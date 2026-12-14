"""Coding axes and the cosine between them (docs/analysis_plans.md, subspace
plan §3.1-3.3).

Input is a per-split table of main effects, one row per electrode x split
(x window): congruency on the two trial halves in `mxA` / `mxB`, switch type in
`myA` / `myB`, as `stability_flexibility_segregation.main_effect_mean_diffs`
(or `compute_sensitivities_per_split(..., main_effects=True)`) writes it. A
table without a `window` column is one window, e.g. a segregation run's
`per_split.csv`.

Per window and split, over the pooled electrodes, with c_A, c_B, s_A, s_B the
congruency and switch vectors on halves A and B:

    cross  = 1/2 [cos(c_A, s_B) + cos(c_B, s_A)]   never two effects from the same trials
    ceil_c = cos(c_A, c_B),   ceil_s = cos(s_A, s_B)   each axis against itself

each averaged over splits; then

    ceiling   = sqrt(ceil_c * ceil_s)    (NaN unless both are > 0)
    alignment = cross / ceiling          0 = separate, 1 = as shared as noise allows

a ratio of split averages, not an average of per-split ratios, since one split's
ceiling can be <= 0. The cosine is uncentred (§3.1); the `_pearson` columns
repeat each number on vectors centred across the pooled electrodes, i.e. the
Pearson r the anatomy reports. Their gap is the part of the sharing that is an
across-the-board shift.

The two tests of §3.2, both needed for "partly shared":
  * Anything shared? `cross_cosine_null` rescored with one factor's labels
    shuffled, tested on the RAW cross cosine, cluster-corrected over windows by
    run length, the test of the decoding figures (`shared_windows`).
  * Not one code? A bootstrap of ceiling - cross (electrodes resampled within
    participant, the paper's main-text unit; `boot_unit='participant'`
    resamples whole participants, the supplement / reviewer version, wider
    because a participant's electrodes share trials): its CI excludes 0.
Windows whose ceilings' CIs include 0 carry no reliable code and are flagged.
`compare_coding_axes` computes all of it from the in-memory tables.
`swap_test` is the permutation version of "not one code" (exchange the two
axes' identities per participant; docs/coding_axes.md §18), and
`single_code` / `single_code_surrogate` make data with the real noise and
one planted code to check it (and the axis decoding) against.

Controls (§3.3): `rt_control` adjusts or RT-matches the trials before scoring
(with a random-subset control for the matching); `remove_mean` is an option of
the scorer; `regress_out` with each electrode's responsiveness is the gain
control (an uncentred cosine is positive for any two effects that both scale
with responsiveness); the region control is a different electrode selection.
"""

import warnings

import numpy as np
import pandas as pd

from . import stability_flexibility_segregation as sfs
from ..utils.resampling import bootstrap_counts

AXIS_COLS = ('mxA', 'mxB', 'myA', 'myB')        # congruency A/B, switch type A/B
DESIGN_COLS = ('congruency', 'switchType', 'incongruent_proportion', 'switch_proportion')
NULL_FACTORS = ('congruency', 'switchType')

# The dot products every cosine is built from: name -> (column, column).
_PAIRS = {'cA_sB': ('mxA', 'myB'), 'cB_sA': ('mxB', 'myA'),
          'cA_cB': ('mxA', 'mxB'), 'sA_sB': ('myA', 'myB'),
          'cA_cA': ('mxA', 'mxA'), 'cB_cB': ('mxB', 'mxB'),
          'sA_sA': ('myA', 'myA'), 'sB_sB': ('myB', 'myB')}


def _complete_rows(per_split):
    """`per_split`'s rows of the electrodes defined on every split and window,
    sorted by window, split and electrode: the order of `axis_arrays`."""
    d = per_split if 'window' in per_split else per_split.assign(window=0)
    n_cells = d.groupby(['window', 'split']).ngroups
    d = d.dropna(subset=list(AXIS_COLS))
    d = d[d.groupby('electrode')['split'].transform('size') == n_cells]
    if d.empty:
        raise ValueError("no electrode has all four effects on every split and window")
    return d.sort_values(['window', 'split', 'electrode'])


def axis_arrays(per_split):
    """``(subjects, {col: (windows, splits, electrodes)})`` for `AXIS_COLS`;
    `subjects` names each electrode's participant, in electrode order.

    Keeps the electrodes defined on every split and window, so every cosine is
    over the same electrodes (the rule `map_reliability` uses). The subspace
    test (`coding_subspaces`) reads its effect matrices from here too."""
    d = _complete_rows(per_split)
    shape = (d['window'].nunique(), d['split'].nunique(), d['electrode'].nunique())
    subjects = d.drop_duplicates('electrode')['subject'].to_numpy()   # electrode order
    return subjects, {c: d[c].to_numpy(float).reshape(shape) for c in AXIS_COLS}


def _pair_products(arrays, center=False):
    """Per electrode, every product in `_PAIRS`: ``{name: (windows, splits,
    electrodes)}``. A cosine over any weighting of the electrodes is a ratio of
    weighted sums of these, which is what makes the bootstrap cheap (a draw is
    a weighting, `utils.resampling.bootstrap_counts`). `center=True` first
    centres each vector across the pooled electrodes (cosine -> Pearson r)."""
    if center:
        arrays = {c: a - a.mean(axis=-1, keepdims=True) for c, a in arrays.items()}
    return {name: arrays[a] * arrays[b] for name, (a, b) in _PAIRS.items()}


def _cosines(sums, weights=None):
    """Split-averaged ``(cross, ceil_c, ceil_s)``, each (windows,) or, with
    `weights` (electrodes, n), (n, windows): one row per weighting."""
    s = {k: (v.sum(-1) if weights is None else v @ weights) for k, v in sums.items()}

    def cos(ab, aa, bb):
        with np.errstate(divide='ignore', invalid='ignore'):
            return s[ab] / np.sqrt(s[aa] * s[bb])

    per_split = (0.5 * (cos('cA_sB', 'cA_cA', 'sB_sB') + cos('cB_sA', 'cB_cB', 'sA_sA')),
                 cos('cA_cB', 'cA_cA', 'cB_cB'), cos('sA_sB', 'sA_sA', 'sB_sB'))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)          # all-NaN windows stay NaN
        out = [np.nanmean(v, axis=1) for v in per_split]         # (windows[, n])
    return tuple(o if weights is None else o.T for o in out)


def _ceiling(ceil_c, ceil_s):
    """sqrt(ceil_c * ceil_s), NaN unless both ceilings are positive."""
    ok = (ceil_c > 0) & (ceil_s > 0)
    return np.where(ok, np.sqrt(np.where(ok, ceil_c * ceil_s, 1.0)), np.nan)


def coding_axis_cosines(per_split):
    """The point estimates of §3.2 per window: cross, the two ceilings, ceiling and
    alignment, as cosines and (``_pearson``) as correlations. One row per window."""
    subjects, arrays = axis_arrays(per_split)
    cross, cc, cs = _cosines(_pair_products(arrays))
    cross_p, cc_p, cs_p = _cosines(_pair_products(arrays, center=True))
    ceiling, ceiling_p = _ceiling(cc, cs), _ceiling(cc_p, cs_p)
    return pd.DataFrame(dict(
        window=np.arange(len(cross)), n_electrodes=len(subjects),
        n_subjects=len(set(subjects)),
        cross=cross, congruency_ceiling=cc, switch_ceiling=cs,
        ceiling=ceiling, alignment=cross / ceiling,
        cross_pearson=cross_p, congruency_ceiling_pearson=cc_p,
        switch_ceiling_pearson=cs_p, ceiling_pearson=ceiling_p,
        alignment_pearson=cross_p / ceiling_p))


def regress_out(per_split, covariate):
    """`per_split` with each of `AXIS_COLS` replaced by its residual on a
    per-electrode `covariate` (a Series indexed by electrode name, e.g. the
    responsiveness of `sfs.add_responsiveness`).

    Separately for every window, split and column (variable x half): each
    participant's electrodes are centred, effect and covariate alike, and one
    slope is fitted across the pooled centred electrodes and removed. This takes
    out each participant's mean effect (what `remove_mean` takes out, here at
    the level of the effects) and the part of every effect that scales with the
    covariate across a participant's electrodes. One pooled slope, not one per
    participant, so participants with few electrodes are not overfitted. It is
    the anatomy's control (`prepare_continuous`: regress on responsiveness,
    centre within participant), with the participant means in the fit.

    Apply it to the real table and to every null draw alike. A participant with
    a single electrode is left with zeros (nothing within it to compare); NaN
    effects stay NaN and are left out of the fit. The bootstrap then resamples
    the residuals; the fit is not redone per draw."""
    d = per_split if 'window' in per_split else per_split.assign(window=0)
    r = d['electrode'].map(covariate).to_numpy(float)
    by_subject = d.groupby(['subject', 'window', 'split'], sort=False).ngroup().to_numpy()
    by_cell = d.groupby(['window', 'split'], sort=False).ngroup().to_numpy()

    def group_sum(groups, v):                        # each row gets its group's sum
        return np.bincount(groups, v, groups.max() + 1)[groups]

    out = per_split.copy()
    for col in AXIS_COLS:
        y = d[col].to_numpy(float)
        ok = np.isfinite(y) & np.isfinite(r)
        y0, r0 = np.where(ok, y, 0.0), np.where(ok, r, 0.0)
        with np.errstate(divide='ignore', invalid='ignore'):
            n = group_sum(by_subject, ok.astype(float))
            yc = np.where(ok, y0 - group_sum(by_subject, y0) / n, 0.0)
            rc = np.where(ok, r0 - group_sum(by_subject, r0) / n, 0.0)
            slope = group_sum(by_cell, rc * yc) / group_sum(by_cell, rc * rc)
        out[col] = np.where(ok, yc - np.nan_to_num(slope) * rc, np.nan)
    return out


RT_CONTROLS = ('none', 'adjust', 'match', 'random')
_RT_GROUPS = ('congruency', 'switchType')        # the factors whose RT is matched


def rt_control(labels, hg_windows, mode='none', n_bins=10, seed=0):
    """The RT control of §3.3, applied to the trials before they are scored.

    'adjust'  removes the RT-linked part of each trial's HG in every window,
              electrode by electrode: `rt_adjust_hg`, the pooled within-design-
              cell slope of HG on RT (as RT_ADJUST_HG in the segregation run).
              Trials without an RT get NaN HG and drop out of the cell means.
    'match'   keeps the subset of each participant's trials in which the four
              congruency x switch-type cells have the same RT distribution
              (`rt_match` with `n_bins` quantile bins: A4's RT_MATCH=rt).
    'random'  the control for 'match': as many trials per participant and cell
              as 'match' keeps, drawn without regard to RT
              (`count_matched_random`). A cross cosine that drops under 'match'
              but not under 'random' is the RT-linked part; a drop under both is
              the smaller sample.
    'none'    the inputs unchanged.

    Trials are kept or dropped per participant, so all of a participant's
    electrodes keep the same trials and the shared halves stay shared.

    `labels` and `hg_windows` are as for
    `stability_flexibility_segregation.main_effect_mean_diffs`; `labels` needs
    an `rt` column. Returns ``(labels, hg_windows, report)`` with `report` a
    dict of tables to save: the per-electrode, per-window slopes for 'adjust';
    the per-participant RT differences before and after, and their summary, for
    'match' and 'random'; empty for 'none'.
    """
    if mode not in RT_CONTROLS:
        raise ValueError(f"mode must be one of {RT_CONTROLS}; got {mode!r}")
    hg_windows = np.asarray(hg_windows, float)
    if mode == 'none':
        return labels, hg_windows, {}
    if mode == 'adjust':
        from .stability_flexibility_brain_behavior import rt_adjust_hg
        columns, slopes = [], []
        for w in range(hg_windows.shape[1]):
            adjusted, slope = rt_adjust_hg(labels.assign(hg=hg_windows[:, w]))
            columns.append(adjusted['hg'].to_numpy(float))
            slopes.append(slope.assign(window=w))
        return (labels, np.column_stack(columns),
                {'rt_adjust_slopes': pd.concat(slopes, ignore_index=True)})

    from src.analysis.utils import rt_matching as rtm
    trials = labels.drop_duplicates(['subject', 'trial']).reset_index(drop=True)
    within = ('subject',)
    keep = rtm.rt_match(trials, _RT_GROUPS, within=within, rt_col='rt',
                        n_bins=n_bins, seed=seed)
    if mode == 'random':
        keep = rtm.count_matched_random(trials, keep, _RT_GROUPS, within=within,
                                        rt_col='rt', seed=seed)
    contrasts = rtm.rt_contrast_table(trials, keep, _RT_GROUPS, within=within, rt_col='rt')
    kept = pd.MultiIndex.from_frame(trials.loc[keep.to_numpy(), ['subject', 'trial']])
    rows = pd.MultiIndex.from_frame(labels[['subject', 'trial']]).isin(kept)
    return (labels.loc[rows].reset_index(drop=True), hg_windows[rows],
            {f'rt_{mode}_contrasts': contrasts,
             f'rt_{mode}_summary': rtm.summarize_rt_contrasts(contrasts)})


def permute_within_cells(df, factors, rng):
    """`df` with the labels of `factors` (one design column, or several moved
    together) shuffled among each participant's trials that share the other
    design factors (§3.2).

    One permutation per participant, applied to all of its electrodes: they share
    trials, so their trial-to-trial noise is correlated, and permuting each
    electrode separately would make that noise independent and the null too
    narrow. Swapping only within cells of the other factors keeps the design
    (cell counts, and congruency's correlation with incProp) and destroys only
    the effects of `factors`. Several factors are permuted as one: each trial
    keeps a real combination of their levels, e.g. both proportions of one
    block."""
    factors = [factors] if isinstance(factors, str) else list(factors)
    others = [c for c in DESIGN_COLS if c not in factors]
    trials = (df.drop_duplicates(['subject', 'trial'])[['subject', 'trial', *factors, *others]]
              .reset_index(drop=True))
    orig = trials[factors].to_numpy()
    new = orig.copy()
    for idx in trials.groupby(['subject', *others], dropna=False).indices.values():
        new[idx] = orig[rng.permutation(idx)]
    rows = pd.MultiIndex.from_frame(trials[['subject', 'trial']]).get_indexer(
        pd.MultiIndex.from_frame(df[['subject', 'trial']]))
    out = df.copy()
    for j, factor in enumerate(factors):
        out[factor] = new[rows, j]
    return out


def null_draws(df, hg_windows, factor, n_perm=1000, n_splits=20, seed=0,
               remove_mean=False, effect='main'):
    """Yield `n_perm` per-split tables rescored with `factor` ('congruency' or
    'switchType') shuffled: the draws of the "no code for `factor`" null (§3.2).

    Each draw shuffles `factor` with `permute_within_cells` and rescores every
    window with `main_effect_mean_diffs` on `n_splits` fresh halves; the other
    factor's effects stay real. `df` and `hg_windows` are as for
    `main_effect_mean_diffs`. Every draw is seeded from `seed`, so the null is
    reproducible from it. Any statistic of the real per-split table can be
    recomputed on each draw: `cross_cosine_null` takes the cross cosine, the
    subspace test (`coding_subspaces.subspace_null_stats`) its own numbers, and
    one pass of this generator can feed both. `effect` is passed to
    `main_effect_mean_diffs`; shuffling `factor` within the cells of the other
    three factors destroys its interaction with the proportion too, so the
    same shuffle is the null for `effect='interaction'`."""
    if factor not in NULL_FACTORS:
        raise ValueError(f"factor must be one of {NULL_FACTORS}; got {factor!r}")
    rng = np.random.default_rng(seed)
    for _ in range(n_perm):
        yield sfs.main_effect_mean_diffs(
            permute_within_cells(df, factor, rng), hg_windows, n_splits=n_splits,
            seed=int(rng.integers(2 ** 31)), remove_mean=remove_mean, effect=effect)


def cross_cosine(per_split):
    """The split-averaged raw cross cosine per window (the `cross` column of
    `coding_axis_cosines`), without the rest of the table: what a null draw
    records."""
    _, arrays = axis_arrays(per_split)
    return _cosines(_pair_products(arrays))[0]


def cross_cosine_null(df, hg_windows, factor, n_perm=1000, n_splits=20, seed=0,
                      remove_mean=False):
    """The raw cross cosine per window with `factor` shuffled: an
    (n_perm, windows) array, the "no code for `factor`" null of §3.2
    (`null_draws`, scored with `cross_cosine`).

    The observed cross cosine averages more splits (200) than each null draw
    (`n_splits`); averaging fewer splits only widens the null, so the test is
    conservative."""
    return np.array([cross_cosine(per) for per in null_draws(
        df, hg_windows, factor, n_perm=n_perm, n_splits=n_splits, seed=seed,
        remove_mean=remove_mean)])


def shared_windows(cross, null, percentile=95, cluster_percentile=95):
    """Boolean per window: inside a run of windows where the cross cosine is above
    the null's pointwise `percentile`, whose LENGTH (number of windows) is above
    the `cluster_percentile` of the longest runs the null draws produce, each
    null draw scored once against the other draws' thresholds.

    The decoding figures' test, called here
    (`find_significant_clusters_of_series_vs_distribution_based_on_percentile`),
    so every time-resolved test in the paper judges clusters with the same code.

    Length assumes the null draws decorrelate across windows. Each draw is one
    shuffle scored in every window; if a draw stayed high everywhere, the null's
    longest runs would span the whole stretch and no real run could be longer.
    The real nulls are far from that (docs/coding_axes.md §9: the 95th
    percentile of the null's longest run is 4 of 21 windows in the main run).
    With a single window there is nothing to cluster, so it is the pointwise
    test."""
    from src.analysis.decoding.accuracy_stats import (
        find_significant_clusters_of_series_vs_distribution_based_on_percentile as clusters_above)
    cross = np.asarray(cross, float).reshape(-1)
    mask = np.zeros(len(cross), bool)
    for start, end in clusters_above(cross, null, percentile=percentile,
                                     cluster_percentile=cluster_percentile):
        mask[start:end + 1] = True
    return mask


def _bootstrap(products, subjects, n_boot, rng, unit='electrode', chunk=200):
    """Bootstrap draws of (cross, ceil_c, ceil_s), each (n_boot, windows).
    `unit` as `utils.resampling.bootstrap_counts`: 'electrode' (default, the
    paper's main-text unit) resamples each participant's electrodes;
    'participant' resamples whole participants, the independent units, which
    gives wider intervals (the supplement / reviewer version)."""
    draws = []
    for start in range(0, n_boot, chunk):
        weights = bootstrap_counts(subjects, min(chunk, n_boot - start), rng, unit).T
        draws.append(_cosines(products, weights))
    return tuple(np.concatenate(d) for d in zip(*draws))


def compare_coding_axes(per_split, null=None, n_boot=2000, seed=0, alpha=0.05,
                        boot_unit='electrode'):
    """Everything §3.2 reports, per window, and its summary.

    `per_split` is the real-label table (module docstring). `null` maps a factor
    to its `cross_cosine_null` array; without it the shuffle test is skipped.
    Returns ``(table, summary)``. `table` has the `coding_axis_cosines` columns
    plus, per window:

        congruency_ceiling_lo/_hi, switch_ceiling_lo/_hi   bootstrap CIs
        cross_lo/_hi, ceiling_lo/_hi                         bootstrap CIs (the
                        error bands of the cosine figure)
        reliable        both ceilings' CIs exclude 0 (grey out the rest)
        gap_lo/_hi      CI of ceiling - cross
        not_one_code    reliable and gap_lo > 0
        alignment_lo/_hi
        null_lo_<f>/null_hi_<f>   the `alpha` and 1 - `alpha` percentiles of the
                        null: the band to plot, whose upper edge is the test's
                        threshold
        p_<f>           pointwise one-sided permutation p of the raw cross cosine
        shared_<f>      cluster-corrected, `shared_windows`
        shared          shared under every factor's null: neither "no congruency
                        code" nor "no switch code" explains the cross cosine

    CIs are the central 1 - `alpha` of the bootstrap, which resamples
    `boot_unit` ('electrode', default: electrodes within participant;
    'participant': whole participants), and so are `reliable` and `not_one_code`. `summary` holds the
    alignment averaged over the reliable windows with its bootstrap CI (the
    number for the text), the windows of each marked run, and the settings.
    """
    subjects, arrays = axis_arrays(per_split)
    products = _pair_products(arrays)
    table = coding_axis_cosines(per_split)
    grid_cols = [c for c in ('window_tmin', 'window_tmax', 'window_center') if c in per_split]
    if grid_cols:
        grid = per_split.drop_duplicates('window')[['window', *grid_cols]]
        table = table.merge(grid, on='window', how='left')

    rng = np.random.default_rng(seed)
    b_cross, b_cc, b_cs = _bootstrap(products, subjects, n_boot, rng, boot_unit)
    b_ceiling = _ceiling(b_cc, b_cs)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        b_align = b_cross / b_ceiling
        q = [100 * alpha / 2, 100 * (1 - alpha / 2)]
        for name, draws in (('congruency_ceiling', b_cc), ('switch_ceiling', b_cs),
                            ('gap', b_ceiling - b_cross), ('alignment', b_align),
                            ('cross', b_cross), ('ceiling', b_ceiling)):
            table[f'{name}_lo'], table[f'{name}_hi'] = np.nanpercentile(draws, q, axis=0)
    table['reliable'] = (table['congruency_ceiling_lo'] > 0) & (table['switch_ceiling_lo'] > 0)
    table['not_one_code'] = table['reliable'] & (table['gap_lo'] > 0)

    for factor, draws in (null or {}).items():
        draws = np.asarray(draws, float)
        table[f'null_lo_{factor}'], table[f'null_hi_{factor}'] = np.percentile(
            draws, [100 * alpha, 100 * (1 - alpha)], axis=0)
        table[f'p_{factor}'] = ((draws >= table['cross'].to_numpy()).sum(0) + 1) / (len(draws) + 1)
        table[f'shared_{factor}'] = shared_windows(
            table['cross'], draws, percentile=100 * (1 - alpha),
            cluster_percentile=100 * (1 - alpha))
    if null:
        table['shared'] = table[[f'shared_{f}' for f in null]].all(axis=1)

    reliable = table['reliable'].to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        b_mean = np.nanmean(b_align[:, reliable], axis=1) if reliable.any() else np.full(n_boot, np.nan)
    summary = dict(
        n_electrodes=int(table['n_electrodes'].iloc[0]),
        n_subjects=int(table['n_subjects'].iloc[0]),
        n_windows=len(table), n_reliable_windows=int(reliable.sum()),
        alignment_reliable_mean=(float(table.loc[reliable, 'alignment'].mean())
                                 if reliable.any() else None),
        alignment_reliable_ci=([float(v) for v in np.nanpercentile(b_mean, q)]
                               if reliable.any() else None),
        not_one_code_windows=table.loc[table['not_one_code'], 'window'].tolist(),
        shared_windows=(table.loc[table['shared'], 'window'].tolist() if null else None),
        n_boot=n_boot, boot_unit=boot_unit, seed=seed, alpha=alpha,
        n_perm={f: int(len(d)) for f, d in (null or {}).items()})
    return table, summary


# ---------------------------------------------------------------------------
# "Not one code?" as a permutation test: exchange the two axes' identities
# ---------------------------------------------------------------------------

def _participant_sums(x, index, n):
    """(windows, splits, electrodes) -> (participants, windows, splits): each
    participant's sum over its electrodes (`index` maps electrode -> participant)."""
    out = np.zeros((n,) + x.shape[:2])
    np.add.at(out, index, np.moveaxis(x, -1, 0))
    return out


def _swap_cosines(totals, deltas, z):
    """Split-averaged (cross, cos_C, cos_T), each (draws, windows), with the
    half-B congruency and switch effects of the participants where `z`
    (draws, participants) is 1 exchanged. `totals` hold every dot product
    with nobody swapped, `deltas` each participant's change in it on swapping
    (`swap_test`)."""
    d = {k: totals[k][None] + np.tensordot(z, v, axes=([1], [0])) for k, v in deltas.items()}
    aa, ss = totals['cA_cA'][None], totals['sA_sA'][None]

    def cos(ab, a2, b2):
        with np.errstate(divide='ignore', invalid='ignore'):
            return ab / np.sqrt(a2 * b2)
    cross = 0.5 * (cos(d['cA_sB'], aa, d['sB_sB']) + cos(d['sA_cB'], ss, d['cB_cB']))
    cos_c = cos(d['cA_cB'], aa, d['cB_cB'])
    cos_t = cos(d['sA_sB'], ss, d['sB_sB'])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return tuple(np.nanmean(v, axis=-1) for v in (cross, cos_c, cos_t))


def ceiling_gap(cross, cos_c, cos_t):
    """G = cos_C * cos_T - cross * |cross|: the squared form of ceiling - cross,
    about 0 under a single code and defined whatever the ceilings' signs."""
    return cos_c * cos_t - cross * np.abs(cross)


def swap_test(per_split, summary_windows=None, n_perm=1000, seed=0, alpha=0.05,
              chunk=250):
    """Were the two codes one? A permutation test that exchanges the axes'
    identities (docs/coding_axes.md §18).

    Under a single code the congruency and switch axes are the same direction
    up to noise, so which is which does not matter. Each draw picks every
    participant with probability 0.5 and, for those picked, exchanges the
    congruency and switch effects of all of their electrodes in half B of
    every split: their ceiling pairs become cross pairs and back. The same
    assignment holds in every split and window. The statistic, per window, is
    `ceiling_gap` of the split-averaged cosines.

    Before permuting, each half's switch effects are rescaled to the norm (over
    the pooled electrodes) of the congruency effects in the same half, split
    and window; every cosine is unchanged, but the swapped vectors are then on
    the same scale as what they replace.

    `per_split` is the real-label table (module docstring); `summary_windows`
    (window indices or a boolean mask) are the windows G is averaged over for
    the one-number test (the paper uses the windows shared under both
    label-shuffle nulls, chosen on the cross cosine alone). Draws are seeded
    from `seed`; the observed assignment (nobody swapped) is not among them.

    Returns ``(table, summary, null)``: `table` one row per window with
    cross, cos_C, cos_T, G, the null's (1 - alpha) percentile `null_hi`,
    pointwise one-sided `p` and `cluster` (inside a run of windows above
    `null_hi` longer than the null's runs: `shared_windows`); `summary` the
    cluster windows, the window-averaged G with its permutation p
    (1 + draws at least as large) / (n_perm + 1), and the settings; `null`
    the (n_perm, windows) G of every draw."""
    subjects, a = axis_arrays(per_split)
    with np.errstate(divide='ignore', invalid='ignore'):
        scale = {h: np.linalg.norm(a[f'mx{h}'], axis=-1, keepdims=True)
                 / np.linalg.norm(a[f'my{h}'], axis=-1, keepdims=True) for h in 'AB'}
    cA, cB = a['mxA'], a['mxB']
    sA, sB = a['myA'] * scale['A'], a['myB'] * scale['B']
    names, index = np.unique(subjects, return_inverse=True)
    n_subj = len(names)
    ps = {k: _participant_sums(x, index, n_subj) for k, x in dict(
        cA_sB=cA * sB, cA_cB=cA * cB, sA_cB=sA * cB, sA_sB=sA * sB,
        cB_cB=cB * cB, sB_sB=sB * sB, cA_cA=cA * cA, sA_sA=sA * sA).items()}
    totals = {k: v.sum(0) for k, v in ps.items()}
    # what swapping one participant changes: B's congruency <-> switch
    deltas = dict(cA_sB=ps['cA_cB'] - ps['cA_sB'], cA_cB=ps['cA_sB'] - ps['cA_cB'],
                  sA_cB=ps['sA_sB'] - ps['sA_cB'], sA_sB=ps['sA_cB'] - ps['sA_sB'],
                  cB_cB=ps['sB_sB'] - ps['cB_cB'], sB_sB=ps['cB_cB'] - ps['sB_sB'])

    cross, cos_c, cos_t = (v[0] for v in _swap_cosines(totals, deltas, np.zeros((1, n_subj))))
    observed = ceiling_gap(cross, cos_c, cos_t)
    rng = np.random.default_rng(seed)
    null = []
    for start in range(0, n_perm, chunk):
        z = (rng.random((min(chunk, n_perm - start), n_subj)) < 0.5).astype(float)
        null.append(ceiling_gap(*_swap_cosines(totals, deltas, z)))
    null = np.concatenate(null)

    pct = 100 * (1 - alpha)
    table = pd.DataFrame(dict(window=np.arange(len(observed)), cross=cross, cos_C=cos_c,
                              cos_T=cos_t, G=observed))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        table['null_hi'] = np.nanpercentile(null, pct, axis=0)
    table['p'] = ((null >= observed).sum(0) + 1) / (n_perm + 1)
    table['cluster'] = shared_windows(observed, null, percentile=pct, cluster_percentile=pct)

    summary = dict(n_perm=n_perm, seed=seed, alpha=alpha, n_subjects=n_subj,
                   n_electrodes=len(subjects),
                   cluster_windows=table.loc[table['cluster'], 'window'].tolist(),
                   any_cluster=bool(table['cluster'].any()))
    if summary_windows is not None:
        mask = np.zeros(len(observed), bool)
        sw = np.asarray(summary_windows)
        mask[sw if sw.dtype != bool else np.flatnonzero(sw)] = True
        if mask.any():
            obs_mean = float(np.nanmean(observed[mask]))
            null_mean = np.nanmean(null[:, mask], axis=1)
            summary.update(summary_windows=np.flatnonzero(mask).tolist(), mean_G=obs_mean,
                           p_mean=float(((null_mean >= obs_mean).sum() + 1) / (n_perm + 1)))
        else:
            summary.update(summary_windows=[], mean_G=None, p_mean=None)
    return table, summary, null


def single_code(per_split):
    """The one code `single_code_surrogate` plants, fitted to the real axes:
    per window, one unit pattern u over electrodes, the bisector of the
    observed congruency and switch axes (each averaged over splits and halves),
    and the two effects' sizes a and b, with a^2 and b^2 the observed
    reproducible energies, split-averaged sum_e c_A c_B and s_A s_B (0 where
    negative). In expectation each planted axis then has the observed
    split-half reliability and size, while the two are one code.

    `per_split` is the real-label table. Returns a small dict (electrodes,
    `pattern` (windows, electrodes), `size_c`, `size_s` (windows,)), cheap to
    pass to parallel workers."""
    subjects, a = axis_arrays(per_split)
    electrodes = _complete_rows(per_split).drop_duplicates('electrode')['electrode'].to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        c_bar = 0.5 * (a['mxA'] + a['mxB']).mean(1)          # (windows, electrodes)
        s_bar = 0.5 * (a['myA'] + a['myB']).mean(1)
        unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
        pattern = np.nan_to_num(unit(unit(c_bar) + unit(s_bar)))
        energy_c = np.nanmean((a['mxA'] * a['mxB']).sum(-1), 1)
        energy_s = np.nanmean((a['myA'] * a['myB']).sum(-1), 1)
    return dict(electrodes=electrodes, pattern=pattern,
                size_c=np.sqrt(np.clip(energy_c, 0, None)),
                size_s=np.sqrt(np.clip(energy_s, 0, None)))


def real_noise(df, hg, rng):
    """The real trial-to-trial noise under a fresh random design: the base of
    every planted-signal check (`single_code_surrogate`,
    `coding_trajectories.planted_adaptation_surrogate`).

    Each electrode's HG minus its mean in each of the 16 design cells
    (congruency x switch type x both proportions), per column, so every real
    condition effect is removed and the noise is kept. Each participant's
    trials are then reassigned to the design cells at random (one permutation
    per participant, shared by its electrodes, so the noise correlations
    between electrodes are kept; cell counts are kept), so each call gives a
    fresh noise draw.

    `df` as for `main_effect_mean_diffs`; `hg` (rows of `df`, columns), any
    columns (windows, axis-window means, or both side by side). Returns
    ``(df, noise)``: the relabelled trials and their noise, row for row."""
    hg = np.asarray(hg, float)
    design = list(DESIGN_COLS)
    cell = df.groupby(['electrode', *design], sort=False, dropna=False).ngroup().to_numpy()
    sums = np.zeros((cell.max() + 1, hg.shape[1]))
    counts = np.zeros_like(sums)
    ok = np.isfinite(hg)
    np.add.at(sums, cell, np.where(ok, hg, 0.0))
    np.add.at(counts, cell, ok.astype(float))
    with np.errstate(divide='ignore', invalid='ignore'):
        noise = hg - (sums / counts)[cell]
    return permute_within_cells(df, design, rng), noise   # every factor: within participant


def single_code_surrogate(df, hg_windows, code, rng):
    """Trial data with ONE planted code, the real noise and design: the
    simulation that checks `swap_test` and the axis decoding against what a
    single code plus noise gives.

    1. Noise: `real_noise`.
    2. Code: `code` (from `single_code`): the congruency effect size_c * u and
       the switch effect size_s * u, added as +/- half the effect on each
       factor's two levels. Electrodes not in `code` get none.

    `df`, `hg_windows` as for `main_effect_mean_diffs`. Returns
    ``(df, hg_windows)`` to score like the real data."""
    out, noise = real_noise(df, hg_windows, rng)
    work, _ = sfs._proportion_work(out)
    sign_c = np.where(work['_scond'].to_numpy() == 1.0, 0.5, -0.5)
    sign_s = np.where(work['_fcond'].to_numpy() == 1.0, 0.5, -0.5)
    pos = pd.Index(code['electrodes']).get_indexer(out['electrode'].to_numpy())
    pattern = np.where(pos[:, None] >= 0, code['pattern'].T[np.clip(pos, 0, None)], 0.0)
    planted = pattern * (sign_c[:, None] * code['size_c'] + sign_s[:, None] * code['size_s'])
    return out, noise + planted
