"""Trajectories of the four condition means in the coding plane
(docs/analysis_plans.md, subspace plan §4), and adaptation as block-split
projections onto the same axes (§6). The worked math is in
docs/walkthroughs/subspace_math_walkthrough.md §6.

For every split of each participant's trials into halves A and B:

1. **Axes on half A.** The congruency axis c and the switch axis s, each
   electrode's main effect on HG averaged over an axis window (0-1.5 s for the
   main figure), scored exactly as the coding axes are
   (`main_effect_mean_diffs`, proportion blocks weighted equally).
2. **Coordinates in the plane span{c, s}** (`coordinates`). 'oblique' (the
   default, the main figure): a cell's in-plane part written as
   x c_hat + y s_hat (`_oblique`), so a change along either axis moves only
   that coordinate. The axes are not perpendicular (cos(c, s) is in the
   summary), so distances on the plot are not distances in electrode space.
   'orthonormal': Gram-Schmidt, congruency first,

       x = c / |c|                          pure congruency
       y = s_perp / |s_perp|,  s_perp = s - (s . x) x
                                            switch beyond what it shares with c

   which keeps distances but hands the part the codes share to congruency.

3. **Cells on half B.** Each electrode's mean HG in the four congruency x
   switch-type cells at every time bin, each the equal-weight mean of its four
   proportion blocks (incProp x switchProp), so no block difference leaks in.
   Centred: the mean of the four cells is subtracted at each time bin, which
   removes the evoked response they all share.
4. **Project:** a cell's coordinates at time t come from p(t) . c_hat and
   p(t) . s_hat, summed over the pooled electrodes.

Then the same with the halves swapped, and everything averaged over splits.
Axes and cells never come from the same trials, so noise in the axes cannot
push the cells apart.

Every quantity is a ratio of sums over electrodes, so it is computed from
per-electrode sums, and a bootstrap (electrodes within participant by
default, `boot_unit`) only re-weights them.

**How much of the condition-dependent activity the plane holds** (§4 step 5),
per time bin and overall:

    plane_fraction          sum (x^2 + y^2) / sum |p|^2  over the four centred cells,
                            x, y orthonormal whatever `coordinates` is,
                            on the held-out half. Noise fills every one of the
                            ~400 electrode directions, so this is a lower bound;
                            a random plane would get about 2 / n_electrodes.
    plane_fraction_signal   the same with noise removed by crossing the halves:
                            sum [x_AB x_BA + y_AB y_BA] / sum p_A . p_B, where
                            x_AB is x from A's axes and B's cells. Independent
                            noise averages out of both sums, so this estimates
                            the share of the condition-dependent SIGNAL in the
                            plane (as estimated from noisy axes). Noisy; can
                            leave [0, 1] where there is little signal.

**Adaptation as block-split separations** (plan §6, `block_separations`): on
the same axes and halves, within each of the four proportion blocks
(incProp x switchProp), the held-out congruency separation

    mean(IS, IR) - mean(CS, CR)               (switch types weighted equally)

and the switch separation, mean(IS, CS) - mean(IR, CR), each in the same
oblique coordinates as the trajectories: a component along the congruency
axis and one along the switch axis (`axis` column). The double dissociation
predicts that the congruency separation changes with incProp but not
switchProp along the congruency axis, and the switch separation with
switchProp but not incProp along the switch axis. An oblique coordinate
changes only with a change along its own axis, so an adaptation of the part
the codes share is not counted on both. The coordinates are linear, so the
oblique change with a proportion is exactly the `proportion_trajectories`
change of the same variable x proportion. `coordinates='projection'` gives
the dot products with the unit c and s axes instead (the main analysis
before 2026-11-28), which count the shared part on both axes. (The earlier
unique axes, each axis's part orthogonal to the other, gave the oblique
coordinate times sin(c, s), split by split, and were dropped.)

**Is a block change bigger than chance?** (`block_null`): the two proportion
labels shuffled together among each participant's trials of the same
congruency x switch-type cell, so every trial keeps a real block, then
everything rescored on fresh halves. Under "the blocks do not matter" every
block contrast and proportion change is centred on 0; `block_separations` and
`proportion_trajectories` take the draws as `null=` and report a two-sided
permutation p. Trials are exchanged across blocks, which were run at different
times, so slow drift that the blocks would carry in the data is not in the
null.

**Adaptation as trajectories** (plan §6, `proportion_trajectories`): each
variable crossed with each proportion gives four conditions, the variable's two
levels in the 25 % and 75 % blocks of that proportion (e.g. i25, c25, i75,
c75), every other factor weighted equally. Their held-out means are drawn on
the congruency and switch axes themselves, in oblique coordinates: a
condition's activity in the plane written as a c_hat + b s_hat. The axes are
not perpendicular, so this is not the projection; it makes a change along
c_hat move only a, and one along s_hat only b, which is what the prediction is
about. These are the coordinates of the trajectories and block separations.
"""

import warnings

import numpy as np
import pandas as pd

from . import coding_axes as ca
from . import stability_flexibility_segregation as sfs
from ..utils.resampling import bootstrap_counts

# The four cells in (`_scond`, `_fcond`) levels (1 = incongruent / switch), and
# the four proportion blocks, (incProp, switchProp), in (`_smod`, `_fmod`)
# levels (1 = low proportion).
CELLS = {'incongruent-switch': (1.0, 1.0), 'incongruent-repeat': (1.0, 0.0),
         'congruent-switch': (0.0, 1.0), 'congruent-repeat': (0.0, 0.0)}
BLOCKS = {('low', 'low'): (1.0, 1.0), ('low', 'high'): (1.0, 0.0),
          ('high', 'low'): (0.0, 1.0), ('high', 'high'): (0.0, 0.0)}
_SYSTEM = {'cells': (('_scond', '_fcond', '_smod', '_fmod'),
                     tuple((*cell, *block) for cell in CELLS.values() for block in BLOCKS.values()))}
TRAJECTORY_COORDINATES = ('oblique', 'orthonormal')
# Block-separation coordinates -> the suffix of their output files and of their
# `block_null` key ('contrasts' + suffix); the main analysis has none.
BLOCK_COORDINATES = {'oblique': '', 'projection': '_projection'}
# Each variable's separation as weights over CELLS (the other variable's
# levels weighted equally), and the two proportion effects (low - high) as
# weights over BLOCKS (the other proportion weighted equally).
_SEPARATION = {'congruency': np.array([0.5, 0.5, -0.5, -0.5]),
               'switchType': np.array([0.5, -0.5, 0.5, -0.5])}
_PROPORTION = {'incProp': np.array([0.5, 0.5, -0.5, -0.5]),
               'switchProp': np.array([0.5, -0.5, 0.5, -0.5])}
# The proportion each variable's own adaptation runs over (LWPC, LWPS).
OWN_PROPORTION = {'congruency': 'incProp', 'switchType': 'switchProp'}
_TRAJECTORY_SUMS = ('cc', 'ss', 'cs', 'cQ', 'sQ', 'PP', 'PAPB')
_PROJECTION_SUMS = ('cc', 'ss', 'cs', 'cQ', 'sQ')
# The block-balanced cells as weights over (cell, block): cell n, blocks equal.
_CELL_WEIGHTS = np.repeat(np.eye(len(CELLS))[:, :, None], len(BLOCKS), -1) / len(BLOCKS)
# Each variable's index into the CELLS levels and the names of its levels 1 and
# 0, and each proportion's index into the BLOCKS levels (level 1 = low = 25 %).
_LEVELS = {'congruency': (0, ('i', 'c')), 'switchType': (1, ('s', 'r'))}
_PROPS = {'incProp': 0, 'switchProp': 1}


def axis_window_means(hg, times, windows):
    """Each row's mean HG over each axis window: (rows, len(windows)).

    `hg` holds equal-length time courses (the `hg` column of a long table built
    with ``assemble_long_df(..., time_courses=True)``), `times` their sample
    times (s), `windows` a list of (tmin, tmax) in s, both ends included."""
    x = np.vstack(np.asarray(hg))
    times = np.asarray(times, float)
    cols = []
    for tmin, tmax in windows:
        sel = (times >= tmin - 1e-9) & (times <= tmax + 1e-9)
        if not sel.any():
            raise ValueError(f"axis window [{tmin}, {tmax}] s has no samples in "
                             f"[{times[0]:.3f}, {times[-1]:.3f}] s")
        cols.append(x[:, sel].mean(axis=1))
    return np.column_stack(cols)


def cell_block_means(df, hg_windows, halves, remove_mean=False):
    """Per participant, each electrode's mean HG in the four congruency x
    switch-type cells within each of the four proportion blocks, every time
    bin, split and half. Yields ``(subject, electrodes, means)`` with `means`
    (electrodes, time bins, splits, 2 halves, 4 cells, 4 blocks), in `CELLS`
    and `BLOCKS` order; NaN where a cell has no trial in that block and half.
    The mean over the last axis is the block-balanced cell mean."""
    for subj, elecs, cm in sfs.half_cell_means(df, hg_windows, _SYSTEM, halves, remove_mean):
        means, _ = cm['cells']                          # (..., 16) cell-major
        yield subj, elecs, means.reshape(*means.shape[:-1], len(CELLS), len(BLOCKS))


def _participant_axes(axes, subj, elecs):
    """{col: (electrodes, axis windows, splits)} for one participant, from the
    `main_effect_mean_diffs` table (electrode-major, then window, then split)."""
    a = axes[axes['subject'] == subj]
    n_ax, n_sp = a['window'].nunique(), a['split'].nunique()
    if not np.array_equal(a['electrode'].to_numpy()[::n_ax * n_sp], elecs):
        raise RuntimeError(f"axis and cell electrodes are not in the same order for {subj}")
    return {c: a[c].to_numpy(float).reshape(len(elecs), n_ax, n_sp)
            for c in ('mxA', 'mxB', 'myA', 'myB')}


def trajectory_sums(df, hg_windows, axis_hg, n_splits=200, seed=0, remove_mean=False,
                    by='participant'):
    """Per-participant (or, `by='electrode'`, per-electrode) sums everything in
    the trajectories is built from.

    `df` is the long table (one row per electrode x trial, with `trial` and the
    four design columns); `hg_windows` (rows of `df`, time bins) the HG the
    cells are averaged from; `axis_hg` (rows of `df`, n_axes) each trial's HG
    averaged over each axis window. Both go through `remove_mean` if set.

    Directions: d = 0 takes the axes from half A and the cells from half B,
    d = 1 the reverse. Returns ``(sums, info)``: `sums` maps a name to a
    (units, ...) array, one unit per participant (`by='participant'`, enough
    for a total, as the null needs) or per kept electrode (`by='electrode'`,
    which the bootstrap needs: any weighting of electrodes or participants is
    then a weighted sum over units),

        cc, ss, cs      c.c, s.s, c.s                 (n_axes, splits, 2)
        cQ, sQ          c.p, s.p of every cell in every proportion block,
                        uncentred      (n_axes, splits, 2, time, 4 cells, 4 blocks)
        PP              |p|^2 summed over the cells   (splits, 2, time)
        PAPB            p_A . p_B summed over cells   (splits, time)

    with p a centred block-balanced cell mean in PP and PAPB. A projection is
    linear, so the projection of any combination of cell means (a
    block-balanced cell, a separation, a proportion condition) is the same
    combination of cQ (sQ); `_projections` forms it.

    over each participant's electrodes defined everywhere (axes on every split
    and axis window; every cell of every block on every split, half and time
    bin). `info` has the subjects, the electrodes kept and dropped per
    participant, `electrodes` (the kept ones' names) and `unit_subjects`, each
    unit's participant.
    """
    axis_hg = np.asarray(axis_hg, float)
    if axis_hg.ndim == 1:
        axis_hg = axis_hg[:, None]
    halves = sfs.shared_halves(df, n_splits=n_splits, seed=seed)
    axes = sfs.main_effect_mean_diffs(df, axis_hg, remove_mean=remove_mean, halves=halves)
    if by not in ('participant', 'electrode'):
        raise ValueError(f"by must be 'participant' or 'electrode', not {by!r}")
    parts = {k: [] for k in _TRAJECTORY_SUMS}
    info = dict(subjects=[], n_kept=[], n_dropped=[], unit_subjects=[], electrodes=[])
    # per-electrode products, then summed over the participant's electrodes
    # unless the units are electrodes
    unit = (lambda x: x) if by == 'electrode' else (lambda x: x.sum(0))
    for subj, elecs, blocks in cell_block_means(df, hg_windows, halves, remove_mean):
        ax = _participant_axes(axes, subj, elecs)
        c = np.stack([ax['mxA'], ax['mxB']], -1)        # (e, axes, splits, d): d=0 -> A
        s = np.stack([ax['myA'], ax['myB']], -1)
        blocks = blocks[:, :, :, ::-1]                  # (e, t, splits, d, 4, 4): d=0 -> B
        centred = blocks.mean(-1)                       # block-balanced cells, centred
        centred = centred - centred.mean(-1, keepdims=True)
        ok = (np.isfinite(c).all((1, 2, 3)) & np.isfinite(s).all((1, 2, 3))
              & np.isfinite(blocks).all((1, 2, 3, 4, 5)))
        info['subjects'].append(subj)
        info['n_kept'].append(int(ok.sum()))
        info['n_dropped'].append(int((~ok).sum()))
        info['electrodes'] += list(np.asarray(elecs)[ok])
        c, s, centred, blocks = c[ok], s[ok], centred[ok], blocks[ok]
        info['unit_subjects'] += [subj] * (int(ok.sum()) if by == 'electrode' else 1)
        parts['cc'].append(unit(c * c))
        parts['ss'].append(unit(s * s))
        parts['cs'].append(unit(c * s))
        for name, axis in (('c', c), ('s', s)):
            parts[f'{name}Q'].append(unit(np.einsum('eakd,etkdxb->eakdtxb', axis, blocks)))
        parts['PP'].append(unit(np.einsum('etkdx,etkdx->ekdt', centred, centred)))
        parts['PAPB'].append(unit(np.einsum('etkx,etkx->ekt', centred[:, :, :, 1],
                                            centred[:, :, :, 0])))
    if not sum(info['n_kept']):
        raise ValueError("no electrode has every cell in every half; the trajectories need "
                         "at least one trial per cell and proportion block in each half")
    join = np.concatenate if by == 'electrode' else np.stack
    return {k: join(v) for k, v in parts.items()}, info


def _projections(sums, weights):
    """(c.p, s.p) of the conditions `weights` (n, 4 cells, 4 blocks) defines
    as combinations of cell means, each (..., n_axes, splits, 2, time, n).
    `sums` combined over participants, possibly with leading (draw) axes."""
    return tuple(np.einsum('...xb,nxb->...n', sums[k], weights) for k in ('cQ', 'sQ'))


def _coordinates(sums, coordinates='oblique', cells='centred'):
    """(x, y), each (n_axes, splits, 2, time, 4), of the block-balanced cells
    in the plane span{c, s}, from sums combined over participants: 'oblique',
    the in-plane part written as x c_hat + y s_hat (`_oblique`), or
    'orthonormal', Gram-Schmidt with congruency first. Only the orthonormal
    ones are distances in electrode space, so the plane fractions use them."""
    if coordinates not in TRAJECTORY_COORDINATES:
        raise ValueError(f"coordinates must be one of {TRAJECTORY_COORDINATES}; "
                         f"got {coordinates!r}")
    ap, bp = _projections(sums, _CELL_WEIGHTS)
    if cells == 'centred':                               # centring commutes with projecting
        ap, bp = ap - ap.mean(-1, keepdims=True), bp - bp.mean(-1, keepdims=True)
    if coordinates == 'oblique':
        return _oblique(sums, ap, bp)
    aa, bb, ab = sums['cc'], sums['ss'], sums['cs']
    expand = (Ellipsis, None, None)
    with np.errstate(divide='ignore', invalid='ignore'):
        x = ap / np.sqrt(aa)[expand]
        y = (bp - (ab / aa)[expand] * ap) / np.sqrt(bb - ab ** 2 / aa)[expand]   # / |s_perp|
    return x, y


def _fractions(x, y, sums):
    """Per axis window, (plane_fraction, plane_fraction_signal) per time bin
    (n_axes, time) and overall (n_axes,). Ratios of sums over splits."""
    num_raw = (x ** 2 + y ** 2).sum(-1).sum((1, 2))               # (axes, time)
    den_raw = sums['PP'].sum((0, 1))                              # (time,)
    num_sig = (x[:, :, 0] * x[:, :, 1] + y[:, :, 0] * y[:, :, 1]).sum(-1).sum(1)
    den_sig = sums['PAPB'].sum(0)
    with np.errstate(divide='ignore', invalid='ignore'):
        return (num_raw / den_raw, num_sig / den_sig,
                num_raw.sum(-1) / den_raw.sum(), num_sig.sum(-1) / den_sig.sum())


def _weighted(sums, weights):
    """Sums over participants with weights (participants,) or (participants, n)
    -> leading axis n (or none)."""
    return {k: np.tensordot(weights, v, axes=([0], [0])) for k, v in sums.items()}


def _present_sums(df, hg_windows, axis_hg, axis_labels, n_splits, seed, remove_mean, keys):
    """``(sums, info, axis_labels)``: `trajectory_sums` per kept electrode,
    kept to `keys`, and the axis labels checked against the axis windows
    (default '0', '1', ...). Per electrode, so that `_boot_weights` can
    resample electrodes or participants."""
    sums, info = trajectory_sums(df, hg_windows, axis_hg, n_splits=n_splits, seed=seed,
                                 remove_mean=remove_mean, by='electrode')
    n_ax = sums['cc'].shape[1]
    axis_labels = [str(i) for i in range(n_ax)] if axis_labels is None else list(axis_labels)
    if len(axis_labels) != n_ax:
        raise ValueError(f"{len(axis_labels)} axis labels for {n_ax} axis windows")
    return {k: sums[k] for k in keys}, info, axis_labels


def _boot_weights(info, n, rng, unit):
    """(electrodes, n) bootstrap weights over `_present_sums`' electrodes:
    `utils.resampling.bootstrap_counts`, 'electrode' (the default of the
    analyses: within participant) or 'participant' (whole participants)."""
    return bootstrap_counts(info['unit_subjects'], n, rng, unit).T


def condition_trajectories(df, hg_windows, axis_hg, axis_labels=None, n_splits=200, seed=0,
                           remove_mean=False, coordinates='oblique', n_boot=1000, alpha=0.05,
                           boot_seed=None, chunk=25, boot_unit='electrode'):
    """The four condition-mean trajectories in the coding plane (§4).

    Arguments as for `trajectory_sums`; with the coding axes' `n_splits` and
    `seed` the halves are theirs. `axis_labels` names each column of `axis_hg`
    (default '0', '1', ...); `coordinates` is 'oblique' (x along the
    congruency axis, y along the switch axis; the axes are at `axis_cosine`,
    so distances in a perpendicular plot are not distances in electrode
    space: say so in the caption) or 'orthonormal' (Gram-Schmidt, congruency
    first). The fractions are those of the plane, whatever `coordinates` is. `boot_seed`
    seeds the bootstrap (default `seed`); `boot_unit` is what it resamples:
    'electrode' (default: within participant, the paper's main-text unit)
    or 'participant' (whole participants; the reviewer version).

    Returns ``(trajectories, fractions, summary)``:

    trajectories  one row per axis window, cells ('centred' or 'uncentred'),
                  cell and time bin (`window`, 0-based): x, y, averaged over
                  splits and both directions; for centred cells also
                  x_lo/x_hi, y_lo/y_hi, the bootstrap CI (`boot_unit`).
    fractions     one row per axis window and time bin, plus `window` = -1
                  for all bins together: plane_fraction, plane_fraction_signal
                  (module docstring), with bootstrap CIs on the overall row.
    summary       per axis window: electrodes and participants used, the
                  cosine between its c and s axes (split-averaged; the plot
                  draws them perpendicular, the codes are not), the overall
                  fractions with CIs, and the chance
                  level 2 / n_electrodes of the raw fraction.
    """
    sums, info, axis_labels = _present_sums(df, hg_windows, axis_hg, axis_labels, n_splits,
                                            seed, remove_mean, _TRAJECTORY_SUMS)
    n_units = len(sums['cc'])          # kept electrodes
    total = _weighted(sums, np.ones(n_units))
    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]

    # bootstrap (electrodes within participant, or participants: `boot_unit`)
    # of the centred coordinates and the fractions
    rng = np.random.default_rng(seed if boot_seed is None else boot_seed)
    b_x, b_y, b_raw, b_sig = [], [], [], []
    for start in range(0, n_boot, chunk):
        w = _boot_weights(info, min(chunk, n_boot - start), rng, boot_unit)
        weighted = _weighted(sums, w)                    # each (draws in chunk, ...)
        for j in range(w.shape[1]):
            one = {k: v[j] for k, v in weighted.items()}
            x, y = _coordinates(one, coordinates)
            b_x.append(np.nanmean(x, (1, 2)))
            b_y.append(np.nanmean(y, (1, 2)))
            fx, fy = (x, y) if coordinates == 'orthonormal' else _coordinates(one, 'orthonormal')
            _, _, raw, sig = _fractions(fx, fy, one)
            b_raw.append(raw)
            b_sig.append(sig)

    rows, frac_rows = [], []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        ci = {name: np.nanpercentile(np.array(d), q, axis=0)
              for name, d in (('x', b_x), ('y', b_y), ('raw', b_raw), ('sig', b_sig))}
        for cells in ('centred', 'uncentred'):
            x, y = _coordinates(total, coordinates, cells)
            xm, ym = np.nanmean(x, (1, 2)), np.nanmean(y, (1, 2))     # (axes, time, 4)
            for a, label in enumerate(axis_labels):
                for ci_cell, cell in enumerate(CELLS):
                    for t in range(xm.shape[1]):
                        r = dict(axes=label, cells=cells, cell=cell, window=t,
                                 x=xm[a, t, ci_cell], y=ym[a, t, ci_cell])
                        if cells == 'centred':
                            r.update(x_lo=ci['x'][0][a, t, ci_cell], x_hi=ci['x'][1][a, t, ci_cell],
                                     y_lo=ci['y'][0][a, t, ci_cell], y_hi=ci['y'][1][a, t, ci_cell])
                        rows.append(r)
        raw_t, sig_t, raw, sig = _fractions(*_coordinates(total, 'orthonormal'), total)
        cos_axes = np.nanmean(total['cs'] / np.sqrt(total['cc'] * total['ss']), (1, 2))
    n_e = int(sum(info['n_kept']))
    summary = {}
    for a, label in enumerate(axis_labels):
        for t in range(raw_t.shape[1]):
            frac_rows.append(dict(axes=label, window=t, plane_fraction=raw_t[a, t],
                                  plane_fraction_signal=sig_t[a, t]))
        frac_rows.append(dict(axes=label, window=-1, plane_fraction=raw[a],
                              plane_fraction_signal=sig[a],
                              plane_fraction_lo=ci['raw'][0][a], plane_fraction_hi=ci['raw'][1][a],
                              plane_fraction_signal_lo=ci['sig'][0][a],
                              plane_fraction_signal_hi=ci['sig'][1][a]))
        summary[label] = dict(
            axis_cosine=float(cos_axes[a]),
            plane_fraction=float(raw[a]),
            plane_fraction_ci=[float(v) for v in ci['raw'][:, a]],
            plane_fraction_chance=2 / n_e,
            plane_fraction_signal=float(sig[a]),
            plane_fraction_signal_ci=[float(v) for v in ci['sig'][:, a]])
    summary = dict(axes=summary, coordinates=coordinates, n_electrodes=n_e,
                   n_subjects=int(sum(k > 0 for k in info['n_kept'])),
                   n_electrodes_dropped=int(sum(info['n_dropped'])),
                   dropped_by_subject={s: d for s, d in zip(info['subjects'], info['n_dropped'])
                                       if d},
                   n_splits=n_splits, n_boot=n_boot, boot_unit=boot_unit, seed=seed,
                   boot_seed=boot_seed, alpha=alpha, remove_mean=bool(remove_mean))
    return pd.DataFrame(rows), pd.DataFrame(frac_rows), summary


VARIABLES = tuple(_SEPARATION)                               # ('congruency', 'switchType')
CONTRASTS = ('incProp', 'switchProp', 'own_minus_other')
# Each variable's own axis and the other's, in the order `_separations` stacks them.
AXES_OF = {'congruency': ('congruency', 'switch'), 'switchType': ('switch', 'congruency')}


def _separations(sums, coordinates='oblique'):
    """Each variable's held-out separation per block along its own axis and
    the other variable's, averaged over splits and directions: (...,
    variables, 2 axes (own, other: `AXES_OF`), n_axes, time, blocks), in
    `VARIABLES` and `BLOCKS` order. 'oblique': the separation's in-plane part
    written as a c_hat + b s_hat (`_oblique`); 'projection': its dot products
    with the unit c and s axes. `sums` may carry leading (draw) axes. The
    axes are per split and direction, from the pooled c and s."""
    if coordinates not in BLOCK_COORDINATES:
        raise ValueError(f"coordinates must be one of {tuple(BLOCK_COORDINATES)}; "
                         f"got {coordinates!r}")

    def sep(q, var):                                 # axis . separation, per block
        return np.einsum('...xb,x->...b', sums[q], _SEPARATION[var])
    cd, sd = sep('cQ', 'congruency'), sep('sQ', 'congruency')     # c.d_c, s.d_c
    cw, sw = sep('cQ', 'switchType'), sep('sQ', 'switchType')     # c.d_s, s.d_s
    if coordinates == 'oblique':
        (cong_c, cong_s), (sw_c, sw_s) = _oblique(sums, cd, sd), _oblique(sums, cw, sw)
    else:
        e = (Ellipsis, None, None)
        nc, ns = np.sqrt(sums['cc'])[e], np.sqrt(sums['ss'])[e]
        cong_c, cong_s, sw_c, sw_s = cd / nc, sd / ns, cw / nc, sw / ns
    pairs = ((cong_c, cong_s), (sw_s, sw_c))         # each variable: own axis, then the other's
    return np.stack([np.stack([p.mean((-4, -3)) for p in var], -4) for var in pairs], -5)


def _contrasts(seps):
    """(..., variables, 2 axes, n_axes, time, contrasts) from `_separations`, in
    `CONTRASTS` order: the change with incProp and with switchProp (low - high,
    the other proportion weighted equally), and own - other."""
    change = {p: seps @ w for p, w in _PROPORTION.items()}   # (..., variables, 2, axes, time)
    own = np.stack([change[OWN_PROPORTION[v]][..., i, :, :, :] for i, v in enumerate(VARIABLES)],
                   -4)
    other = change['incProp'] + change['switchProp'] - own
    return np.stack([change['incProp'], change['switchProp'], own - other], -1)


def _perm_p(observed, draws):
    """Two-sided permutation p of `observed` against `draws` (n_draws, ...):
    the share of draws at least as far from 0, counting the observed one."""
    draws = np.asarray(draws, float)
    return ((np.abs(draws) >= np.abs(observed)).sum(0) + 1) / (len(draws) + 1)


def _with_overall(a, axis=-2):
    """Append the mean over time bins (`axis`) as a last bin, read as window -1."""
    return np.concatenate([a, a.mean(axis, keepdims=True)], axis)


def _block_draws(sums, info, coordinates, n_boot, boot_seed, boot_unit, chunk=25):
    """Bootstrap draws (`boot_unit`) of the block separations and contrasts,
    each with the overall bin appended (`_with_overall`): (n_boot, variables,
    2 axes, n_axes, time + 1, blocks or contrasts). Everything is a ratio of
    electrode sums, so a draw only re-weights them."""
    rng = np.random.default_rng(boot_seed)
    b_seps, b_cons = [], []
    for start in range(0, n_boot, chunk):
        w = _boot_weights(info, min(chunk, n_boot - start), rng, boot_unit)
        draws = _separations(_weighted(sums, w), coordinates)   # (draws, variables, 2, axes, time, blocks)
        b_seps.append(_with_overall(draws))
        b_cons.append(_with_overall(_contrasts(draws)))
    return np.concatenate(b_seps), np.concatenate(b_cons)


def block_separations(df, hg_windows, axis_hg, axis_labels=None, n_splits=200, seed=0,
                      remove_mean=False, coordinates='oblique', n_boot=1000, alpha=0.05, boot_seed=None,
                      chunk=25, null=None, boot_unit='electrode'):
    """Adaptation in the trajectories (plan §6): the held-out congruency and
    switch separations within each proportion block, along each variable's own
    axis and the other's (module docstring).

    Arguments as for `condition_trajectories`; with the same `n_splits` and
    `seed` the axes, halves and electrodes are the trajectories' own.
    `coordinates`: 'oblique' (the main analysis) or 'projection' (module
    docstring). `null`, the `block_null` draws for the same data, axis windows
    and `remove_mean`, adds permutation p.

    Returns ``(separations, contrasts, summary)``:

    separations  one row per axis window (`axes`), variable ('congruency',
                 'switchType'), `axis` it is projected on ('congruency',
                 'switch'; the variable's own is `AXES_OF[variable][0]`),
                 block (`inc_prop`, `switch_prop`: 'low' / 'high') and time
                 bin (`window`, 0-based; -1 = the mean over all bins):
                 separation (its coordinate along that axis, HG), and its
                 bootstrap CI (lo, hi; `boot_unit`).
    contrasts    one row per axis window, variable, axis, contrast and window:
                 estimate, lo, hi, excludes_0 (the CI excludes 0), and with
                 `null` p (two-sided, against the shuffled blocks).
                     incProp          separation in the low- minus the high-
                                      incProp blocks, switchProp weighted equally
                     switchProp       the same for switchProp
                     own_minus_other  the change with the variable's own
                                      proportion (congruency: incProp; switch:
                                      switchProp) minus the change with the other
                 Positive = a larger separation in the low-proportion blocks,
                 the behavioural direction of LWPC and LWPS. The double
                 dissociation predicts the own change away from 0 and the other
                 at 0. own_minus_other compares them within the same electrodes
                 and trials, so overall responsiveness, which scales both,
                 cancels.
    summary      per axis window and variable, the overall (window -1)
                 contrasts on the own axis with CIs (and p), the same on the
                 other axis under `other_axis`; electrodes and participants
                 used; settings.
    """
    sums, info, axis_labels = _present_sums(df, hg_windows, axis_hg, axis_labels, n_splits,
                                            seed, remove_mean, _PROJECTION_SUMS)
    n_units = len(sums['cc'])          # kept electrodes
    key = 'contrasts' + BLOCK_COORDINATES[coordinates]                 # its null draws
    total = _separations(_weighted(sums, np.ones(n_units)), coordinates)
    seps, cons = _with_overall(total), _with_overall(_contrasts(total))
    p = None if null is None else _perm_p(cons, null[key])

    b_seps, b_cons = _block_draws(sums, info, coordinates, n_boot,
                                  seed if boot_seed is None else boot_seed, boot_unit, chunk)
    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    seps_lo, seps_hi = np.percentile(b_seps, q, axis=0)
    cons_lo, cons_hi = np.percentile(b_cons, q, axis=0)

    n_t = seps.shape[-2]
    windows = [*range(n_t - 1), -1]
    sep_rows, con_rows, summary = [], [], {}
    for a, label in enumerate(axis_labels):
        summary[label] = {}
        for v, var in enumerate(VARIABLES):
            overall = {}
            for o, axis in enumerate(AXES_OF[var]):
                i = (v, o, a)
                for t, window in enumerate(windows):
                    for b, (inc, sw) in enumerate(BLOCKS):
                        sep_rows.append(dict(axes=label, variable=var, axis=axis, inc_prop=inc,
                                             switch_prop=sw, window=window,
                                             separation=seps[(*i, t, b)],
                                             lo=seps_lo[(*i, t, b)], hi=seps_hi[(*i, t, b)]))
                    for j, con in enumerate(CONTRASTS):
                        lo, hi = cons_lo[(*i, t, j)], cons_hi[(*i, t, j)]
                        row = dict(axes=label, variable=var, axis=axis, contrast=con,
                                   window=window, estimate=cons[(*i, t, j)], lo=lo, hi=hi,
                                   excludes_0=bool(lo > 0 or hi < 0))
                        if p is not None:
                            row['p'] = p[(*i, t, j)]
                        con_rows.append(row)
                overall[o] = {con: dict(estimate=float(cons[(*i, -1, j)]),
                                        ci=[float(cons_lo[(*i, -1, j)]),
                                            float(cons_hi[(*i, -1, j)])],
                                        **({} if p is None else dict(p=float(p[(*i, -1, j)]))))
                              for j, con in enumerate(CONTRASTS)}
            summary[label][var] = dict(overall[0], own_proportion=OWN_PROPORTION[var],
                                       other_axis=overall[1])
    summary = dict(axes=summary, n_electrodes=int(sum(info['n_kept'])),
                   n_subjects=int(sum(k > 0 for k in info['n_kept'])), boot_unit=boot_unit,
                   n_electrodes_dropped=int(sum(info['n_dropped'])),
                   n_splits=n_splits, n_boot=n_boot, seed=seed, boot_seed=boot_seed,
                   alpha=alpha, remove_mean=bool(remove_mean), coordinates=coordinates,
                   n_null=None if null is None else int(len(null['contrasts'])))
    cons = pd.DataFrame(con_rows)
    if null is not None:
        cons = contrast_clusters(cons, null[key], alpha=alpha)
    return pd.DataFrame(sep_rows), cons, summary


def contrast_clusters(contrasts, null, alpha=0.05):
    """`contrasts` (`block_separations`' table) with the block null per row:
    `null_lo`, `null_mid`, `null_hi`, its alpha / 2, 50 and 1 - alpha / 2
    percentiles (the band a figure draws as chance), and `cluster`: +1 where
    the time-resolved contrast is inside a cluster of windows above the null,
    -1 inside one below it, 0 elsewhere (and on the overall rows, window -1,
    which are tested by `p`).

    Two-sided, alpha / 2 per tail, each tail by `coding_axes.shared_windows`
    (the cosine figure's test: pointwise threshold at the null's percentile,
    clusters judged by length against the null's longest runs).
    `null` is the matching `block_null` draws, ``(n_perm, variables, 2 axes,
    axis windows, time + 1, contrasts)``: 'contrasts' for the oblique table,
    'contrasts_projection' for the projection one. Axis windows are in the order they
    first appear in `contrasts`, as `block_separations` writes them."""
    out = contrasts.copy()
    out['cluster'] = 0
    pct = 100 * (1 - alpha / 2)
    band = (100 * alpha / 2, 50, pct)
    for a, label in enumerate(dict.fromkeys(contrasts['axes'])):
        for v, var in enumerate(VARIABLES):
            for o, axis in enumerate(AXES_OF[var]):
                for j, con in enumerate(CONTRASTS):
                    rows = out.index[(out['axes'] == label) & (out['variable'] == var)
                                     & (out['axis'] == axis) & (out['contrast'] == con)
                                     & (out['window'] >= 0)]
                    rows = out.loc[rows].sort_values('window').index
                    obs = out.loc[rows, 'estimate'].to_numpy(float)
                    draws = null[:, v, o, a, :len(obs), j]
                    all_rows = out.index[(out['axes'] == label) & (out['variable'] == var)
                                         & (out['axis'] == axis) & (out['contrast'] == con)]
                    windows = out.loc[all_rows, 'window'].to_numpy()
                    full = null[:, v, o, a, windows, j]            # window -1 -> overall
                    for col, q in zip(('null_lo', 'null_mid', 'null_hi'), band):
                        out.loc[all_rows, col] = np.percentile(full, q, axis=0)
                    up = ca.shared_windows(obs, draws, pct, pct)
                    down = ca.shared_windows(-obs, -draws, pct, pct)
                    out.loc[rows, 'cluster'] = up.astype(int) - down.astype(int)
    return out


PROPORTION_SETS = tuple((v, p) for v in _LEVELS for p in _PROPS)
_CHANGE = np.array([1.0, -1.0, -1.0, 1.0])      # (level 1 - level 0) at 25 % minus at 75 %
_AXIS_NAMES = ('congruency', 'switch')


def _set_weights(variable, proportion):
    """The four conditions of `variable` x `proportion`: names (e.g. 'i25') and
    weights (4, 4 cells, 4 blocks), in the order level 1 at 25 %, level 0 at
    25 %, level 1 at 75 %, level 0 at 75 %. Each is the equal-weight mean of
    its cells over the other variable and its blocks over the other
    proportion."""
    v, level_names = _LEVELS[variable]
    p = _PROPS[proportion]
    names, weights = [], []
    for block_level, pct in ((1.0, '25'), (0.0, '75')):
        for level, name in zip((1.0, 0.0), level_names):
            cell = np.array([c[v] == level for c in CELLS.values()], float)
            block = np.array([b[p] == block_level for b in BLOCKS.values()], float)
            names.append(name + pct)
            weights.append(np.outer(cell, block) / (cell.sum() * block.sum()))
    return names, np.stack(weights)


def _oblique(sums, cp, sp):
    """(a, b): the in-plane part of each condition written as a c_hat + b s_hat,
    from its projections `cp`, `sp` (..., n_axes, splits, 2, time, n). Solves
    p.c_hat = a + b k and p.s_hat = a k + b, with k = cos(c, s)."""
    nc = np.sqrt(sums['cc'])[..., None, None]
    ns = np.sqrt(sums['ss'])[..., None, None]
    k = sums['cs'][..., None, None] / (nc * ns)
    pc, ps = cp / nc, sp / ns
    return (pc - k * ps) / (1 - k ** 2), (ps - k * pc) / (1 - k ** 2)


def _proportion_coordinates(sums, weights):
    """(a, b) of every condition in `weights`, centred on the grand mean of the
    sixteen cell-block means and averaged over splits and directions:
    (..., n_axes, time, n, 2)."""
    cp, sp = _projections(sums, np.concatenate([weights, np.full((1, 4, 4), 1 / 16)]))
    a, b = _oblique(sums, cp[..., :-1] - cp[..., -1:], sp[..., :-1] - sp[..., -1:])
    return np.stack([a, b], -1).mean((-5, -4))


_SET_WEIGHTS = [_set_weights(v, p) for v, p in PROPORTION_SETS]


def _proportion_changes(sums):
    """``(coordinates, changes)`` of the `PROPORTION_SETS` conditions:
    coordinates (..., n_axes, time, 16, 2) as `_proportion_coordinates`, and
    each set's change in separation along each axis, (..., n_axes, time + 1,
    sets, 2), the last time bin the mean over bins."""
    weights = np.concatenate([w for _, w in _SET_WEIGHTS])        # (16, 4 cells, 4 blocks)
    coords = _proportion_coordinates(sums, weights)
    by_set = coords.reshape(*coords.shape[:-2], len(_SET_WEIGHTS), 4, 2)
    return coords, _with_overall(np.einsum('...sxc,x->...sc', by_set, _CHANGE), -3)


BLOCK_FACTORS = ('incongruent_proportion', 'switch_proportion')


def block_null(df, hg_windows, axis_hg, n_perm=500, n_splits=20, seed=0, remove_mean=False):
    """The "blocks do not matter" null of every §6 statistic (module docstring).

    Each draw shuffles the two proportion labels together among each
    participant's trials of the same congruency x switch-type cell
    (`coding_axes.permute_within_cells`), rescores the trajectory sums on
    `n_splits` fresh halves, and records the block contrasts in both
    `BLOCK_COORDINATES` and the proportion changes. Arguments as for
    `block_separations`; every draw is seeded from `seed`. The observed
    statistics average more splits (200) than a draw does; fewer splits only
    widen the null, so the test is conservative.

    Returns ``{'contrasts': (n_perm, ...) as block_separations' oblique
    contrasts, 'contrasts_projection': the same as projections, 'changes': (n_perm, ...)
    as proportion_trajectories' changes}``, to pass to either as `null=`.
    """
    rng = np.random.default_rng(seed)
    draws = {**{'contrasts' + tag: [] for tag in BLOCK_COORDINATES.values()}, 'changes': []}
    for _ in range(n_perm):
        shuffled = ca.permute_within_cells(df, BLOCK_FACTORS, rng)
        sums, info = trajectory_sums(shuffled, hg_windows, axis_hg, n_splits=n_splits,
                                     seed=int(rng.integers(2 ** 31)), remove_mean=remove_mean)
        present = np.array(info['n_kept']) > 0
        total = _weighted({k: sums[k][present] for k in _PROJECTION_SUMS}, np.ones(present.sum()))
        for coordinates, tag in BLOCK_COORDINATES.items():
            draws['contrasts' + tag].append(
                _with_overall(_contrasts(_separations(total, coordinates))))
        draws['changes'].append(_proportion_changes(total)[1])
    return {k: np.stack(v) for k, v in draws.items()}


def proportion_trajectories(df, hg_windows, axis_hg, axis_labels=None, n_splits=200, seed=0,
                            remove_mean=False, n_boot=1000, alpha=0.05, boot_seed=None,
                            chunk=25, null=None, boot_unit='electrode'):
    """Adaptation as trajectories (plan §6): for each variable crossed with each
    proportion, the held-out means of the variable's two levels in the 25 % and
    75 % blocks, on the congruency and switch axes (oblique coordinates, module
    docstring). Centred on the mean of all conditions at each time bin, the
    same centre as `condition_trajectories`.

    Arguments as for `condition_trajectories`; with the same `n_splits` and
    `seed` the axes, halves and electrodes are the trajectories' own.

    The prediction: in the own sets (congruency x incProp, switchType x
    switchProp) the separation between the two levels differs between the 25 %
    and 75 % blocks along the variable's own axis only; in the cross sets it
    does not differ.

    Returns ``(trajectories, changes, summary)``:

    trajectories  one row per axis window (`axes`), set ('congruency x
                  incProp', ...), condition ('i25', 'c25', 'i75', 'c75'; 's',
                  'r' for switch type; the number is the set's proportion) and
                  time bin: `congruency` and `switch` coordinates (HG), with
                  bootstrap CIs (`*_lo`, `*_hi`; `boot_unit`); `own` marks the
                  own sets.
    changes       one row per axis window, set, `axis` ('congruency',
                  'switch') and time bin (-1 = mean over bins): the change in
                  separation, (level 1 - level 0) at 25 % minus at 75 %, along
                  that axis: estimate, lo, hi, excludes_0, and with `null`
                  (the `block_null` draws for the same data, axis windows and
                  `remove_mean`) p. Positive = a larger separation in the 25 %
                  blocks (the sign of `block_separations`).
    summary       per axis window: the axes' cosine and, per set, `own` and
                  the overall change along each axis with its CI (and p);
                  electrodes and participants used; settings.
    """
    sums, info, axis_labels = _present_sums(df, hg_windows, axis_hg, axis_labels, n_splits,
                                            seed, remove_mean, _PROJECTION_SUMS)
    n_units = len(sums['cc'])          # kept electrodes

    total = _weighted(sums, np.ones(n_units))
    coords, changes = _proportion_changes(total)
    p = None if null is None else _perm_p(changes, null['changes'])
    cos_axes = (total['cs'] / np.sqrt(total['cc'] * total['ss'])).mean((1, 2))

    # bootstrap (`boot_unit`); a draw only re-weights the electrode sums
    rng = np.random.default_rng(seed if boot_seed is None else boot_seed)
    b_coords, b_changes = [], []
    for start in range(0, n_boot, chunk):
        w = _boot_weights(info, min(chunk, n_boot - start), rng, boot_unit)
        bc, bch = _proportion_changes(_weighted(sums, w))
        b_coords.append(bc)
        b_changes.append(bch)
    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    co_lo, co_hi = np.percentile(np.concatenate(b_coords), q, axis=0)
    ch_lo, ch_hi = np.percentile(np.concatenate(b_changes), q, axis=0)

    n_t = coords.shape[1]
    traj_rows, change_rows, summary = [], [], {}
    for a, label in enumerate(axis_labels):
        summary[label] = dict(axis_cosine=float(cos_axes[a]), sets={})
        for s, ((var, prop), (names, _)) in enumerate(zip(PROPORTION_SETS, _SET_WEIGHTS)):
            name, own = f'{var} x {prop}', OWN_PROPORTION[var] == prop
            for t in range(n_t):
                for n, cond in enumerate(names):
                    i = 4 * s + n
                    traj_rows.append(dict(
                        axes=label, set=name, own=own, condition=cond, window=t,
                        **{f'{ax}{suffix}': v[a, t, i, j]
                           for j, ax in enumerate(_AXIS_NAMES)
                           for suffix, v in (('', coords), ('_lo', co_lo), ('_hi', co_hi))}))
            for t, window in enumerate([*range(n_t), -1]):
                for j, ax in enumerate(_AXIS_NAMES):
                    lo, hi = ch_lo[a, t, s, j], ch_hi[a, t, s, j]
                    row = dict(axes=label, set=name, own=own, axis=ax, window=window,
                               estimate=changes[a, t, s, j], lo=lo, hi=hi,
                               excludes_0=bool(lo > 0 or hi < 0))
                    if p is not None:
                        row['p'] = p[a, t, s, j]
                    change_rows.append(row)
            summary[label]['sets'][name] = dict(own=own, **{
                ax: dict(estimate=float(changes[a, -1, s, j]),
                         ci=[float(ch_lo[a, -1, s, j]), float(ch_hi[a, -1, s, j])],
                         **({} if p is None else dict(p=float(p[a, -1, s, j]))))
                for j, ax in enumerate(_AXIS_NAMES)})
    summary = dict(axes=summary, n_electrodes=int(sum(info['n_kept'])),
                   n_subjects=int(sum(k > 0 for k in info['n_kept'])), boot_unit=boot_unit,
                   n_electrodes_dropped=int(sum(info['n_dropped'])),
                   n_splits=n_splits, n_boot=n_boot, seed=seed, boot_seed=boot_seed,
                   alpha=alpha, remove_mean=bool(remove_mean),
                   n_null=None if null is None else int(len(null['changes'])))
    return pd.DataFrame(traj_rows), pd.DataFrame(change_rows), summary


# ---------------------------------------------------------------------------
# Direction of each adaptation in the coding plane (docs/coding_axes.md §19)
# ---------------------------------------------------------------------------

ADAPTATIONS = {'congruency': 'LWPC', 'switchType': 'LWPS'}
DIRECTIONS = ('shared', 'whole', 'specific')


def direction_benchmarks(r_own, r_other, k):
    """The direction ratio rho = (component along the other axis) / (along
    the variable's own axis) that a change along each reference direction
    gives, on axes estimated from noisy halves.

    shared    the bisector of the two axes (one difficulty / demand signal)
    whole     the variable's own axis (a proportional change of its code)
    specific  the part of its own axis orthogonal to the other axis

    `r_own`, `r_other` are the two axes' split-half reliabilities (the cosine
    between each axis's estimates from the two halves), `k` the noise-corrected
    alignment, cross / sqrt(r_own r_other). Noise-free (r = 1) they are 1, 0
    and -k. Assumes noise independent between halves and of equal variance
    across electrodes: the estimated unit axes then carry sqrt(r) of the true
    ones and their cosine is k sqrt(r_own r_other), and the oblique coordinates
    follow. For LWPS (own = task sequence) rho is x / y, for LWPC y / x."""
    root = np.sqrt(r_other / r_own)
    with np.errstate(divide='ignore', invalid='ignore'):
        return dict(shared=root * (1 - k * r_own) / (1 - k * r_other),
                    whole=root * k * (1 - r_own) / (1 - k ** 2 * r_other),
                    specific=-k * np.sqrt(r_own * r_other))


def _classify(lo, hi, bench):
    """The reference direction whose benchmark the CI [lo, hi] contains while
    excluding the other two; 'none' if it contains none, 'ambiguous' if
    several."""
    inside = [d for d in DIRECTIONS if lo <= bench[d] <= hi]
    return inside[0] if len(inside) == 1 else ('none' if not inside else 'ambiguous')


def adaptation_directions(df, hg_windows, axis_hg, axis_labels=None, n_splits=200, seed=0,
                          remove_mean=False, n_boot=1000, alpha=0.05, boot_seed=None,
                          chunk=25, null=None, boot_unit='electrode'):
    """Along which direction in the coding plane does each adaptation move
    the separation?

    Each adaptation is the change of its variable's held-out separation with
    its own proportion (LWPC: congruency, 25 % minus 75 % incongruent blocks;
    LWPS: task sequence, 25 % minus 75 % switch blocks), averaged over time
    bins, in the oblique coordinates of `block_separations` (the same axes,
    halves, electrodes and, with the same `boot_seed`, bootstrap draws). Its
    direction ratio rho = other-axis component / own-axis component (LWPS:
    x / y; LWPC: y / x) is compared with `direction_benchmarks`, computed from
    the reliabilities and alignment of the same axes (HG averaged over each
    axis window, split-averaged, both pairings of halves).

    rho describes the in-plane direction of a change, so it is reported only
    where the own-axis component differs from 0 under `null` (the
    `block_null` draws of the same data: two-sided p < `alpha`); without
    `null` every row is reported. A change lies along a reference direction
    when rho's bootstrap CI holds that direction's benchmark and not the
    other two (`classification`).

    Returns ``(table, summary)``: one row per axis window and adaptation with
    the two components (CIs, p), rho and its CI, r_own, r_other, cross, k, the
    three benchmarks, `reported` and `classification`; and the same as a dict."""
    sums, info, axis_labels = _present_sums(df, hg_windows, axis_hg, axis_labels, n_splits,
                                            seed, remove_mean, _PROJECTION_SUMS)
    total = _separations(_weighted(sums, np.ones(len(sums['cc']))))
    cons = _with_overall(_contrasts(total))
    _, b_cons = _block_draws(sums, info, 'oblique', n_boot,
                             seed if boot_seed is None else boot_seed, boot_unit, chunk)
    p = None if null is None else _perm_p(cons, null['contrasts'])

    # the axes' reliabilities and alignment, on the same halves and electrodes
    axis_hg = np.asarray(axis_hg, float).reshape(len(df), -1)
    axes = sfs.main_effect_mean_diffs(df, axis_hg, remove_mean=remove_mean,
                                      halves=sfs.shared_halves(df, n_splits=n_splits, seed=seed))
    cos = ca.coding_axis_cosines(axes[axes['electrode'].isin(info['electrodes'])])

    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    rows = []
    for a, label in enumerate(axis_labels):
        r_c = float(cos.loc[a, 'congruency_ceiling'])
        r_t = float(cos.loc[a, 'switch_ceiling'])
        cross = float(cos.loc[a, 'cross'])
        k = cross / np.sqrt(r_c * r_t) if r_c > 0 and r_t > 0 else np.nan
        for v, var in enumerate(VARIABLES):
            j = CONTRASTS.index(OWN_PROPORTION[var])
            own, other = cons[v, 0, a, -1, j], cons[v, 1, a, -1, j]
            b_own, b_other = b_cons[:, v, 0, a, -1, j], b_cons[:, v, 1, a, -1, j]
            with np.errstate(divide='ignore', invalid='ignore'):
                rho, b_rho = other / own, b_other / b_own
            r_own, r_other = (r_c, r_t) if var == 'congruency' else (r_t, r_c)
            bench = direction_benchmarks(r_own, r_other, k)
            lo, hi = np.nanpercentile(b_rho, q)
            p_own = None if p is None else float(p[v, 0, a, -1, j])
            reported = p_own is None or p_own < alpha
            rows.append(dict(
                axes=label, adaptation=ADAPTATIONS[var], variable=var,
                proportion=OWN_PROPORTION[var],
                own_component=float(own), own_lo=float(np.percentile(b_own, q[0])),
                own_hi=float(np.percentile(b_own, q[1])), p_own=p_own,
                other_component=float(other), other_lo=float(np.percentile(b_other, q[0])),
                other_hi=float(np.percentile(b_other, q[1])),
                p_other=None if p is None else float(p[v, 1, a, -1, j]),
                rho=float(rho), rho_lo=float(lo), rho_hi=float(hi),
                r_own=r_own, r_other=r_other, cross=cross, k=float(k),
                **{f'benchmark_{d}': float(bench[d]) for d in DIRECTIONS},
                reported=bool(reported),
                classification=_classify(lo, hi, bench) if reported else 'not reported'))
    table = pd.DataFrame(rows)
    summary = dict(rows=table.to_dict('records'), n_electrodes=int(sum(info['n_kept'])),
                   n_subjects=int(sum(k > 0 for k in info['n_kept'])), n_splits=n_splits,
                   n_boot=n_boot, boot_unit=boot_unit, seed=seed, boot_seed=boot_seed,
                   alpha=alpha, remove_mean=bool(remove_mean),
                   n_null=None if null is None else int(len(null['contrasts'])))
    return table, summary


# ---------------------------------------------------------------------------
# Checking the direction classification against real noise (2026-12-14)
# ---------------------------------------------------------------------------

def planted_codes(df, axis_hg, axis=0, n_splits=200, seed=0, remove_mean=False):
    """The two codes `planted_adaptation_surrogate` plants, fitted to the real
    axes of axis window `axis` (a column of `axis_hg`), on the same halves as
    `adaptation_directions` (same `n_splits`, `seed`).

    Sizes and alignment are the reproducible ones, so that with the real
    noise added back the estimated axes have, in expectation, the observed
    reliabilities and cross cosine: |c|^2 and |s|^2 are the split-averaged
    sum_e c_A c_B and s_A s_B, and the codes' cosine k is the split-averaged
    cross product (c_A s_B + c_B s_A) / 2 over sqrt(|c|^2 |s|^2), the
    noise-corrected alignment. c points along the observed congruency axis;
    s lies in the observed plane at angle arccos(k) from it.

    Returns ``dict(electrodes, c, s, k)``: c, s are (electrodes,) vectors in HG
    units, electrodes those defined on every split (`ca.axis_arrays`)."""
    per = sfs.main_effect_mean_diffs(df, np.asarray(axis_hg, float)[:, [axis]],
                                     remove_mean=remove_mean,
                                     halves=sfs.shared_halves(df, n_splits=n_splits, seed=seed))
    _, a = ca.axis_arrays(per)
    electrodes = ca._complete_rows(per).drop_duplicates('electrode')['electrode'].to_numpy()
    cA, cB, sA, sB = (a[col][0] for col in ('mxA', 'mxB', 'myA', 'myB'))   # (splits, electrodes)
    energy_c = np.clip(np.mean((cA * cB).sum(-1)), 0, None)
    energy_s = np.clip(np.mean((sA * sB).sum(-1)), 0, None)
    energy_cs = np.mean(0.5 * ((cA * sB).sum(-1) + (cB * sA).sum(-1)))
    k = float(np.clip(energy_cs / np.sqrt(energy_c * energy_s), -1, 1))
    unit = lambda v: v / np.linalg.norm(v)
    u1 = unit((cA + cB).mean(0))
    s_bar = (sA + sB).mean(0)
    u2 = unit(s_bar - (s_bar @ u1) * u1)
    return dict(electrodes=electrodes, c=np.sqrt(energy_c) * u1,
                s=np.sqrt(energy_s) * (k * u1 + np.sqrt(1 - k ** 2) * u2), k=k)


def reference_direction(codes, variable, direction):
    """The unit vector (over `codes['electrodes']`) of one of `DIRECTIONS` for
    `variable`'s adaptation, from the planted (true) codes: 'shared', the
    bisector of the two codes; 'whole', the variable's own code; 'specific',
    its own code's part orthogonal to the other code. These are the
    directions whose noise-free direction ratios are 1, 0 and -k."""
    unit = lambda v: v / np.linalg.norm(v)
    own, other = ((codes['c'], codes['s']) if variable == 'congruency'
                  else (codes['s'], codes['c']))
    u_own, u_other = unit(own), unit(other)
    return {'shared': unit(u_own + u_other), 'whole': u_own,
            'specific': unit(u_own - (u_own @ u_other) * u_other)}[direction]


def planted_adaptation_surrogate(df, hg, codes, direction, size, rng, variable='switchType'):
    """Trial data with two known codes and one known adaptation, on the real
    noise and design: the check of `adaptation_directions` (does the
    classification recover a change planted along each reference direction
    when the noise is the data's own, not the benchmarks' assumption?).

    1. Noise: `ca.real_noise`, so all real condition and block effects are
       removed and a fresh random design is drawn.
    2. Codes: `codes` (`planted_codes`), the congruency code c and the switch
       code s, added as +/- half of each on the factor's two levels.
    3. Adaptation: `variable`'s separation made larger by ``size`` in the
       25 % blocks of its own proportion than in the 75 % blocks (each +/-
       half), along `reference_direction` (its sign: towards the own code).

    The planted values do not vary over time, so `hg` may hold windows and
    axis-window means side by side (``np.column_stack``); each column gets
    the same. Electrodes not in `codes` get nothing. Returns ``(df, hg)`` to
    score like the real data.

    (Considered: passing the change vector itself, which is more general, but
    every use plants along a reference direction with a given size, so the
    direction is built here.)"""
    out, noise = ca.real_noise(df, hg, rng)
    work, _ = sfs._proportion_work(out)
    half = lambda col: np.where(work[col].to_numpy() == 1.0, 0.5, -0.5)
    sign_c, sign_s = half('_scond'), half('_fcond')          # 1 = incongruent / switch
    low_own = half('_smod' if variable == 'congruency' else '_fmod')   # 1 = 25 % block
    sign_var = sign_c if variable == 'congruency' else sign_s
    pos = pd.Index(codes['electrodes']).get_indexer(out['electrode'].to_numpy())
    on = lambda v: np.where(pos >= 0, v[np.clip(pos, 0, None)], 0.0)
    change = size * reference_direction(codes, variable, direction)
    planted = (sign_c * on(codes['c']) + sign_s * on(codes['s'])
               + sign_var * low_own * on(change))       # separation +size/2 in 25 %, -size/2 in 75 %
    return out, noise + planted[:, None]
