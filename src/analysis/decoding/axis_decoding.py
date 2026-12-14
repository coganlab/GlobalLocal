"""Decoding along the coding axes with their shared part removed
(docs/coding_axes.md §20; Zac's follow-up to the state-space analysis).

If congruency and task sequence were one code, removing the direction the two
axes share would leave nothing to decode either variable from. If they are
partly separate codes, each variable stays decodable from what is left. And
how much is lost tells how much of each code is the shared part.

In each cross-validation fold, on the TRAINING trials only:

    c, s        each electrode's congruency and switch-type effect (mean
                difference, the 16 design cells weighted equally, as the coding
                axes are scored), stacked over all participants' electrodes,
                per window
    shared      the bisector of the unit axes, (c_hat + s_hat) / |.|
    specific    each axis's part orthogonal to the other, e.g. for congruency
                c_hat - (c_hat . s_hat) s_hat, normalised

Each variable is then decoded on the held-out trials in two ways:

1. **1-D readouts** (`READOUTS`): the test trials projected on one direction
   and classified by the midpoint between the two training classes'
   projected means. 'own' (the variable's whole axis: the ceiling), 'other'
   (the other variable's axis), 'shared' and 'specific'.
2. **PCA -> LDA** (equal priors, `explained_variance` kept; the paper's
   decoder) on every electrode ('lda_full'), and on every electrode with the
   shared direction projected out of both training and test data
   ('lda_residual').

**Pseudo-trials.** Participants were recorded on different trials, so a
population vector pools them: for each of the 16 design cells, a pseudo-trial
takes one trial of that cell from each participant, and all of a
participant's electrodes come from that same trial (keeping their noise
correlations). Training and test pseudo-trials are drawn only from their own
fold's trials and are balanced over the 16 cells, so neither proportion block
can carry a class. A missing electrode value is filled with that electrode's
training mean (no class information).

**Chance** (`decode_null`): the decoded variable's labels shuffled among each
participant's training trials within the cells of the other three factors,
everything refit, scored against the real test labels.

**What a single code gives** (`coding_axes.single_code_surrogate`): the same
decoding on data with the real noise and one planted code. The 'specific'
readouts and 'lda_residual' then show how much decoding noise in the axes
alone leaves when nothing is separate.
"""

import warnings

import numpy as np
import pandas as pd

from src.analysis.stats import stability_flexibility_segregation as sfs

VARIABLES = ('congruency', 'switchType')
READOUTS = ('own', 'other', 'shared', 'specific')
MODELS = ('lda_full', 'lda_residual')
METHODS = READOUTS + MODELS
_N_CELLS = 16                                     # congruency x switch x incProp x switchProp
_BITS = np.array([8, 4, 2, 1])                    # cell code from (_scond, _fcond, _smod, _fmod)


def participant_arrays(df, hg_windows):
    """Per participant: its electrodes, HG as (trials, electrodes, windows) (NaN
    where an electrode lacks a trial) and each trial's design cell, 0-15, whose
    bits are (incongruent, switch, low incProp, low switchProp). `df` and
    `hg_windows` as for `sfs.main_effect_mean_diffs`."""
    work, _ = sfs._proportion_work(df)
    hg_windows = np.asarray(hg_windows, float)
    parts = []
    for subj, sub in work.groupby('subject', sort=True):
        trials = np.sort(sub['trial'].unique())
        elecs, x = sfs._participant_hg(sub, trials, hg_windows, remove_mean=False)
        lab = (sub.drop_duplicates('trial').set_index('trial')
               .loc[trials, ['_scond', '_fcond', '_smod', '_fmod']].to_numpy())
        parts.append(dict(subject=subj, electrodes=elecs, x=np.moveaxis(x, 0, 1),
                          cell=(lab @ _BITS).astype(int)))
    return parts


def _class_of(cell, variable):
    """1 = incongruent (switch) for cell codes, by `variable`."""
    bit = 8 if variable == 'congruency' else 4
    return (np.asarray(cell) & bit) > 0


def _folds(parts, n_folds, rng):
    """Per participant, each trial's fold, stratified on the 16 cells."""
    out = []
    for p in parts:
        fold = np.empty(len(p['cell']), int)
        for q in range(_N_CELLS):
            idx = np.flatnonzero(p['cell'] == q)
            fold[rng.permutation(idx)] = np.arange(len(idx)) % n_folds
        out.append(fold)
    return out


def _shuffle_within(cell, variable, rng):
    """Cell codes with `variable`'s level shuffled among trials that share the
    other three factors (one draw)."""
    bit = 8 if variable == 'congruency' else 4
    level, rest = cell & bit, cell & ~bit
    out = cell.copy()
    for r in np.unique(rest):
        idx = np.flatnonzero(rest == r)
        out[idx] = rest[idx] | level[rng.permutation(idx)]
    return out


def _cell_means(x, cell):
    """(16, electrodes, windows) nan-means of trials `x` per cell code."""
    out = np.full((_N_CELLS,) + x.shape[1:], np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        for q in range(_N_CELLS):
            sel = cell == q
            if sel.any():
                out[q] = np.nanmean(x[sel], axis=0)
    return out


def _class_means(means, variable):
    """The two classes' equal-weight means over their 8 cells, (2, e, w):
    level 0 then level 1."""
    cls = _class_of(np.arange(_N_CELLS), variable)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)          # an all-NaN electrode stays NaN
        return np.stack([np.nanmean(means[~cls], 0), np.nanmean(means[cls], 0)])


def _unit(v):
    n = np.linalg.norm(v, axis=0, keepdims=True)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(n > 0, v / n, 0.0)


def _directions(c, s):
    """Unit directions (electrodes, windows) per variable and readout."""
    ch, sh = _unit(c), _unit(s)
    k = (ch * sh).sum(0, keepdims=True)
    shared = _unit(ch + sh)
    return {'congruency': dict(own=ch, other=sh, shared=shared, specific=_unit(ch - k * sh)),
            'switchType': dict(own=sh, other=ch, shared=shared, specific=_unit(sh - k * ch))}


def _pseudo_trials(parts, sides, fill, n_per_cell, rng):
    """Pseudo-trials (16 * n_per_cell, electrodes, windows) and their cells.

    For each cell and pseudo-trial, each participant contributes one random
    trial of that cell from its own `sides` (a boolean mask of its trials),
    with replacement; all of its electrodes take that trial. A participant
    without such a trial, and any missing value, gets `fill` (its electrodes'
    training means)."""
    cells = np.repeat(np.arange(_N_CELLS), n_per_cell)
    blocks = []
    for p, side, f in zip(parts, sides, fill):
        x = np.empty((len(cells),) + p['x'].shape[1:])
        for q in range(_N_CELLS):
            pool = np.flatnonzero(side & (p['cell'] == q))
            rows = slice(q * n_per_cell, (q + 1) * n_per_cell)
            x[rows] = p['x'][rng.choice(pool, n_per_cell)] if len(pool) else f
        blocks.append(np.where(np.isfinite(x), x, f))
    return np.concatenate(blocks, axis=1), cells


def _lda(explained_variance):
    from sklearn.decomposition import PCA
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.pipeline import make_pipeline
    return make_pipeline(PCA(n_components=explained_variance, svd_solver='full'),
                         LinearDiscriminantAnalysis(priors=[0.5, 0.5]))


def _decode_fold(parts, train, test, cells_train, variables, rng, n_train, n_test,
                 explained_variance, models):
    """One fold: correct counts and test counts per (variable, method, window).
    `cells_train` are the (possibly shuffled) training cell codes per
    participant; test labels are always real."""
    means = [_cell_means(p['x'][tr], ct[tr]) for p, tr, ct in zip(parts, train, cells_train)]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        fill = [np.nan_to_num(np.nanmean(m, 0)) for m in means]   # (e, w) per participant
    cls_means = {v: np.nan_to_num(np.concatenate([_class_means(m, v) for m in means], 1))
                 for v in VARIABLES}                       # (2, E, W)
    c = cls_means['congruency'][1] - cls_means['congruency'][0]
    s = cls_means['switchType'][1] - cls_means['switchType'][0]
    dirs = _directions(c, s)

    x_test, q_test = _pseudo_trials(parts, test, fill, n_test, rng)
    n_w = x_test.shape[2]
    out = {}
    for v in variables:
        y = _class_of(q_test, v)
        for name, w in dirs[v].items():
            m0, m1 = (cls_means[v] * w[None]).sum(1)          # (W,) each
            score = np.einsum('new,ew->nw', x_test, w)
            pred = (score - 0.5 * (m0 + m1)) * np.sign(m1 - m0) > 0
            out[(v, name)] = (pred == y[:, None]).sum(0)
    if models:
        # training pseudo-trials with the (possibly shuffled) training labels
        shuffled = [dict(p, cell=ct) for p, ct in zip(parts, cells_train)]
        x_train, q_train = _pseudo_trials(shuffled, train, fill, n_train, rng)
        for v in variables:
            y_tr, y_te = _class_of(q_train, v), _class_of(q_test, v)
            b = dirs[v]['shared']
            for model in models:
                correct = np.zeros(n_w)
                for t in range(n_w):
                    xtr, xte = x_train[:, :, t], x_test[:, :, t]
                    if model == 'lda_residual':
                        xtr = xtr - np.outer(xtr @ b[:, t], b[:, t])
                        xte = xte - np.outer(xte @ b[:, t], b[:, t])
                    correct[t] = (_lda(explained_variance).fit(xtr, y_tr).predict(xte) == y_te).sum()
                out[(v, model)] = correct
    return out, len(q_test)


def decode_once(parts, rng, n_folds=5, n_train=25, n_test=10, explained_variance=0.9,
                shuffle=None, models=MODELS):
    """One cross-validated pass (one fold split): accuracy per variable, method
    and window, ``{(variable, method): (windows,)}``.

    `shuffle` = a variable shuffles its training labels within the cells of the
    other three factors in every fold (a draw of the chance null; only that
    variable is decoded). `n_train`, `n_test`: pseudo-trials per design cell in
    each fold's training and test sets. `models` = () skips PCA -> LDA."""
    folds = _folds(parts, n_folds, rng)
    variables = VARIABLES if shuffle is None else (shuffle,)
    correct, total = {}, 0
    for f in range(n_folds):
        train = [fold != f for fold in folds]
        test = [fold == f for fold in folds]
        cells_train = [p['cell'] if shuffle is None else
                       _shuffled_training(p['cell'], tr, shuffle, rng)
                       for p, tr in zip(parts, train)]
        got, n = _decode_fold(parts, train, test, cells_train, variables, rng, n_train,
                              n_test, explained_variance, models)
        total += n
        for key, v in got.items():
            correct[key] = correct.get(key, 0) + v
    return {key: v / total for key, v in correct.items()}


def _shuffled_training(cell, train, variable, rng):
    """`cell` with `variable` shuffled among the training trials only."""
    out = cell.copy()
    idx = np.flatnonzero(train)
    out[idx] = _shuffle_within(cell[idx], variable, rng)
    return out


def decode(parts, n_repeats=20, seed=0, n_jobs=1, **kw):
    """`decode_once` over `n_repeats` fold splits: ``{(variable, method):
    (n_repeats, windows)}``. Every repeat is seeded from `seed`."""
    from joblib import Parallel, delayed
    seeds = np.random.default_rng(seed).integers(2 ** 31, size=n_repeats)
    runs = Parallel(n_jobs=n_jobs)(
        delayed(decode_once)(parts, np.random.default_rng(int(s)), **kw) for s in seeds)
    return {key: np.stack([r[key] for r in runs]) for key in runs[0]}


def decode_null(parts, variable, n_perm=1000, seed=0, n_jobs=1, **kw):
    """The chance null for `variable`: `n_perm` passes of `decode_once` with its
    training labels shuffled, ``{method: (n_perm, windows)}``. Every draw is
    seeded from `seed`."""
    from joblib import Parallel, delayed
    seeds = np.random.default_rng(seed).integers(2 ** 31, size=n_perm)
    runs = Parallel(n_jobs=n_jobs)(
        delayed(decode_once)(parts, np.random.default_rng(int(s)), shuffle=variable, **kw)
        for s in seeds)
    return {m: np.stack([r[(variable, m)] for r in runs]) for _, m in runs[0]}


def summarize(observed, null=None, single_code=None, summary_windows=None, alpha=0.05):
    """The accuracy table and the window-averaged tests.

    `observed` from `decode`; `null` ``{variable: {method: (n_perm, windows)}}``
    from `decode_null`; `single_code` ``{(variable, method): (n_sim, windows)}``,
    the mean accuracy of each single-code surrogate. Per (variable, method,
    window): mean accuracy over repeats, its SD, and

        null_lo, null_hi, p, above_chance
                                        against the shuffle null: its alpha
                                        and (1 - alpha) percentiles (a
                                        figure's band), pointwise p, and
                                        run-length clusters
        single_mean, null_lo_single, null_hi_single, p_single, above_single,
        below_single                    the same against the single-code
                                        surrogates: is the accuracy above
                                        (or below) what one code plus noise
                                        gives?

    `summary` adds, over `summary_windows`, the mean accuracy and its p against
    each reference ((1 + references at least as large) / (n + 1))."""
    from src.analysis.stats.coding_axes import shared_windows
    rows, summary = [], {}
    pct = 100 * (1 - alpha)
    mask = None
    if summary_windows is not None:
        n_w = next(iter(observed.values())).shape[1]
        mask = np.zeros(n_w, bool)
        mask[np.asarray(summary_windows, int)] = True
    for (v, m), acc in observed.items():
        mean = acc.mean(0)
        t = pd.DataFrame(dict(variable=v, method=m, window=np.arange(len(mean)),
                              accuracy=mean, sd=acc.std(0)))
        entry = dict()
        for ref_name, ref in (('chance', None if null is None else null.get(v, {}).get(m)),
                              ('single', None if single_code is None else single_code.get((v, m)))):
            if ref is None:
                continue
            col = '' if ref_name == 'chance' else '_single'
            if ref_name == 'single':
                t['single_mean'] = ref.mean(0)
            t[f'null_hi{col}'] = np.percentile(ref, pct, axis=0)
            t[f'null_lo{col}'] = np.percentile(ref, 100 - pct, axis=0)    # a band's lower edge
            t[f'p{col}'] = ((ref >= mean).sum(0) + 1) / (len(ref) + 1)
            t['above_chance' if ref_name == 'chance' else 'above_single'] = shared_windows(
                mean, ref, percentile=pct, cluster_percentile=pct)
            if ref_name == 'single':
                # the other-axis claim runs the other way: below what one code
                # gives (the same cluster test on the negated series; 2026-12-11)
                t['below_single'] = shared_windows(-mean, -ref, percentile=pct,
                                                   cluster_percentile=pct)
            if mask is not None and mask.any():
                obs = float(mean[mask].mean())
                ref_mean = ref[:, mask].mean(1)
                entry[f'mean_accuracy'] = obs
                entry[f'p_mean_vs_{ref_name}'] = float(((ref_mean >= obs).sum() + 1)
                                                       / (len(ref) + 1))
                entry[f'{ref_name}_mean_accuracy'] = float(ref_mean.mean())
        if mask is not None and 'mean_accuracy' not in entry and mask.any():
            entry['mean_accuracy'] = float(mean[mask].mean())
        summary[f'{v}/{m}'] = entry
        rows.append(t)
    return pd.concat(rows, ignore_index=True), summary
