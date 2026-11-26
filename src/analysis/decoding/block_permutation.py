"""The block-permutation test of a context comparison: is a contrast decoded
better in one block type than in the other?

The context comparison (context_comparison.py) decodes a contrast, e.g.
congruency, separately within the 25 % and within the 75 % blocks, and tests
the two accuracy traces against each other across CV repeats and pseudo-trial
draws. Those samples re-use the same trials, so that test becomes more
significant the more of them are run. This module tests the same difference
the way the window-mean group comparison tests its groups
(window_mean_decoding.py): the label under test is shuffled and the whole
decode repeated.

The label is the block a trial came from (e.g. its incongruent proportion). In
each participant it is permuted among the trials that share every other design
factor (congruency, task sequence and the other proportion), so every condition
keeps its trial count and its mix of the other factors, and only which block a
trial belongs to is random. The null is "the block a trial came from does not
change how well the contrast is decoded". Anything else that differs between
the blocks' decodes, such as the blocks' unequal trial counts, is in the null
too, so the null need not be centred on zero. Trials are shuffled one by one,
not as whole blocks, so a slow drift that differs between blocks counts as part
of the effect.

Computation only: callers load the epochs, save the results and plot them.
"""

from __future__ import annotations

import contextlib
import os

import mne
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .process_bootstrap import process_bootstrap

MNE_OBJECT_TYPE = 'HG_ev1_power_rescaled'     # what the decoding bootstrap reads


def permute_block_labels(subjects_mne_objects, conditions, column, strata, rng=None,
                         mne_object_type=MNE_OBJECT_TYPE):
    """The epochs of `conditions`, re-dealt after permuting each participant's
    `column` among its trials that share `strata`.

    Parameters
    ----------
    subjects_mne_objects : dict
        ``{subject: {condition: {mne_object_type: Epochs}}}``, as
        ``create_subjects_mne_objects_dict`` builds it, with metadata.
    conditions : dict
        ``{name: {'metadata_query': str, ...}}``: disjoint sets of trials, each
        selected by its query (the block-balanced condition sets).
    column, strata : str, list of str
        The metadata column permuted and the columns it is permuted within.
    rng : numpy.random.Generator, optional
        None keeps the real labels. The observed statistic is computed through
        the same re-dealing, so it and the null differ only in the labels.

    Returns
    -------
    dict
        Same shape as `subjects_mne_objects`, holding only `mne_object_type`
        and the conditions a subject has.

    Raises ValueError if a condition's trial count changes, which happens when
    the conditions overlap or a query uses a column outside `column` and
    `strata`; the permutation would then not be the test described above.
    """
    out = {}
    for sub, by_condition in subjects_mne_objects.items():
        present = [c for c in conditions if mne_object_type in by_condition.get(c, {})]
        if not present:
            continue
        epochs = mne.concatenate_epochs(
            [by_condition[c][mne_object_type] for c in present], verbose=False)
        metadata = epochs.metadata.reset_index(drop=True)
        if rng is not None:
            labels = metadata[column].to_numpy().copy()
            for idx in metadata.groupby(list(strata), sort=True, dropna=False).indices.values():
                labels[idx] = rng.permutation(labels[idx])
            metadata[column] = labels
        epochs.metadata = metadata
        out[sub] = {}
        for c in present:
            keep = np.flatnonzero(
                metadata.eval(conditions[c]['metadata_query']).fillna(False).to_numpy())
            if len(keep) != len(by_condition[c][mne_object_type]):
                raise ValueError(
                    f"{sub} {c}: {len(keep)} trials after re-dealing, "
                    f"{len(by_condition[c][mne_object_type])} before. The conditions must be "
                    f"disjoint and defined only by {column!r} and {list(strata)}")
            out[sub][c] = {mne_object_type: epochs[keep]}
    return out


def block_difference_traces(subjects_mne_objects, args, rois, condition_names, electrodes,
                            comparisons):
    """Mean accuracy of the first comparison minus the second, per window and
    ROI: the difference the context comparison plots.

    Each bootstrap is the battery's decode (``process_bootstrap``, seeds
    ``args.random_state + b``) without the shuffles; the accuracies are
    averaged over ``args.bootstraps`` pseudo-trial draws and ``args.n_repeats``
    CV repeats. `comparisons` is ``{name: strings_to_find}``, exactly two, in
    the order first minus second.

    Returns ``({roi: (n_windows,)}, window centres in s)``.
    """
    if len(comparisons) != 2:
        raise ValueError(f"need exactly two comparisons, got {list(comparisons)}")
    first, second = comparisons
    sums, centres = {}, None
    for b in range(args.bootstraps):
        res = process_bootstrap(b, subjects_mne_objects, args, rois, condition_names,
                                electrodes, comparisons, save_dir=None, shuffles=False)
        results = res['time_window_results']
        for roi in rois:
            if roi not in results[first]:
                continue
            diff = (results[first][roi]['accuracies_true'].mean(axis=1)
                    - results[second][roi]['accuracies_true'].mean(axis=1))
            sums[roi] = sums.get(roi, 0) + diff
            centres = results[first][roi]['time_window_centers']
    return {roi: s / args.bootstraps for roi, s in sums.items()}, np.asarray(centres, float)


def _one_permutation(k, seed, subjects_mne_objects, conditions, column, strata, args, rois,
                     electrodes, comparisons, quiet):
    """Difference traces for permutation `k` (-1: the real labels)."""
    rng = None if k < 0 else np.random.default_rng([seed, k])
    permuted = permute_block_labels(subjects_mne_objects, conditions, column, strata, rng)
    # the battery prints thousands of lines per bootstrap; one line per
    # permutation is enough here
    with open(os.devnull, 'w') as sink, \
            (contextlib.redirect_stdout(sink) if quiet else contextlib.nullcontext()):
        traces, centres = block_difference_traces(permuted, args, rois, list(conditions),
                                                  electrodes, comparisons)
    print(f"[block permutation] permutation {k} done", flush=True)
    return traces, centres


def block_permutation_differences(subjects_mne_objects, args, rois, electrodes, comparisons,
                                  conditions, column, strata, permutations, seed=0, n_jobs=1,
                                  quiet=True):
    """Difference traces under permuted block labels, one per id in
    `permutations`; id -1 is the real labels (the observed statistic).

    Permutation k's labels come from ``numpy.random.default_rng([seed, k])``,
    so a permutation is the same whichever job or chunk computes it. The other
    arguments are as in :func:`permute_block_labels` and
    :func:`block_difference_traces`.

    Returns ``({roi: (len(permutations), n_windows)}, window centres in s)``.
    """
    permutations = list(permutations)
    out = Parallel(n_jobs=n_jobs)(
        delayed(_one_permutation)(k, seed, subjects_mne_objects, conditions, column, strata,
                                  args, rois, electrodes, comparisons, quiet)
        for k in permutations)
    rois_found = [roi for roi in rois if roi in out[0][0]]
    return ({roi: np.stack([traces[roi] for traces, _ in out]) for roi in rois_found},
            out[0][1])


def block_permutation_test(observed, null, alpha=0.05):
    """Two-sided test of one ROI's observed difference trace against its
    permutation null.

    `observed` is ``(n_windows,)``, `null` ``(n_perm, n_windows)``. Returns one
    row per window: ``difference``; ``null_lo``, ``null_mid``, ``null_hi``,
    the null's alpha / 2, 50 and 1 - alpha / 2 percentiles; ``p``, pointwise
    and two-sided by doubling the smaller tail (the null need not be centred
    on zero); and ``cluster``: +1 inside a cluster where the first comparison
    is decoded better, -1 where the second is, 0 elsewhere.

    Each tail is tested at alpha / 2 by ``coding_axes.shared_windows``, the
    rule of every time-resolved test in the paper: pointwise threshold at the
    null's percentile, and runs of windows kept when longer than that
    percentile of the null draws' longest runs.
    """
    from src.analysis.stats.coding_axes import shared_windows
    observed, null = np.asarray(observed, float), np.asarray(null, float)
    pct = 100 * (1 - alpha / 2)
    tail = np.minimum((null >= observed).sum(0), (null <= observed).sum(0))
    up = shared_windows(observed, null, pct, pct)
    down = shared_windows(-observed, -null, pct, pct)
    return pd.DataFrame(dict(
        window=np.arange(len(observed)), difference=observed,
        null_lo=np.percentile(null, 100 - pct, axis=0),
        null_mid=np.percentile(null, 50, axis=0),
        null_hi=np.percentile(null, pct, axis=0),
        p=np.minimum(1.0, 2 * (1 + tail) / (1 + len(null))),
        cluster=up.astype(int) - down.astype(int)))
