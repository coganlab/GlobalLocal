"""Decoding from each electrode's window-mean high gamma, and comparing
electrode groups on it.

Each trial is one vector of per-electrode mean HG over a window (0-1.5 s by
default): channels are the features and time is not. The question this answers
is whether electrode groups (task-significant, non-significant, all) carry the
decoded contrast equally well, so it is a comparison between groups, and two
things make a naive comparison misleading:

* Size. Accuracy grows with the number of electrodes, so every group is
  decoded at one matched size, ``n_match`` electrodes drawn at random from the
  group, afresh for each bootstrap.
* Pseudo-replication. The bootstraps and CV repeats re-use the same trials, so
  a test across them (an ANOVA on bootstrap accuracies) becomes significant
  just by running more of them. Two groups are compared instead with a
  membership permutation: the electrodes of both groups are pooled and dealt
  back into groups of the original sizes (keeping any overlap the two groups
  have), and the whole matched decode is repeated. The null is "group
  membership does not matter", at the electrodes' level.

``match_electrodes=False`` turns the size matching off: every group is decoded
on all of its electrodes. The accuracies then mix what each electrode carries
with how many there are, but the permutation test still compares each group
with random groups of its own size.

:func:`accuracy_by_electrode_count` shows the size effect itself: each group
decoded on random subsets of 1, 2, 4, ... electrodes up to its whole size, so
the groups can be compared at any count.

Computation only: callers load the data, save the results and plot them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from statsmodels.stats.multitest import multipletests

from src.analysis.utils.labeled_array_utils import get_data_in_time_range
from .data_prep import concatenate_and_balance_data_for_decoding
from .decoder import Decoder


def window_mean_dataset(roi_labeled_array, strings_to_find, time_range=(0.0, 1.5),
                        balance_method='subsample', balance_strata=True, random_state=None):
    """One bootstrap's decoding data as window means.

    ``roi_labeled_array``: one ROI's LabeledArray (condition, trial, channel,
    time), as the decoding bootstrap builds it. The trials are balanced as in
    the time-resolved decode, then each electrode's HG is averaged over
    ``time_range`` (s, inclusive).

    Returns ``(X, y, cats, channels)``: X is (n_trials, n_channels), y the class
    labels, cats the class coding, channels the ``'<subject>-<electrode>'``
    names of X's columns.
    """
    cropped = get_data_in_time_range(roi_labeled_array, time_range)
    data, y, cats = concatenate_and_balance_data_for_decoding(
        {'roi': cropped}, 'roi', strings_to_find, obs_axs=0, balance_method=balance_method,
        balance_strata=balance_strata, random_state=random_state)
    X = np.nanmean(np.asarray(data, float), axis=-1)
    channels = np.asarray(cropped.labels[2]).astype(str)
    return X, np.asarray(y), cats, channels


def _sd(a):
    """SD over resamples (ddof 0, as the time-resolved decoding bands)."""
    return float(np.std(np.asarray(a, float)))


def summary_with_sd(summary, accuracies, keys):
    """``summary`` with an ``sd`` column computed from ``accuracies`` (grouped
    by ``keys``) if it has none: tables saved before 2026-12-08 have only the
    percentiles."""
    if 'sd' in summary:
        return summary
    sd = accuracies.groupby(list(keys))['accuracy'].agg(_sd).rename('sd').reset_index()
    return summary.merge(sd, on=list(keys), how='left')


def decode_accuracy(X, y, cats, columns, clf, explained_variance=0.9, n_splits=5,
                    n_repeats=5, random_state=0, shuffle=False):
    """Cross-validated accuracy of decoding ``y`` from columns ``columns`` of X,
    one value per CV repeat. ``shuffle`` permutes the training labels (chance)."""
    dec = Decoder(cats, explained_variance, oversample=True, n_splits=n_splits,
                  n_repeats=n_repeats, clf=clf, clf_params={}, random_state=random_state)
    cm = dec.cv_cm_jim_window_shuffle(X[:, columns, None], y, normalize=None, obs_axs=0,
                                      time_axs=-1, window=None, shuffle=shuffle)
    return np.trace(cm, axis1=-2, axis2=-1) / cm.sum(axis=(-2, -1))   # (n_repeats,)


def _group_columns(members, n_match, rng):
    """The columns a group is decoded on, sorted: ``n_match`` drawn without
    replacement from ``members``, or all of ``members`` when ``n_match`` is None."""
    if n_match is None:
        return np.sort(members)
    return np.sort(rng.choice(members, size=n_match, replace=False))


def _group_diff(datasets, cols1, cols2, n_match, seed, decode_kw):
    """Mean accuracy of group 1 minus group 2 over bootstraps and repeats, each
    group decoded on its own ``n_match`` random members in every bootstrap (all
    of them when ``n_match`` is None): the statistic of one membership
    permutation."""
    rng = np.random.default_rng(seed)
    diffs = []
    for b, (X, y, cats) in enumerate(datasets):
        a1 = decode_accuracy(X, y, cats, _group_columns(cols1, n_match, rng),
                             random_state=seed + b, **decode_kw)
        a2 = decode_accuracy(X, y, cats, _group_columns(cols2, n_match, rng),
                             random_state=seed + b, **decode_kw)
        diffs.append(a1.mean() - a2.mean())
    return float(np.mean(diffs))


def _chance_null(datasets, columns, seed, decode_kw):
    """Mean accuracy over bootstraps and repeats with the training labels
    shuffled, each bootstrap decoded on ``columns[b]``: the statistic of one
    label permutation."""
    return float(np.mean([
        decode_accuracy(X, y, cats, columns[b], random_state=seed + b, shuffle=True,
                        **decode_kw).mean()
        for b, (X, y, cats) in enumerate(datasets)]))


def compare_electrode_groups(datasets, channels, groups, pairs=None, n_match=None,
                             match_electrodes=True, n_perm=1000, seed=0, n_jobs=1, clf=None,
                             explained_variance=0.9, n_splits=5, n_repeats=5,
                             n_chance_perm=0):
    """Decode every group at a matched size (or at its own size) and test pairs
    of groups by membership permutation.

    Parameters
    ----------
    datasets : list of (X, y, cats)
        One per bootstrap (pseudo-trial draw), from :func:`window_mean_dataset`;
        every X has the same columns, named by ``channels``.
    groups : dict
        ``{name: collection of channel names}``; channels not in ``channels``
        are ignored. Groups may overlap or nest (all contains sig).
    pairs : list of (name, name), optional
        Which groups to test; default every pair.
    n_match : int, optional
        Electrodes decoded per group; default the smallest group's size. Only
        with ``match_electrodes``.
    match_electrodes : bool
        True (default) decodes every group at ``n_match`` electrodes. False
        decodes every group on all its electrodes; each permutation then deals
        pseudo-groups of the real groups' sizes and decodes them whole, so the
        null carries the size difference. That null is not centred on zero, so
        p is two-sided by doubling the smaller tail rather than from absolute
        differences (the matched null is symmetric about zero).
    n_perm : int
        Membership permutations per pair. The p-value cannot go below
        1 / (n_perm + 1) (2 / (n_perm + 1) unmatched). 0 decodes the groups
        and tests nothing (``tests`` is empty).
    n_chance_perm : int
        Label permutations for testing each group against chance (0, the
        default, skips it). Each permutation decodes every bootstrap on the
        same electrodes as the observed accuracy, with the training labels
        shuffled (as the ``chance`` column, a new shuffle each time), and
        averages over bootstraps and repeats; p is one-sided,
        (1 + #null >= observed) / (1 + n_chance_perm), Holm across groups.
    seed : int
        Seeds the electrode draws, the CV splits and the permutations.

    Returns
    -------
    dict
        ``accuracies``: one row per group, bootstrap and repeat (true and
        shuffled-label accuracy); ``summary``: per group, mean accuracy, its
        SD (``sd``, what the figure draws) and 2.5-97.5 percentiles over
        bootstraps and repeats, mean chance;
        ``tests``: per pair, the observed accuracy difference, permutation p,
        Holm-adjusted p and the null's 2.5-97.5 percentiles; ``n_match``
        (None unmatched); ``group_sizes``; ``null`` ({pair: null differences}).
        The summary's ``n_decoded`` is the electrodes each group was decoded on.
        ``chance_tests``: per group, the observed mean accuracy, the label-
        permutation null's mean and 95th percentile, p and Holm p (empty
        without ``n_chance_perm``); ``chance_null`` ({group: null accuracies}).
    """
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    clf = LinearDiscriminantAnalysis() if clf is None else clf
    decode_kw = dict(clf=clf, explained_variance=explained_variance, n_splits=n_splits,
                     n_repeats=n_repeats)
    index = {c: i for i, c in enumerate(channels)}
    members = {g: np.array(sorted(index[c] for c in chans if c in index))
               for g, chans in groups.items()}
    sizes = {g: len(m) for g, m in members.items()}
    if min(sizes.values()) < 2:
        raise ValueError(f"every group needs at least 2 electrodes; sizes: {sizes}")
    if not match_electrodes:
        if n_match is not None:
            raise ValueError(f"n_match={n_match} needs match_electrodes=True; unmatched, "
                             f"every group is decoded on all its electrodes")
    else:
        n_match = int(n_match or min(sizes.values()))
        if n_match > min(sizes.values()):
            raise ValueError(f"n_match={n_match} exceeds the smallest group ({sizes})")
    names = list(groups)
    pairs = list(pairs) if pairs is not None else [
        (a, b) for i, a in enumerate(names) for b in names[i + 1:]]
    if not n_perm:
        pairs = []

    # every group at the matched size (or whole); the shuffled-label decode
    # gives chance
    rng = np.random.default_rng(seed)
    rows = []
    used = {g: [] for g in names}   # each bootstrap's columns, for the chance test
    for b, (X, y, cats) in enumerate(datasets):
        for g in names:
            cols = _group_columns(members[g], n_match, rng)
            used[g].append(cols)
            true = decode_accuracy(X, y, cats, cols, random_state=seed + b, **decode_kw)
            null = decode_accuracy(X, y, cats, cols, random_state=seed + b, shuffle=True,
                                   **decode_kw)
            rows += [dict(group=g, bootstrap=b, repeat=r, accuracy=t, chance=s)
                     for r, (t, s) in enumerate(zip(true, null))]
    acc = pd.DataFrame(rows)
    summary = (acc.groupby('group', sort=False)
               .agg(mean=('accuracy', 'mean'), sd=('accuracy', _sd),
                    lo=('accuracy', lambda a: np.percentile(a, 2.5)),
                    hi=('accuracy', lambda a: np.percentile(a, 97.5)),
                    chance=('chance', 'mean'))
               .reindex(names).reset_index())
    summary['n_electrodes'] = summary['group'].map(sizes)
    summary['n_match'] = n_match
    summary['n_decoded'] = n_match if match_electrodes else summary['n_electrodes']

    # pairs: the observed difference against membership permutations
    tests, nulls = [], {}
    perm_rng = np.random.default_rng(seed + 1)
    mean_acc = acc.groupby('group')['accuracy'].mean()
    for g1, g2 in pairs:
        # observed: the same matched draws the summary reports
        observed = float(mean_acc[g1] - mean_acc[g2])
        pool = np.union1d(members[g1], members[g2])
        n1, n2 = sizes[g1], sizes[g2]
        # dealing the shuffled pool front (g1) and back (g2) keeps the overlap
        # size: disjoint groups split the pool, a group equal to the pool stays it
        deals = [perm_rng.permutation(pool) for _ in range(int(n_perm))]
        null = np.array(Parallel(n_jobs=n_jobs)(
            delayed(_group_diff)(datasets, d[:n1], d[len(pool) - n2:], n_match,
                                 seed + 2 + k, decode_kw)
            for k, d in enumerate(deals)))
        if match_electrodes:
            p = (1 + np.sum(np.abs(null) >= abs(observed))) / (1 + len(null))
        else:
            # unmatched, the null is centred on the size difference
            tail = min(np.sum(null >= observed), np.sum(null <= observed))
            p = min(1.0, 2 * (1 + tail) / (1 + len(null)))
        tests.append(dict(group_1=g1, group_2=g2, difference=observed, p=float(p),
                          null_lo=float(np.percentile(null, 2.5)),
                          null_hi=float(np.percentile(null, 97.5)), n_perm=int(n_perm)))
        nulls[(g1, g2)] = null
    tests = pd.DataFrame(tests)
    if len(tests):
        tests['p_holm'] = multipletests(tests['p'], method='holm')[1]

    # each group against chance: the observed mean accuracy against label
    # permutations on the same electrodes. The shuffles' seeds start past the
    # observed decodes' (seed + bootstrap) so no permutation repeats the
    # ``chance`` column's shuffle.
    chance_tests, chance_nulls = [], {}
    if n_chance_perm:
        n_boot = len(datasets)
        for g in names:
            null = np.array(Parallel(n_jobs=n_jobs)(
                delayed(_chance_null)(datasets, used[g], seed + (k + 1) * n_boot, decode_kw)
                for k in range(int(n_chance_perm))))
            observed = float(mean_acc[g])
            chance_tests.append(dict(
                group=g, n_decoded=int(len(used[g][0])), accuracy=observed,
                null_mean=float(null.mean()), null_95=float(np.percentile(null, 95)),
                p=float((1 + np.sum(null >= observed)) / (1 + len(null))),
                n_perm=int(n_chance_perm)))
            chance_nulls[g] = null
    chance_tests = pd.DataFrame(chance_tests)
    if len(chance_tests):
        chance_tests['p_holm'] = multipletests(chance_tests['p'], method='holm')[1]
    return dict(accuracies=acc, summary=summary, tests=tests, n_match=n_match,
                group_sizes=sizes, null=nulls, chance_tests=chance_tests,
                chance_null=chance_nulls)


def _added_null(datasets, base_cols, added_cols, base_acc, perm_seed, cv_seed, decode_kw):
    """One permutation of :func:`gain_from_added_electrodes`: in every bootstrap
    the added columns' trials are shuffled (one permutation of the trial order
    shared by all of them) and the base + scrambled-added decode is compared
    with the base decode, on the same CV splits. Returns the mean difference
    over bootstraps and repeats."""
    rng = np.random.default_rng(perm_seed)
    cols = np.sort(np.concatenate([base_cols, added_cols]))
    diffs = []
    for b, (X, y, cats) in enumerate(datasets):
        Xp = X.copy()
        Xp[:, added_cols] = X[rng.permutation(len(X))][:, added_cols]
        diffs.append(decode_accuracy(Xp, y, cats, cols, random_state=cv_seed + b,
                                     **decode_kw).mean() - base_acc[b])
    return float(np.mean(diffs))


def gain_from_added_electrodes(datasets, channels, base, added, n_perm=1000, seed=0, n_jobs=1,
                               clf=None, explained_variance=0.9, n_splits=5, n_repeats=5):
    """Does decoding from ``base`` + ``added`` electrodes beat ``base`` alone by
    more than adding the same number of uninformative electrodes would?

    Statistic: mean accuracy (over bootstraps and CV repeats) of the union
    minus that of ``base``; both decodes of a bootstrap use the same CV splits.
    Null: the same difference with the added electrodes' trials shuffled (one
    permutation per bootstrap, shared by the added electrodes), so they keep
    their distributions and their correlations with each other but carry no
    information about the labels and none shared with ``base``. One-sided
    p = (1 + #null >= observed) / (1 + n_perm). A membership permutation cannot
    test this when ``base`` is a subset of the union: the union is the same in
    every deal.

    ``datasets``, ``channels`` and the decoder arguments are as in
    :func:`compare_electrode_groups`; ``base`` and ``added`` are collections of
    channel names (channels in both count as base).

    Returns dict: ``test`` (one-row DataFrame: n_base, n_added, base and union
    accuracy, difference, null mean and 95th percentile, p, n_perm) and
    ``null`` (the null differences).
    """
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    clf = LinearDiscriminantAnalysis() if clf is None else clf
    decode_kw = dict(clf=clf, explained_variance=explained_variance, n_splits=n_splits,
                     n_repeats=n_repeats)
    index = {c: i for i, c in enumerate(channels)}
    base_cols = np.array(sorted(index[c] for c in base if c in index))
    added_cols = np.array(sorted({index[c] for c in added if c in index} - set(base_cols)))
    union = np.sort(np.concatenate([base_cols, added_cols]))
    base_acc = [decode_accuracy(X, y, cats, base_cols, random_state=seed + b, **decode_kw).mean()
                for b, (X, y, cats) in enumerate(datasets)]
    union_acc = [decode_accuracy(X, y, cats, union, random_state=seed + b, **decode_kw).mean()
                 for b, (X, y, cats) in enumerate(datasets)]
    observed = float(np.mean(union_acc) - np.mean(base_acc))
    null = np.array(Parallel(n_jobs=n_jobs)(
        delayed(_added_null)(datasets, base_cols, added_cols, base_acc, [seed, k], seed, decode_kw)
        for k in range(int(n_perm))))
    test = pd.DataFrame([dict(
        n_base=len(base_cols), n_added=len(added_cols), base_accuracy=float(np.mean(base_acc)),
        union_accuracy=float(np.mean(union_acc)), difference=observed,
        null_mean=float(null.mean()), null_95=float(np.percentile(null, 95)),
        p=float((1 + np.sum(null >= observed)) / (1 + len(null))), n_perm=int(n_perm))])
    return dict(test=test, null=null)


def electrode_counts(size, spacing='log', step=20):
    """Electrode counts for an accuracy-by-count curve up to ``size``: powers of
    two from 1 (``'log'``) or multiples of ``step`` (``'linear'``), always ending
    at ``size`` itself."""
    if spacing == 'log':
        counts = 2 ** np.arange(int(np.log2(size)) + 1)
    elif spacing == 'linear':
        counts = np.arange(step, size, step)
    else:
        raise ValueError(f"spacing must be 'log' or 'linear', not {spacing!r}")
    return sorted({int(c) for c in counts} | {int(size)})


def accuracy_by_electrode_count(datasets, channels, groups, step=20, n_subsets=10, seed=0,
                                n_jobs=1, clf=None, explained_variance=0.9, n_splits=5,
                                n_repeats=5):
    """Accuracy of each group decoded on random subsets of its electrodes, at
    every count on the log and linear grids of :func:`electrode_counts`.

    In every bootstrap, ``n_subsets`` independent random subsets of each count
    are decoded, so the spread at a count shows how much accuracy depends on
    which electrodes are picked as well as on the pseudo-trials. A group's full
    size has only one subset; it is decoded once per bootstrap with
    :func:`compare_electrode_groups`' CV seeds, so it equals that group's
    unmatched bar. ``datasets``, ``channels``, ``groups`` and the decoder
    arguments are as in :func:`compare_electrode_groups`; ``seed`` seeds the
    subsets (per group and count, so changing the grid leaves the other points
    alone) and the CV splits.

    Returns
    -------
    dict
        ``accuracies``: one row per group, count, bootstrap and subset, with the
        accuracy (mean over CV repeats) and whether the count is on the log and
        on the linear grid; ``summary``: per group and count, mean accuracy, its
        SD (``sd``, what the figure draws) and 2.5-97.5 percentiles over
        bootstraps x subsets.
    """
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    clf = LinearDiscriminantAnalysis() if clf is None else clf
    decode_kw = dict(clf=clf, explained_variance=explained_variance, n_splits=n_splits,
                     n_repeats=n_repeats)
    index = {c: i for i, c in enumerate(channels)}
    jobs = []   # (row of the accuracy table, columns to decode)
    for gi, (g, chans) in enumerate(groups.items()):
        members = np.array(sorted(index[c] for c in chans if c in index))
        if len(members) == 0:
            continue
        log_grid, linear_grid = (electrode_counts(len(members), s, step)
                                 for s in ('log', 'linear'))
        for n in sorted(set(log_grid) | set(linear_grid)):
            rng = np.random.default_rng([seed, gi, n])
            for b in range(len(datasets)):
                for k in range(1 if n == len(members) else n_subsets):
                    row = dict(group=g, n_electrodes=n, bootstrap=b, subset=k,
                               log_grid=n in log_grid, linear_grid=n in linear_grid)
                    jobs.append((row, _group_columns(members, n, rng)))
    accs = Parallel(n_jobs=n_jobs)(
        delayed(decode_accuracy)(*datasets[row['bootstrap']], cols,
                                 random_state=seed + row['bootstrap'], **decode_kw)
        for row, cols in jobs)
    acc = pd.DataFrame([dict(row, accuracy=a.mean()) for (row, _), a in zip(jobs, accs)])
    summary = (acc.groupby(['group', 'n_electrodes'], sort=False)
               .agg(mean=('accuracy', 'mean'), sd=('accuracy', _sd),
                    lo=('accuracy', lambda a: np.percentile(a, 2.5)),
                    hi=('accuracy', lambda a: np.percentile(a, 97.5)),
                    log_grid=('log_grid', 'first'), linear_grid=('linear_grid', 'first'))
               .reset_index())
    return dict(accuracies=acc, summary=summary)
