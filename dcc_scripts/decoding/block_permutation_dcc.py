"""Block-permutation test of a condition set's context comparison (e.g. LWPC:
congruency decoded in the 25 % vs the 75 % incongruent blocks).

Two modes, both called by ``decoding_dcc.main`` (``BLOCK_PERMUTATION=1``
through ``run_decoding_dcc.py``):

* a chunk (array task ``SLURM_ARRAY_TASK_ID``): permutations
  ``task * BLOCK_PERM_COUNT`` to ``(task + 1) * BLOCK_PERM_COUNT - 1``, plus the
  real labels (permutation -1) in task 0, saved to ``chunk_<first>-<last>.npz``;
* ``BLOCK_PERM_COMBINE=1``: reads every chunk and writes, per ROI,
  ``test_<roi>.csv``, ``clusters_<roi>.csv`` and ``difference_<roi>.png``/``.pdf``,
  plus ``summary.json``. It does not load the epochs.

The computation is :mod:`src.analysis.decoding.block_permutation`; this file
loads, saves and plots. Docs: ``docs/decoding.md`` §2.5.
"""
import glob
import json
import os

import numpy as np
import pandas as pd

from src.analysis.config.condition_registry import (
    get_block_permutation_settings, get_comparisons, get_context_comparison_kwargs,
    get_trace_labels)
from src.analysis.decoding.accuracy_stats import find_contiguous_clusters
from src.analysis.config.plotting_parameters import ACCURACY_LABEL
from src.analysis.decoding.block_permutation import (
    MNE_OBJECT_TYPE, block_permutation_differences, block_permutation_test)

ALPHA = 0.05       # two-sided; alpha / 2 per tail, as the context comparison's two tests


def block_permutation_dir(args, save_dir):
    """The run's folder: the condition set, electrodes, ROIs and every setting
    the statistic depends on, so runs with different settings never mix."""
    tag = (f"{args.condition_label}_{args.electrodes}_elecs_{'-'.join(args.rois_dict)}_"
           f"{args.bootstraps}bts_{args.n_splits}splts_{args.n_repeats}rps_"
           f"{args.feature_mode}_seed{args.random_state}")
    return os.path.join(save_dir, 'block_permutation', tag)


def _settings(condition_label):
    """(column, strata, {first: strings, second: strings}) of the set's test."""
    perm = get_block_permutation_settings(condition_label)
    context = get_context_comparison_kwargs(condition_label)
    if perm is None or context is None:
        raise ValueError(f"{condition_label} has no 'block_permutation' and "
                         f"'context_comparison' in the condition registry")
    all_comparisons = get_comparisons(condition_label)
    names = (context['condition_comparison_1'], context['condition_comparison_2'])
    return perm['column'], perm['strata'], {n: all_comparisons[n] for n in names}


def _keep_only_decoded_electrodes(subjects_mne_objects, electrodes, rois, condition_names):
    """Each subject's epochs of the set's conditions, cut to the electrodes of
    `rois` that are decoded. Every permutation copies its subjects' epochs,
    and every parallel worker gets its own copy, so the rest is dead weight."""
    out = {}
    for sub, by_condition in subjects_mne_objects.items():
        keep = sorted({e for roi in rois for e in electrodes.get(roi, {}).get(sub, [])})
        if not keep:
            continue
        out[sub] = {c: {MNE_OBJECT_TYPE: by_condition[c][MNE_OBJECT_TYPE].copy().pick(keep)}
                    for c in condition_names if MNE_OBJECT_TYPE in by_condition.get(c, {})}
    return out


def run_block_permutation_chunk(args, rois, condition_names, electrodes, subjects_mne_objects,
                                save_dir):
    """This array task's permutations (and the real labels in task 0)."""
    column, strata, comparisons = _settings(args.condition_label)
    out_dir = block_permutation_dir(args, save_dir)
    os.makedirs(out_dir, exist_ok=True)
    first = args.block_perm_task * args.block_perm_count
    ids = list(range(first, first + args.block_perm_count))
    if args.block_perm_task == 0:
        ids = [-1] + ids
    small = _keep_only_decoded_electrodes(subjects_mne_objects, electrodes, rois,
                                          condition_names)
    conditions = {c: args.conditions[c] for c in condition_names}
    print(f"[block permutation] {args.condition_label}: permute {column!r} within {strata}; "
          f"{list(comparisons)[0]} - {list(comparisons)[1]}; permutations {ids[0]}..{ids[-1]}",
          flush=True)
    traces, centres = block_permutation_differences(
        small, args, rois, electrodes, comparisons, conditions, column, strata, ids,
        seed=args.random_state, n_jobs=args.n_jobs)
    path = os.path.join(out_dir, f"chunk_{first:05d}-{first + args.block_perm_count - 1:05d}.npz")
    np.savez(path, ids=np.array(ids), centres=centres, rois=np.array(list(traces)),
             **{f"diff_{roi}": d for roi, d in traces.items()})
    with open(os.path.join(out_dir, 'params.json'), 'w') as f:
        json.dump(dict(condition_label=args.condition_label, comparisons=list(comparisons),
                       permuted_column=column, strata=list(strata), rois=list(rois),
                       electrodes=args.electrodes, subjects=args.subjects,
                       bootstraps=args.bootstraps, n_splits=args.n_splits,
                       n_repeats=args.n_repeats, feature_mode=args.feature_mode,
                       classifier=args.clf_model_str, explained_variance=args.explained_variance,
                       window_size=args.window_size, step_size=args.step_size,
                       balance_method=args.balance_method, balance_strata=args.balance_strata,
                       seed=args.random_state, perms_per_task=args.block_perm_count,
                       epochs_root_file=args.epochs_root_file), f, indent=2)
    print(f"[block permutation] saved {path}")


def combine_block_permutation(args, save_dir):
    """Read every chunk of the run and write the test, clusters and figures."""
    out_dir = block_permutation_dir(args, save_dir)
    paths = sorted(glob.glob(os.path.join(out_dir, 'chunk_*.npz')))
    if not paths:
        raise FileNotFoundError(f"no chunks in {out_dir}")
    chunks = [np.load(p) for p in paths]
    ids = np.concatenate([c['ids'] for c in chunks])
    if len(set(ids.tolist())) != len(ids):
        raise ValueError(f"permutation ids repeat across chunks in {out_dir}")
    if -1 not in ids:
        raise ValueError(f"the real labels (task 0) are missing from {out_dir}")
    centres = chunks[0]['centres']
    labels = get_trace_labels(args.condition_label)
    _, _, comparisons = _settings(args.condition_label)
    first, second = (labels.get(c, c) for c in comparisons)
    expected = set(range(int(ids.max()) + 1))
    missing = sorted(expected - set(ids.tolist()))
    summary = dict(condition_label=args.condition_label, comparison=f"{first} - {second}",
                   n_perm=int((ids >= 0).sum()), missing_permutations=missing, alpha=ALPHA,
                   rois={})
    for roi in chunks[0]['rois']:
        diffs = np.concatenate([c[f'diff_{roi}'] for c in chunks])
        observed, null = diffs[ids == -1][0], diffs[ids >= 0]
        table = block_permutation_test(observed, null, alpha=ALPHA)
        table.insert(1, 'time_s', centres)
        table.to_csv(os.path.join(out_dir, f'test_{roi}.csv'), index=False)
        spans = _cluster_spans(table, first, second)
        spans.to_csv(os.path.join(out_dir, f'clusters_{roi}.csv'), index=False)
        summary['rois'][str(roi)] = spans.to_dict('records')
        _plot(table, null, os.path.join(out_dir, f'difference_{roi}'),
              f"{roi}: {first} - {second}, {len(null)} block permutations")
        print(f"[block permutation] {roi}:\n{spans.to_string(index=False) or 'no clusters'}")
    with open(os.path.join(out_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    if missing:
        print(f"[block permutation] WARNING: {len(missing)} permutations missing "
              f"(failed tasks?); the test used {summary['n_perm']}")


def _cluster_spans(table, first, second):
    """One row per cluster: direction, first and last window centre (s)."""
    rows = []
    for sign, direction in ((1, f"{first} > {second}"), (-1, f"{second} > {first}")):
        for start, end in find_contiguous_clusters(table['cluster'].to_numpy() == sign):
            rows.append(dict(direction=direction, start_s=table['time_s'][start],
                             end_s=table['time_s'][end], n_windows=end - start + 1,
                             min_p=table['p'][start:end + 1].min()))
    return pd.DataFrame(rows, columns=['direction', 'start_s', 'end_s', 'n_windows', 'min_p'])


def _plot(table, null, path, title):
    """The observed difference over the null's central band, with a bar under
    each cluster (solid: first > second, dashed: second > first, as on the
    context-comparison figures)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    t = table['time_s'].to_numpy()
    fig, ax = plt.subplots(figsize=(4.5, 3))
    ax.fill_between(t, table['null_lo'], table['null_hi'], color='0.85', lw=0,
                    label=f'null {100 * ALPHA / 2:g}-{100 * (1 - ALPHA / 2):g} %')
    ax.plot(t, table['null_mid'], color='0.55', lw=1, ls='--', label='null median')
    ax.plot(t, table['difference'], color='k', lw=1.5, label='observed')
    ax.axhline(0, color='0.3', lw=0.5)
    ax.axvline(0, color='0.3', lw=0.5)
    y = ax.get_ylim()[0]
    for sign, ls in ((1, '-'), (-1, '--')):
        for start, end in find_contiguous_clusters(table['cluster'].to_numpy() == sign):
            ax.plot([t[start], t[end]], [y, y], color='k', lw=3, ls=ls,
                    solid_capstyle='butt')
    ax.set(xlabel='Time from stimulus (s)', ylabel=f'{ACCURACY_LABEL} difference', title=title)
    ax.title.set_fontsize(8)
    ax.legend(fontsize=6, frameon=False)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(f'{path}.{ext}', dpi=300)
    plt.close(fig)
