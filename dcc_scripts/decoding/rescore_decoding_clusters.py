#!/usr/bin/env python
"""
Rescore finished decoding runs' true-vs-shuffle cluster test with the current
null (every shuffle trace held out once, since 2026-11-25; 100 random held-out
traces before), from the traces saved in each MASTER_RESULTS pickle. No data
loading, no decoding.

Rewrites only what that test decides: ``stats[comparison][roi]
['significant_clusters']``. Every other entry is checked to come out
identical, and the script refuses to write a pickle if one does not. The
pickle it replaces is first copied to ``--backup-root`` under the same
relative path, and ``metadata['cluster_null']`` records the rule used.

The A-vs-B context t-test (``comparison_clusters``) is a different test and is
left as it is.

    python dcc_scripts/decoding/rescore_decoding_clusters.py --pkl <MASTER_RESULTS.pkl> [...] \
        --backup-root <dir> [--log changes.csv] [--redraw] [--dry-run]

``--redraw`` re-draws each run's figures with ``plots.replot`` into
``replot_loo_null/`` next to its pickle, leaving the job's own figures alone.
"""
import argparse
import os
import pickle
import shutil
import sys

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd

from src.analysis.stats.coding_axes import shared_windows
from src.analysis.decoding.plots.replot import (
    _NON_COMPARISON_STATS_KEYS, load_master_results, replot_master_results)

CLUSTER_NULL = 'leave_one_out'   # what metadata['cluster_null'] says after a rescore
REDRAW_DIRNAME = 'replot_loo_null'


def _mask_string(mask):
    return ''.join('1' if v else '.' for v in mask)


def rescore_master(master):
    """(rescored copy of `master`, change records). Only `significant_clusters` moves.

    The test's inputs are read back exactly as the decoding job stored them: the
    mean true trace (`mean_true_across_<unit>s`) and every shuffle trace
    (`<unit>_shuffle_accs`), at the run's own `percentile` / `cluster_percentile`.
    """
    args = master['metadata']['args']
    pct, cluster_pct = args.get('percentile', 95), args.get('cluster_percentile', 95)
    new = pickle.loads(pickle.dumps(master))        # deep copy that keeps numpy arrays exact
    changes = []
    for comparison, per_roi in new['stats'].items():
        if comparison in _NON_COMPARISON_STATS_KEYS:
            continue
        for roi, stats in per_roi.items():
            unit = stats['unit_of_analysis']
            old_mask = np.asarray(stats['significant_clusters'], bool)
            new_mask = shared_windows(stats[f'mean_true_across_{unit}s'],
                                      stats[f'{unit}_shuffle_accs'], pct, cluster_pct)
            stats['significant_clusters'] = new_mask
            if not np.array_equal(old_mask, new_mask):
                changes.append(dict(comparison=comparison, roi=roi,
                                    old=_mask_string(old_mask), new=_mask_string(new_mask)))
    new['metadata']['cluster_null'] = CLUSTER_NULL
    return new, changes


def _check_only_clusters_changed(old, new, where):
    """Raise unless `new['stats']` equals `old['stats']` outside `significant_clusters`."""
    for comparison, per_roi in old['stats'].items():
        for roi, stats in per_roi.items():
            if not isinstance(stats, dict):
                continue
            for key, value in stats.items():
                if key == 'significant_clusters':
                    continue
                other = new['stats'][comparison][roi][key]
                same = (np.array_equal(np.asarray(value), np.asarray(other), equal_nan=True)
                        if isinstance(value, np.ndarray) else value == other)
                if not same:
                    raise RuntimeError(f'{where}: stats[{comparison}][{roi}][{key}] changed')


def rescore(path, backup_root, dry_run=False, redraw=False):
    """Rescore one pickle (and optionally redraw). Returns its change records."""
    path = os.path.abspath(path)
    rel = os.path.relpath(path, project_root)
    master = load_master_results(path)
    if master.get('metadata', {}).get('cluster_null') == CLUSTER_NULL:
        print(f'{rel}: already rescored, skipped')
        return []
    new, changes = rescore_master(master)
    _check_only_clusters_changed(master, new, rel)
    for c in changes:
        c['run'] = rel

    if not dry_run:
        backup = os.path.join(backup_root, rel)
        os.makedirs(os.path.dirname(backup), exist_ok=True)
        if not os.path.exists(backup):                  # keep the original (old-null) version
            shutil.copy2(path, backup)
        with open(path, 'wb') as f:
            pickle.dump(new, f)
        if redraw:
            written = replot_master_results(
                new, save_dir=os.path.join(os.path.dirname(path), REDRAW_DIRNAME))
            print(f'{rel}: {len(written)} figures redrawn')
    return changes


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--pkl', nargs='+', required=True, help='MASTER_RESULTS pickles')
    parser.add_argument('--backup-root', required=True)
    parser.add_argument('--log', help='CSV of every cluster decision that changed')
    parser.add_argument('--redraw', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    changes = []
    for path in args.pkl:
        changes += rescore(path, args.backup_root, args.dry_run, args.redraw)
    log = pd.DataFrame(changes, columns=['run', 'comparison', 'roi', 'old', 'new'])
    if args.log:
        log.to_csv(args.log, index=False)
    print(f'{len(args.pkl)} runs, {log["run"].nunique()} with a changed cluster decision')
    print(log.to_string() if len(log) else 'no changes')


if __name__ == '__main__':
    main()
