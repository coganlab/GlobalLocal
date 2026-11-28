#!/usr/bin/env python
"""
Rescore a finished coding-axes run's cluster tests with the current
`coding_axes.shared_windows` (run length since 2026-11-17; cluster mass
before), from the run's saved nulls. No data loading, no new shuffles.

Rewrites only what the cluster test decides:
  * coding_axis_cosines.csv: `shared_<factor>` and `shared`
  * summary.json: `shared_windows`
  * block_contrasts{,_projection,_unique}.csv: `cluster` (and the null band, recomputed
    from the same draws, so unchanged)
Every other column is checked to come out identical; the script refuses to
write a file if one does not. The files it replaces are first copied to
`--backup-root`, under the same relative path.

    python dcc_scripts/subspace/rescore_clusters.py --run-dir <coding-axes run> [...] \
        --backup-root <dir> [--dry-run]

Then redraw with redraw_figures.py.
"""
import argparse
import json
import os
import shutil
import sys

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import numpy as np
import pandas as pd

from src.analysis.stats import coding_axes as ca
from src.analysis.stats.coding_trajectories import contrast_clusters


def _rescore_cosines(run_dir):
    """(new table, new summary) or None when the run has no shuffle null."""
    path = lambda name: os.path.join(run_dir, name)
    if not (os.path.exists(path('coding_axis_cosines.csv')) and os.path.exists(path('null_cross.npz'))):
        return None
    table = pd.read_csv(path('coding_axis_cosines.csv'))
    summary = json.load(open(path('summary.json'))) if os.path.exists(path('summary.json')) else {}
    alpha = summary.get('alpha', 0.05)
    null = np.load(path('null_cross.npz'))
    factors = [f for f in ca.NULL_FACTORS if f in null and f'shared_{f}' in table]
    if not factors:
        return None
    new = table.copy()
    pct = 100 * (1 - alpha)
    for f in factors:
        new[f'shared_{f}'] = ca.shared_windows(new['cross'], null[f], pct, pct)
    new['shared'] = new[[f'shared_{f}' for f in factors]].all(axis=1)
    if 'shared_windows' in summary:
        summary = dict(summary, shared_windows=new.loc[new['shared'], 'window'].tolist())
    return new, summary


def _rescore_blocks(run_dir):
    """{filename: new table} for the block-contrast tables that carry clusters."""
    path = lambda name: os.path.join(run_dir, name)
    if not os.path.exists(path('null_block.npz')):
        return {}
    null = np.load(path('null_block.npz'))
    out = {}
    for tag in ('', '_projection', '_unique'):        # the null key is 'contrasts' + tag
        key = f'contrasts{tag}'
        name = f'block_contrasts{tag}.csv'
        if not os.path.exists(path(name)) or key not in null:
            continue
        cons = pd.read_csv(path(name))
        if 'cluster' not in cons:
            continue                  # written before the cluster test; redraw_figures adds it
        new = contrast_clusters(cons.drop(columns=['cluster']), null[key])[cons.columns]
        out[name] = new
    return out


def _write_json(obj, path):
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2)                  # as coding_axes_dcc writes it


def _same_except(old, new, allowed):
    """True if every column outside `allowed` is identical (NaN == NaN)."""
    for c in old.columns:
        if c in allowed:
            continue
        a, b = old[c], new[c]
        if a.dtype.kind in 'fc' or b.dtype.kind in 'fc':
            if not np.allclose(a.to_numpy(float), b.to_numpy(float), equal_nan=True, rtol=0, atol=1e-12):
                return False
        elif not a.equals(b):
            return False
    return True


def rescore(run_dir, backup_root, dry_run=False):
    """Rescore one run. Returns a list of change records (one per decision that changed)."""
    run_dir = os.path.abspath(run_dir)
    rel = os.path.relpath(run_dir, project_root)
    path = lambda name: os.path.join(run_dir, name)
    writes, changes = {}, []

    cos = _rescore_cosines(run_dir)
    if cos is not None:
        new, summary = cos
        old = pd.read_csv(path('coding_axis_cosines.csv'))
        flags = [c for c in new.columns if c == 'shared' or c.startswith('shared_')]
        if not _same_except(old, new, flags):
            raise RuntimeError(f'{rel}: a column other than the shared flags changed')
        for c in flags:
            if (old[c].astype(bool) != new[c]).any():
                changes.append(dict(run=rel, file='coding_axis_cosines.csv', item=c,
                                    old=''.join('1' if v else '.' for v in old[c].astype(bool)),
                                    new=''.join('1' if v else '.' for v in new[c])))
        writes['coding_axis_cosines.csv'] = lambda p, t=new: t.to_csv(p, index=False)
        if os.path.exists(path('summary.json')):
            writes['summary.json'] = lambda p, s=summary: _write_json(s, p)

    for name, new in _rescore_blocks(run_dir).items():
        old = pd.read_csv(path(name))
        if not _same_except(old, new, {'cluster'}):
            raise RuntimeError(f'{rel}/{name}: a column other than `cluster` changed')
        differ = old['cluster'].to_numpy() != new['cluster'].to_numpy()
        if differ.any():
            keys = [c for c in ('axes', 'variable', 'axis', 'contrast') if c in old]
            for k, g in old.assign(new=new['cluster'])[differ].groupby(keys):
                changes.append(dict(run=rel, file=name, item=' | '.join(map(str, k)),
                                    old=str(g['cluster'].tolist()), new=str(g['new'].tolist()),
                                    windows=str(g['window'].tolist())))
        writes[name] = lambda p, t=new: t.to_csv(p, index=False)

    if not dry_run:
        for name, write in writes.items():
            backup = os.path.join(backup_root, rel, name)
            os.makedirs(os.path.dirname(backup), exist_ok=True)
            if not os.path.exists(backup):           # keep the first (mass) version
                shutil.copy2(path(name), backup)
            write(path(name))
    return changes


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--run-dir', nargs='+', required=True)
    parser.add_argument('--backup-root', required=True)
    parser.add_argument('--log', help='CSV of every decision that changed')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    changes = []
    for run_dir in args.run_dir:
        changes += rescore(run_dir, args.backup_root, args.dry_run)
    log = pd.DataFrame(changes, columns=['run', 'file', 'item', 'windows', 'old', 'new'])
    if args.log:
        log.to_csv(args.log, index=False)
    print(f'{len(args.run_dir)} runs, {log["run"].nunique()} with a changed cluster decision')
    print(log.to_string() if len(log) else 'no changes')


if __name__ == '__main__':
    main()
