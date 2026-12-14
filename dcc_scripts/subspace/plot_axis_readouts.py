#!/usr/bin/env python
"""
The axis-decoding readout figure for the supplement (2026-12-11): along the
variable's distinct part, the shared direction and the other variable's axis,
with the single-code references (`subspace_figures.plot_axis_readouts`).

Redrawn from a finished axis-decoding run's saved arrays (no decoding): the
observed accuracies, shuffle nulls and single-code surrogates in
``axis_decoding/axis_decoding.npz``, re-summarized with the current
`axis_decoding.summarize` (which adds the 'below one code' test the other-axis
readout needs), over the run's own summary windows. The run's existing
tables are not touched.

    python dcc_scripts/subspace/plot_axis_readouts.py --run-dir <coding-axes run>

Writes ``<run>/axis_decoding/axis_readouts.{png,pdf,tif}``.
"""
import argparse
import json
import os
import sys

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import numpy as np
import pandas as pd

from src.analysis.decoding.axis_decoding import summarize
from dcc_scripts.subspace.subspace_figures import plot_axis_readouts, time_axis_label


def load_run(folder):
    """The saved arrays as `summarize` takes them, and the summary windows:
    ``(observed, null, single, windows)``."""
    observed, null, single = {}, {}, {}
    with np.load(os.path.join(folder, 'axis_decoding.npz')) as z:
        for key in z.files:
            kind, v, m = key.split('/')
            if kind == 'observed':
                observed[(v, m)] = z[key]
            elif kind == 'null':
                null.setdefault(v, {})[m] = z[key]
            else:
                single[(v, m)] = z[key]
    with open(os.path.join(folder, 'axis_decoding_summary.json')) as f:
        windows = json.load(f)['summary_windows']
    return observed, null, single, windows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', required=True)
    run_dir = p.parse_args().run_dir
    folder = os.path.join(run_dir, 'axis_decoding')
    observed, null, single, windows = load_run(folder)
    table, _ = summarize(observed, null, single, summary_windows=windows)
    # window times, as the run's own table records them
    saved = pd.read_csv(os.path.join(folder, 'axis_decoding.csv'))
    table['window_center'] = table['window'].map(
        saved.drop_duplicates('window').set_index('window')['window_center'])
    with open(os.path.join(run_dir, 'run_config.json')) as f:
        epochs = json.load(f).get('epochs_root_file')
    paths = plot_axis_readouts(table, os.path.join(folder, 'axis_readouts.png'),
                               time_label=time_axis_label(epochs))
    print('\n'.join(paths))


if __name__ == '__main__':
    main()
