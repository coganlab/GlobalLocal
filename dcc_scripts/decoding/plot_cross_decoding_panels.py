#!/usr/bin/env python
"""
The congruency <-> task-sequence cross-decoding as supplementary panels
(docs/decoding.md › A4 §14; supports "not one code"): one panel per transfer
direction, in the style of the Fig 3 decoding panels.

Each panel shows the transfer, "Cross" (a decoder trained on one variable,
scored against the other's labels; reddish purple, as the cross cosine in
Fig 4b), and its "Ceiling" (the within-contrast decode of the labelling it is
scored on; bluish green, as in Fig 4b), the shuffle (grey dashed), and three rows
of bars: each trace > chance in its colour (the job's test against the
shuffle traces) and ceiling > cross (the job's `below_ceiling_windows`).
`stab_to_flex` is the congruency decoder scored on task sequence (its
ceiling: task sequence within), `flex_to_stab` the reverse.
Bands are the SD over the CV repeats and pseudo-trial draws, as in Fig 3.

    python plot_cross_decoding_panels.py <A4 run folder> [--group all]
        [--window-size 64 --step-size 16 --first-time-point -1.0]

Writes `<run folder>/panels/cross_decoding_<direction>[variant].{png,pdf,tif}`
(the label-less variants of `utils.panel_layout.save_panel_variants`).
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np

from src.analysis.decoding.plots.accuracies import plot_accuracies_with_multiple_sig_clusters
from src.analysis.utils.panel_layout import PANEL_MM, save_panel_variants
from src.analysis.config.plotting_parameters import ACCURACY_LABEL
from dcc_scripts.vis.paper_panels import XLIM, DECODING_YLIM, BASE_FONTSIZE, sig_layout
from dcc_scripts.subspace.subspace_figures import CROSS, CEILING, SHUFFLE

# direction -> its ceiling (the within-contrast decode of the labelling the
# transfer is scored on). The direction itself goes in the file name and the
# caption: the panel is too narrow to name it.
DIRECTIONS = {'stab_to_flex': 'flex_to_flex', 'flex_to_stab': 'stab_to_stab'}
# Named as in Fig 4b (the coding axes' cosine panel), in the same colours.
WITHIN, TRANSFER = 'Ceiling', 'Cross'


def window_centers(n_windows, window_size, step_size, first_time_point, sfreq=256.0):
    """Window centres (s) of the job's sliding windows."""
    return first_time_point + (np.arange(n_windows) * step_size + window_size / 2) / sfreq


def panel(run_dir, group, direction, times):
    """``(accuracies, significance, colors, linestyles)`` of one direction."""
    traces = np.load(os.path.join(run_dir, 'accuracy_traces.npz'))
    with open(os.path.join(run_dir, 'cross_decoding.json')) as f:
        info = json.load(f)['label_transfer'][group]
    ceiling = DIRECTIONS[direction]
    key = lambda d, kind: f'labeltransfer_{group}_{d}_{kind}'
    acc = {WITHIN: traces[key(ceiling, 'true')].T,                 # (samples, windows)
           TRANSFER: traces[key(direction, 'true')].T,
           'Shuffle': traces[key(direction, 'shuffle')].T}
    mask = lambda v: np.asarray(v, bool) if v is not None else np.zeros(len(times), bool)
    sig = {'ceiling_vs_transfer': dict(clusters=mask(info[direction].get('below_ceiling_windows')),
                                       color='black', kind='contrast',
                                       label=f'{WITHIN} > {TRANSFER.lower()}'),
           'ceiling_vs_chance': dict(clusters=mask(info[ceiling]['significant_windows']),
                                     color=CEILING, kind='chance', label='> chance'),
           'transfer_vs_chance': dict(clusters=mask(info[direction]['significant_windows']),
                                      color=CROSS, kind='chance', label='> chance')}
    colors = {WITHIN: CEILING, TRANSFER: CROSS, 'Shuffle': SHUFFLE}
    styles = {'Shuffle': '--'}
    return acc, sig, colors, styles


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('run_dir')
    p.add_argument('--group', default='all')
    p.add_argument('--window-size', type=int, default=64)
    p.add_argument('--step-size', type=int, default=16)
    p.add_argument('--first-time-point', type=float, default=-1.0)
    p.add_argument('--out', default=None, help='default: <run_dir>/panels')
    a = p.parse_args()
    out = a.out or os.path.join(a.run_dir, 'panels')
    n_windows = np.load(os.path.join(a.run_dir, 'accuracy_traces.npz'))[
        f'labeltransfer_{a.group}_stab_to_flex_true'].shape[0]
    times = window_centers(n_windows, a.window_size, a.step_size, a.first_time_point)
    written = []
    for direction in DIRECTIONS:
        acc, sig, colors, styles = panel(a.run_dir, a.group, direction, times)
        written += save_panel_variants(
            lambda ax, acc=acc, sig=sig, colors=colors, styles=styles:
            plot_accuracies_with_multiple_sig_clusters(
                time_points=times, accuracies_dict=acc, significance_clusters_dict=sig,
                colors=colors, linestyles=styles, ylim=DECODING_YLIM, xlim=XLIM,
                ylabel=ACCURACY_LABEL, show_chance_level=False, show_legend=True,
                legend_loc='right', show_sig_legend=True, sig_legend_loc='rows',
                **sig_layout(3, PANEL_MM), base_fontsize=BASE_FONTSIZE, linewidth=1.2, ax=ax),
            os.path.join(out, f'cross_decoding_{direction}'))
    print('\n'.join(written))


if __name__ == '__main__':
    main()
