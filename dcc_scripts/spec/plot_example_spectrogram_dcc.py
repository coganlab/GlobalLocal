#!/usr/bin/env python
"""
Example-electrode spectrogram for Fig 2c: high-gamma power rising after
stimulus onset in one lPFC electrode.

Reads the rescaled (dB re: pre-stimulus baseline) TFRs written by
make_wavelets_dcc.py, averages the requested conditions, and saves the panel
as .pdf, .png and 450-dpi .tif to dcc_scripts/spec/figs/. The filename records the subject,
channel, conditions, display window and colour limits.

Light enough to run directly (no sbatch):
    python dcc_scripts/spec/plot_example_spectrogram_dcc.py
"""
import os
import sys

try:
    current_script_dir = os.path.dirname(os.path.abspath(__file__))
except NameError:
    current_script_dir = os.getcwd()

project_root = os.path.abspath(os.path.join(current_script_dir, '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import matplotlib
matplotlib.use('Agg')  # headless backend for the cluster
import matplotlib.pyplot as plt
import mne

from ieeg.io import get_data
from src.analysis.spec.wavelet_functions import (load_wavelets, load_multitaper,
                                                 plot_channel_spectrogram)
from src.analysis.utils.general_utils import resolve_lab_root
from src.analysis.config.plotting_parameters import TRACE_FIGURE_STYLE
from src.analysis.utils.panel_layout import save_figure

# ============================================================================
# PARAMETERS
# ============================================================================
LAB_ROOT = None  # None -> resolve_lab_root default
TASK = 'GlobalLocal'

# D0057 RAI7: the electrode from the original example panel (multitaper_spec.ipynb).
# Its anatomical label is Right-Cerebral-White-Matter, so it isn't in the lPFC ROI.
# Alternative inside lPFC: D0094 LFPM12 (ctx_lh_S_front_inf; in both the lPFC and
# dlPFC ROIs), which had the largest mean 70-150 Hz response, 0.1-0.8 s after
# onset, of the 418 lPFC channels across the 24 subjects.
# SUBJECT_ID = 'D0057'
# CHANNEL = 'RAI7'
# D0094 LFPM12 and D0139A LIA15 both peak early (~0.2-0.3 s), unlike the lPFC
# power trace, which peaks near 0.5 s.

# D0133 LFAI9 (ctx_lh_G_front_middle; task-significant, in lpfc_no_insula), chosen
# 2026-11-19 to match the lPFC power trace: its wavelet 70-150 Hz response peaks at
# 0.53 s (group mean of the 130 task-sig lpfc_no_insula channels: 0.55 s), with
# a quiet baseline and little early (0.1-0.3 s) activity.
SUBJECT_ID = 'D0133'
CHANNEL = 'LFAI9'

# Stimulus_c + Stimulus_i together are all correct trials (stimulus_congruency_conditions).
CONDITION_NAMES = ['Stimulus_c', 'Stimulus_i']
SPEC_TYPE = 'wavelet'  # multitaper's linear 2 Hz bins resolve high gamma; wavelets have ~6 bins in 70-200 Hz

TIMES = (-0.5, 1.5)    # display window (s); trims wavelet edge artifacts
FREQ_RANGE = (None, 200.)  # Hz; None -> lowest computed frequency
HG_BAND = (70., 150.)  # marked with dotted lines
VLIM = (-2., 2.)       # dB; LFAI9's 0.4-0.8 s 70-150 Hz mean is ~2.5 dB, so +-2 saturates the response
YSCALE = 'linear'
XTICKS = (-0.5, 0, 0.5, 1.0, 1.5)  # s; the power traces' 0.5-s spacing (28-pt labels collide at 0.25 s)
# Space (pt) between each axis label (time, frequency, colourbar power) and its
# tick labels. 2026-12-01: matplotlib's default 4 pt set the labels against
# the tick numbers at these font sizes (reviewer comment on Fig 2b).
LABEL_PAD = 16

# Save figures to the figs folder inside dcc_scripts/spec/figs.
SAVE_DIR = os.path.join(project_root, "dcc_scripts", "spec", "figs")


def main():
    layout = get_data(TASK, root=resolve_lab_root(LAB_ROOT))
    load_func = {'wavelet': load_wavelets, 'multitaper': load_multitaper}[SPEC_TYPE]

    specs = [load_func(SUBJECT_ID, layout, cond, rescaled=True)
             for cond in CONDITION_NAMES]
    if CHANNEL in specs[0].info['bads']:
        raise ValueError(f"{CHANNEL} is marked bad for {SUBJECT_ID}")
    # Equal weights: each condition's mean counts once, regardless of trial count.
    spec = mne.time_frequency.combine_tfr(specs, weights='equal')
    spec.crop(*TIMES)

    # Same canvas and font sizes as the power traces (TRACE_FIGURE_STYLE), so
    # the two F2 panels show the same text size once scaled to one width.
    # Axis labels and the colourbar label follow axes.labelsize; tick labels,
    # the colourbar's included, follow x/ytick.labelsize.
    style = TRACE_FIGURE_STYLE
    with plt.rc_context({'axes.labelsize': style['axis_font_size'],
                         'xtick.labelsize': style['tick_font_size'],
                         'ytick.labelsize': style['tick_font_size']}):
        fig, ax = plt.subplots(figsize=style['figsize'])
        plot_channel_spectrogram(spec, CHANNEL, fmin=FREQ_RANGE[0],
                                 fmax=FREQ_RANGE[1], vlim=VLIM,
                                 yscale=YSCALE, band=HG_BAND, ax=ax)
        ax.set_xlabel(style['x_label'], labelpad=LABEL_PAD)
        ax.yaxis.labelpad = LABEL_PAD
        # the colourbar is the figure's other axes (plot_channel_spectrogram adds it)
        for cax in fig.axes:
            if cax is not ax:
                cax.yaxis.labelpad = LABEL_PAD
        ax.set_xticks(XTICKS)
        fig.tight_layout()

    os.makedirs(SAVE_DIR, exist_ok=True)
    stem = (f"example_spectrogram_{SUBJECT_ID}_{CHANNEL}_"
            f"{'+'.join(CONDITION_NAMES)}_{SPEC_TYPE}_"
            f"{TIMES[0]}to{TIMES[1]}s_vlim{VLIM[1]}dB")
    for path in save_figure(fig, os.path.join(SAVE_DIR, stem), bbox_inches='tight'):
        print("Saved figure:", path)
    plt.close(fig)


if __name__ == "__main__":
    main()
