#!/usr/bin/env python
"""
The paper's power-trace (Fig 3) and decoding (Fig 4) panels, redrawn from the
saved outputs at one size and style, for assembly in Illustrator.

Every panel uses `panel_layout.PANEL_MM`: same canvas, axes at the same place,
same x range (-1 to 1.5 s) and the same y range within each figure, so panels
line up when stacked. Each is saved full and without its x and/or y axis label
(`panel_layout.save_panel_variants`), as PNG and TIFF (450 dpi) and PDF.

Fig 3: the windowed-ANOVA runs' per-electrode cell means (`*_evoked.npz`). By
default (`PAPER_DESIGN`, since 2026-12-10) the terms come from the two 8-cell
block-balanced runs: each cell is one condition in one block type, and each
trace is the equal-weight mean of the term's cells over the other proportion,
so the power traces group trials as the block-balanced decoding beside them
does. `--power-design two_way` draws each term from its own pooled 2 x 2 run
(the paper's design 2026-11-10 to 12-10), whose four cells hold every trial of
that condition at that proportion level; in the cross terms those cells mix the
other proportion's blocks about 3:1 vs 1:3, so a block offset enters the
contrast (docs/analysis_plans.md, Power-trace ANOVA design §2). `four_way` draws
from the full 16-cell run, whose weighting matches the behavioural analysis. Mean +- SEM across electrodes,
with the term's cluster-corrected interaction mask (`*_interaction_cluster.npz`).
Colour = proportion block (`PROPORTION_COLORS`, shared with the behavioural and
decoding figures), line style = condition (solid c / r, dashed i / s); one
legend entry per trace, e.g. 'r, 25% S'. Each term also gets a difference
panel: the per-block effect (i − c or s − r), one solid line per block, with
the same interaction bar. The congruency and switch-type main effects get one
panel each, from the LWPC and LWPS runs: each condition is the equal-weight
mean of its two proportion blocks, e.g. ½(i, 25% I + i, 75% I), so the two
lines differ by exactly the contrast the run's main-effect term tests. Both
lines grey, solid c / r and dashed i / s, with that term's cluster mask.

Fig 4: the decoding results files (`replot.context_comparison_panel`): the two
blocks' accuracies, the pooled shuffle, the contrast and against-chance bars;
plus each comparison's accuracy difference. Since 2026-12-09 the cross-effect
decodings (congruency by switch proportion, switch type by incongruent
proportion) are main-figure panels (`fig4_*_cross`) beside their power traces,
drawn like LWPC and LWPS, instead of a supplement. The 25 % vs 75 % bars are the
block-permutation test's clusters (`docs/decoding.md` §2.5; since 2026-11-30)
wherever that run exists, else the results file's own contrast test; the
config records which (`contrast_tests`). The two directions are told apart by
colour: first > second in black, the reverse in grey (`REVERSE_COLOR`).
Main-effect decoding (since 2026-11-30): i vs c and s vs r over all four
blocks (block-balanced), true vs shuffle with the > chance bar, drawn like the
main-effect power traces (`fig4_*_main_effect`); skipped until their results
files exist.

Writes <out>/<panel><variant>.<png|pdf|tif> and <out>/paper_panels_config.json.
The default <out> is dcc_scripts/vis/paper_panels_<roi>_<baseline>[_sigtrials-<s>][_all-elecs][_<design>],
with no design suffix for `PAPER_DESIGN`.
``--sig-trials`` names the task-responsive selection (`config.epochs`
SIG_TRIALS_TAGS); the paper's is ``correct`` (since 2026-12-07).

    python dcc_scripts/vis/paper_panels.py [--baseline fixed|random] [--subject-set good]
                                           [--sig-trials correct|all]
                                           [--electrodes sig|all]
                                           [--electrodes sig|all]
                                           [--power-design two_way|four_way] [--out DIR]
"""
import argparse
import glob
import json
import itertools
import os
import re
import sys

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import numpy as np
import matplotlib
matplotlib.use('Agg')

from src.analysis.config.plotting_parameters import (POWER_TRACE_AXES, PROPORTION_COLORS,
                                                      ACCURACY_LABEL, POWER_LABEL)
from src.analysis.config.condition_registry import get_conditions_obj
from src.analysis.decoding.plots.accuracies import plot_accuracies_with_multiple_sig_clusters
from src.analysis.decoding.plots.replot import context_comparison_panel, load_master_results
from src.analysis.utils.panel_layout import PANEL_MM, save_panel_variants

from src.analysis.config.epochs import DEFAULT_BASELINE, EPOCHS_ROOT_FILES, SIG_TRIALS_TAGS

DCC = os.path.join(project_root, 'dcc_scripts')

# --- choices for these figures -------------------------------------------------
ROI = 'lpfc_no_insula'                # the paper's electrode set (power and decoding runs of 2026-11-19)
XLIM = (-0.5, 1.5)                    # s, every panel (-1.0 to 1.5 until 2026-12-11)
DECODING_YLIM = (0.3, 0.95)              # the highest mean + SD drawn is 0.94
BASE_FONTSIZE = 8.0                   # pt: axis labels 8, ticks 7, legend 6.5, row labels 7
SIG_ROW_MM = 2.8                      # mm between significance rows: 7-pt labels clear each other
# Fig 3 panel canvas, mm (2026-12-11; PANEL_MM's 89 x 60 before). Fig 3 is laid
# out as two 89-mm columns (power | decoding) of six rows, so each row must be
# about 40 mm for the figure to fit one page at 100 %: placed unscaled, the
# 8-pt text keeps its size against the data instead of shrinking with it.
FIG3_PANEL_MM = dict(width=89.0, height=40.0, left=12.0, right=21.0, bottom=9.5, top=1.0)
BETWEEN_BLOCK_COLOR = '#0b0b0b'       # every between-block test (power interaction, decoding 25 % vs 75 %); colour marks vs chance
# The second direction of a decoding contrast ('75% > 25%'), when it has a
# cluster: grey, so a panel with both directions shows two different bars
# (2026-11-30 reviewer comment). Black stays the first direction ('25% > 75%').
REVERSE_COLOR = '#8c8c8c'
# Fig 3 panels: (name, the term's two factors). Rows of the figure: switch cost,
# congruency effect; columns: switch, incongruent proportion.
POWER_PANELS = (('fig3_switch_x_switchprop_LWPS', ('switchType', 'switchProportion')),
                ('fig3_switch_x_incprop_cross', ('switchType', 'incongruentProportion')),
                ('fig3_congruency_x_switchprop_cross', ('congruency', 'switchProportion')),
                ('fig3_congruency_x_incprop_LWPC', ('congruency', 'incongruentProportion')))
# The windowed-ANOVA condition set behind each Fig 3 term, by design. A term is
# '<condition>_x_<proportion>', as in the runs' interaction file names.
# two_way: one pooled 4-cell run per term; each cell holds every trial of that
#   condition at that proportion level, so everything else is trial-weighted.
# three_way: the 8-cell block-balanced runs; each cell is one block type,
#   pooling the other trial type at that block's ratio.
# four_way: one 16-cell run, every trial type its own cell.
TERMS = [f'{c}_x_{p}' for _, (c, p) in POWER_PANELS]
POWER_CONDITIONS = {
    'two_way': {'switchType_x_switchProportion': 'stimulus_lwps_conditions',
                'switchType_x_incongruentProportion': 'stimulus_switch_type_by_incongruent_proportion_conditions',
                'congruency_x_switchProportion': 'stimulus_congruency_by_switch_proportion_conditions',
                'congruency_x_incongruentProportion': 'stimulus_lwpc_conditions'},
    'three_way': {t: 'stimulus_lwpc_block_balanced_conditions' if t.startswith('congruency')
                  else 'stimulus_lwps_block_balanced_conditions' for t in TERMS},
    'four_way': {t: 'stimulus_experiment_conditions' for t in TERMS},
}
# The design the paper's Fig 3 uses; the others are drawn on request. Block-
# balanced since 2026-12-10, to match the block-balanced decoding beside it and
# to keep block offsets out of the cross terms (two_way until then; on all lPFC
# its two cross clusters, one starting before the stimulus, vanish when the
# blocks are balanced).
PAPER_DESIGN = 'three_way'
# Fig 4 decoding job per panel, by (baseline, subject set, task-responsive
# selection's trials, electrodes). Every results folder holds several runs per
# condition (other ROIs, all vs sig electrodes, reruns), so each panel names its
# job instead of globbing. Block-balanced conditions. 'sig' electrodes are the
# paper's; 'all' (every lPFC electrode, 2026-12-08) is its supplementary
# counterpart and does not depend on the selection, but its runs were made on
# the correct-trial root. Fixed, all trials: the
# power-sigtest epochs, 1000-permutation reruns of 2026-11-25 (62133498-501
# were on the fixed epochs before 2026-11-24). Fixed, correct trials: the
# 2026-12-07 reruns on the correct-trial selection. Random: 2026-11-19. (The
# earlier lpfc panels used 60508450-53, random baseline, good set.) The
# Results numbers (report_task_responsive_numbers.py) read these too.
DECODING_JOBS = {
    ('fixed', 'good', 'all', 'sig'): {'fig4_LWPC': 62691794, 'fig4_LWPS': 62691795,
                                      'fig4_congruency_by_switchprop_cross': 62691796,
                                      'fig4_switch_by_incprop_cross': 62691797},
    ('fixed', 'good', 'correct', 'sig'): {'fig4_LWPC': 63435464, 'fig4_LWPS': 63435465,
                                          'fig4_congruency_by_switchprop_cross': 63435466,
                                          'fig4_switch_by_incprop_cross': 63435467},
    ('fixed', 'good', 'correct', 'all'): {'fig4_LWPC': 63484916, 'fig4_LWPS': 63484917,
                                          'fig4_congruency_by_switchprop_cross': 63484918,
                                          'fig4_switch_by_incprop_cross': 63484919},
    ('random', 'good', 'all', 'sig'): {'fig4_LWPC': 62133517, 'fig4_LWPS': 62133518,
                                       'fig4_congruency_by_switchprop_cross': 62133519,
                                       'fig4_switch_by_incprop_cross': 62133520},
}
# Main-effect decoding (2026-11-30): i vs c and s vs r over all four blocks,
# each block weighted equally (`stimulus_*_block_balanced_conditions` in the
# condition registry), true vs shuffle. Sig electrodes, the fixed-baseline
# power-sigtest epochs, 1000-trace null. Panels whose file is not there yet
# are skipped with a message.
MAIN_EFFECT_DECODING_JOBS = {
    ('fixed', 'good', 'all', 'sig'): {'fig4_congruency_main_effect': (63013961, 'i_vs_c'),
                                      'fig4_switch_main_effect': (63013962, 's_vs_r')},
    ('fixed', 'good', 'correct', 'sig'): {'fig4_congruency_main_effect': (63482066, 'i_vs_c'),
                                          'fig4_switch_main_effect': (63482067, 's_vs_r')},
    ('fixed', 'good', 'correct', 'all'): {'fig4_congruency_main_effect': (63484920, 'i_vs_c'),
                                          'fig4_switch_main_effect': (63484921, 's_vs_r')},
}
MAIN_EFFECT_DECODING_LABEL = {'i_vs_c': 'i vs c', 's_vs_r': 's vs r'}
# The block-permutation runs (docs/decoding.md §2.5) behind each panel's 25 %
# vs 75 % bars, as <dec_dir>/block_permutation/<condition>_<sig|all>_elecs_<ROI>_<BLOCK_PERM_TAG>.
BLOCK_PERM_TAG = '5bts_5splts_5rps_channels_x_time_seed42'

# Legends use the abbreviations the paper defines earlier: c / i / r / s, and
# I / S for the block proportions.
ABBREV = {'incongruent': 'I', 'switch': 'S'}    # decoding legends: '25% switch' -> '25% S'
PROPORTION_LETTER = {'incongruentProportion': 'I', 'switchProportion': 'S'}
# Legend label -> colour, e.g. '25% I' -> the shared 25 % incongruent colour
COLORS = {f'{pct}% {letter}': PROPORTION_COLORS[factor][pct]
          for factor, letter in PROPORTION_LETTER.items() for pct in PROPORTION_COLORS[factor]}
EASY = ('c', 'r')                     # solid; the other condition dashed
# Difference-panel y label, by the term's condition factor
EFFECT_LABEL = {'congruency': 'i − c (z)', 'switchType': 's − r (z)'}
# Main-effect panels: (name, the adaptation term whose run supplies the cells).
# Each condition is averaged with equal weight over its own proportion's two
# blocks: the weighting of the anatomy scores and the electrode selection. The
# stimulus_congruency_conditions and stimulus_switch_type_conditions runs pool
# trials by count instead, which lets block differences leak into the effect.
MAIN_EFFECT_PANELS = (('fig3_switch_main_effect', ('switchType', 'switchProportion')),
                      ('fig3_congruency_main_effect', ('congruency', 'incongruentProportion')))
MAIN_EFFECT_COLOR = '#404040'         # both main-effect lines, as the decoding difference waves


def abbreviate(text):
    """``text`` with the condition words of `ABBREV` shortened, e.g.
    '25% incongruent' -> '25% I'."""
    return re.sub(r'\b(' + '|'.join(ABBREV) + r')\b', lambda m: ABBREV[m.group(1)], text)


def abbreviated(panel):
    """A `context_comparison_panel` dict with its trace labels abbreviated
    (`abbreviate`) in every place they key: the accuracies, colours, line
    styles and ``labels``."""
    out = dict(panel)
    for key in ('accuracies_dict', 'colors', 'linestyles'):
        out[key] = {abbreviate(k): v for k, v in panel[key].items()}
    out['labels'] = tuple(abbreviate(lab) for lab in panel['labels'])
    return out


def term_mask(run_dir, condition_label, term, n_subjects, roi=ROI):
    """The cluster-corrected mask (bool, over the evoked ``times``) of one term
    of a windowed-ANOVA run, e.g. ``'congruency'`` or
    ``'congruency_x_incongruentProportion'``, from the run's F-trace file.
    Factor order doesn't matter: the run names an interaction in its design's
    factor order (the four-way run writes 'incongruentProportion_x_switchType'
    for 'switchType_x_incongruentProportion'), so every order is tried."""
    stem = os.path.join(run_dir, 'anova_F_traces', f'{condition_label}_{n_subjects}_subjects_{roi}_')
    orders = ['_x_'.join(p) for p in itertools.permutations(term.split('_x_'))]
    path = next((stem + o + '.npz' for o in orders if os.path.exists(stem + o + '.npz')),
                stem + term + '.npz')       # none found: fail on the name asked for
    return np.load(path)['sample_mask'].astype(bool)


def power_panel(run_dir, condition_label, factors, n_subjects, roi=ROI):
    """One Fig 3 panel's data from a windowed-ANOVA run of ``condition_label``:
    ``(times, traces, mask)``. ``traces`` maps (condition, block), e.g.
    ``('c', '25% S')``, to (electrodes, times): the equal-weight mean of every
    cell at that condition and block, so the factors outside the term count
    equally. ``mask`` is the term's cluster mask over ``times``. Raises if the
    cells' electrodes differ, since cells are averaged and subtracted electrode
    by electrode."""
    condition, proportion = factors
    stem = os.path.join(run_dir, roi, f'{condition_label}_{n_subjects}_subjects')
    traces, times, channels = {}, None, None
    for cell, levels in get_conditions_obj(condition_label).items():
        z = np.load(f'{stem}_{cell}_{roi}_evoked.npz')
        if channels is None:
            channels = z['ch_names']
        elif not np.array_equal(z['ch_names'], channels):
            raise ValueError(f"{cell}: electrodes differ from the run's other cells")
        key = (levels[condition], f'{levels[proportion]} {PROPORTION_LETTER[proportion]}')
        traces.setdefault(key, []).append(z['data'])
        times = z['times']
    mask = term_mask(run_dir, condition_label, f'{condition}_x_{proportion}', n_subjects, roi)
    return times, {k: np.mean(v, axis=0) for k, v in traces.items()}, mask


def effect_traces(traces):
    """Per-block effect, per electrode, from `power_panel` traces:
    ``{(None, block): i − c or s − r}``. Keyed like the traces so `draw_power`
    styles them the same way; no condition -> solid line, block-only legend."""
    out = {}
    for (condition, block), data in traces.items():
        if condition not in EASY:
            easy = next(c for c, b in traces if b == block and c in EASY)
            out[(None, block)] = data - traces[(easy, block)]
    return out


def main_effect_traces(traces):
    """Main-effect traces, per electrode, from `power_panel` traces:
    ``{(condition, None): equal-weight mean over the blocks}``, e.g.
    ½(i, 25% I + i, 75% I). Equal weight makes their difference the contrast
    the run's main-effect term tests, whatever the blocks' trial counts."""
    by_condition = {}
    for (condition, _), data in traces.items():
        by_condition.setdefault(condition, []).append(data)
    return {(c, None): np.mean(v, axis=0) for c, v in by_condition.items()}


def check_power_ylim(panels, ylim, what):
    """Warn when a set of Fig 3 panels ``[(times, traces, mask)]`` runs outside
    ``ylim``: their mean +- SEM extremes within XLIM. The y ranges are fixed
    (`POWER_TRACE_AXES`), so new data can outgrow them; the warning says so
    instead of a panel silently clipping. Returns the extremes."""
    lo, hi = np.inf, -np.inf
    for times, traces, _ in panels:
        sel = (times >= XLIM[0]) & (times <= XLIM[1])
        for data in traces.values():
            m = data.mean(0)[sel]
            sem = data.std(0)[sel] / np.sqrt(len(data))
            lo, hi = min(lo, (m - sem).min()), max(hi, (m + sem).max())
    if lo < ylim[0] or hi > ylim[1]:
        print(f"WARNING: {what} mean +- SEM spans {lo:.3f} to {hi:.3f}, outside ylim {ylim}; "
              "the panels clip. Widen POWER_TRACE_AXES (plotting_parameters.py).")
    return float(lo), float(hi)


def sig_layout(n_rows, geometry=FIG3_PANEL_MM):
    """Significance-strip keywords for a figure whose fullest panel has
    ``n_rows`` rows, on panels of ``geometry`` (mm, as `PANEL_MM`). Every
    panel of the figure is laid out for that many slots, so its rows sit at
    the same heights as in the others, and the strip grows with ``n_rows`` so
    rows are always `SIG_ROW_MM` apart whatever the panel height. (0.035 is
    the strip's inset above and below its rows, set in
    `accuracies._draw_sig_strip`.)"""
    g = {**PANEL_MM, **geometry}
    pitch = SIG_ROW_MM / (g['height'] - g['bottom'] - g['top'])     # axes fraction
    return dict(sig_band_frac=0.035 + pitch * max(n_rows - 1, 1),
                sig_row_slots=n_rows, sig_split_contrasts=True)


def n_sig_rows(sig):
    """Rows a significance dict draws with each contrast direction on its own
    row: one per entry with a significant cluster."""
    return int(sum(np.asarray(e['clusters']).any() for e in sig.values()))


def draw_power(times, traces, mask, axes, layout, ylabel=POWER_LABEL):
    """``draw(ax)`` for one Fig 3 panel. ``traces`` maps (condition, block) to
    (electrodes, times): colour = block, dashed = i / s, solid otherwise;
    legend 'c, 25% I', or just '25% I' for a difference wave (condition None,
    `effect_traces`), whose panel also gets a zero line, or just 'c' for a
    main effect (block None, `main_effect_traces`), drawn in `MAIN_EFFECT_COLOR`.
    Plus ``mask`` as one bar, unlabelled: what it tests (interaction or main
    effect) is the panel's title and caption (since 2026-12-10; the bars read
    'Interaction' / 'Main effect' before).
    ``axes`` is one `POWER_TRACE_AXES` entry: its ylim and yticks."""
    order = sorted(traces, key=lambda k: (k[1], k[0] not in EASY))
    labels = {k: k[1] if k[0] is None else k[0] if k[1] is None else f'{k[0]}, {k[1]}'
              for k in order}
    difference = any(k[0] is None for k in order)    # an effect_traces panel: zero line

    def draw(ax):
        plot_accuracies_with_multiple_sig_clusters(
            time_points=times, accuracies_dict={labels[k]: traces[k] for k in order},
            significance_clusters_dict={'interaction': {
                'clusters': mask, 'label': None,
                'color': BETWEEN_BLOCK_COLOR, 'kind': 'contrast'}},
            colors={labels[k]: MAIN_EFFECT_COLOR if k[1] is None else COLORS[k[1]] for k in order},
            linestyles={labels[k]: '-' if k[0] in (*EASY, None) else '--' for k in order},
            band='sem', ylim=axes['ylim'], xlim=XLIM, ylabel=ylabel,
            show_chance_level=False, show_legend=True, legend_loc='right',
            show_sig_legend=True, sig_legend_loc='rows', **layout,
            base_fontsize=BASE_FONTSIZE, linewidth=1.2, ax=ax)
        ax.set_yticks(axes['yticks'])
        if difference:
            ax.axhline(0, color='#BFBFBF', linewidth=0.8, zorder=0)
    return draw


def paper_sig_entries(panel):
    """The panel's significance rows in one scheme for every figure: each
    contrast direction in black, labelled '25% > 75%' or '75% > 25%', and
    each block against chance in its block's colour, labelled
    '25% > chance'. The legend beside them names the variable. The
    second direction is grey (`REVERSE_COLOR`) so the two can be told apart."""
    a, b = (lab.split(' ')[0] for lab in panel['labels'])        # '25%', '75%'
    full_a = panel['labels'][0]
    out, n_contrast = {}, 0
    for key, entry in panel['significance_clusters_dict'].items():
        entry = dict(entry)
        if entry.get('kind') == 'chance':
            who = a if entry.get('label', '').startswith(full_a) else b
            entry['label'] = f'{who} > chance'
        else:
            # `replot._contrast_entries` stores the two directions in order:
            # first labels[0] > labels[1], then the reverse.
            entry.update(label=f'{a} > {b}' if n_contrast == 0 else f'{b} > {a}',
                         color=BETWEEN_BLOCK_COLOR if n_contrast == 0 else REVERSE_COLOR,
                         linestyle='-')
            n_contrast += 1
        out[key] = entry
    return out


def with_block_permutation(panel, master, dec_dir, roi=ROI):
    """``(panel, test)``: the panel with its two contrast rows' clusters taken
    from the block-permutation run of the same condition set (per-window
    ``cluster`` column of ``test_<roi>.csv``: +1 = first label > second, -1 =
    the reverse), and ``test`` naming the source. Without that run the panel is
    returned unchanged, with ``test`` = 'results file contrast test'. Raises if
    the run's windows are not the panel's."""
    import pandas as pd
    args = master['metadata']['args']
    condition = args['condition_label']
    # the results file's own electrode set (sig or all) names its permutation run
    run = os.path.join(dec_dir, 'block_permutation',
                       f"{condition}_{args.get('electrodes', 'sig')}_elecs_{roi}_{BLOCK_PERM_TAG}")
    table_path = os.path.join(run, f'test_{roi}.csv')
    if not os.path.exists(table_path):
        print(f"WARNING: no block-permutation test for {condition} ({table_path}); "
              "its 25 % vs 75 % bars use the results file's own contrast test")
        return panel, 'results file contrast test'
    table = pd.read_csv(table_path)
    if not np.allclose(table['time_s'].to_numpy(), np.asarray(panel['time_points'], float)):
        raise ValueError(f"{table_path}: windows differ from the results file's")
    cluster = table['cluster'].to_numpy()
    out = dict(panel, significance_clusters_dict=dict(panel['significance_clusters_dict']))
    n_contrast = 0
    for key, entry in panel['significance_clusters_dict'].items():
        if entry.get('kind') != 'chance':
            # `replot._contrast_entries` order: first > second, then the reverse
            out['significance_clusters_dict'][key] = dict(
                entry, clusters=cluster == (1 if n_contrast == 0 else -1))
            n_contrast += 1
    return out, f'block permutation ({os.path.relpath(run, DCC)})'


def main_effect_decoding_panel(master, comparison, roi=ROI):
    """``(times, {label: (samples, times)}, significance)`` of one main-effect
    decoding comparison: the true accuracies and the shuffle, and the
    true-vs-shuffle clusters as one '> chance' row."""
    unit = master['metadata']['args'].get('unit_of_analysis', 'repeat')
    stats = master['stats'][comparison][roi]
    label = MAIN_EFFECT_DECODING_LABEL[comparison]
    acc = {label: np.asarray(stats[f'{unit}_true_accs'], float),
           'Shuffle': np.asarray(stats[f'{unit}_shuffle_accs'], float)}
    sig = {'vs_chance': {'clusters': stats.get('significant_clusters'), 'color': MAIN_EFFECT_COLOR,
                         'kind': 'chance', 'label': '> chance'}}
    return np.asarray(master['metadata']['time_window_centers'], float), acc, sig


def draw_decoding(panel, layout):
    """``draw(ax)`` for one Fig 4 comparison panel (`context_comparison_panel`)."""
    short = abbreviated(panel)
    kwargs = {k: short[k] for k in ('time_points', 'accuracies_dict', 'colors', 'linestyles')}
    kwargs['significance_clusters_dict'] = paper_sig_entries(panel)

    def draw(ax):
        plot_accuracies_with_multiple_sig_clusters(
            **kwargs, ylim=DECODING_YLIM, xlim=XLIM, ylabel=ACCURACY_LABEL,
            show_chance_level=False, show_sig_legend=True, legend_loc='right',
            sig_legend_loc='rows', **layout,
            base_fontsize=BASE_FONTSIZE, linewidth=1.2, ax=ax)
    return draw


def difference_panel(panel):
    """The (25 % - 75 %) accuracy difference and the contrast bars of one
    comparison, as ``(times, {label: (samples, times)}, significance)``."""
    a, b = panel['labels']
    diff = np.asarray(panel['accuracies_dict'][a], float) - np.asarray(panel['accuracies_dict'][b], float)
    # Black bars, no row label: beside a difference wave the curve's sign gives the direction.
    sig = {k: dict(v, label='') for k, v in paper_sig_entries(panel).items()
           if v.get('kind') != 'chance'}
    # '25% S − 75% S' runs off the panel canvas; write it '25 − 75% S'
    ma, mb = (re.fullmatch(r'(\d+)% (\w+)', abbreviate(lab)) for lab in (a, b))
    label = (f'{ma[1]} − {mb[1]}% {ma[2]}' if ma and mb and ma[2] == mb[2]
             else f'{abbreviate(a)} − {abbreviate(b)}')
    return panel['time_points'], {label: diff}, sig


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--baseline', default=os.environ.get('BASELINE') or DEFAULT_BASELINE,
                   choices=EPOCHS_ROOT_FILES,
                   help=f'the epochs the power and decoding runs used (default $BASELINE, else {DEFAULT_BASELINE})')
    p.add_argument('--subject-set', default='good',
                   help="the power and decoding runs' subject set; must have jobs in DECODING_JOBS")
    p.add_argument('--sig-trials', default=os.environ.get('SIG_TRIALS') or 'correct',
                   choices=SIG_TRIALS_TAGS,
                   help="the task-responsive selection's trials (default $SIG_TRIALS, else correct, "
                        "the paper's)")
    p.add_argument('--electrodes', default='sig', choices=('sig', 'all'),
                   help="sig: the paper's task-responsive electrodes; all: every lPFC electrode "
                        "(the supplementary counterpart; power from its _all_elecs run)")
    p.add_argument('--power-design', default=PAPER_DESIGN, choices=POWER_CONDITIONS,
                   help=f'Fig 3 source (default {PAPER_DESIGN}): two_way = one pooled 4-cell run per term, '
                        'three_way = the 8-cell block-balanced runs, four_way = the 16-cell run')
    p.add_argument('--out', default=None,
                   help='default dcc_scripts/vis/paper_panels_<roi>_<baseline>, plus _<design> off the paper design')
    args = p.parse_args()
    key = (args.baseline, args.subject_set, args.sig_trials, args.electrodes)
    if key not in DECODING_JOBS:
        p.error(f'no decoding jobs for {key}; have {sorted(DECODING_JOBS)}')
    # The decoding jobs belong to one root's epochs, so $EPOCHS_ROOT_FILE is
    # not consulted here (unlike resolve_epochs_root_file).
    epochs = EPOCHS_ROOT_FILES[args.baseline] + SIG_TRIALS_TAGS[args.sig_trials]
    out_name = f'paper_panels_{ROI}_{args.baseline}'
    if args.sig_trials != 'all':
        out_name += f'_sigtrials-{args.sig_trials}'
    if args.electrodes == 'all':
        out_name += '_all-elecs'
    if args.power_design != PAPER_DESIGN:
        out_name += f'_{args.power_design}'
    out = args.out or os.path.join(DCC, 'vis', out_name)
    conditions = POWER_CONDITIONS[args.power_design]

    suffix = f'_subjects-{args.subject_set}'
    n_subjects = 23   # the good set
    # run_power_traces_dcc.py writes an 'all' electrodes run to its own folder
    power_dir = os.path.join(DCC, 'power', 'figs', epochs,
                             f"anova_within_roi{'_all_elecs' if args.electrodes == 'all' else ''}{suffix}")
    os.makedirs(out, exist_ok=True)

    dec_dir = os.path.join(DCC, 'decoding', 'figs', epochs + suffix)
    decoding_files, decoding_panels, contrast_tests = {}, {}, {}
    for name, job in DECODING_JOBS[key].items():
        decoding_files[name] = glob.glob(os.path.join(dec_dir, f'*_MASTER_RESULTS_job{job}_*.pkl'))[0]
        master = load_master_results(decoding_files[name])
        decoding_panels[name], contrast_tests[name] = with_block_permutation(
            context_comparison_panel(master, ROI), master, dec_dir)
    # One strip layout for every panel, sized for the fullest decoding panel,
    # so power and decoding panels line up
    layout = sig_layout(max([1] + [n_sig_rows(paper_sig_entries(panel))
                                   for panel in decoding_panels.values()]))

    power = [power_panel(power_dir, conditions[f'{c}_x_{p}'], (c, p), n_subjects) for _, (c, p) in POWER_PANELS]
    # y axes shared with the full-size power-trace figures (run_power_traces_dcc.py)
    power_axes = POWER_TRACE_AXES[args.baseline]
    effects = [(times, effect_traces(traces), mask) for times, traces, mask in power]
    main_effects = []
    for _, (c, p) in MAIN_EFFECT_PANELS:
        times, traces, _ = power[TERMS.index(f'{c}_x_{p}')]
        main_effects.append((times, main_effect_traces(traces),
                             term_mask(power_dir, conditions[f'{c}_x_{p}'], c, n_subjects)))
    extents = {'raw': check_power_ylim(power + main_effects, power_axes['raw']['ylim'], 'raw traces'),
               'difference': check_power_ylim(effects, power_axes['difference']['ylim'], 'difference waves')}
    written = []
    for (name, factors), raw, effect in zip(POWER_PANELS, power, effects):
        written += save_panel_variants(draw_power(*raw, power_axes['raw'], layout),
                                       os.path.join(out, name), FIG3_PANEL_MM)
        written += save_panel_variants(
            draw_power(*effect, power_axes['difference'], layout, ylabel=EFFECT_LABEL[factors[0]]),
            os.path.join(out, f'{name}_difference'), FIG3_PANEL_MM)
    for (name, _), main in zip(MAIN_EFFECT_PANELS, main_effects):
        written += save_panel_variants(
            draw_power(*main, power_axes['raw'], layout),
            os.path.join(out, name), FIG3_PANEL_MM)

    diffs = []
    for name, panel in decoding_panels.items():
        written += save_panel_variants(draw_decoding(panel, layout), os.path.join(out, name), FIG3_PANEL_MM)
        diffs.append((f'{name}_difference', difference_panel(panel)))
    # one symmetric y range for the difference panels
    spread = max(np.max(np.abs(d.mean(0)) + d.std(0)) for _, (_, acc, _) in diffs for d in acc.values())
    diff_ylim = (-np.ceil(spread * 10) / 10, np.ceil(spread * 10) / 10)
    for name, (times, acc, sig) in diffs:
        label = next(iter(acc))
        written += save_panel_variants(
            lambda ax, times=times, acc=acc, sig=sig, label=label: plot_accuracies_with_multiple_sig_clusters(
                time_points=times, accuracies_dict=acc, significance_clusters_dict=sig,
                colors={label: '#404040'}, ylim=diff_ylim, xlim=XLIM, ylabel=f'{ACCURACY_LABEL} difference',
                show_chance_level=True, chance_level=0.0, show_legend=True, legend_loc='right',
                show_sig_legend=True, sig_legend_loc='rows', **layout,
                base_fontsize=BASE_FONTSIZE, linewidth=1.2, ax=ax),
            os.path.join(out, name), FIG3_PANEL_MM)

    # Main-effect decoding: true vs shuffle, drawn like the main-effect power
    # panels (one grey trace, the shuffle dashed, the > chance bar).
    for name, (job, comparison) in MAIN_EFFECT_DECODING_JOBS.get(key, {}).items():
        found = glob.glob(os.path.join(dec_dir, f'*_MASTER_RESULTS_job{job}_*.pkl'))
        if not found:
            print(f"skipping {name}: no results file for job {job} in {dec_dir} yet")
            continue
        decoding_files[name] = found[0]
        times, acc, sig = main_effect_decoding_panel(load_master_results(found[0]), comparison)
        label = MAIN_EFFECT_DECODING_LABEL[comparison]
        written += save_panel_variants(
            lambda ax, times=times, acc=acc, sig=sig, label=label: plot_accuracies_with_multiple_sig_clusters(
                time_points=times, accuracies_dict=acc, significance_clusters_dict=sig,
                colors={label: MAIN_EFFECT_COLOR, 'Shuffle': '#949494'},
                linestyles={label: '-', 'Shuffle': '--'},
                ylim=DECODING_YLIM, xlim=XLIM, ylabel=ACCURACY_LABEL,
                show_chance_level=False, show_legend=True, legend_loc='right',
                show_sig_legend=True, sig_legend_loc='rows', **layout,
                base_fontsize=BASE_FONTSIZE, linewidth=1.2, ax=ax),
            os.path.join(out, name), FIG3_PANEL_MM)

    with open(os.path.join(out, 'paper_panels_config.json'), 'w') as f:
        json.dump(dict(roi=ROI, baseline=args.baseline, epochs=epochs,
                       subject_set=args.subject_set, sig_trials=args.sig_trials,
                       electrodes=args.electrodes,
                       power_design=args.power_design,
                       power_conditions=conditions, power_run=power_dir,
                       main_effect_runs={name: conditions[f'{c}_x_{p}'] for name, (c, p) in MAIN_EFFECT_PANELS},
                       decoding_files=decoding_files, contrast_tests=contrast_tests,
                       reverse_contrast_color=REVERSE_COLOR, panel_mm=FIG3_PANEL_MM, xlim=XLIM,
                       power_axes=power_axes, power_data_extents=extents,
                       decoding_ylim=DECODING_YLIM,
                       difference_ylim=list(map(float, diff_ylim)), base_fontsize=BASE_FONTSIZE,
                       sig_layout=layout), f, indent=2)
    print(f"wrote {len(written)} files to {out} (power y {power_axes['raw']['ylim']}, "
          f"power difference y {power_axes['difference']['ylim']}, decoding difference y {diff_ylim})")


if __name__ == '__main__':
    main()
