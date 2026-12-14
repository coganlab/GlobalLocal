# Axis titles shared by every paper figure (2026-12-11), so decoding and power
# axes read the same everywhere: decoding accuracy and high-gamma power
# (z-scored against the pre-stimulus baseline).
ACCURACY_LABEL = 'accuracy'
POWER_LABEL = 'HG power (z)'

# Block-proportion colours shared by every paper figure (behavioural bars,
# power traces, decoding, subspace, brain-behaviour scatter): Wong (2011)
# colour-blind-safe palette, light = 25 % block, dark = 75 % block.
PROPORTION_COLORS = {
    'incongruentProportion': {25: '#E69F00', 75: '#D55E00'},   # orange, vermillion
    'switchProportion':      {25: '#56B4E9', 75: '#0072B2'},   # sky blue, Wong blue
}

# Electrode-set colours shared by the coverage brain (Fig 1/2) and the
# electrode-group decoding figures (bars and electrode-count curves): the
# task-significant electrodes of the ROI in dark green, all analyzed ones in a
# lighter green of the same hue (sig is a subset of all; the two differ in
# lightness, so they stay apart for colour-blind readers), the
# non-significant rest in grey. Green stays clear of the proportion colours
# (orange / blue) and of the red / blue / black univariate brain plots.
# 2026-11-30: was Wong yellow '#F0E442' / dark olive '#857300'; the yellow was
# too pale on white (reviewer comment on Fig 2). 2026-12-11: sig darkened from
# '#1B7837' to the coverage brain's '#00441B', so the task-significant set is one
# colour in every figure; 'all' keeps '#7FBF7B' (the brain's pale '#C7E9C0' is
# too faint as a line).
# univariate (congruency and/or switch-type main-effect electrodes; supplement
# curve only): Wong reddish purple, between the red congruency and blue
# switch-type brain-plot colours.
ELECTRODE_SET_COLORS = {'sig': '#00441B', 'all': '#7FBF7B', 'nonsig': '#999999',
                        'univariate': '#CC79A7'}

# Electrode-count curves (accuracy vs number of electrodes): one y axis for
# every contrast, so congruency and task sequence read on the same scale
# (2026-12-08). The range is congruency's own automatic one (its bands span
# 0.44-0.89 with matplotlib's 5 % margin); the 1-2 electrode bands dip below
# 0.5, so the axis starts under chance rather than clipping them.
ELECTRODE_CURVE_YLIM = (0.41, 0.92)
ELECTRODE_CURVE_YTICKS = (0.5, 0.6, 0.7, 0.8, 0.9)

plotting_parameters = {
    # The all-trials power trace (Fig 2), drawn on the task-significant
    # electrodes: their colour (2026-12-01; Wong yellow '#F0E442' before).
    'Stimulus': {
    'condition_parameter': 'All trials',
    'color': ELECTRODE_SET_COLORS['sig'],
    'line_style': '-'
},
    'Stimulus_r': {
    'condition_parameter': 'repeat',
    'color': 'blue',
    "line_style": "-"
},
'Stimulus_s': {
    'condition_parameter': 'switch',
    'color': 'blue',
    "line_style": "--"
},
'Stimulus_c': {
    'condition_parameter': 'congruent',
    'color': 'red',
    "line_style": "-"
},
'Stimulus_i': {
    'condition_parameter': 'incongruent',
    'color': 'red',
    "line_style": "--"
},
"Stimulus_c_in_25switchBlock": {
    "condition_parameter": "congruent, 25% switch",
    "color": "pink",
    "line_style": "-",
},
"Stimulus_i_in_25switchBlock": {
    "condition_parameter": "incongruent, 25% switch",
    "color": "pink",
    "line_style": "--",
},
"Stimulus_c_in_75switchBlock": {
    "condition_parameter": "congruent, 75% switch",
    "color": "orange",
    "line_style": "-",
},
"Stimulus_i_in_75switchBlock": {
    "condition_parameter": "incongruent, 75% switch",
    "color": "orange",
    "line_style": "--",
},
"Stimulus_s_in_25incongruentBlock": {
    "condition_parameter": "switch, 25% incongruent",
    "color": "skyblue",
    "line_style": "--",
},
"Stimulus_r_in_25incongruentBlock": {
    "condition_parameter": "repeat, 25% incongruent",
    "color": "skyblue",
    "line_style": "-",
},
"Stimulus_s_in_75incongruentBlock": {
    "condition_parameter": "switch, 75% incongruent",
    "color": "purple",
    "line_style": "--",
},
"Stimulus_r_in_75incongruentBlock": {
    "condition_parameter": "repeat, 75% incongruent",
    "color": "purple",
    "line_style": "-",
},
"Stimulus_ir": {
    "condition_parameter": "IR",
    "color": "blue",
    "line_style": "-"
},
"Stimulus_is": {
    "condition_parameter": "IS",
    "color": "blue",
    "line_style": "--"
},
"Stimulus_cr": {
    "condition_parameter": "CR",
    "color": "red",
    "line_style": "-"
},
"Stimulus_cs": {
    "condition_parameter": "CS",
    "color": "red",
    "line_style": "--"
},
# The numeric suffix is the INCONGRUENT proportion, matching the BIDS event
# names ("Stimulus/c25.0") and experiment_conditions. These four labels were
# left on the old congruency-proportion convention when everything else was
# converted, so every legend drawn from `condition_parameter` (i.e. every
# plot_power_trace_for_roi figure) named c25 as "c75" and vice versa. The
# colors were already on the new convention -- only the label strings were
# stale, so past figures were mislabeled but not miscolored.
"Stimulus_c25": {
    "condition_parameter": "c25",
    "color": "pink",
    "line_style": "-"
},
"Stimulus_c75": {
    "condition_parameter": "c75",
    "color": "orange",
    "line_style": "-"
},
"Stimulus_i25": {
    "condition_parameter": "i25",
    "color": "pink",
    "line_style": "--"
},
"Stimulus_i75": {
    "condition_parameter": "i75",
    "color": "orange",
    "line_style": "--"
},
"Stimulus_s25": {
    "condition_parameter": "s25",
    "color": "skyblue",
    "line_style": "--"
},
"Stimulus_s75": {
    "condition_parameter": "s75",
    "color": "purple",
    "line_style": "--"
},
"Stimulus_r25": {
    "condition_parameter": "r25",
    "color": "skyblue",
    "line_style": "-"
},
"Stimulus_r75": {
    "condition_parameter": "r75",
    "color": "purple",
    "line_style": "-"
},
"Stimulus_bigH": {
    "condition_parameter": "bigH",
    "color": "green",
    "line_style": "-"
},
"Stimulus_bigS": {
    "condition_parameter": "bigS",
    "color": "green",
    "line_style": "--"
},
"Stimulus_smallH": {
    "condition_parameter": "smallH",
    "color": "orange",
    "line_style": "-"
},
"Stimulus_smallS": {
    "condition_parameter": "smallS",
    "color": "orange",
    "line_style": "--"
},
"Stimulus_taskG": {
    "condition_parameter": "taskG",
    "color": "gray",
    "line_style": "-"
},
"Stimulus_taskL": {
    "condition_parameter": "taskL",
    "color": "gray",
    "line_style": "--"
},
# commenting these out for now, going to put them in black
"Stimulus_err": {
     "condition_parameter": "error",
     "color": "firebrick",
     "line_style": "-",
 },
 "Stimulus_corr": {
     "condition_parameter": "correct",
     "color": "seagreen",
     "line_style": "-", 
 },
 "Response_err": {
     "condition_parameter": "error",
     "color": "firebrick",
     "line_style": "-",
 },
 "Response_corr": {
     "condition_parameter": "correct",
     "color": "seagreen",
     "line_style": "-", 
 },
# "Stimulus_err": {
#    "condition_parameter": "error",
#    "color": "black",
#    "line_style": "--",
#},
# "Stimulus_corr": {
#   "condition_parameter": "correct",
#    "color": "black",
#    "line_style": "-", 
# },
"Stimulus_err_inc": {
    "condition_parameter": "err-inc",
    "color": "black",
    "line_style": "--",
},
"Stimulus_err_con": {
    "condition_parameter": "err-con",
    "color": "black",
    "line_style": "-", 
},
"Stimulus_err_iS": {
    "condition_parameter": "err-iS",
    "color": "black",
    "line_style": "-", 
},
"Stimulus_err_cR": {
    "condition_parameter": "err-cR",
    "color": "black",
    "line_style": "--", 
},
"Stimulus_err_iR": {
    "condition_parameter": "err-iR",
    "color": "darkred",
    "line_style": "-", 
},
"Stimulus_err_cS": {
    "condition_parameter": "err-cS",
    "color": "midnightblue",
    "line_style": "-", 
},
"Stimulus_inc_err": {
    "condition_parameter": "err-inc",
    "color": "black",
    "line_style": "-",
},
"Stimulus_switch_err": {
    "condition_parameter": "err-switch",
    "color": "black",
    "line_style": "-",
},
'Stimulus_i75-Stimulus_c75': {
    "condition_parameter": "i75-c75",
    "color": "orange",
    "line_style": "-"
},
'Stimulus_i25-Stimulus_c25': {
    "condition_parameter": "i25-c25",
    "color": "pink",
    "line_style": "-"
},
'Stimulus_s75-Stimulus_r75': {
    "condition_parameter": "s75-r75",
    "color": "purple",
    "line_style": "-"
},
'Stimulus_s25-Stimulus_r25': {
    "condition_parameter": "s25-r25",
    "color": "skyblue",
    "line_style": "-"
},

# === 16-condition entries (congruency × incongruentProportion × switchType × switchProportion) ===
# Color carries (congruency, incongruentProportion):
#   c25 -> pink,    c75 -> orange    (warm hues = congruency family)
#   i25 -> skyblue, i75 -> purple    (cool hues = incongruency family)
# Linestyle carries switchType:  r -> '-',  s -> '--'
# Linewidth carries switchProportion: 25 -> 1.5, 75 -> 2.5
"Stimulus_c25r25": {"condition_parameter": "c25r25", "color": "pink",    "line_style": "-",  "linewidth": 1.5},
"Stimulus_c25r75": {"condition_parameter": "c25r75", "color": "pink",    "line_style": "-",  "linewidth": 2.5},
"Stimulus_c25s25": {"condition_parameter": "c25s25", "color": "pink",    "line_style": "--", "linewidth": 1.5},
"Stimulus_c25s75": {"condition_parameter": "c25s75", "color": "pink",    "line_style": "--", "linewidth": 2.5},
"Stimulus_c75r25": {"condition_parameter": "c75r25", "color": "orange",  "line_style": "-",  "linewidth": 1.5},
"Stimulus_c75r75": {"condition_parameter": "c75r75", "color": "orange",  "line_style": "-",  "linewidth": 2.5},
"Stimulus_c75s25": {"condition_parameter": "c75s25", "color": "orange",  "line_style": "--", "linewidth": 1.5},
"Stimulus_c75s75": {"condition_parameter": "c75s75", "color": "orange",  "line_style": "--", "linewidth": 2.5},
"Stimulus_i25r25": {"condition_parameter": "i25r25", "color": "skyblue", "line_style": "-",  "linewidth": 1.5},
"Stimulus_i25r75": {"condition_parameter": "i25r75", "color": "skyblue", "line_style": "-",  "linewidth": 2.5},
"Stimulus_i25s25": {"condition_parameter": "i25s25", "color": "skyblue", "line_style": "--", "linewidth": 1.5},
"Stimulus_i25s75": {"condition_parameter": "i25s75", "color": "skyblue", "line_style": "--", "linewidth": 2.5},
"Stimulus_i75r25": {"condition_parameter": "i75r25", "color": "purple",  "line_style": "-",  "linewidth": 1.5},
"Stimulus_i75r75": {"condition_parameter": "i75r75", "color": "purple",  "line_style": "-",  "linewidth": 2.5},
"Stimulus_i75s25": {"condition_parameter": "i75s25", "color": "purple",  "line_style": "--", "linewidth": 1.5},
"Stimulus_i75s75": {"condition_parameter": "i75s75", "color": "purple",  "line_style": "--", "linewidth": 2.5},

}

# Canvas (inches), font sizes (pt) and x label of the full-size trace figures:
# the power traces (run_power_traces_dcc.py) and the example spectrogram.
# Figures drawn at one canvas size and scaled to the same width show the same
# text size.
TRACE_FIGURE_STYLE = {'figsize': (12, 8), 'axis_font_size': 38, 'tick_font_size': 28,
                      'x_label': 'Time from stimulus onset (s)'}

# Fig 3 power-trace y axes (z), by baseline (src/analysis/config/epochs.py),
# shared by the full-size figures (run_power_traces_dcc.py) and the paper
# panels (paper_panels.py). 'raw' = the condition traces; 'difference' = the
# per-block effect (i - c or s - r), which carries the interaction bar.
# lpfc_no_insula sig electrodes, mean + SEM: raw peaks 0.34 fixed, 0.41 random;
# difference waves -0.05 to 0.17 fixed, -0.07 to 0.19 random (one range for
# both). sig_cluster_height (data units, inside ylim, above the traces) places
# the bar in the full-size figures only; the paper panels draw it above the axes.
POWER_TRACE_AXES = {
    'fixed': {'raw': {'ylim': (-0.1, 0.4), 'yticks': [-0.1, 0, 0.1, 0.2, 0.3, 0.4],
                      'sig_cluster_height': 0.38},
              'difference': {'ylim': (-0.1, 0.25), 'yticks': [-0.1, 0, 0.1, 0.2],
                             'sig_cluster_height': 0.22}},
    'random': {'raw': {'ylim': (-0.1, 0.5), 'yticks': [-0.1, 0, 0.1, 0.2, 0.3, 0.4],
                       'sig_cluster_height': 0.46},
               'difference': {'ylim': (-0.1, 0.25), 'yticks': [-0.1, 0, 0.1, 0.2],
                              'sig_cluster_height': 0.22}},
}

# Reference lines (stimulus onset at t = 0, zero power) in every trace figure.
REFERENCE_LINE_STYLE = {'color': 'black', 'linestyle': ':', 'alpha': 0.5}
