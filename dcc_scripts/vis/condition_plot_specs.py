#!/usr/bin/env python
"""
Registry of named condition-sets to plot on the brain.

This is the single place you edit to define *what to compare*. Each entry in
``PLOT_CONDITION_SETS`` is a self-contained comparison (which conditions, where
their significant electrodes come from, and — optionally — colors, ROI
restriction, and overlap behavior). Select which one to render by setting the
``PLOT_SET_LABEL`` environment variable in the submit script, exactly like
``CONDITION_LABEL`` in the power / decoding pipelines. Nothing here is specific
to any one comparison; LWPC-vs-LWPS is just one example entry.

To add a comparison:
    1. (If needed) point ANOVA_RUNS_BASE / add an epochs_root_file below.
    2. Add an entry to PLOT_CONDITION_SETS using the ``sig_chans(...)`` and
       ``anova_effect(...)`` builders.
    3. Submit with PLOT_SET_LABEL=<your_label>.

Two electrode sources are supported per condition:
    * sig_chans(epochs_root_file)      -> sig_chans_{subject}_{root}.json (one contrast)
    * anova_effect(run_dir, effect)    -> electrodes significant for a specific effect
                                          in a within-electrode ANOVA run
                                          (e.g. interaction terms like LWPC / LWPS).
"""
import os
from collections import OrderedDict

from matplotlib.colors import to_rgb

from src.analysis.config.rois import rois_dict
from src.analysis.config.plotting_parameters import ELECTRODE_SET_COLORS

# ===========================================================================
# Colors
# ===========================================================================
# Visually distinct RGB tuples (0-1). Conditions with no explicit 'color' are
# assigned from this palette in order. Add/reorder as you like.
DEFAULT_PALETTE = [
    (1.0, 0.0, 0.0),   # red
    (0.0, 0.0, 1.0),   # blue
    (0.0, 0.7, 0.0),   # green
    (1.0, 0.6, 0.0),   # orange
    (0.6, 0.0, 0.8),   # purple
    (0.0, 0.75, 0.75),  # teal
    (0.9, 0.4, 0.7),   # pink
]

# Electrodes significant in >1 condition are drawn once in this color.
OVERLAP_COLOR = (0.0, 0.0, 0.0)  # black


def assign_colors(conditions, palette=None):
    """Fill in a 'color' for any condition that didn't specify one."""
    palette = palette or DEFAULT_PALETTE
    out = OrderedDict()
    i = 0
    for name, cfg in conditions.items():
        cfg = dict(cfg)
        if "color" not in cfg or cfg["color"] is None:
            cfg["color"] = palette[i % len(palette)]
            i += 1
        out[name] = cfg
    return out


# ===========================================================================
# Condition-source builders (keep each condition a one-liner)
# ===========================================================================
def sig_chans(epochs_root_file, color=None, **extra):
    """A condition whose electrodes come from sig_chans_{subject}_{root}.json."""
    cfg = {"epochs_root_file": epochs_root_file}
    if color is not None:
        cfg["color"] = color
    cfg.update(extra)
    return cfg


def all_chans(epochs_root_file, color=None, **extra):
    """A condition holding every channel analyzed for ``epochs_root_file``.

    The same channels the sig_chans files were computed from, so the matching
    ``sig_chans(...)`` condition is always a subset of this one.
    """
    return sig_chans(epochs_root_file, color=color, all_chans=True, **extra)


def anova_effect(anova_run_dir, effect, color=None, use_fdr=True, p_thresh=0.05,
                 anova_roi=None, **extra):
    """A condition whose electrodes are significant for ``effect`` in an ANOVA run.

    ``effect`` is the statsmodels term name, e.g. ``'C(congruency)'`` (main effect)
    or ``'C(congruency):C(incongruentProportion)'`` (interaction).
    """
    cfg = {"anova_run_dir": anova_run_dir, "effect": effect,
           "use_fdr": use_fdr, "p_thresh": p_thresh}
    if anova_roi is not None:
        cfg["anova_roi"] = anova_roi
    if color is not None:
        cfg["color"] = color
    cfg.update(extra)
    return cfg


def power_trace_set(anova_run_dir, color, include_effects=(), exclude_effects=(),
                    anova_roi="lpfc", use_fdr=True, p_thresh=0.05):
    """Electrode set read directly from a power-trace ``summary.csv``.

    Electrodes must be significant for every included effect and no excluded
    effect.
    """
    return {
        "anova_run_dir": anova_run_dir,
        "color": color,
        "include_effects": tuple(include_effects),
        "exclude_effects": tuple(exclude_effects),
        "anova_roi": anova_roi,
        "use_fdr": use_fdr,
        "p_thresh": p_thresh,
    }


def anova_label_set(labels_csv, effect, color, correction="flags", alpha=0.05,
                    roi=None, label=None):
    """Electrode set selected from an A1 ``anova_labels.csv`` table.
    ``label`` is the legend text (default: the set's registry name)."""
    cfg = {
        "anova_labels_csv": labels_csv,
        "anova_label_effect": effect,
        "anova_label_correction": correction,
        "anova_label_alpha": alpha,
        "anova_label_roi": roi,
        "color": color,
    }
    if label is not None:
        cfg["label"] = label
    return cfg


# ===========================================================================
# Data locations (edit these once for your machine / cluster)
# ===========================================================================
# Within-electrode ANOVA runs are written by run_power_traces_dcc.py into:
#
#   <POWER_FIGS_BASE>/<ANOVA_EPOCHS_ROOT>/anova_within_<ANOVA_UNIT>/
#       <condition_label>_<n_subjects>_subjects/
#           significant_effects_structure.json   (and summary.csv)
#
# so anova_run(condition_label, n_subjects) rebuilds that path. Any of the three
# pieces can be overridden with an env var (exported by the submit script)
# without editing this file.
_USER = os.environ.get("USER", "")
if os.path.exists("/hpc/home") and _USER:
    _DEFAULT_POWER_FIGS_BASE = (
        f"/hpc/home/{_USER}/coganlab/{_USER}/GlobalLocal/dcc_scripts/power/figs")
else:
    _DEFAULT_POWER_FIGS_BASE = "/path/to/GlobalLocal/dcc_scripts/power/figs"  # <- EDIT ME

POWER_FIGS_BASE = os.environ.get("POWER_FIGS_BASE", _DEFAULT_POWER_FIGS_BASE)

# The epochs_root_file the ANOVA was run on (the directory name under figs/).
ANOVA_EPOCHS_ROOT = os.environ.get(
    "ANOVA_EPOCHS_ROOT",
    "Stimulus_-1.0to1.5sec_0.5sec_within-1.0-0.0sec_base_decFactor_8_outliers_10_"
    "drop_thresh_perc_5.0_70.0-150.0_Hz_padLength_1.5s_filterbank_hilbert_stat_func_"
    "ttest_ind_equal_var_False_nan_policy_omit")

# 'electrode' (within-electrode ANOVA) -> anova_within_electrode. Must be
# 'electrode' to get per-electrode significance for brain plotting.
ANOVA_UNIT = os.environ.get("ANOVA_UNIT", "electrode")


def anova_run(condition_label, n_subjects):
    """Path to a within-electrode ANOVA run dir produced by run_power_traces_dcc.

    ``condition_label`` is the CONDITION_LABEL the ANOVA was submitted with (e.g.
    'stimulus_lwpc_conditions'); ``n_subjects`` is the subject count baked into the
    run-directory name (e.g. 24) -- this must match the existing directory, which
    is independent of the SUBJECTS list you plot with.
    """
    return os.path.join(POWER_FIGS_BASE, ANOVA_EPOCHS_ROOT,
                        f"anova_within_{ANOVA_UNIT}",
                        f"{condition_label}_{n_subjects}_subjects")


# A couple of commonly-used sig_chans epochs_root_files, for reference.
STIM_HG_ROOT = ("Stimulus_0.5sec_within-1.0-0.0sec_base_decFactor_8_outliers_10_"
                "drop_thresh_perc_5.0_70.0-150.0_Hz_padLength_0.5s_stat_func_"
                "ttest_ind_equal_var_False_nan_policy_omit")


# ===========================================================================
# THE REGISTRY  --  add your comparisons here
# ===========================================================================
# Each entry: {'conditions': OrderedDict(name -> source cfg), and optionally
#              'rois_dict', 'mutually_exclusive', 'overlap_color'}.
# Colors are optional; unspecified ones are auto-assigned from DEFAULT_PALETTE.
# Subject count baked into the ANOVA run-directory names (the "_N_subjects"
# suffix). Set to whatever the ANOVA was actually run with.
N_SUBJECTS_IN_ANOVA = 24

# Simple, notebook-style population registry. The epochs root identifies both
# the make_epoched_data baseline-significance files and the power-trace ANOVA.
_FULL_RUN = anova_run("stimulus_experiment_conditions", N_SUBJECTS_IN_ANOVA)
ANOVA_LABELS_CSV = os.environ.get("ANOVA_LABELS_CSV", "")
# How the *_labels sets threshold that table: 'flags' uses its saved S/F flags
# (whatever correction produced the CSV); 'none' re-flags at raw p < .05;
# 'fdr_bh' at q < .05.
ANOVA_LABELS_CORRECTION = os.environ.get("ANOVA_LABELS_CORRECTION", "flags")

# The lPFC definition the LPFC sets are cut to (src/analysis/config/rois.py).
# The paper's analyses use lpfc_no_insula since 2026-11-18; until 2026-11-30
# this was fixed to "lpfc" (with the insular sulci). LPFC_ROI in the
# environment picks another.
LPFC_ROI = os.environ.get("LPFC_ROI", "lpfc_no_insula")
LPFC_ROIS = {LPFC_ROI: rois_dict[LPFC_ROI]}

# Fig 2 coverage colours on the brain (2026-12-03): all contacts very light
# grey, analyzed LPFC pale green, task-significant LPFC dark green, for more
# contrast between the two LPFC sets than ELECTRODE_SET_COLORS gives.
BRAIN_SET_COLORS = {'all_recon': (0.85, 0.85, 0.85),
                    'all_lpfc': to_rgb('#C7E9C0'),
                    'sig_lpfc': to_rgb(ELECTRODE_SET_COLORS['sig'])}   # shared with the line plots since 2026-12-11

ELECTRODE_PLOT_SETS = OrderedDict([
    ("all_lpfc", all_chans(ANOVA_EPOCHS_ROOT, color=(0.0, 0.7, 0.0))),
    ("task_relevant_lpfc", sig_chans(
        ANOVA_EPOCHS_ROOT, color=(1.0, 1.0, 0.0))),
    # Fig 2 coverage. Hue = region (neutral whole brain, green LPFC, the
    # hue of the electrode-group decoding figures' ELECTRODE_SET_COLORS).
    # LPFC: dark green = task significant, pale green = all analyzed; every
    # localized contact in very light grey, so it recedes. Since 2026-12-03
    # the brain uses its own, more contrasting greens (BRAIN_SET_COLORS):
    # the palette's '#7FBF7B' / '#1B7837' were too close on the brain, and
    # the pale green would be too faint as a decoding line.
    # (yellow / olive before 2026-11-30); whole brain: black = task
    # significant, grey = all analyzed.
    # Each sets its own ROI, so they can share a figure with any ROI.
    # 'label' is the legend text.
    # 'alpha' (optional, default 1) is the set's electrode opacity: every
    # contact is drawn see-through so it recedes behind the LPFC sets.
    # 'size' (optional, default the launcher's MARKER_SIZE) is the set's marker
    # size: every contact at the LPFC sets' 0.45 buried the brain (2026-12-10).
    ("all_recon_elecs", {"all_recon": True, "color": BRAIN_SET_COLORS['all_recon'],
                         "alpha": 0.35, "size": 0.2,
                         "label": "All electrodes"}),
    ("all_elecs", all_chans(
        ANOVA_EPOCHS_ROOT, color=(0.6, 0.6, 0.6), rois_dict=None,
        label="Analyzed electrodes")),
    ("all_lpfc_elecs", all_chans(
        ANOVA_EPOCHS_ROOT, color=BRAIN_SET_COLORS['all_lpfc'], rois_dict=LPFC_ROIS,
        label="Analyzed LPFC electrodes")),
    ("sig_elecs", sig_chans(
        ANOVA_EPOCHS_ROOT, color=(0.0, 0.0, 0.0), rois_dict=None,
        label="Task-significant electrodes")),
    ("sig_lpfc_elecs", sig_chans(
        ANOVA_EPOCHS_ROOT, color=BRAIN_SET_COLORS['sig_lpfc'], rois_dict=LPFC_ROIS,
        label="Task-significant LPFC electrodes")),
    ("congruency_only", power_trace_set(
        _FULL_RUN, color=(1.0, 0.0, 0.0),
        include_effects=("C(congruency)",),
        exclude_effects=("C(switchType)",))),
    ("switch_type_only", power_trace_set(
        _FULL_RUN, color=(0.0, 0.0, 1.0),
        include_effects=("C(switchType)",),
        exclude_effects=("C(congruency)",))),
    ("both", power_trace_set(
        _FULL_RUN, color=(0.0, 0.0, 0.0),
        include_effects=("C(congruency)", "C(switchType)"))),
    # Alternative window-mean definitions. These read a source labels CSV --
    # A1's anova_labels.csv or the segregation run's permutation labels.csv,
    # which share the S/F columns -- not the power-trace figures generated after
    # applying that selection. congruency/switch_type names are for a
    # condition-mode table, lwpc/lwps names for a proportion-mode one;
    # both_labels (S and F) fits either.
    ("congruency_labels", anova_label_set(
        ANOVA_LABELS_CSV, "congruency", color=(1.0, 0.0, 0.0),
        correction=ANOVA_LABELS_CORRECTION, label="Congruency effect")),
    ("switch_type_labels", anova_label_set(
        ANOVA_LABELS_CSV, "switch_type", color=(0.0, 0.0, 1.0),
        correction=ANOVA_LABELS_CORRECTION, label="Task-sequence effect")),
    ("congruency_only_labels", anova_label_set(
        ANOVA_LABELS_CSV, "congruency_only", color=(1.0, 0.0, 0.0),
        correction=ANOVA_LABELS_CORRECTION, label="Congruency effect only")),
    ("switch_type_only_labels", anova_label_set(
        ANOVA_LABELS_CSV, "switch_type_only", color=(0.0, 0.0, 1.0),
        correction=ANOVA_LABELS_CORRECTION, label="Task-sequence effect only")),
    ("both_labels", anova_label_set(
        ANOVA_LABELS_CSV, "both", color=(0.0, 0.0, 0.0),
        correction=ANOVA_LABELS_CORRECTION, label="Both effects")),
    ("lwpc_labels", anova_label_set(
        ANOVA_LABELS_CSV, "lwpc", color=(1.0, 0.0, 0.0),
        correction=ANOVA_LABELS_CORRECTION, label="LWPC")),
    ("lwps_labels", anova_label_set(
        ANOVA_LABELS_CSV, "lwps", color=(0.0, 0.0, 1.0),
        correction=ANOVA_LABELS_CORRECTION, label="LWPS")),
    ("lwpc_only_labels", anova_label_set(
        ANOVA_LABELS_CSV, "lwpc_only", color=(1.0, 0.0, 0.0),
        correction=ANOVA_LABELS_CORRECTION, label="LWPC only")),
    ("lwps_only_labels", anova_label_set(
        ANOVA_LABELS_CSV, "lwps_only", color=(0.0, 0.0, 1.0),
        correction=ANOVA_LABELS_CORRECTION, label="LWPS only")),
])

PLOT_CONDITION_SETS = {

    # Choose any subset with PLOT_SETS=all_lpfc,task_relevant_lpfc,... .
    # PLOT_SETS order is draw order: list narrower sets last to draw them on top.
    "lpfc_power_trace_sets": {
        "conditions": ELECTRODE_PLOT_SETS,
        "rois_dict": LPFC_ROIS,
        "mutually_exclusive": False,
    },

    # LWPC vs LWPS interaction electrodes.
    # unique LWPC -> palette[0] (red), unique LWPS -> palette[1] (blue),
    # overlap -> black.
    "lwpc_vs_lwps": {
        "conditions": OrderedDict([
            ("lwpc", anova_effect(
                anova_run("stimulus_lwpc_conditions", N_SUBJECTS_IN_ANOVA),
                "C(congruency):C(incongruentProportion)")),
            ("lwps", anova_effect(
                anova_run("stimulus_lwps_conditions", N_SUBJECTS_IN_ANOVA),
                "C(switchType):C(switchProportion)")),
        ]),
    },

    # Congruency vs switch-type MAIN effects. Both live in the full 16-cell
    # experiment ANOVA run (factors congruency, incongruentProportion,
    # switchType, switchProportion), so pull both from that one run.
    "congruency_vs_switchType": {
        "conditions": OrderedDict([
            ("congruency", anova_effect(
                anova_run("stimulus_experiment_conditions", N_SUBJECTS_IN_ANOVA),
                "C(congruency)")),
            ("switchType", anova_effect(
                anova_run("stimulus_experiment_conditions", N_SUBJECTS_IN_ANOVA),
                "C(switchType)")),
        ]),
    },

    # Example of the OTHER electrode source: two different sig_chans contrasts
    # (not ANOVA-based). Replace the roots with your actual epochs_root_files.
    "stim_vs_response": {
        "conditions": OrderedDict([
            ("stimulus", sig_chans(STIM_HG_ROOT)),
            ("response", sig_chans("Response_..._REPLACE_ME")),            # <- EDIT root
        ]),
    },
}


def resolve_plot_set(label, palette=None):
    """Return a normalized spec for ``label``: colors filled in, defaults set.

    Returns
    -------
    dict with keys: 'conditions' (OrderedDict), 'rois_dict', 'mutually_exclusive',
    'overlap_color'.
    """
    if label not in PLOT_CONDITION_SETS:
        raise KeyError(
            f"Unknown PLOT_SET_LABEL '{label}'. "
            f"Available: {sorted(PLOT_CONDITION_SETS)}")
    spec = PLOT_CONDITION_SETS[label]
    conditions = spec["conditions"]
    if label == "lpfc_power_trace_sets":
        requested = [name.strip() for name in os.environ.get(
            "PLOT_SETS", ",".join(conditions)).split(",") if name.strip()]
        unknown = set(requested) - set(conditions)
        if unknown:
            raise KeyError(f"Unknown PLOT_SETS entries: {sorted(unknown)}; "
                           f"available: {list(conditions)}")
        conditions = OrderedDict((name, conditions[name]) for name in requested)
    return {
        "conditions": assign_colors(conditions, palette),
        "rois_dict": spec.get("rois_dict"),
        "mutually_exclusive": spec.get("mutually_exclusive", True),
        "overlap_color": spec.get("overlap_color", OVERLAP_COLOR),
    }
