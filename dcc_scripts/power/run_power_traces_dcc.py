
#!/usr/bin/env python
"""
Submit script for power traces analysis.
This sets up input args for and calls power_traces_dcc.py
Should be wrapped in an sbatch script for cluster submission.
"""
import sys
import os
import numpy as np
from functools import partial
from scipy.stats import ttest_ind, ttest_rel
from types import SimpleNamespace
from datetime import datetime
from ieeg.calc.fast import mean_diff, ttest

# ============================================================================
# PATH SETUP
# ============================================================================
# Detect if we're on cluster or local machine
if os.path.exists("/hpc/home"):
    # We're on the cluster
    USER = os.environ.get('USER')
    sys.path.append(f"/hpc/home/{USER}/coganlab/{USER}/GlobalLocal/IEEG_Pipelines/")
    current_script_dir = os.path.dirname(os.path.abspath(__file__))
else:
    # Local machine (Windows)
    sys.path.append("C:/Users/jz421/Desktop/GlobalLocal/IEEG_Pipelines/")
    try:
        current_file_path = os.path.abspath(__file__)
        current_script_dir = os.path.dirname(current_file_path)
    except NameError:
        current_script_dir = os.getcwd()

project_root = os.path.abspath(os.path.join(current_script_dir, '..', '..'))

if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Import after path is set up
from dcc_scripts.power.power_traces_dcc import main
from src.analysis.config import experiment_conditions
from src.analysis.config.rois import select_rois
from src.analysis.utils.anova_label_selection import anova_label_run_slug
from src.analysis.config.subjects import resolve_subject_set
from src.analysis.config.epochs import DEFAULT_BASELINE, EPOCHS_ROOT_FILES
from src.analysis.config.plotting_parameters import POWER_TRACE_AXES, TRACE_FIGURE_STYLE, POWER_LABEL

# ============================================================================
# ANALYSIS PARAMETERS
# ============================================================================
LAB_ROOT = None # Will be determined automatically in main()

# Subject configuration
# subjects for iR-cS err
# SUBJECTS = ['D0059', 'D0069', 'D0077', 'D0090', 'D0094', 'D0102', 'D0103', 'D0107A', 'D0121']
# subjetcs for err-corr
# SUBJECTS = ['D0057', 'D0063', 'D0065', 'D0069', 'D0077', 'D0094', 'D0100', 'D0102', 'D0103', 'D0107A', 'D0116', 'D0117', 'D0121']
# SUBJECTS = ['D0057', 'D0059', 'D0063', 'D0065', 'D0069', 'D0071', 'D0077', 'D0090', 'D0094', 'D0100', 'D0102', 'D0103', 'D0107A', 'D0110', 'D0116', 'D0117', 'D0121', 'D0133']
# Below is for power traces, removing D0110, D0059, D0071
# SUBJECTS = ['D0057', 'D0063', 'D0065', 'D0069', 'D0077', 'D0094', 'D0100', 'D0102', 'D0103', 'D0107A', 'D0116', 'D0117', 'D0121', 'D0130', 'D0133', 'D0134']

# SUBJECT_SET in the environment picks a set from src/analysis/config/subjects.py
SUBJECTS, SUBJECT_SET_SUFFIX = resolve_subject_set('good')
# SUBJECTS, SUBJECT_SET_SUFFIX = resolve_subject_set('all24')

# task
TASK = 'GlobalLocal'

# Trial selection
# switch to False for err-corr 
ACC_TRIALS_ONLY = True

# Parallel processing
N_JOBS = -1 

# stats
STATISTICAL_METHOD = 'anova' # 'time_perm_cluster' or 'anova' or 'time_perm_cluster_interaction' (follow up tests for anova)
SAMPLING_RATE = 256 # Or whatever your decimated sampling rate is (e.g., 100 Hz)
WINDOW_SIZE = 64 # Sliding window size in samples. Set to None for time perm cluster stats. This is just for ANOVA.
STEP_SIZE = 16 # Sliding window step size in samples. Set to None for time perm cluster stats. This is just for ANOVA.
SPLIT_CLUSTERS_BY_SIGN = True
MIN_TRIALS_PER_CELL=4

# 'extent' (count of suprathreshold windows) or 'mass' (summed excess F).
# 'extent' is magnitude-blind and the windows overlap 75%; 'mass' is the better
# default for new runs. Kept at 'extent' so existing runs reproduce.
CLUSTER_STAT = os.environ.get('CLUSTER_STAT', 'extent')

ANOVA_LABELS_CSV = os.environ.get('ANOVA_LABELS_CSV') or None
ANOVA_LABEL_EFFECT = os.environ.get('ANOVA_LABEL_EFFECT', 'lwpc')
ANOVA_LABEL_CORRECTION = os.environ.get('ANOVA_LABEL_CORRECTION', 'flags')
ANOVA_LABEL_ALPHA = float(os.environ.get('ANOVA_LABEL_ALPHA', 0.05))
ANOVA_LABEL_ROI = os.environ.get('ANOVA_LABEL_ROI') or None

if STATISTICAL_METHOD in ('time_perm_cluster', 'time_perm_cluster_interaction'):
    WINDOW_SIZE = None
    STEP_SIZE = None
    
# Additional parameters for time-permutation cluster statistics - these are only relevant if STATISTICAL_METHOD = 'time_perm_cluster'
# Options: 'ttest', 'ttest_ind', 'ttest_rel', or 'mean_diff'.
STAT_FUNC_CHOICE = 'ttest'

if STATISTICAL_METHOD == 'time_perm_cluster_interaction':
    STAT_FUNC_CHOICE = 'ttest_rel' # relative ttest is required for the interaction since the difference scores are in the same electrodes

if STAT_FUNC_CHOICE == 'mean_diff':
    STAT_FUNC = mean_diff
    STAT_FUNC_STR = 'mean_diff'
    # Choose based on whether the observations are matched.
    PERMUTATION_TYPE = 'independent'

elif STAT_FUNC_CHOICE == 'ttest_ind':
    STAT_FUNC = partial(
        ttest_ind,
        equal_var=False,
        nan_policy='omit',
    )
    STAT_FUNC_STR = 'ttest_ind'
    PERMUTATION_TYPE = 'independent'

elif STAT_FUNC_CHOICE == 'ttest_rel':
    STAT_FUNC = partial(
        ttest_rel,
        nan_policy='omit',
    )
    STAT_FUNC_STR = 'ttest_rel'
    PERMUTATION_TYPE = 'samples'

elif STAT_FUNC_CHOICE == 'ttest':
    # IEEG Pipelines' vectorized independent Welch t statistic.
    STAT_FUNC = ttest
    STAT_FUNC_STR = 'ttest'
    PERMUTATION_TYPE = 'independent'

else:
    raise ValueError(
        f"Unknown STAT_FUNC_CHOICE: {STAT_FUNC_CHOICE!r}"
    )

P_THRESH_FOR_TIME_PERM_CLUSTER_STATS = 0.05
P_CLUSTER = 0.05
# 1000 to match the paper's other permutation tests (500 before 2026-12-10).
# Named POWER_N_PERM, not N_PERM: other launchers pass N_PERM, and sbatch's
# --export=ALL would carry a stray one in from the submitting shell.
N_PERM = int(os.environ.get('POWER_N_PERM', 1000))
TAILS = 2

# ============================================================================
# Condition selection - NOW FROM SUBMIT SCRIPT
# Pass a condition_label (string key into condition_registry.CONDITION_REGISTRY).
# The registry resolves: conditions_obj, comparisons, subtraction_pairs,
# anova_factors, anova_interactions, etc.
# Example labels: 'stimulus_err_corr_conditions', 'stimulus_lwpc_conditions',
# 'stimulus_experiment_conditions' (16-cell ANOVA).
CONDITION_LABEL = os.environ.get('CONDITION_LABEL')
if CONDITION_LABEL is None:
    raise ValueError("CONDITION_LABEL environment variable not set. "
                     "Set it via sbatch --export=ALL,CONDITION_LABEL=...")

EPOCHS_ROOT_FILE = os.environ.get('EPOCHS_ROOT_FILE')
if EPOCHS_ROOT_FILE is None:
    raise ValueError("EPOCHS_ROOT_FILE environment variable not set. "
                     "Set it via sbatch --export=ALL,EPOCHS_ROOT_FILE=...")
    
ANOVA_UNIT = os.environ.get('ANOVA_UNIT')
if ANOVA_UNIT is None:
    raise ValueError("ANOVA_UNIT environment variable not set. "
                     "Set it via sbatch --export=ALL,ANOVA_UNIT=...")
# ROI dictionary
# ROIS_DICT = {
#     'dlpfc': ["G_front_middle", "G_front_sup", "S_front_inf", "S_front_middle", "S_front_sup"],
#     'acc': ["G_and_S_cingul-Ant", "G_and_S_cingul-Mid-Ant"],
#     'parietal': ["G_parietal_sup", "S_intrapariet_and_P_trans", "G_pariet_inf-Angular", "G_pariet_inf-Supramar"],
#     'lpfc': ["G_front_inf-Opercular", "G_front_inf-Orbital", "G_front_inf-Triangul", "G_front_middle", "G_front_sup", "Lat_Fis-ant-Horizont", "Lat_Fis-ant-Vertical", "S_circular_insula_ant", "S_circular_insula_sup", "S_front_inf", "S_front_middle", "S_front_sup"],
#     'v1': ["G_oc-temp_med-Lingual", "S_calcarine", "G_cuneus"],
#     'occ': ["G_cuneus", "G_and_S_occipital_inf", "G_occipital_middle", "G_occipital_sup", "G_oc-temp_lat-fusifor", "G_oc-temp_med-Lingual", "Pole_occipital", "S_calcarine", "S_oc_middle_and_Lunatus", "S_oc_sup_and_transversal", "S_occipital_ant"]
# }

# adding parietal, dlpfc, acc for err-corr decoding
# ROIS_DICT = {
#       'lpfc': ["G_front_inf-Opercular", "G_front_inf-Orbital", "G_front_inf-Triangul", "G_front_middle", "G_front_sup", "Lat_Fis-ant-Horizont", "Lat_Fis-ant-Vertical", "S_circular_insula_ant", "S_circular_insula_sup", "S_front_inf", "S_front_middle", "S_front_sup"],
#       'occ': ["G_cuneus", "G_and_S_occipital_inf", "G_occipital_middle", "G_occipital_sup", "G_oc-temp_lat-fusifor", "G_oc-temp_med-Lingual", "Pole_occipital", "S_calcarine", "S_oc_middle_and_Lunatus", "S_oc_sup_and_transversal", "S_occipital_ant"],
#       'dlpfc': ["G_front_middle", "G_front_sup", "S_front_inf", "S_front_middle", "S_front_sup"],
#       'acc': ["G_and_S_cingul-Ant", "G_and_S_cingul-Mid-Ant"],
#       'mfc': ["G_and_S_cingul-Ant", "G_and_S_cingul-Mid-Ant", "G_and_S_cingul-Mid-Post", "G_and_S_paracentral"],
#       'insula_ant': ["G_insular_short", "S_circular_insula_ant"]
# }

ROIS_DICT = {
    'lpfc_no_insula': ["G_front_inf-Opercular", "G_front_inf-Orbital", "G_front_inf-Triangul", "G_front_middle", "G_front_sup", "Lat_Fis-ant-Horizont", "Lat_Fis-ant-Vertical", "S_front_inf", "S_front_middle", "S_front_sup"],
}

# ROIS_DICT = {
#       'lpfc': ["G_front_inf-Opercular", "G_front_inf-Orbital", "G_front_inf-Triangul", "G_front_middle", "G_front_sup", "Lat_Fis-ant-Horizont", "Lat_Fis-ant-Vertical", "S_circular_insula_ant", "S_circular_insula_sup", "S_front_inf", "S_front_middle", "S_front_sup"],
#       'occ': ["G_cuneus", "G_and_S_occipital_inf", "G_occipital_middle", "G_occipital_sup", "G_oc-temp_lat-fusifor", "G_oc-temp_med-Lingual", "Pole_occipital", "S_calcarine", "S_oc_middle_and_Lunatus", "S_oc_sup_and_transversal", "S_occipital_ant"],
#       'dlpfc': ["G_front_middle", "G_front_sup", "S_front_inf", "S_front_middle", "S_front_sup"],
# }

# ROIS in the environment (comma-separated names from config/rois.py) replaces
# the dict above, e.g. ROIS=lpfc to measure a score selection made in lPFC.
if os.environ.get('ROIS'):
    ROIS_DICT = select_rois(os.environ['ROIS'])


# ROIS_DICT = {
#       'lpfc': ["G_front_inf-Opercular", "G_front_inf-Orbital", "G_front_inf-Triangul", "G_front_middle", "G_front_sup", "Lat_Fis-ant-Horizont", "Lat_Fis-ant-Vertical", "S_circular_insula_ant", "S_circular_insula_sup", "S_front_inf", "S_front_middle", "S_front_sup"],
#       'occ': ["G_cuneus", "G_and_S_occipital_inf", "G_occipital_middle", "G_occipital_sup", "G_oc-temp_lat-fusifor", "G_oc-temp_med-Lingual", "Pole_occipital", "S_calcarine", "S_oc_middle_and_Lunatus", "S_oc_sup_and_transversal", "S_occipital_ant"],
#       'dlpfc': ["G_front_middle", "G_front_sup", "S_front_inf", "S_front_middle", "S_front_sup"],
# }




# Which electrodes to use: 'all' (every electrode in the ROI) or 'sig' (those
# significant vs baseline). This is a different, earlier filter than
# ANOVA_LABELS_CSV, which narrows further to a saved ANOVA subpopulation.
ELECTRODES = os.environ.get('ELECTRODES', 'all')
if ELECTRODES not in ('all', 'sig'):
    raise ValueError(f"ELECTRODES must be 'all' or 'sig', got {ELECTRODES!r}")

# Electrodes to drop outright, comma separated: "LFMI8" drops that name in
# every subject, "D0121:LFMI8" drops it in one. Use this for electrodes that
# `diagnose_electrode_deviations.py` shows are single-handedly moving the ROI
# mean -- one electrode shifts it by excursion/n_electrodes, which for a
# 170-electrode ROI is enough to put a visible feature on the trace.
EXCLUDE_ELECTRODES = [
    e.strip() for e in os.environ.get('EXCLUDE_ELECTRODES', '').split(',')
    if e.strip()
]

# plotting
PLOT_STYLE = {
    **TRACE_FIGURE_STYLE,  # figsize, axis and tick font sizes, shared with the example spectrogram

    # Toggles
    'show_title': False,
    'show_xlabel': True,
    'show_ylabel': True,
    'show_legend': False,
    
    # Labels
    'title': None,        # None = auto-generate from ROI name
    'y_label': POWER_LABEL,
    
    # Font sizes
    'title_font_size': 14,
    'legend_font_size': 14,
    
    # Tick customization
    'xticks': [-0.5, 0, 0.5, 1.0, 1.5],       # None = auto, or pass array
    # ylim, yticks and sig_cluster_height come from POWER_TRACE_AXES, below.
    # sig_cluster_height is in data units, inside ylim and above the traces;
    # the 2-way interaction figure draws a second (negative-direction) bar 4 %
    # of the y span lower.
    'xtick_labels': None, # Custom labels for xticks (like 'baseline', 'onset', etc), which are placed at the xtick locations.
    'ytick_labels': None,
    'xlim': (-0.5, 1.5),

    # Other
    'text_color': 'black',

    # Electrode-level context. Drawing all ~170 electrodes is an unreadable
    # gray mat, so draw only the most deviant few, each in its own color.
    # Ranking on (None, 0.0) -- epoch start through stimulus onset -- picks the
    # electrodes that misbehave in the baseline, which are the ones that can
    # manufacture a pre-stimulus cluster. Ranking over the whole epoch instead
    # just finds the biggest responders, which is not the question.
    'show_electrode_traces': False,
    'n_electrode_traces': 5,
    'electrode_trace_window': (None, 0.0),
    'n_outlier_labels': 5,
    'n_electrode_deviations_reported': 25,
}

# Per-condition changes to PLOT_STYLE, keyed by CONDITION_LABEL.
PLOT_STYLE_BY_CONDITION = {
    # F2c: every stimulus-locked trial, over the example spectrogram's -0.5 to 1.5 s window.
    # The y axis still runs to -0.1 but is labelled from 0: at this figure's
    # font size a '-0.1' label collides with the '-0.5' x label in the corner
    # (2026-12-10; the trace stays above -0.03, so no label is lost). The
    # narrower tick labels then let the 'p' of 'power' reach '0.1', hence the pad.
    'stimulus_all_conditions': {'xlim': (-0.5, 1.5), 'y_label': POWER_LABEL,
                                'yticks': [0, 0.1, 0.2, 0.3, 0.4], 'y_labelpad': 14},
}
# y axes by baseline, shared with the paper panels (POWER_TRACE_AXES in
# plotting_parameters.py). Epochs that are not one of EPOCHS_ROOT_FILES (e.g.
# response-locked) get the default baseline's axes.
BASELINE_OF_EPOCHS = {epochs: name for name, epochs in EPOCHS_ROOT_FILES.items()}
POWER_AXES = POWER_TRACE_AXES[BASELINE_OF_EPOCHS.get(EPOCHS_ROOT_FILE, DEFAULT_BASELINE)]
PLOT_STYLE = {**PLOT_STYLE, **POWER_AXES['raw'], **PLOT_STYLE_BY_CONDITION.get(CONDITION_LABEL, {})}

# The difference-wave figure ((i-c) per block for lwpc, (s-r) per block for
# lwps), which carries the interaction bar.
SUBTRACTION_PLOT_STYLE = {**PLOT_STYLE, **POWER_AXES['difference']}

# # # # testing params (comment out)
# SUBJECTS = ['D0103']
# N_PERM = 2
# N_JOBS = 1
# ROIS_DICT = {
#   'lpfc': ["G_front_inf-Opercular", "G_front_inf-Orbital", "G_front_inf-Triangul", "G_front_middle", "G_front_sup", "Lat_Fis-ant-Horizont", "Lat_Fis-ant-Vertical", "S_circular_insula_ant", "S_circular_insula_sup", "S_front_inf", "S_front_middle", "S_front_sup"]
# }

# One electrode set from score_electrode_selection_dcc.py's score_selection.json,
# on the trials the selection did not use (docs/decoding.md §3.7). ELECTRODE_SET
# names the set (lwpc, lwps, lwpc_only, congruency, ...); one set per job.
ELECTRODE_SETS_JSON = os.environ.get('ELECTRODE_SETS_JSON') or None
ELECTRODE_SET = os.environ.get('ELECTRODE_SET') or None
if ELECTRODE_SETS_JSON and not ELECTRODE_SET:
    raise ValueError("ELECTRODE_SETS_JSON is set; name one set with ELECTRODE_SET")

# The run's file names (evoked .npz, F traces, metadata) do not carry the
# electrode set, so 'all' writes to its own folder (_all_elecs, since
# 2026-12-08) and never overwrites the task-responsive ('sig') run the paper's
# Fig 3 reads from the plain folder.
SAVE_DIR = os.path.join(current_script_dir, 'figs', EPOCHS_ROOT_FILE,
                        'anova_within_' + ANOVA_UNIT + ('_all_elecs' if ELECTRODES == 'all' else '')
                        + SUBJECT_SET_SUFFIX)
if ELECTRODE_SETS_JSON:
    SAVE_DIR = os.path.join(
        SAVE_DIR, 'score_selections',
        os.path.basename(os.path.dirname(os.path.abspath(ELECTRODE_SETS_JSON))),
        ELECTRODE_SET, CONDITION_LABEL)
if ANOVA_LABELS_CSV:
    SAVE_DIR = os.path.join(
        SAVE_DIR, 'anova_label_selections',
        anova_label_run_slug(
            ANOVA_LABELS_CSV, ANOVA_LABEL_EFFECT, ANOVA_LABEL_CORRECTION,
            ANOVA_LABEL_ALPHA, ANOVA_LABEL_ROI,
        ),
        CONDITION_LABEL,
    )

def run_analysis():
    """Execute the bandpass-filtered decoding analysis."""
    # Generate a timestamp string
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Create argument namespace
    args = SimpleNamespace(
        timestamp=timestamp,
        LAB_root=LAB_ROOT,
        subjects=SUBJECTS,
        acc_trials_only=ACC_TRIALS_ONLY,
        n_jobs=N_JOBS,
        task=TASK,
        condition_label=CONDITION_LABEL,
        epochs_root_file=EPOCHS_ROOT_FILE,
        rois_dict=ROIS_DICT,
        electrodes=ELECTRODES,
        exclude_electrodes=EXCLUDE_ELECTRODES,
        p_thresh_for_time_perm_cluster_stats=P_THRESH_FOR_TIME_PERM_CLUSTER_STATS,
        p_cluster=P_CLUSTER,
        stat_func=STAT_FUNC,
        permutation_type=PERMUTATION_TYPE,
        stat_func_str=STAT_FUNC_STR,
        statistical_method=STATISTICAL_METHOD,
        split_clusters_by_sign=SPLIT_CLUSTERS_BY_SIGN,
        cluster_stat=CLUSTER_STAT,
        anova_unit=ANOVA_UNIT,
        min_trials_per_cell=MIN_TRIALS_PER_CELL,
        anova_labels_csv=ANOVA_LABELS_CSV,
        anova_label_effect=ANOVA_LABEL_EFFECT,
        anova_label_correction=ANOVA_LABEL_CORRECTION,
        anova_label_alpha=ANOVA_LABEL_ALPHA,
        anova_label_roi=ANOVA_LABEL_ROI,
        electrode_sets_json=ELECTRODE_SETS_JSON,
        electrode_set=ELECTRODE_SET,
        sampling_rate=SAMPLING_RATE,
        window_size=WINDOW_SIZE,
        step_size=STEP_SIZE,
        n_perm=N_PERM,
        tails=TAILS,
        plot_style=PLOT_STYLE,
        subtraction_plot_style=SUBTRACTION_PLOT_STYLE,
        save_dir=SAVE_DIR
    )

    # Print configuration summary
    print("=" * 70)
    print("BANDPASS FILTERED DECODING ANALYSIS")
    print("=" * 70)
    print(f"Subjects:          {SUBJECTS}")
    print(f"Condition label:        {CONDITION_LABEL}")
    print(f"ROIs:              {list(ROIS_DICT.keys())}")
    print(f"Epochs file:       {os.path.basename(EPOCHS_ROOT_FILE)}")
    print(f"Electrodes (all or sig):       {ELECTRODES}")
    print(f"Excluded electrodes:       {EXCLUDE_ELECTRODES or 'none'}")
    print(f"Score-selected set:        "
          f"{f'{ELECTRODE_SET} from {ELECTRODE_SETS_JSON}' if ELECTRODE_SETS_JSON else 'off'}")
    print(f"sampling rate: {SAMPLING_RATE}"),

    print("-" * 70)
    
    print("Perm Cluster Statistical Parameters:")
    print(f"  P-value Threshold: {P_THRESH_FOR_TIME_PERM_CLUSTER_STATS}")
    print(f"  P cluster: {P_CLUSTER}")
    print(f"  Stat Func: {STAT_FUNC_STR}")
    print(f"  Permutation Type: {PERMUTATION_TYPE}")
    print(f"  Number of Permutations: {N_PERM}")
    print(f"  Tails: {TAILS}")
    print("=" * 70)

    print("ANOVA Parameters:")
    print(f"  Window Size: {WINDOW_SIZE}")
    print(f"  Step Size: {STEP_SIZE}")
    print(f"  Split ANOVA Clusters By Sign: {SPLIT_CLUSTERS_BY_SIGN}")
    print(f" ANOVA unit: {ANOVA_UNIT}")
    print(f" Min trials per ANOVA cell: {MIN_TRIALS_PER_CELL}")
    print(f" ANOVA labels CSV: {ANOVA_LABELS_CSV}"),
    if ANOVA_LABELS_CSV:
        print(f" label effect/correction/alpha/ROI: {ANOVA_LABEL_EFFECT} / "
              f"{ANOVA_LABEL_CORRECTION} / {ANOVA_LABEL_ALPHA} / {ANOVA_LABEL_ROI or 'all'}")
    print("=" * 70)
    
    print('plotting parameters:')
    print(f"\n{PLOT_STYLE}")
    print(f"subtraction figure ylim / yticks / bar height: {SUBTRACTION_PLOT_STYLE['ylim']} / "
          f"{SUBTRACTION_PLOT_STYLE['yticks']} / {SUBTRACTION_PLOT_STYLE['sig_cluster_height']}")
    print("=" * 70)

    
    # Run the analysis
    print("\nStarting analysis...")
    try:
        main(args)
        print("\n✓ Analysis completed successfully!")
    except Exception as e:
        print(f"\n✗ Analysis failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    run_analysis()
