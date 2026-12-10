
#!/usr/bin/env python
"""
Submit script for  decoding analysis.
This sets up input args for and calls decoding_dcc.py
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

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.svm import SVC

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
from dcc_scripts.decoding.decoding_dcc import main
from src.analysis.config import experiment_conditions
from src.analysis.config.condition_registry import get_conditions_obj, get_balance_strata
from src.analysis.utils.anova_label_selection import anova_label_run_slug
from src.analysis.config.subjects import resolve_subject_set
from src.analysis.config.epochs import resolve_epochs_root_file
# ============================================================================
# ANALYSIS PARAMETERS
# ============================================================================
SLURM_JOB_ID = os.environ.get('SLURM_JOB_ID', 'local') # 'local' fallback when run off-cluster
LAB_ROOT = None  # Will be determined automatically in main()

# SUBJECT_SET in the environment picks a set from src/analysis/config/subjects.py
SUBJECTS, SUBJECT_SET_SUFFIX = resolve_subject_set('good')

LEAVE_OUT = os.environ.get('LEAVE_OUT')  # e.g. "D0071", or None to use full list
if LEAVE_OUT:
    SUBJECTS = [s for s in SUBJECTS if s != LEAVE_OUT]

# task
TASK = 'GlobalLocal'

# Trial selection
ACC_TRIALS_ONLY = True

# Parallel processing
N_JOBS = int(os.environ.get('N_JOBS', os.environ.get('SLURM_CPUS_PER_TASK', 5)))


def _env_bool(name, default):
    """A boolean setting from the environment ('1'/'true'/'yes'/'on'), else default."""
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() in ('1', 'true', 'yes', 'on')


# DECODING PARAMETERS
# First, choose your classifier
MODEL_CHOICE = 'LDA'  # Options: 'LDA', 'SVC'

if MODEL_CHOICE == 'LDA':
    CLF_MODEL = LinearDiscriminantAnalysis()
    CLF_MODEL_STR = 'LDA'
elif MODEL_CHOICE == 'SVC':
    # You can configure your model here
    CLF_MODEL = SVC(C=1.0, kernel='linear', probability=False)
    CLF_MODEL_STR = 'SVC_C1_linear'
else:
    raise ValueError(f"Unknown MODEL_CHOICE: {MODEL_CHOICE}")

# Then, choose your decoding parameters
N_SPLITS = 5
N_REPEATS = 5
RANDOM_STATE = 42
EXPLAINED_VARIANCE = 0.90
BALANCE_METHOD = 'subsample'
NORMALIZE = 'true'
BOOTSTRAPS = 5
OBS_AXS = 0
CHANS_AXS = 1
TIME_AXS = -1

# Time-windowed decoding parameters
WINDOW_SIZE = 64  # Window size in samples (e.g., 64 samples = 250 ms at 256 Hz)
STEP_SIZE = 16    # Step size in samples (e.g., 16 samples = 62.5 ms at 256 Hz)
SAMPLING_RATE = 256 # Sampling rate of the data in Hz
FIRST_TIME_POINT = -1.5 # The time in seconds of the first sample in the epoch
TAILS = 1 # 1 for one-tailed (e.g., accuracy > chance), 2 for two-tailed
N_SHUFFLE_PERMS = 200 # label-shuffled refits per bootstrap, each a full N_SPLITS-fold CV with fresh shuffles per fold. x BOOTSTRAPS (5) = 1000 null traces, the paper's permutation count (50 before 2026-11-25)

# whether to do stats across fold, repeat, or bootstrap
UNIT_OF_ANALYSIS='repeat'

# whether to store individual folds (true) or sum them within repeats (false)
FOLDS_AS_SAMPLES = True if UNIT_OF_ANALYSIS == 'fold' else False

# percentile stats parameters
PERCENTILE=95
CLUSTER_PERCENTILE=95
N_CLUSTER_PERMS=100 # permutations of the A-vs-B context t-test only; the true-vs-shuffle test holds out every shuffle trace once (docs/decoding.md §2.3)

# additional parameters for permutation cluster stats
STAT_FUNC_CHOICE = 'ttest' # 'ttest_ind', 'ttest_rel', 'mean_diff', or 'ttest' (the ieeg pipelines version)

if STAT_FUNC_CHOICE == 'mean_diff':
    STAT_FUNC = mean_diff
    STAT_FUNC_STR = 'mean_diff'
elif STAT_FUNC_CHOICE == 'ttest_ind':
    STAT_FUNC = partial(ttest_ind, equal_var=False, nan_policy='omit')
    STAT_FUNC_STR = 'ttest_ind'
elif STAT_FUNC_CHOICE == 'ttest_rel':
    STAT_FUNC = partial(ttest_rel, nan_policy='omit')
    STAT_FUNC_STR = 'ttest_rel'
elif STAT_FUNC_CHOICE == 'ttest':
    STAT_FUNC = ttest
    STAT_FUNC_STR = 'ttest'
    
P_THRESH_FOR_TIME_PERM_CLUSTER_STATS = 0.025
P_CLUSTER = 0.025
PERMUTATION_TYPE = 'independent'
# CLUSTER_TAILS = 2

# plotting
SINGLE_COLUMN = True
SHOW_LEGEND = True
# Collapsed onto the first two PCs, this plots each trial and the SVM or LDA hyperplane.
# Memory-heavy; a launcher can turn it off with RUN_VISUALIZATION_DEBUG=0.
RUN_VISUALIZATION_DEBUG = _env_bool('RUN_VISUALIZATION_DEBUG', False)

# Condition selection - this comes in via the submit script now. Kind of confusing because everything else is set in this script. Oh well.
CONDITION_NAME = os.environ.get('CONDITION_NAME')
if CONDITION_NAME is None:
    raise ValueError("CONDITION_NAME env var must be set")
CONDITIONS = get_conditions_obj(CONDITION_NAME)
CONDITION_LABEL = CONDITION_NAME  # pass this into args for output path naming

BALANCE_STRATA = get_balance_strata(CONDITION_NAME)

# Epochs file selection
# $EPOCHS_ROOT_FILE, else $BASELINE (fixed | random; src/analysis/config/epochs.py)
EPOCHS_ROOT_FILE = resolve_epochs_root_file()

# EPOCHS_ROOT_FILE="Stimulus_-1.0to1.5sec_0.5sec_within-1.0-0.0sec_base_decFactor_8_outliers_10_drop_thresh_perc_5.0_70.0-150.0_Hz_padLength_1.5s_filterbank_hilbert_stat_func_ttest_ind_equal_var_False_nan_policy_omit"
# EPOCHS_ROOT_FILE = "Stimulus_-1.0to1.5sec_0.5sec_within-1.0-0.0sec_base_decFactor_8_outliers_10_none_thresh_perc_5.0_70.0-150.0_Hz_padLength_0.5s_stat_func_ttest_ind_equal_var_False_nan_policy_omit"
# EPOCHS_ROOT_FILE = "Stimulus_-1.0to1.5sec_0.5sec_within-1.0-0.0sec_base_decFactor_8_outliers_10_drop_thresh_perc_5.0_70.0-150.0_Hz_padLength_0.5s_stat_func_ttest_ind_equal_var_False_nan_policy_omit"
# EPOCHS_ROOT_FILE = "Stimulus_0.5sec_within-1.0-0.0sec_base_decFactor_8_outliers_10_drop_thresh_perc_5.0_4.0-8.0_Hz_padLength_0.5s_stat_func_ttest_ind_equal_var_False_nan_policy_omit"
# EPOCHS_ROOT_FILE = "Stimulus_0.5sec_within-1.0-0.0sec_base_decFactor_8_outliers_10_drop_thresh_perc_5.0_70.0-150.0_Hz_padLength_0.5s_stat_func_ttest_ind_equal_var_False_nan_policy_omit"
# EPOCHS_ROOT_FILE = "Stimulus_0.5sec_within-1.0-0.0sec_base_decFactor_8_outliers_10_drop_and_nan_thresh_perc_5.0_70.0-150.0_Hz_padLength_0.5s_stat_func_ttest_ind_equal_var_False_nan_policy_omit"
# EPOCHS_ROOT_FILE = "Stimulus_0.5sec_within-1-0sec_randoffset_StimulusBase_decFactor_8_markOutliersAsNaN_False_passband_70.0-150.0_padLength_0.5s_stat_func_ttest_ind_equal_var_False"
# EPOCHS_ROOT_FILE = "Stimulus_0.5sec_within-1-0sec_randoffset_StimulusBase_decFactor_8_markOutliersAsNaN_False_passband_4.0-8.0_padLength_0.5s_stat_func_ttest_ind_equal_var_False"
# EPOCHS_ROOT_FILE = "Stimulus_0.5sec_within-1-0sec_randoffset_StimulusBase_decFactor_8_outlier_policy_interpolate_outliers_10_passband_70.0-150.0_padLength_0.5s_stat_func_ttest_ind_equal_var_False"
# EPOCHS_ROOT_FILE = "Stimulus_0.5sec_within1sec_randoffset_preStimulusBase_decFactor_8_outliers_10_passband_70.0-150.0_padLength_0.5s_stat_func_ttest_ind_equal_var_False"
# EPOCHS_ROOT_FILE = "Response_0.5sec_within1sec_randoffset_preStimulusBase_decFactor_8_outliers_10_passband_70.0-150.0_padLength_0.5s_stat_func_ttest_ind"
# EPOCHS_ROOT_FILE = "Stimulus_-1.0to1.5sec_0.5sec_within-1.0-0.0sec_base_decFactor_8_outliers_10_none_thresh_perc_5.0_4.0-8.0_Hz_padLength_1.5s_bandpass_stat_func_ttest_ind_equal_var_False_nan_policy_omit"
# EPOCHS_ROOT_FILE = "Stimulus_-1.0to1.5sec_0.5sec_within-1.0-0.0sec_base_decFactor_8_outliers_10_none_thresh_perc_5.0_13.0-30.0_Hz_padLength_1.5s_bandpass_stat_func_ttest_ind_equal_var_False_nan_policy_omit"

# EPOCHS_ROOT_FILE = "Response_-1.5to1.5sec_0.5sec_within-1.0-0.0sec_base_decFactor_8_outliers_10_none_thresh_perc_5.0_70.0-150.0_Hz_padLength_1.5s_filterbank_hilbert_stat_func_ttest_ind_equal_var_False_nan_policy_omit"
# EPOCHS_ROOT_FILE = "Response_-1.5to1.5sec_0.5sec_within-1.0-0.0sec_base_decFactor_8_outliers_10_none_thresh_perc_5.0_13.0-30.0_Hz_padLength_1.5s_bandpass_stat_func_ttest_ind_equal_var_False_nan_policy_omit"
# EPOCHS_ROOT_FILE = "Response_-1.5to1.5sec_0.5sec_within-1.0-0.0sec_base_decFactor_8_outliers_10_none_thresh_perc_5.0_4.0-8.0_Hz_padLength_1.5s_bandpass_stat_func_ttest_ind_equal_var_False_nan_policy_omit"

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
#      'lpfc': ["G_front_inf-Opercular", "G_front_inf-Orbital", "G_front_inf-Triangul", "G_front_middle", "G_front_sup", "Lat_Fis-ant-Horizont", "Lat_Fis-ant-Vertical", "S_circular_insula_ant", "S_circular_insula_sup", "S_front_inf", "S_front_middle", "S_front_sup"],
#      'occ': ["G_cuneus", "G_and_S_occipital_inf", "G_occipital_middle", "G_occipital_sup", "G_oc-temp_lat-fusifor", "G_oc-temp_med-Lingual", "Pole_occipital", "S_calcarine", "S_oc_middle_and_Lunatus", "S_oc_sup_and_transversal", "S_occipital_ant"],
#      'dlpfc': ["G_front_middle", "G_front_sup", "S_front_inf", "S_front_middle", "S_front_sup"],
#      'acc': ["G_and_S_cingul-Ant", "G_and_S_cingul-Mid-Ant"],
#      # 'parietal': ["G_parietal_sup", "S_intrapariet_and_P_trans", "G_pariet_inf-Angular", "G_pariet_inf-Supramar"],
#      # 'mfc': ["G_and_S_cingul-Ant", "G_and_S_cingul-Mid-Ant", "G_and_S_cingul-Mid-Post", "G_and_S_paracentral"],
#      'insula_ant': ["G_insular_short", "S_circular_insula_ant"]
#  }

# ROIS_DICT = {
#     'lpfc': ["G_front_inf-Opercular", "G_front_inf-Orbital", "G_front_inf-Triangul", "G_front_middle", "G_front_sup", "Lat_Fis-ant-Horizont", "Lat_Fis-ant-Vertical", "S_circular_insula_ant", "S_circular_insula_sup", "S_front_inf", "S_front_middle", "S_front_sup"],
#     'occ': ["G_cuneus", "G_and_S_occipital_inf", "G_occipital_middle", "G_occipital_sup", "G_oc-temp_lat-fusifor", "G_oc-temp_med-Lingual", "Pole_occipital", "S_calcarine", "S_oc_middle_and_Lunatus", "S_oc_sup_and_transversal", "S_occipital_ant"]
# }

# ROIS_DICT = {
#    'lpfc': ["G_front_inf-Opercular", "G_front_inf-Orbital", "G_front_inf-Triangul", "G_front_middle", "G_front_sup", "Lat_Fis-ant-Horizont", "Lat_Fis-ant-Vertical", "S_circular_insula_ant", "S_circular_insula_sup", "S_front_inf", "S_front_middle", "S_front_sup"]
# }

# ROIS_DICT = {
#     'occ': ["G_cuneus", "G_and_S_occipital_inf", "G_occipital_middle", "G_occipital_sup", "G_oc-temp_lat-fusifor", "G_oc-temp_med-Lingual", "Pole_occipital", "S_calcarine", "S_oc_middle_and_Lunatus", "S_oc_sup_and_transversal", "S_occipital_ant"]
# }

ROIS_DICT = {
     'dlpfc': ["G_front_middle", "G_front_sup", "S_front_inf", "S_front_middle", "S_front_sup"],
     'lpfc': ["G_front_inf-Opercular", "G_front_inf-Orbital", "G_front_inf-Triangul", "G_front_middle", "G_front_sup", "Lat_Fis-ant-Horizont", "Lat_Fis-ant-Vertical", "S_circular_insula_ant", "S_circular_insula_sup", "S_front_inf", "S_front_middle", "S_front_sup"],
     'occ': ["G_cuneus", "G_and_S_occipital_inf", "G_occipital_middle", "G_occipital_sup", "G_oc-temp_lat-fusifor", "G_oc-temp_med-Lingual", "Pole_occipital", "S_calcarine", "S_oc_middle_and_Lunatus", "S_oc_sup_and_transversal", "S_occipital_ant"]
}

# A launcher can override the ROIs without editing this file: ROIS=lpfc,occ.
# Names are resolved against src/analysis/config/rois.py, which raises on a
# misspelling rather than silently decoding an empty electrode set. The
# coupling launcher needs this — a cross-region pair type has to decode both
# of its ROIs.
if os.environ.get('ROIS'):
    from src.analysis.config.rois import select_rois
    ROIS_DICT = select_rois(os.environ['ROIS'])
    
# which electrodes to use (all or sig) - TODO: add in an option to include a dictionary of electrodes here, like congruencySigElectrodes
ELECTRODES = os.environ.get('ELECTRODES', 'all')
if ELECTRODES not in ('all', 'sig'):
    raise ValueError(f"ELECTRODES must be 'all' or 'sig', got {ELECTRODES!r}")

# --- Disjoint electrode-definition / decoding split (circularity control) ---
# When True, each subject's trials are split into a definition set and a decode
# set; electrodes are (re)selected on the definition set and decoding runs only
# on the disjoint decode set, so electrode selection can't inflate decoding
# accuracy. Off by default so existing runs reproduce. See
# docs/analysis_guide.md §21. VALIDATE on one subject
# before a full re-run.
#
# Every value below can be overridden from the environment so a submit/sbatch
# script can turn the split on without editing this file (the hardcoded values
# are the defaults). The dedicated launcher
# ``submit_decoding_with_electrode_definition_split_dcc.sh`` sets these.
ELECTRODE_DEFINITION_SPLIT = _env_bool('ELECTRODE_DEFINITION_SPLIT', False)
ELECTRODE_DEFINITION_SPLIT_FRAC = float(
    os.environ.get('ELECTRODE_DEFINITION_SPLIT_FRAC', 0.5))   # fraction of trials used to define electrodes
ELECTRODE_DEFINITION_SPLIT_STRATA = (
    os.environ['ELECTRODE_DEFINITION_SPLIT_STRATA'].split(',')
    if os.environ.get('ELECTRODE_DEFINITION_SPLIT_STRATA')
    else ['congruency', 'switchType', 'blockType'])
ELECTRODE_DEFINITION_SPLIT_SEED = int(
    os.environ.get('ELECTRODE_DEFINITION_SPLIT_SEED', 0))
ELECTRODE_DEFINITION_SPLIT_ALPHA = float(
    os.environ.get('ELECTRODE_DEFINITION_SPLIT_ALPHA', 0.05))  # FDR q for the held-out responsiveness selector

# --- ANOVA-defined electrode sets on a held-out trial split ------------------
# Same disjoint-trial idea as ELECTRODE_DEFINITION_SPLIT above, but the selector
# is the power-traces within-electrode windowed ANOVA with permutation cluster
# correction, run once per selection condition set. That gives named electrode
# sets (lwpc, lwps, lwpc_only, lwps_only, overlap, union) and the decoding
# battery is run once per set, each into its own subdirectory with the set in
# every figure title and filename.
#
#   ANOVA_ELECTRODE_SELECTION      turn it on
#   ELECTRODE_SELECTION_FRAC       fraction of trials spent on SELECTION
#                                  (0.3 -> 30% select / 70% decode)
#   ELECTRODE_SELECTION_LABELS     comma-separated condition_registry keys whose
#                                  ANOVA defines the electrodes
#   ELECTRODE_SELECTION_SETS       comma-separated subset of the available set
#                                  names; empty -> all of them
#   ELECTRODE_SELECTION_EFFECT     'interaction' (default; the LWPC/LWPS term),
#                                  'any', a factor name, or an explicit
#                                  statsmodels effect name
#   ELECTRODE_SELECTION_N_PERM     permutations per electrode. This is the cost
#                                  driver: the ANOVA refits at every window on
#                                  every permutation. Start at 200.
ANOVA_ELECTRODE_SELECTION = _env_bool('ANOVA_ELECTRODE_SELECTION', False)
ELECTRODE_SELECTION_FRAC = float(os.environ.get('ELECTRODE_SELECTION_FRAC', 0.3))
ELECTRODE_SELECTION_CONDITION_LABELS = (
    os.environ['ELECTRODE_SELECTION_LABELS'].split(',')
    if os.environ.get('ELECTRODE_SELECTION_LABELS')
    else ['stimulus_lwpc_conditions', 'stimulus_lwps_conditions'])
ELECTRODE_SELECTION_SETS = (
    os.environ['ELECTRODE_SELECTION_SETS'].split(',')
    if os.environ.get('ELECTRODE_SELECTION_SETS')
    else None)   # None -> every set: each label, each *_only, overlap, union
ELECTRODE_SELECTION_EFFECT = os.environ.get('ELECTRODE_SELECTION_EFFECT', 'interaction')
ELECTRODE_SELECTION_N_PERM = int(os.environ.get('ELECTRODE_SELECTION_N_PERM', 200))
ELECTRODE_SELECTION_SEED = int(os.environ.get('ELECTRODE_SELECTION_SEED', 0))
ELECTRODE_SELECTION_ALPHA = float(os.environ.get('ELECTRODE_SELECTION_ALPHA', 0.05))
ELECTRODE_SELECTION_USE_FDR = _env_bool('ELECTRODE_SELECTION_USE_FDR', True)
ELECTRODE_SELECTION_MIN_TRIALS_PER_CELL = int(
    os.environ.get('ELECTRODE_SELECTION_MIN_TRIALS_PER_CELL', 2))
# Metadata columns to stratify the trial split on. These must be REAL metadata
# columns (see parse_event_name): congruency, task_sequence, block_type,
# incongruent_proportion, switch_proportion, ...
ELECTRODE_SELECTION_STRATA = (
    os.environ['ELECTRODE_SELECTION_STRATA'].split(',')
    if os.environ.get('ELECTRODE_SELECTION_STRATA')
    else ['congruency', 'task_sequence', 'block_type'])

# --- Coupling-defined electrode sets (PAC gamma-envelope correlation) --------
# Splits the candidate electrodes by whether they take part in at least one
# significantly high gamma-envelope correlation pair, using the PAC path's
# per-subject `high_corr_<pairtype>_<condition>_<subject>.csv` files, and runs
# the decoding battery on the coupled set plus COUPLING_N_DRAWS independent
# n-matched sets of non-coupled electrodes.
#
# The n-match is not optional bookkeeping: the decoding bootstrap resamples
# TRIALS, not electrodes (labeled_array_utils.make_bootstrapped_labeled_arrays_for_roi),
# so every electrode in a set is in every bootstrap and accuracy tracks set
# size. Comparing 15 coupled against 85 non-coupled electrodes measures the 85.
#
#   COUPLING_ELECTRODE_SELECTION  turn it on
#   COUPLING_CSV_DIR              directory holding the high_corr_*.csv files
#   COUPLING_PAIR_TYPE            lpfc-occ | lpfc-lpfc | occ-occ (any spelling;
#                                 punctuation is ignored). Determines which ROIs
#                                 are decoded, so ROIS must contain them.
#   COUPLING_CONDITION            the condition token in the CSV filenames that
#                                 DEFINES coupling. Keep this 'Stimulus' (all
#                                 trials) unless you mean to define coupling on
#                                 the same labels you decode — that is circular.
#                                 This does NOT make coupling orthogonal to the
#                                 decodes: pooled across-trial correlation partly
#                                 measures shared condition tuning. See
#                                 analysis_guide.md §22.3.
#   COUPLING_N_DRAWS              independent matched control draws. This is the
#                                 cost driver (one full decoding battery each)
#                                 and it floors the exceedance p-value at
#                                 1/(N+1): 20 draws cannot go below p = 0.048.
#   COUPLING_MATCH_LEVEL          'global' (match total n) or 'within_subject'
#                                 (match n per subject, so subject composition
#                                 is identical between the sets)
#   COUPLING_MATCH_DEGREE         match controls to coupled electrodes on how
#                                 many partners they were tested against.
#                                 "Coupled" means significant in >=1 pair, so a
#                                 high-degree electrode qualifies more easily.
#   COUPLING_DRAW_RANGE           which draws THIS job decodes: '0-4', '7',
#                                 '0-2,9', or unset/'all' for every draw. One
#                                 battery takes hours, so 1 + COUPLING_N_DRAWS
#                                 of them in a single job overruns the SLURM
#                                 time limit; this splits them across jobs that
#                                 share one save_dir. Draw k is seeded and named
#                                 from k alone, so the slices reassemble into
#                                 exactly the run a single job would have made.
#   COUPLING_DECODE_COUPLED       whether THIS job also decodes the coupled set.
#                                 Set it on exactly one job of a fanned-out run,
#                                 or the same 6h battery is paid for repeatedly.
#                                 A partial job never runs the comparison; run
#                                 run_coupling_comparison_dcc.py once every
#                                 slice has landed.
COUPLING_ELECTRODE_SELECTION = _env_bool('COUPLING_ELECTRODE_SELECTION', False)
COUPLING_CSV_DIR = os.environ.get('COUPLING_CSV_DIR') or None
COUPLING_PAIR_TYPE = os.environ.get('COUPLING_PAIR_TYPE', 'lpfc-occ')
COUPLING_CONDITION = os.environ.get('COUPLING_CONDITION', 'Stimulus')
COUPLING_N_DRAWS = int(os.environ.get('COUPLING_N_DRAWS', 20))
COUPLING_SEED = int(os.environ.get('COUPLING_SEED', 0))
COUPLING_MATCH_LEVEL = os.environ.get('COUPLING_MATCH_LEVEL', 'global')
COUPLING_MATCH_DEGREE = _env_bool('COUPLING_MATCH_DEGREE', False)
COUPLING_DRAW_RANGE = os.environ.get('COUPLING_DRAW_RANGE') or None
COUPLING_DECODE_COUPLED = _env_bool('COUPLING_DECODE_COUPLED', True)

# Reuse a completed stats/results/anova_conjunction_windows A1 definition.
ANOVA_LABELS_CSV = os.environ.get('ANOVA_LABELS_CSV') or None
ANOVA_LABEL_EFFECT = os.environ.get('ANOVA_LABEL_EFFECT', 'lwpc')
ANOVA_LABEL_CORRECTION = os.environ.get('ANOVA_LABEL_CORRECTION', 'flags')
ANOVA_LABEL_ALPHA = float(os.environ.get('ANOVA_LABEL_ALPHA', 0.05))
ANOVA_LABEL_ROI = os.environ.get('ANOVA_LABEL_ROI') or None

# --- What one decoder sample is (docs/decoding.md §2.4) -------------------------
#   'channels_x_time'  a trial; its channels x time points in the window are the
#                      features (the original decoder)
#   'channels'         a trial at one time point; its channels are the features.
#                      A test trial is scored by averaging its time points'
#                      decision scores. Folds are cut by trial either way.
FEATURE_MODE = os.environ.get('FEATURE_MODE', 'channels_x_time')

# --- Window-mean decoding in sig / nonsig / all electrodes (docs/decoding.md §3.6) ---
# Replaces the battery: each electrode's HG averaged over WINDOW_MEAN_TMIN..TMAX
# (s) is one feature, every group is decoded at the smallest group's size (or
# WINDOW_MEAN_N_MATCH; WINDOW_MEAN_MATCH_ELECTRODES=false decodes each group on
# all its electrodes instead), and each pair of groups gets a membership-permutation
# test (WINDOW_MEAN_N_PERM permutations, Holm across pairs). WINDOW_MEAN_BOOTSTRAPS
# pseudo-trial draws; they are cheap here, so more than BOOTSTRAPS.
# WINDOW_MEAN_CURVE_SUBSETS random subsets per electrode count and bootstrap for
# the accuracy-by-electrode-count curve (0 skips it). WINDOW_MEAN_N_PERM=0 skips
# the tests, e.g. to add the curve to a finished run. With ANOVA_LABELS_CSV set,
# its ANOVA_LABEL_EFFECT selection (e.g. union) is decoded as a fourth group,
# 'univariate'.
WINDOW_MEAN_GROUPS = _env_bool('WINDOW_MEAN_GROUPS', False)
WINDOW_MEAN_TMIN = float(os.environ.get('WINDOW_MEAN_TMIN', 0.0))
WINDOW_MEAN_TMAX = float(os.environ.get('WINDOW_MEAN_TMAX', 1.5))
WINDOW_MEAN_BOOTSTRAPS = int(os.environ.get('WINDOW_MEAN_BOOTSTRAPS', 20))
WINDOW_MEAN_N_PERM = int(os.environ.get('WINDOW_MEAN_N_PERM', 1000))
WINDOW_MEAN_N_MATCH = (int(os.environ['WINDOW_MEAN_N_MATCH'])
                       if os.environ.get('WINDOW_MEAN_N_MATCH') else None)
WINDOW_MEAN_MATCH_ELECTRODES = _env_bool('WINDOW_MEAN_MATCH_ELECTRODES', True)
WINDOW_MEAN_CURVE_SUBSETS = int(os.environ.get('WINDOW_MEAN_CURVE_SUBSETS', 10))
# Label permutations testing each group's accuracy against chance (0 skips;
# compare_electrode_groups' n_chance_perm). Added 2026-12-08.
WINDOW_MEAN_CHANCE_PERM = int(os.environ.get('WINDOW_MEAN_CHANCE_PERM', 0))
# Scrambled-electrode permutations testing whether adding the nonsig electrodes
# to the sig ones raises accuracy (0 skips; gain_from_added_electrodes).
WINDOW_MEAN_ADDED_PERM = int(os.environ.get('WINDOW_MEAN_ADDED_PERM', 0))

# --- Block-permutation test of the context comparison (docs/decoding.md §2.5) ---
# Replaces the battery: the true decode of the set's two context comparisons is
# repeated with each participant's block labels permuted. A SLURM array: task k
# runs permutations k * BLOCK_PERM_COUNT .. (k + 1) * BLOCK_PERM_COUNT - 1 (task 0
# also the real labels); BLOCK_PERM_COMBINE=1 then reads every task's chunk and
# writes the test. submit_block_permutation_dcc.sh submits both.
BLOCK_PERMUTATION = _env_bool('BLOCK_PERMUTATION', False)
BLOCK_PERM_COUNT = int(os.environ.get('BLOCK_PERM_COUNT', 20))
BLOCK_PERM_TASK = int(os.environ.get('SLURM_ARRAY_TASK_ID', 0))
BLOCK_PERM_COMBINE = _env_bool('BLOCK_PERM_COMBINE', False)

# --- Electrode sets from a score-selection file (docs/decoding.md §3.7) ---------
# score_electrode_selection_dcc.py's score_selection.json: the battery runs once
# per set (ELECTRODE_SETS, comma separated; default all) on the trials the
# selection did not use.
ELECTRODE_SETS_JSON = os.environ.get('ELECTRODE_SETS_JSON') or None
ELECTRODE_SETS = (os.environ['ELECTRODE_SETS'].split(',')
                  if os.environ.get('ELECTRODE_SETS') else None)

SAVE_DIR = os.path.join(current_script_dir, 'figs', EPOCHS_ROOT_FILE + SUBJECT_SET_SUFFIX)
if ELECTRODE_SETS_JSON:
    SAVE_DIR = os.path.join(
        SAVE_DIR, 'score_selections',
        os.path.basename(os.path.dirname(os.path.abspath(ELECTRODE_SETS_JSON))),
        CONDITION_LABEL)
if ANOVA_LABELS_CSV:
    SAVE_DIR = os.path.join(
        SAVE_DIR, 'anova_label_selections',
        anova_label_run_slug(
            ANOVA_LABELS_CSV, ANOVA_LABEL_EFFECT, ANOVA_LABEL_CORRECTION,
            ANOVA_LABEL_ALPHA, ANOVA_LABEL_ROI,
        ),
        CONDITION_LABEL,
    )

# # # # testing params (comment out)
# SUBJECTS = ['D0103']
# N_SPLITS = 2
# N_REPEATS = 1
# N_PERM = 2
# N_CLUSTER_PERMS= 2
# BOOTSTRAPS = 2
# N_JOBS = 1
# ROIS_DICT = {
#   'lpfc': ["G_front_inf-Opercular", "G_front_inf-Orbital", "G_front_inf-Triangul", "G_front_middle", "G_front_sup", "Lat_Fis-ant-Horizont", "Lat_Fis-ant-Vertical", "S_circular_insula_ant", "S_circular_insula_sup", "S_front_inf", "S_front_middle", "S_front_sup"]
# }


def run_analysis():
    """Execute the bandpass-filtered decoding analysis."""
    # Generate a timestamp string
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Create argument namespace
    args = SimpleNamespace(
        timestamp=timestamp,
        slurm_job_id=SLURM_JOB_ID,
        LAB_root=LAB_ROOT,
        subjects=SUBJECTS,
        acc_trials_only=ACC_TRIALS_ONLY,
        n_jobs=N_JOBS,
        tails=TAILS,
        n_splits=N_SPLITS,
        n_repeats=N_REPEATS,
        random_state=RANDOM_STATE,
        task=TASK,
        conditions=CONDITIONS,
        epochs_root_file=EPOCHS_ROOT_FILE,
        rois_dict=ROIS_DICT,
        electrodes=ELECTRODES,
        clf_model=CLF_MODEL,           
        clf_model_str=CLF_MODEL_STR,  
        explained_variance=EXPLAINED_VARIANCE,
        balance_method=BALANCE_METHOD,
        balance_strata=BALANCE_STRATA,
        bootstraps=BOOTSTRAPS,
        obs_axs=OBS_AXS,
        chans_axs=CHANS_AXS,
        time_axs=TIME_AXS,
        window_size=WINDOW_SIZE,
        step_size=STEP_SIZE,
        sampling_rate=SAMPLING_RATE,
        first_time_point=FIRST_TIME_POINT,
        folds_as_samples=FOLDS_AS_SAMPLES,
        unit_of_analysis=UNIT_OF_ANALYSIS,
        percentile=PERCENTILE,
        cluster_percentile=CLUSTER_PERCENTILE,
        n_cluster_perms=N_CLUSTER_PERMS,
        n_shuffle_perms=N_SHUFFLE_PERMS,
        p_thresh_for_time_perm_cluster_stats=P_THRESH_FOR_TIME_PERM_CLUSTER_STATS,
        p_cluster=P_CLUSTER,
        stat_func=STAT_FUNC,
        permutation_type=PERMUTATION_TYPE,
        stat_func_str=STAT_FUNC_STR,
        single_column=SINGLE_COLUMN,
        show_legend=SHOW_LEGEND,
        run_visualization_debug=RUN_VISUALIZATION_DEBUG,
        condition_label=CONDITION_LABEL,
        save_dir=SAVE_DIR,
        held_out_subject=LEAVE_OUT,
        electrode_definition_split=ELECTRODE_DEFINITION_SPLIT,
        electrode_definition_split_frac=ELECTRODE_DEFINITION_SPLIT_FRAC,
        electrode_definition_split_strata=ELECTRODE_DEFINITION_SPLIT_STRATA,
        electrode_definition_split_seed=ELECTRODE_DEFINITION_SPLIT_SEED,
        electrode_definition_split_alpha=ELECTRODE_DEFINITION_SPLIT_ALPHA,
        anova_electrode_selection=ANOVA_ELECTRODE_SELECTION,
        electrode_selection_frac=ELECTRODE_SELECTION_FRAC,
        electrode_selection_condition_labels=ELECTRODE_SELECTION_CONDITION_LABELS,
        electrode_selection_sets=ELECTRODE_SELECTION_SETS,
        electrode_selection_effect=ELECTRODE_SELECTION_EFFECT,
        electrode_selection_n_perm=ELECTRODE_SELECTION_N_PERM,
        electrode_selection_seed=ELECTRODE_SELECTION_SEED,
        electrode_selection_alpha=ELECTRODE_SELECTION_ALPHA,
        electrode_selection_use_fdr=ELECTRODE_SELECTION_USE_FDR,
        electrode_selection_min_trials_per_cell=ELECTRODE_SELECTION_MIN_TRIALS_PER_CELL,
        electrode_selection_strata=ELECTRODE_SELECTION_STRATA,
        coupling_electrode_selection=COUPLING_ELECTRODE_SELECTION,
        coupling_csv_dir=COUPLING_CSV_DIR,
        coupling_pair_type=COUPLING_PAIR_TYPE,
        coupling_condition=COUPLING_CONDITION,
        coupling_n_draws=COUPLING_N_DRAWS,
        coupling_seed=COUPLING_SEED,
        coupling_match_level=COUPLING_MATCH_LEVEL,
        coupling_match_degree=COUPLING_MATCH_DEGREE,
        coupling_draw_range=COUPLING_DRAW_RANGE,
        coupling_decode_coupled=COUPLING_DECODE_COUPLED,
        anova_labels_csv=ANOVA_LABELS_CSV,
        anova_label_effect=ANOVA_LABEL_EFFECT,
        anova_label_correction=ANOVA_LABEL_CORRECTION,
        anova_label_alpha=ANOVA_LABEL_ALPHA,
        anova_label_roi=ANOVA_LABEL_ROI,
        feature_mode=FEATURE_MODE,
        window_mean_groups=WINDOW_MEAN_GROUPS,
        window_mean_tmin=WINDOW_MEAN_TMIN,
        window_mean_tmax=WINDOW_MEAN_TMAX,
        window_mean_bootstraps=WINDOW_MEAN_BOOTSTRAPS,
        window_mean_n_perm=WINDOW_MEAN_N_PERM,
        window_mean_n_match=WINDOW_MEAN_N_MATCH,
        window_mean_match_electrodes=WINDOW_MEAN_MATCH_ELECTRODES,
        window_mean_curve_subsets=WINDOW_MEAN_CURVE_SUBSETS,
        window_mean_chance_perm=WINDOW_MEAN_CHANCE_PERM,
        window_mean_added_perm=WINDOW_MEAN_ADDED_PERM,
        block_permutation=BLOCK_PERMUTATION,
        block_perm_count=BLOCK_PERM_COUNT,
        block_perm_task=BLOCK_PERM_TASK,
        block_perm_combine=BLOCK_PERM_COMBINE,
        electrode_sets_json=ELECTRODE_SETS_JSON,
        electrode_sets=ELECTRODE_SETS,
        # cluster_tails=CLUSTER_TAILS,
    )

    # Print configuration summary
    print("=" * 70)
    print("BANDPASS FILTERED DECODING ANALYSIS")
    print("=" * 70)
    print(f"Subjects:          {SUBJECTS}")
    print(f"Conditions:        {list(CONDITIONS.keys())}")
    print(f"ROIs:              {list(ROIS_DICT.keys())}")
    print(f"Epochs file:       {os.path.basename(EPOCHS_ROOT_FILE)}")
    print(f"Electrodes (all or sig):       {ELECTRODES}")
    print(f"Electrode-definition split:    {ELECTRODE_DEFINITION_SPLIT}"
          + (f" (frac_def={ELECTRODE_DEFINITION_SPLIT_FRAC}, "
             f"strata={ELECTRODE_DEFINITION_SPLIT_STRATA}, "
             f"seed={ELECTRODE_DEFINITION_SPLIT_SEED}, "
             f"alpha={ELECTRODE_DEFINITION_SPLIT_ALPHA})"
             if ELECTRODE_DEFINITION_SPLIT else ""))
    print(f"ANOVA electrode selection:     {ANOVA_ELECTRODE_SELECTION}")
    print(f"Coupling electrode selection:  {COUPLING_ELECTRODE_SELECTION}"
          + (f" (pair_type={COUPLING_PAIR_TYPE}, "
             f"coupling_condition={COUPLING_CONDITION}, "
             f"draws={COUPLING_N_DRAWS}, seed={COUPLING_SEED}, "
             f"match={COUPLING_MATCH_LEVEL}"
             f"{'+degree' if COUPLING_MATCH_DEGREE else ''})"
             if COUPLING_ELECTRODE_SELECTION else ""))
    if COUPLING_ELECTRODE_SELECTION:
        print(f"  This job decodes:            "
              f"{'coupled + ' if COUPLING_DECODE_COUPLED else ''}"
              f"draws {COUPLING_DRAW_RANGE or 'all'}"
              + ("" if COUPLING_DRAW_RANGE is None and COUPLING_DECODE_COUPLED
                 else "  (a slice — run run_coupling_comparison_dcc.py after "
                      "every slice has finished)"))
    print(f"Saved ANOVA-label selection:   {ANOVA_LABELS_CSV or 'off'}")
    if ANOVA_LABELS_CSV:
        print(f"  effect/correction/alpha/ROI: {ANOVA_LABEL_EFFECT} / "
              f"{ANOVA_LABEL_CORRECTION} / {ANOVA_LABEL_ALPHA} / {ANOVA_LABEL_ROI or 'all'}")
    if ANOVA_ELECTRODE_SELECTION:
        print(f"  Selection/decode split:    {ELECTRODE_SELECTION_FRAC:.0%} select / "
              f"{1 - ELECTRODE_SELECTION_FRAC:.0%} decode (seed={ELECTRODE_SELECTION_SEED})")
        print(f"  Selection condition sets:  {ELECTRODE_SELECTION_CONDITION_LABELS}")
        print(f"  Electrode sets to decode:  {ELECTRODE_SELECTION_SETS or 'all (labels, *_only, overlap, union)'}")
        print(f"  ANOVA effect:              {ELECTRODE_SELECTION_EFFECT}")
        print(f"  ANOVA perms / alpha / FDR: {ELECTRODE_SELECTION_N_PERM} / "
              f"{ELECTRODE_SELECTION_ALPHA} / {ELECTRODE_SELECTION_USE_FDR}")
        print(f"  Split strata:              {ELECTRODE_SELECTION_STRATA}")
    print(f"Feature mode:                  {FEATURE_MODE}")
    print(f"Window-mean group comparison:  {WINDOW_MEAN_GROUPS}"
          + (f" ({WINDOW_MEAN_TMIN}-{WINDOW_MEAN_TMAX} s, {WINDOW_MEAN_BOOTSTRAPS} bootstraps, "
             f"{WINDOW_MEAN_N_PERM} permutations, "
             + (f"n_match={WINDOW_MEAN_N_MATCH or 'smallest group'})" if WINDOW_MEAN_MATCH_ELECTRODES
                else "unmatched: each group on all its electrodes)")
             + f"; curve: {WINDOW_MEAN_CURVE_SUBSETS or 'off'}"
             + f"; chance test: {WINDOW_MEAN_CHANCE_PERM or 'off'}"
             + f"; added-electrode test: {WINDOW_MEAN_ADDED_PERM or 'off'}"
             + (" subsets per count" if WINDOW_MEAN_CURVE_SUBSETS else "")
             if WINDOW_MEAN_GROUPS else ""))
    print(f"Block permutation:             {BLOCK_PERMUTATION}"
          + ((" (combine)" if BLOCK_PERM_COMBINE else
              f" (task {BLOCK_PERM_TASK}: permutations {BLOCK_PERM_TASK * BLOCK_PERM_COUNT}"
              f"..{(BLOCK_PERM_TASK + 1) * BLOCK_PERM_COUNT - 1})")
             if BLOCK_PERMUTATION else ""))
    print(f"Score-selected electrode sets: {ELECTRODE_SETS_JSON or 'off'}"
          + (f" (sets: {ELECTRODE_SETS or 'all'})" if ELECTRODE_SETS_JSON else ""))
    print(f"Explained variance: {EXPLAINED_VARIANCE}")
    print(f"Balance method:     {BALANCE_METHOD}")
    print(f"Balance strata:     {BALANCE_STRATA}")
    print(f"Obs axs:            {OBS_AXS}")
    print(f"Chans axs:          {CHANS_AXS}")
    print(f"Time axs:           {TIME_AXS}")
    print("-" * 70)
    print("Decoding Parameters:")
    print(f"Classifier Model:   {CLF_MODEL_STR}")
    print(f"  CV Splits/Repeats: {N_SPLITS}/{N_REPEATS}")
    print(f"  Balance Method:    {BALANCE_METHOD}")
    print(f"  Explained Variance:{EXPLAINED_VARIANCE}")
    print(f"  Window/Step (samp):{WINDOW_SIZE}/{STEP_SIZE}")
    print(f"  Sampling Rate (Hz):{SAMPLING_RATE}")
    print("-" * 70)
    
    print("Perm Cluster Statistical Parameters:")
    print(f"  P-value Threshold: {P_THRESH_FOR_TIME_PERM_CLUSTER_STATS}")
    print(f"  P cluster: {P_CLUSTER}")
    print(f"  Stat Func: {STAT_FUNC_STR}")
    print(f"  Permutation Type: {PERMUTATION_TYPE}")
    # print(f"  Tails:             {CLUSTER_TAILS}")

    print(f" unit of analysis for stats (bootstrap, repeat, or fold): {UNIT_OF_ANALYSIS}")
    
    print("Percentile Statistical Parameters:")
    print(f"  Percentile: {PERCENTILE}")
    print(f"  Cluster Percentile: {CLUSTER_PERCENTILE}")
    print(f"  Cluster null: every shuffle trace held out once (leave-one-out)")
    print(f"  N Cluster Perms (A-vs-B t-test only): {N_CLUSTER_PERMS}")
    print("=" * 70)
    print("=" * 70)
    
    print("plotting params")
    print(f" single column figure: {SINGLE_COLUMN}")
    print(f" show legend: {SHOW_LEGEND}")
    print(f" run visualization debugging of first two PCs and decision boundary: {RUN_VISUALIZATION_DEBUG}")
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
