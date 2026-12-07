#!/usr/bin/env python
"""
Entrypoint for the coding-axes analysis (docs/analysis_plans.md, subspace plan
§3.1-3.4, §4 and §6: the coding axes and their cosine, the subspace test, the
trajectories and the block-split separations). Sets the parameters and calls coding_axes_dcc.main(). Wrapped by
sbatch_coding_axes_dcc.sh; the per-run choices come from submit_coding_axes_dcc.sh
as environment variables (EPOCHS_ROOT_FILE, DATA_SOURCE, WINDOWS_TMIN,
WINDOWS_TMAX, WINDOW_SIZE, STEP_SIZE, REMOVE_MEAN, REGRESS_RESPONSIVENESS,
RT_CONTROL, RT_MATCH_BINS,
ELECTRODES, ROIS, N_SPLITS,
N_PERM, N_NULL_SPLITS, N_BOOT, N_BLOCK_PERM, N_BLOCK_NULL_SPLITS, ALPHA, SEED, K_MAX,
TRAJ_AXES, EFFECT), and ANALYSIS for the follow-ups of followups_dcc.py
(N_JOBS, N_SWAP_PERM, N_SIM, DEC_REPEATS, DEC_PERM, SIM_REPEATS, DEC_FOLDS,
DEC_TRAIN, DEC_TEST, EXPLAINED_VARIANCE).
"""
import sys
import os
from types import SimpleNamespace
from datetime import datetime

# ---------------------------------------------------------------------------
# PATH SETUP (detect cluster vs local, mirror the other run_* scripts)
# ---------------------------------------------------------------------------
if os.path.exists("/hpc/home"):
    USER = os.environ.get('USER')
    sys.path.append(f"/hpc/home/{USER}/coganlab/{USER}/GlobalLocal/IEEG_Pipelines/")
    current_script_dir = os.path.dirname(os.path.abspath(__file__))
else:
    try:
        current_script_dir = os.path.dirname(os.path.abspath(__file__))
    except NameError:
        current_script_dir = os.getcwd()

project_root = os.path.abspath(os.path.join(current_script_dir, '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from dcc_scripts.subspace.coding_axes_dcc import main
from dcc_scripts.subspace.followups_dcc import ANALYSES as FOLLOWUPS
from src.analysis.config.subjects import resolve_subject_set


def _flag(name, default='0'):
    return os.environ.get(name, default) not in ('0', '', 'false', 'False')


# ---------------------------------------------------------------------------
# ANALYSIS PARAMETERS
# ---------------------------------------------------------------------------
LAB_ROOT = None                      # auto-resolved in main()
TASK = 'GlobalLocal'
ACC_TRIALS_ONLY = True

# SUBJECT_SET in the environment picks a set from src/analysis/config/subjects.py
SUBJECTS, SUBJECT_SET_SUFFIX = resolve_subject_set()

# --- data source: 'real' (epoched data) or 'synthetic' (validate pipeline) ---
DATA_SOURCE = os.environ.get('DATA_SOURCE', 'real')
SYNTHETIC_RHO = float(os.environ.get('SYNTHETIC_RHO', '0.4'))
SYNTHETIC_SFREQ = 256.0              # synthetic samples per second, as the real data

EPOCHS_ROOT_FILE = os.environ.get('EPOCHS_ROOT_FILE')
if DATA_SOURCE == 'real' and EPOCHS_ROOT_FILE is None:
    raise ValueError("EPOCHS_ROOT_FILE environment variable not set. "
                     "Set it via sbatch --export=ALL,EPOCHS_ROOT_FILE=... "
                     "(or run with DATA_SOURCE=synthetic to skip data loading).")

# --- the window grid -----------------------------------------------------------
# Sliding windows tile [WINDOWS_TMIN, WINDOWS_TMAX] s, relative to the event the
# epochs file is locked to (Stimulus_ or Response_). The A4
# cross-decoding uses 64-sample windows every 16 samples at 256 Hz (250 ms every
# 62.5 ms) starting from -1 s; WINDOWS_TMIN on that grid (a multiple of 62.5 ms)
# gives the same windows.
WINDOWS_TMIN = float(os.environ.get('WINDOWS_TMIN', '0.0'))
WINDOWS_TMAX = float(os.environ.get('WINDOWS_TMAX', '1.5'))
WINDOW_SIZE = int(os.environ.get('WINDOW_SIZE', '64'))     # samples per window
STEP_SIZE = int(os.environ.get('STEP_SIZE', '16'))         # samples between starts

# REMOVE_MEAN=1: subtract each participant's mean across its electrodes, per
# trial and window, before scoring (A4's remove_mean; the overall-activity
# control the plan says to run first, §3.3).
REMOVE_MEAN = _flag('REMOVE_MEAN')

# REGRESS_RESPONSIVENESS=1: the gain control. Regress each electrode's
# responsiveness (mean |HG|, the anatomy's covariate) out of every coding axis,
# within participant, before the cosines and the subspace test, on the real
# labels and every shuffle alike (`coding_axes.regress_out`). The trajectory and
# block steps are skipped (they build their own axes).
REGRESS_RESPONSIVENESS = _flag('REGRESS_RESPONSIVENESS')

# RT_CONTROL (§3.3), applied to the trials before scoring:
#   none   -- no control [default]
#   adjust -- regress each electrode's pooled within-cell HG~RT slope out of
#             every window (as RT_ADJUST_HG in the segregation run)
#   match  -- keep trials whose RT distributions match across the four
#             congruency x switch-type cells, per participant (A4's RT_MATCH=rt)
#   random -- match's control: as many trials per participant and cell, at random
# RT_MATCH_BINS: quantile RT bins per participant for match / random.
RT_CONTROL = os.environ.get('RT_CONTROL', 'none').strip().lower()
RT_MATCH_BINS = int(os.environ.get('RT_MATCH_BINS', '10'))
if RT_CONTROL not in ('none', 'adjust', 'match', 'random'):
    raise ValueError(f"RT_CONTROL must be none, adjust, match or random; got {RT_CONTROL!r}")

# EFFECT: which per-electrode scores the coding axes are built from.
#   main        -- congruency and switch-type main effects [default]
#   interaction -- their interactions with the proportions: LWPC (congruency x
#                  incProp, low - high) and LWPS (switch type x switchProp).
#                  Runs the cosines and the subspace test only; the trajectory
#                  and block steps are defined on the main-effect axes.
EFFECT = os.environ.get('EFFECT', 'main').strip().lower()
if EFFECT not in ('main', 'interaction'):
    raise ValueError(f"EFFECT must be main or interaction; got {EFFECT!r}")

# --- electrode selection ---
ELECTRODES = os.environ.get('ELECTRODES', 'all')            # 'all' or 'sig'
ROIS = os.environ.get('ROIS', 'lpfc')                       # config ROI names, or 'all'
from src.analysis.config.rois import select_rois
ROIS_DICT = select_rois(ROIS)

# --- splits, null, bootstrap ---
N_SPLITS = int(os.environ.get('N_SPLITS', '200'))           # split halves, real labels
N_PERM = int(os.environ.get('N_PERM', '1000'))              # shuffles per factor
# Split halves per shuffle. Defaults to N_SPLITS so each null draw averages as
# many splits as the real statistic; fewer would widen the null (decided 2026-11-29).
N_NULL_SPLITS = int(os.environ.get('N_NULL_SPLITS') or N_SPLITS)
N_BOOT = int(os.environ.get('N_BOOT', '2000'))              # bootstrap resamples
# BOOT_UNIT: what the bootstrap resamples. 'electrode' (default): electrodes
# within participant, the paper's main-text unit, as for the power traces and
# the anatomy; 'participant': whole participants (utils/resampling.py), wider
# intervals, kept for the supplement or a reviewer (decided 2026-11-13).
# Folders of electrode runs end '_bootelectrode'; participant runs have no
# suffix.
BOOT_UNIT = os.environ.get('BOOT_UNIT', 'electrode').strip().lower()
# The shuffled-blocks null of the §6 block contrasts and proportion changes
# (`coding_trajectories.block_null`): N_BLOCK_PERM draws of N_BLOCK_NULL_SPLITS
# halves each (default N_SPLITS, as for N_NULL_SPLITS); 0 skips it (each draw
# rescores the trajectory sums).
N_BLOCK_PERM = int(os.environ.get('N_BLOCK_PERM', '0'))
N_BLOCK_NULL_SPLITS = int(os.environ.get('N_BLOCK_NULL_SPLITS') or N_SPLITS)
ALPHA = float(os.environ.get('ALPHA', '0.05'))
SEED = int(os.environ.get('SEED', '0'))                     # every other seed derives from it

# --- subspace test (§3.4) ---
# K_MAX: subspace dimensions compared (k = 1..K_MAX) and tested for
# reproducibility; the primary k is the largest at which both variables'
# leading dimensions all beat their shuffle null. The plan reports k = 1-3.
K_MAX = int(os.environ.get('K_MAX', '3'))

# --- trajectories (§4) ---
# TRAJ_AXES: the windows (s) the trajectory axes c and s are averaged over,
# 'tmin:tmax' comma-separated, one figure each. The first is the main figure
# (0-1.5 s, the anatomy's window); the other two are the early-vs-late variant.
TRAJ_AXES = [tuple(float(v) for v in w.split(':'))
             for w in os.environ.get('TRAJ_AXES', '0.0:1.5,0.1:0.5,0.6:1.4').split(',')]

# --- output ---
# The follow-ups (docs/coding_axes.md §18-20, followups_dcc.py): with the same
# settings as a finished run they read its outputs and write into a subfolder
# of its directory. ANALYSIS=coding_axes (the default) is the run itself.
ANALYSIS = os.environ.get('ANALYSIS', 'coding_axes').strip().lower()
if ANALYSIS != 'coding_axes' and ANALYSIS not in FOLLOWUPS:
    raise ValueError(f"ANALYSIS must be coding_axes or one of {sorted(FOLLOWUPS)}; got {ANALYSIS!r}")
N_JOBS = int(os.environ.get('N_JOBS') or os.environ.get('SLURM_CPUS_PER_TASK') or 1)
N_SWAP_PERM = int(os.environ.get('N_SWAP_PERM', '1000'))    # identity-swap draws
N_SIM = int(os.environ.get('N_SIM', '0'))                   # single-code surrogates
DEC_REPEATS = int(os.environ.get('DEC_REPEATS', '20'))      # axis decoding: CV fold splits
DEC_PERM = int(os.environ.get('DEC_PERM', '1000'))          # its shuffles per variable
SIM_REPEATS = int(os.environ.get('SIM_REPEATS', '4'))       # fold splits per surrogate
DEC_FOLDS = int(os.environ.get('DEC_FOLDS', '5'))
DEC_TRAIN = int(os.environ.get('DEC_TRAIN', '25'))          # pseudo-trials per design cell
DEC_TEST = int(os.environ.get('DEC_TEST', '10'))
EXPLAINED_VARIANCE = float(os.environ.get('EXPLAINED_VARIANCE', '0.9'))

_tag = EPOCHS_ROOT_FILE if EPOCHS_ROOT_FILE else f'synthetic_rho{SYNTHETIC_RHO}'
_roi_tag = 'all_rois' if ROIS_DICT is None else '-'.join(ROIS_DICT)
SAVE_DIR = os.path.join(current_script_dir, 'results', _tag, 'coding_axes',
                        f'windows_{WINDOWS_TMIN}to{WINDOWS_TMAX}s_w{WINDOW_SIZE}s{STEP_SIZE}'
                        f'_{ELECTRODES}_{_roi_tag}_mean_diff'
                        f'_splits{N_SPLITS}_perm{N_PERM}x{N_NULL_SPLITS}_seed{SEED}'
                        + ('' if EFFECT == 'main' else f'_{EFFECT}')
                        + ('_remove_mean' if REMOVE_MEAN else '')
                        + ('_resp_regressed' if REGRESS_RESPONSIVENESS else '')
                        + {'none': '', 'adjust': '_rt_adjust'}.get(
                            RT_CONTROL, f'_rt_{RT_CONTROL}{RT_MATCH_BINS}')
                        # named unless it is the original 500 x 20, so earlier
                        # runs keep their folder names and a 1000-permutation
                        # rerun (2026-11-25) cannot overwrite a 500 one
                        + (f'_blocknull{N_BLOCK_PERM}x{N_BLOCK_NULL_SPLITS}'
                           if N_BLOCK_PERM and (N_BLOCK_PERM, N_BLOCK_NULL_SPLITS) != (500, 20)
                           else '')
                        # electrode runs only (earlier runs were participant runs)
                        + ('' if BOOT_UNIT == 'participant' else f'_boot{BOOT_UNIT}')
                        + SUBJECT_SET_SUFFIX)


def run_analysis():
    args = SimpleNamespace(
        timestamp=datetime.now().strftime("%Y%m%d_%H%M%S"),
        LAB_root=LAB_ROOT,
        subjects=SUBJECTS,
        task=TASK,
        acc_trials_only=ACC_TRIALS_ONLY,
        data_source=DATA_SOURCE,
        synthetic_rho=SYNTHETIC_RHO,
        synthetic_sfreq=SYNTHETIC_SFREQ,
        epochs_root_file=EPOCHS_ROOT_FILE,
        windows_tmin=WINDOWS_TMIN,
        windows_tmax=WINDOWS_TMAX,
        window_size=WINDOW_SIZE,
        step_size=STEP_SIZE,
        remove_mean=REMOVE_MEAN,
        regress_responsiveness=REGRESS_RESPONSIVENESS,
        rt_control=RT_CONTROL,
        rt_match_bins=RT_MATCH_BINS,
        electrodes=ELECTRODES,
        rois_dict=ROIS_DICT,
        n_splits=N_SPLITS,
        n_perm=N_PERM,
        n_null_splits=N_NULL_SPLITS,
        n_boot=N_BOOT,
        boot_unit=BOOT_UNIT,
        n_block_perm=N_BLOCK_PERM,
        n_block_null_splits=N_BLOCK_NULL_SPLITS,
        alpha=ALPHA,
        seed=SEED,
        k_max=K_MAX,
        traj_axes=TRAJ_AXES,
        effect=EFFECT,
        save_dir=SAVE_DIR,
        analysis=ANALYSIS,
        n_jobs=N_JOBS,
        n_swap_perm=N_SWAP_PERM,
        n_sim=N_SIM,
        dec_repeats=DEC_REPEATS,
        dec_perm=DEC_PERM,
        sim_repeats=SIM_REPEATS,
        dec_folds=DEC_FOLDS,
        dec_train=DEC_TRAIN,
        dec_test=DEC_TEST,
        explained_variance=EXPLAINED_VARIANCE,
    )

    print("=" * 70)
    print("CODING AXES, SUBSPACE TEST, TRAJECTORIES (subspace plan §3.1-3.4, §4)")
    print("=" * 70)
    print(f"Data source:      {DATA_SOURCE}" + (f" (rho={SYNTHETIC_RHO})" if DATA_SOURCE == 'synthetic' else ""))
    print(f"Subjects:         {SUBJECTS}")
    print(f"Epochs file:      {EPOCHS_ROOT_FILE}")
    print(f"Windows:          {WINDOW_SIZE} samples every {STEP_SIZE} over [{WINDOWS_TMIN}, {WINDOWS_TMAX}] s")
    print(f"Effect:           {EFFECT}")
    print(f"Remove mean:      {REMOVE_MEAN}")
    print(f"Regress resp.:    {REGRESS_RESPONSIVENESS}")
    print(f"RT control:       {RT_CONTROL}" + (f" ({RT_MATCH_BINS} bins)" if RT_CONTROL in ('match', 'random') else ""))
    print(f"Electrodes:       {ELECTRODES} | ROIs: {list(ROIS_DICT.keys()) if ROIS_DICT else 'all'}")
    print(f"n_splits:         {N_SPLITS} | null: {N_PERM} x {N_NULL_SPLITS} splits per factor")
    print(f"n_boot:           {N_BOOT} ({BOOT_UNIT}) | alpha: {ALPHA} | seed: {SEED}")
    print(f"block null:       {N_BLOCK_PERM} x {N_BLOCK_NULL_SPLITS} splits" if N_BLOCK_PERM
          else "block null:       off")
    print(f"Subspace k_max:   {K_MAX}")
    print(f"Trajectory axes:  {TRAJ_AXES} s")
    print(f"Save dir:         {SAVE_DIR}")
    print("=" * 70)

    if ANALYSIS != 'coding_axes':
        print(f"Follow-up:        {ANALYSIS} (n_jobs {N_JOBS}) into {SAVE_DIR}/")
    try:
        (main if ANALYSIS == 'coding_axes' else FOLLOWUPS[ANALYSIS])(args)
        print("\n✓ Analysis completed successfully!")
    except Exception as e:
        print(f"\n✗ Analysis failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    run_analysis()
