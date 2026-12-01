#!/bin/bash
# Submit the coding-axes analysis (docs/analysis_plans.md, subspace plan §3.1-3.4, §4):
# per-electrode congruency and switch-type effects in every A4 decoding window on
# shared split halves, the cosine between them, its ceiling, shuffle null and
# participant bootstrap; the subspace test (principal angles, alignment index);
# the condition trajectories; and the figures. Run from dcc_scripts/subspace/.
#
# Usage:
#   bash submit_coding_axes_dcc.sh                         # real data
#   REMOVE_MEAN=1 bash submit_coding_axes_dcc.sh           # overall-activity control (§3.3)
#   REGRESS_RESPONSIVENESS=1 bash submit_coding_axes_dcc.sh  # gain control: responsiveness regressed out of the axes
#   ROIS=occ bash submit_coding_axes_dcc.sh                # region control (§3.3)
#   EFFECT=interaction bash submit_coding_axes_all.sh      # the same on LWPC / LWPS scores
#   RT_CONTROL=match bash submit_coding_axes_dcc.sh        # RT control (§3.3): adjust | match | random
#   bash submit_coding_axes_all.sh                         # the main run and every control
#   DATA_SOURCE=synthetic N_SPLITS=20 N_PERM=50 N_BOOT=200 bash submit_coding_axes_dcc.sh  # dry run
#
# Response-locked (0 s = the response; windows and trajectory axes must move too):
#   EPOCHS_ROOT_FILE=Response_-1.0to1.5sec_decFactor_8_..._zmax_20 WINDOWS_TMIN=-1.0 \
#       TRAJ_AXES=-1.0:0.0,-1.0:-0.5,-0.5:0.0 bash submit_coding_axes_all.sh

# ---------------------------------------------------------------------------
# Epochs file (high-gamma, rescaled). Match one you actually have on disk.
# ---------------------------------------------------------------------------
# EPOCHS_ROOT_FILE from BASELINE=fixed|random (default fixed); an explicit
# EPOCHS_ROOT_FILE in the environment wins. See dcc_scripts/epochs_root.sh.
source "$(dirname "${BASH_SOURCE[0]}")/../epochs_root.sh"

# Data source: 'real' loads epoched data; 'synthetic' validates the pipeline.
DATA_SOURCE=${DATA_SOURCE:-real}

# ---------------------------------------------------------------------------
# Window grid: WINDOW_SIZE-sample windows every STEP_SIZE samples tiling
# [WINDOWS_TMIN, WINDOWS_TMAX] s. 64 / 16 at 256 Hz from 0 s are the A4 windows.
# ---------------------------------------------------------------------------
WINDOWS_TMIN=${WINDOWS_TMIN:-0.0}
WINDOWS_TMAX=${WINDOWS_TMAX:-1.5}
WINDOW_SIZE=${WINDOW_SIZE:-64}
STEP_SIZE=${STEP_SIZE:-16}

EFFECT=${EFFECT:-main}                        # main | interaction (LWPC, LWPS)
REMOVE_MEAN=${REMOVE_MEAN:-0}                 # 1 = A4's remove_mean control
REGRESS_RESPONSIVENESS=${REGRESS_RESPONSIVENESS:-0}  # 1 = responsiveness regressed out of the axes (gain control)
RT_CONTROL=${RT_CONTROL:-adjust}                # none | adjust | match | random
RT_MATCH_BINS=${RT_MATCH_BINS:-10}            # quantile RT bins (match / random)
ELECTRODES=${ELECTRODES:-all}                 # 'all' or 'sig'
# sbatch --export splits on commas, so a comma-containing ROIS reaches the job
# through `export` + --export=ALL instead (as in the segregation submit script).
export ROIS=${ROIS:-lpfc_no_insula}

N_SPLITS=${N_SPLITS:-200}                     # split halves, real labels
N_PERM=${N_PERM:-1000}                        # shuffles per factor
N_NULL_SPLITS=${N_NULL_SPLITS:-$N_SPLITS}     # split halves per shuffle; as many as the real labels
N_BOOT=${N_BOOT:-2000}                        # bootstrap resamples
BOOT_UNIT=${BOOT_UNIT:-electrode}             # electrode (within participant; main text) | participant (reviewer version)
N_BLOCK_PERM=${N_BLOCK_PERM:-0}               # shuffled-blocks null of the §6 contrasts; 0 = off
N_BLOCK_NULL_SPLITS=${N_BLOCK_NULL_SPLITS:-$N_SPLITS}  # split halves per block shuffle; as many as the real labels
ALPHA=${ALPHA:-0.05}
SEED=${SEED:-0}

K_MAX=${K_MAX:-3}                             # subspace dimensions compared / tested
# Trajectory axis windows (s), 'tmin:tmax'; the first is the main figure. Holds
# commas, so it reaches the job through `export` + --export=ALL, as ROIS does.
export TRAJ_AXES=${TRAJ_AXES:-0.0:1.5,0.1:0.5,0.6:1.4}
mkdir -p out

echo "Submitting coding axes (effect=$EFFECT, source=$DATA_SOURCE, windows=[$WINDOWS_TMIN,$WINDOWS_TMAX]s w$WINDOW_SIZE s$STEP_SIZE, remove_mean=$REMOVE_MEAN, regress_responsiveness=$REGRESS_RESPONSIVENESS, rt_control=$RT_CONTROL, rois=$ROIS, splits=$N_SPLITS, perm=${N_PERM}x$N_NULL_SPLITS, boot=${N_BOOT}x$BOOT_UNIT, seed=$SEED, k_max=$K_MAX, traj_axes=$TRAJ_AXES)"
sbatch --job-name="coding_axes_${DATA_SOURCE}" \
    --export=ALL,EFFECT="$EFFECT",EPOCHS_ROOT_FILE="$EPOCHS_ROOT_FILE",DATA_SOURCE="$DATA_SOURCE",WINDOWS_TMIN="$WINDOWS_TMIN",WINDOWS_TMAX="$WINDOWS_TMAX",WINDOW_SIZE="$WINDOW_SIZE",STEP_SIZE="$STEP_SIZE",REMOVE_MEAN="$REMOVE_MEAN",REGRESS_RESPONSIVENESS="$REGRESS_RESPONSIVENESS",RT_CONTROL="$RT_CONTROL",RT_MATCH_BINS="$RT_MATCH_BINS",ELECTRODES="$ELECTRODES",N_SPLITS="$N_SPLITS",N_PERM="$N_PERM",N_NULL_SPLITS="$N_NULL_SPLITS",N_BOOT="$N_BOOT",BOOT_UNIT="$BOOT_UNIT",N_BLOCK_PERM="$N_BLOCK_PERM",N_BLOCK_NULL_SPLITS="$N_BLOCK_NULL_SPLITS",ALPHA="$ALPHA",SEED="$SEED",K_MAX="$K_MAX" \
    sbatch_coding_axes_dcc.sh
