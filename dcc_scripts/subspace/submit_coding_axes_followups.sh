#!/bin/bash
# Submit the follow-ups to the paper's coding-axes run (docs/coding_axes.md
# §18-20; followups_dcc.py). Each reads that run's saved outputs and writes into
# a subfolder of its directory, so the settings below must be the run's own
# (they rebuild its directory name; README of §2 lists the paper run).
#
# Run from dcc_scripts/subspace:
#     bash submit_coding_axes_followups.sh                 # all three
#     ANALYSES="swap_test" bash submit_coding_axes_followups.sh
#
# Jobs: swap_test (32 cores, 500 single-code surrogates), adaptation_direction
# (8 cores), axis_decoding (32 cores; 20 CV repeats, 1000 shuffles per
# variable, 100 single-code surrogates).

source "$(dirname "${BASH_SOURCE[0]}")/../epochs_root.sh"

# the paper run (coding_axes.md §2): all lPFC without the insula, good set
export SUBJECT_SET=${SUBJECT_SET:-good}
export DATA_SOURCE=real EFFECT=main REMOVE_MEAN=0 REGRESS_RESPONSIVENESS=0
export RT_CONTROL=${RT_CONTROL:-none} ELECTRODES=${ELECTRODES:-all} ROIS=${ROIS:-lpfc_no_insula}
export N_SPLITS=200 N_PERM=1000 N_NULL_SPLITS=200 N_BOOT=2000 BOOT_UNIT=electrode
export N_BLOCK_PERM=1000 N_BLOCK_NULL_SPLITS=200 ALPHA=0.05 SEED=${SEED:-0}
export WINDOWS_TMIN=0.0 WINDOWS_TMAX=1.5 WINDOW_SIZE=64 STEP_SIZE=16 K_MAX=3
export TRAJ_AXES=0.0:1.5,0.1:0.5,0.6:1.4

# follow-up settings
export N_SWAP_PERM=${N_SWAP_PERM:-1000}
export DEC_REPEATS=${DEC_REPEATS:-20} DEC_PERM=${DEC_PERM:-1000} SIM_REPEATS=${SIM_REPEATS:-4}
export DEC_FOLDS=5 DEC_TRAIN=25 DEC_TEST=10 EXPLAINED_VARIANCE=0.9
# one BLAS thread per worker: the parallelism is over draws
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

ANALYSES=${ANALYSES:-"swap_test adaptation_direction axis_decoding"}
mkdir -p out
for A in $ANALYSES; do
    case $A in
        swap_test)            CORES=32; MEM=128G; SIMS=${SWAP_SIMS:-500} ;;
        adaptation_direction) CORES=8;  MEM=64G;  SIMS=0 ;;
        direction_recovery)   CORES=32; MEM=128G; SIMS=${RECOVERY_SIMS:-100} ;;   # needs adaptation_direction
        axis_decoding)        CORES=32; MEM=128G; SIMS=${DECODING_SIMS:-100} ;;
        *) echo "unknown analysis $A"; exit 1 ;;
    esac
    echo "Submitting $A ($CORES cores, $MEM, N_SIM=$SIMS) on $EPOCHS_ROOT_FILE"
    ANALYSIS=$A N_SIM=$SIMS sbatch --job-name="coding_axes_$A" -c "$CORES" --mem="$MEM" \
        --export=ALL sbatch_coding_axes_dcc.sh
done
