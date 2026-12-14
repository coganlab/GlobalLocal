#!/bin/bash
# The robustness checks of the adaptation-direction result (docs/coding_axes.md
# §19; 2026-12-14), on both electrode sets:
#
#   1. direction_recovery on the paper runs: LWPS changes planted along each
#      reference direction into the real noise, each sized so its recovered
#      length matches the observed change (followups_dcc.run_direction_recovery),
#      RECOVERY_SIMS per direction after a calibration pilot.
#   2. the RT control: the coding-axes run with RT_CONTROL=adjust and the block
#      null, then adaptation_direction on it (needs the run: afterok).
#
# Run from dcc_scripts/subspace:   bash submit_direction_checks.sh
#                     only one:      CHECKS=recovery bash submit_direction_checks.sh
# The settings are the paper run's (submit_coding_axes_followups.sh); only
# ELECTRODES / SIG_TRIALS (and RT_CONTROL for 2) change.

cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1
mkdir -p out

export SUBJECT_SET=good DATA_SOURCE=real EFFECT=main REMOVE_MEAN=0 REGRESS_RESPONSIVENESS=0
export ROIS=lpfc_no_insula
export N_SPLITS=200 N_PERM=1000 N_NULL_SPLITS=200 N_BOOT=2000 BOOT_UNIT=electrode
export N_BLOCK_PERM=1000 N_BLOCK_NULL_SPLITS=200 ALPHA=0.05 SEED=0
export WINDOWS_TMIN=0.0 WINDOWS_TMAX=1.5 WINDOW_SIZE=64 STEP_SIZE=16 K_MAX=3
export TRAJ_AXES=0.0:1.5,0.1:0.5,0.6:1.4
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
RECOVERY_SIMS=${RECOVERY_SIMS:-100}
CHECKS=${CHECKS:-"recovery rt"}

# electrode set -> the trials its significance test used (paper: all lPFC on
# all trials, task-responsive on correct trials)
for SET in all:all sig:correct; do
    export ELECTRODES=${SET%%:*} SIG_TRIALS=${SET##*:}
    unset EPOCHS_ROOT_FILE
    source ../epochs_root.sh

    # 1. planted-change recovery on the paper run
    [[ $CHECKS == *recovery* ]] && RT_CONTROL=none ANALYSIS=direction_recovery N_SIM=$RECOVERY_SIMS \
        sbatch --job-name="direction_recovery_$ELECTRODES" -c 32 --mem=128G \
        --export=ALL sbatch_coding_axes_dcc.sh

    # 2. RT-adjusted run with the block null, then the direction on it
    [[ $CHECKS == *rt* ]] || continue
    RUN=$(RT_CONTROL=adjust ANALYSIS=coding_axes N_SIM=0 \
        sbatch --parsable --job-name="coding_axes_rt_adjust_$ELECTRODES" -c 8 --mem=64G \
        --export=ALL sbatch_coding_axes_dcc.sh)
    RT_CONTROL=adjust ANALYSIS=adaptation_direction N_SIM=0 \
        sbatch --dependency=afterok:$RUN --job-name="direction_rt_adjust_$ELECTRODES" \
        -c 8 --mem=64G --export=ALL sbatch_coding_axes_dcc.sh
done
