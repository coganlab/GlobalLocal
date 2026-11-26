#!/bin/bash
# Figure 5 with the top LWPC and LWPS electrodes (fig5_top_sets.py) for the four
# anatomy runs: all and task-significant electrodes, in lPFC and DLPFC. One job
# per run (2 CPUs, 32 GB, minutes). Run from dcc_scripts/stats; extra arguments
# (e.g. --frac 0.1) are passed to every job.
# EPOCHS_ROOT_FILE from BASELINE=fixed|random (default fixed); an explicit
# EPOCHS_ROOT_FILE in the environment wins. See dcc_scripts/epochs_root.sh.
source "$(dirname "${BASH_SOURCE[0]}")/../epochs_root.sh"
RESULTS="$PWD/results/$EPOCHS_ROOT_FILE"

mkdir -p out
for ELECS in all sig; do
    for ROI in lpfc dlpfc; do
        sbatch --job-name="fig5_top_${ROI}_${ELECS}" sbatch_fig5_top_sets_dcc.sh \
            --anatomy-dir "$RESULTS/anatomy_a1_${ROI}_window_0.0to1.5s_${ELECS}/continuous" \
            --seg-dir "$RESULTS/segregation_results/window_0.0to1.5s_${ELECS}_${ROI}_proportion_cohens_d_fdr_bh_main_effects" \
            --brain "$@"
    done
done
