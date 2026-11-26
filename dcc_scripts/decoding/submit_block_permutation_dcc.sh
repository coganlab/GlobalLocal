#!/bin/bash
# Launcher: block-permutation test of each condition set's context comparison
# (LWPC: congruency decoded in the 25 % vs 75 % incongruent blocks; LWPS: switch
# type in the 25 % vs 75 % switch blocks). Per condition set, one SLURM array of
# BLOCK_PERM_N / BLOCK_PERM_COUNT tasks, each decoding BLOCK_PERM_COUNT
# permutations (task 0 also the real labels), then one combine job that writes
# the test once the array has finished.
#
#   bash submit_block_permutation_dcc.sh
#   CONDITIONS="stimulus_lwpc_block_balanced_conditions" BLOCK_PERM_N=2000 \
#       bash submit_block_permutation_dcc.sh
#   BLOCK_PERM_COMBINE_ONLY=1 bash submit_block_permutation_dcc.sh   # rerun the combine
#
# The decoding settings are run_decoding_dcc.py's, so they match the battery's
# figures (Fig 4: jobs 60508450 and 60508451). Docs: docs/decoding.md §2.5.

if [ -n "$CONDITIONS" ]; then
    read -r -a CONDITION_LIST <<< "$CONDITIONS"
else
    CONDITION_LIST=(
        stimulus_lwpc_block_balanced_conditions
        stimulus_lwps_block_balanced_conditions
    )
fi

# EPOCHS_ROOT_FILE from BASELINE=fixed|random (default fixed); an explicit
# EPOCHS_ROOT_FILE in the environment wins. See dcc_scripts/epochs_root.sh.
source "$(dirname "${BASH_SOURCE[0]}")/../epochs_root.sh"
# The ROIs and electrodes of the Fig 4 runs. The ROI order matters: each ROI's
# pseudo-trial seed is its position in the list, so this order reproduces the
# figures' accuracy traces exactly.
ROIS="${ROIS:-dlpfc,lpfc}"
ELECTRODES="${ELECTRODES:-sig}"
# Permutations in all, and per array task (5 cores). The 2026-11-17 smoke test
# (one task, two permutations, two ROIs) took 17 min including about 10 min
# of loading, and peaked at 31 GB.
BLOCK_PERM_N="${BLOCK_PERM_N:-1000}"   # the paper's permutation count (500 before 2026-11-25)
BLOCK_PERM_COUNT="${BLOCK_PERM_COUNT:-20}"
MEM="${MEM:-64G}"
TIME="${TIME:-24:00:00}"

if (( BLOCK_PERM_N % BLOCK_PERM_COUNT )); then
    echo "BLOCK_PERM_N ($BLOCK_PERM_N) must be a multiple of BLOCK_PERM_COUNT ($BLOCK_PERM_COUNT)" >&2
    exit 1
fi
LAST_TASK=$(( BLOCK_PERM_N / BLOCK_PERM_COUNT - 1 ))

# Exported rather than listed in --export, which splits on commas (ROIS has them).
export EPOCHS_ROOT_FILE ROIS ELECTRODES BLOCK_PERM_COUNT

echo "Block permutation: epochs=$EPOCHS_ROOT_FILE rois=$ROIS electrodes=$ELECTRODES"
echo "  $BLOCK_PERM_N permutations in tasks 0-$LAST_TASK of $BLOCK_PERM_COUNT, mem=$MEM"

mkdir -p out
for COND in "${CONDITION_LIST[@]}"; do
    DEPENDENCY=()
    if [ -z "$BLOCK_PERM_COMBINE_ONLY" ]; then
        ARRAY_ID=$(sbatch --parsable --array=0-"$LAST_TASK" --mem="$MEM" --time="$TIME" \
            --job-name="dec_blockperm_${COND}" \
            --export=ALL,CONDITION_NAME="$COND",BLOCK_PERMUTATION=true \
            sbatch_decoding_dcc.sh)
        echo "Submitted $COND permutations: array job $ARRAY_ID"
        # afterany: the combine runs even if a task failed, and reports the
        # missing permutations instead of never running
        DEPENDENCY=(--dependency=afterany:"$ARRAY_ID")
    fi
    COMBINE_ID=$(sbatch --parsable "${DEPENDENCY[@]}" -c 1 --mem=16G --time=2:00:00 \
        --job-name="dec_blockperm_combine_${COND}" \
        --export=ALL,CONDITION_NAME="$COND",BLOCK_PERMUTATION=true,BLOCK_PERM_COMBINE=true \
        sbatch_decoding_dcc.sh)
    echo "Submitted $COND combine: job $COMBINE_ID"
done
