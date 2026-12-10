#!/bin/bash
# Rerun the paper's analyses on one participant set from
# src/analysis/config/subjects.py:
#   F3       power traces: windowed ANOVA on the block-balanced sets, task-responsive lPFC
#   F4, S5b  within-block decoding on the block-balanced sets, task-responsive electrodes,
#            and the block-permutation test of the LWPC / LWPS context comparisons
#   F5 a-c   all-lPFC segregation scores -> continuous anatomy with the §15/16/19 follow-ups
#   F5 d-e   coding axes (all lPFC; the main run with the block null) with the S5 controls (remove_mean,
#            rt_adjust, RT-matched vs random subsets over five seeds)
# Settings are the ones the paper's all24 runs recorded. Every run writes to a
# folder ending in _subjects-<set>, so the all24 results are left alone.
# LPFC names the lPFC definition in src/analysis/config/rois.py that every run
# uses; outputs carry that name, so runs on different definitions sit side by side.
#
# SIG_RUNS_ONLY=1 submits only the runs on task-responsive electrodes (F3, the
# electrode-level ANOVA, F4 and its block permutation, the task-responsive
# segregation), for rerunning after the task-responsive test changes, e.g.
# SIG_TRIALS=correct (src/analysis/config/epochs.py). The all-lPFC runs (F5 a-e)
# do not read that test, so their results would not change.
#
# Usage, with the ieeg env active (sbatch hands the job this shell's conda):
#   SUBJECT_SET=good bash dcc_scripts/submit_subject_set_rerun.sh
#   SUBJECT_SET=good LPFC=lpfc bash dcc_scripts/submit_subject_set_rerun.sh   # with the insular sulci
#   BASELINE=random SUBJECT_SET=good bash dcc_scripts/submit_subject_set_rerun.sh   # random-window baseline
#   SIG_TRIALS=correct SIG_RUNS_ONLY=1 SUBJECT_SET=good bash dcc_scripts/submit_subject_set_rerun.sh
#
# Submits: power 6 + electrode-level ANOVA 4, decoding 4 + block permutation
# (2 arrays of 25 tasks, 2 combines), segregation 3 + 2 on task-responsive
# electrodes, anatomy 1 (held until the first three segregation jobs succeed),
# coding axes 13. The log, with the git
# commit and every job id, goes to dcc_scripts/out/.
set -eo pipefail
command -v conda >/dev/null || { echo "Activate the ieeg conda env first." >&2; exit 1; }

export SUBJECT_SET=${SUBJECT_SET:-good}
LPFC=${LPFC:-lpfc_no_insula}
SIG_RUNS_ONLY=${SIG_RUNS_ONLY:-0}
# True unless SIG_RUNS_ONLY=1: guards the runs on all lPFC electrodes.
all_lpfc_runs() { [ "$SIG_RUNS_ONLY" != 1 ]; }
# The epochs every run reads (and the results folder each writes under), from
# BASELINE=fixed|random (default fixed); an explicit EPOCHS_ROOT_FILE in the
# environment wins. See dcc_scripts/epochs_root.sh.
source "$(dirname "${BASH_SOURCE[0]}")/epochs_root.sh"
DCC="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$DCC/out"
LOG="$DCC/out/subject_set_rerun_${SUBJECT_SET}_${LPFC}_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
echo "SUBJECT_SET=$SUBJECT_SET  LPFC=$LPFC  SIG_RUNS_ONLY=$SIG_RUNS_ONLY  EPOCHS_ROOT_FILE=$EPOCHS_ROOT_FILE  commit=$(git -C "$DCC" rev-parse HEAD)  (uncommitted changes: $(git -C "$DCC" status --porcelain | wc -l))"

# Run one submit script, echo its output, and set LAST_IDS to the job ids it printed.
submit() {
    local out
    out=$("$@")
    echo "$out"
    # `|| true`: a launcher that prints its ids another way (the block
    # permutation's "array job N") leaves grep empty, which under pipefail
    # would otherwise end this script before the remaining sections submit.
    LAST_IDS=$(grep -o 'Submitted batch job [0-9]*' <<< "$out" | awk '{print $4}' | paste -sd: || true)
}

echo "=== F3 power traces"
# One pooled 2 x 2 run per term (the paper's design, `PAPER_DESIGN` in
# vis/paper_panels.py). Each set has its own conditions object and writes
# under its own label, so the four can run at once.
cd "$DCC/power"
submit env CONDITIONS="stimulus_congruency_conditions stimulus_switch_type_conditions stimulus_lwpc_conditions stimulus_lwps_conditions stimulus_congruency_by_switch_proportion_conditions stimulus_switch_type_by_incongruent_proportion_conditions" \
    ELECTRODES=sig ROIS="$LPFC" bash submit_specific_conditions_power_traces_dcc.sh

echo "=== electrode-level ANOVA: which task-responsive lPFC electrodes carry each effect"
# One within-electrode windowed ANOVA per electrode, BH-FDR across the ROI's
# electrodes; writes sig_electrodes_<effect>.json under anova_within_electrode<suffix>/.
submit env CONDITIONS="stimulus_congruency_conditions stimulus_switch_type_conditions stimulus_lwpc_conditions stimulus_lwps_conditions" \
    ANOVA_UNIT=electrode ELECTRODES=sig ROIS="$LPFC" bash submit_specific_conditions_power_traces_dcc.sh

echo "=== F4 decoding (and the S5b cross-effects)"
# ROIS is required here: without it run_decoding_dcc.py falls back to its own
# hard-coded ROIS_DICT (dlpfc, the original lpfc, occ) and ignores LPFC.
cd "$DCC/decoding"
submit env CONDITIONS="stimulus_lwpc_block_balanced_conditions stimulus_lwps_block_balanced_conditions stimulus_congruency_by_switch_prop_block_balanced_conditions stimulus_switch_type_by_inc_prop_block_balanced_conditions" \
    ELECTRODES=sig ROIS="$LPFC" FEATURE_MODE=channels_x_time bash submit_specific_conditions_decoding_dcc.sh
# The F4 context comparisons' block-permutation test (docs/decoding.md §2.5),
# which the paper reports; 25 array tasks plus a combine per set.
submit env ELECTRODES=sig ROIS="$LPFC" bash submit_block_permutation_dcc.sh

cd "$DCC/stats"
# ELECTRODES=all: the launcher's own default is sig; the task-responsive runs
# further down override it.
seg_env=(env ROIS="$LPFC" ELECTRODES=all MAIN_EFFECTS=1 RT_ADJUST_HG=0 SHARED_SPLIT=0 EFFECT_MEASURE=cohens_d N_SPLITS=200)
# SHARED_SPLIT=1: one trial split per participant, shared by all its electrodes,
# so the overlap test's cross-electrode statistics (within-participant centring,
# the permutation null, reliabilities) never mix halves that share trials
# (decided 2026-11-29). Its folder ends in _shared_split, which the anatomy job
# reads. The scatter-only runs below ignore SHARED_SPLIT, and the
# task-responsive runs' labels do not depend on the split, so they keep 0 and
# their folders (which other scripts read by name) stay the same.
if all_lpfc_runs; then
    echo "=== F5 a-c segregation scores, then anatomy"
    submit "${seg_env[@]}" SHARED_SPLIT=1 SCATTER_ONLY=0 bash submit_stability_flexibility_segregation_dcc.sh
    seg_ids=$LAST_IDS
    # The two long tables with trial ids that the §19 follow-ups read.
    submit "${seg_env[@]}" SCATTER_ONLY=1 SCATTER_N_SPLITS=0 bash submit_stability_flexibility_segregation_dcc.sh
    seg_ids=$seg_ids:$LAST_IDS
    submit "${seg_env[@]}" SCATTER_ONLY=1 SCATTER_N_SPLITS=200 RT_ADJUST_HG=1 bash submit_stability_flexibility_segregation_dcc.sh
    seg_ids=$seg_ids:$LAST_IDS
    submit env DEPENDENCY="afterok:$seg_ids" ROI="$LPFC" ELECTRODES=all ARM=continuous \
        ANAT_LEVEL=destrieux N_PERM=10000 bash submit_stability_flexibility_anatomy_dcc.sh
fi

echo "=== segregation on task-responsive lPFC electrodes only"
# Per-electrode labels with BH-FDR over the task-responsive electrodes (the
# electrode-level ANOVA's set): LWPC/LWPS (proportion), and congruency/switch
# type main effects (condition).
submit "${seg_env[@]}" ELECTRODES=sig SCATTER_ONLY=0 bash submit_stability_flexibility_segregation_dcc.sh
# The task-responsive overlap test the Results quote (paper_draft §3.4), on
# shared trial splits like the all-lPFC one (added 2026-12-08; the 11-29 run was
# submitted by hand).
submit "${seg_env[@]}" ELECTRODES=sig SHARED_SPLIT=1 SCATTER_ONLY=0 bash submit_stability_flexibility_segregation_dcc.sh
submit "${seg_env[@]}" ELECTRODES=sig CONTRAST_MODE=condition MAIN_EFFECTS=0 SCATTER_ONLY=0 \
    bash submit_stability_flexibility_segregation_dcc.sh

all_lpfc_runs || { echo "Log: $LOG"; exit 0; }
echo "=== F5 d-e coding axes and the S5 controls"
cd "$DCC/subspace"
coding_axes() {
    submit env ROIS="$LPFC" ELECTRODES=all EFFECT=main REMOVE_MEAN=0 REGRESS_RESPONSIVENESS=0 \
        RT_CONTROL=none SEED=0 "$@" bash submit_coding_axes_dcc.sh
}
# The paper run (docs/coding_axes.md §5), with the shuffled-blocks null of the
# block contrasts (F5e). Every run's nulls use as many splits as its real
# labels (the launcher's default since 2026-11-29), controls included.
coding_axes N_BLOCK_PERM=1000
coding_axes REMOVE_MEAN=1
coding_axes REGRESS_RESPONSIVENESS=1                 # gain control (added 2026-11-28)
coding_axes RT_CONTROL=adjust
for seed in 0 1 2 3 4; do
    coding_axes RT_CONTROL=match SEED=$seed
    coding_axes RT_CONTROL=random SEED=$seed
done

echo "Log: $LOG"
