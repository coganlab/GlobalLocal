#!/bin/bash
# The supplement and reviewer runs on one participant set from
# src/analysis/config/subjects.py, after submit_subject_set_rerun.sh has done
# the main-text runs (F3-F5 and the stimulus-locked coding axes):
#   S-F2   window-mean decoding of sig / nonsig / all lPFC and DLPFC: matched-count
#          bars with membership permutations, and the electrode-count curves
#   S-F3   power traces, task-responsive DLPFC
#   S-F4   within-block decoding on all lPFC electrodes
#   S-F5   DLPFC segregation scores -> continuous anatomy
#   S-F6   coding axes response-locked (main, remove_mean, rt_adjust, RT-matched
#          vs random seed 0) and occipital (both frames), with the
#          shuffled-blocks null on the main and control runs
#   reviewers  Figure 5 with the top 20 % LWPC / LWPS electrodes (lPFC now,
#          DLPFC after its anatomy); the every-trial score selection, whose
#          power traces are submitted when it finishes (see the end)
# Settings are the all24 runs' recorded ones. Every run writes to a folder
# ending in _subjects-<set>.
# LPFC names the lPFC definition in src/analysis/config/rois.py (outputs carry
# the name). LPFC_RUNS_ONLY=1 skips the DLPFC- and occipital-only runs (S-F3,
# S-F5, the DLPFC Figure 5, occipital coding axes), whose electrodes do not
# depend on the lPFC definition, for rerunning after that definition changes.
# SIG_RUNS_ONLY=1 submits only the runs whose electrodes come from the
# task-responsive test (S-F2 and S-F3), for rerunning after that test changes,
# e.g. SIG_TRIALS=correct (src/analysis/config/epochs.py).
#
# Usage, with the ieeg env active:
#   SUBJECT_SET=good bash dcc_scripts/submit_subject_set_supplement.sh
#   SIG_TRIALS=correct SIG_RUNS_ONLY=1 SUBJECT_SET=good bash dcc_scripts/submit_subject_set_supplement.sh
#   SUBJECT_SET=good LPFC_RUNS_ONLY=1 bash dcc_scripts/submit_subject_set_supplement.sh
set -eo pipefail
command -v conda >/dev/null || { echo "Activate the ieeg conda env first." >&2; exit 1; }

export SUBJECT_SET=${SUBJECT_SET:-good}
LPFC=${LPFC:-lpfc_no_insula}
LPFC_RUNS_ONLY=${LPFC_RUNS_ONLY:-0}
SIG_RUNS_ONLY=${SIG_RUNS_ONLY:-0}
# True unless LPFC_RUNS_ONLY=1: guards the runs that do not involve lPFC.
non_lpfc_runs() { [ "$LPFC_RUNS_ONLY" != 1 ]; }
DCC="$(cd "$(dirname "$0")" && pwd)"
# The output-folder suffix of this set ('' for the default), from the config itself.
SUFFIX=$(cd "$DCC/.." && python -c "from src.analysis.config.subjects import resolve_subject_set as r; print(r()[1])")
# The stimulus-locked epochs every run reads; set EPOCHS_ROOT_FILE to rerun on others.
# EPOCHS_ROOT_FILE from BASELINE=fixed|random (default fixed); an explicit
# EPOCHS_ROOT_FILE in the environment wins. See dcc_scripts/epochs_root.sh.
source "$(dirname "${BASH_SOURCE[0]}")/epochs_root.sh"
EPOCHS=$EPOCHS_ROOT_FILE
EPOCHS_RESP=${EPOCHS/Stimulus_/Response_}
mkdir -p "$DCC/out"
LOG="$DCC/out/subject_set_supplement_${SUBJECT_SET}_${LPFC}_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
echo "SUBJECT_SET=$SUBJECT_SET (suffix '$SUFFIX')  LPFC=$LPFC  LPFC_RUNS_ONLY=$LPFC_RUNS_ONLY  EPOCHS_ROOT_FILE=$EPOCHS  commit=$(git -C "$DCC" rev-parse HEAD)  (uncommitted changes: $(git -C "$DCC" status --porcelain | wc -l))"

# Run one submit script, echo its output, and set LAST_IDS to the job ids it printed.
submit() {
    local out
    out=$("$@")
    echo "$out"
    # `|| true`: a launcher that prints no id this way must not end the script
    # under pipefail before the remaining sections submit.
    LAST_IDS=$(grep -oE 'Submitted batch job [0-9]+|^[0-9]+$' <<< "$out" | grep -oE '[0-9]+' | paste -sd: || true)
}

echo "=== S-F2 window-mean decoding: matched bars, then the electrode-count curves"
cd "$DCC/decoding"
# Electrodes are matched within each ROI, so the ROIs can run together or apart.
wm_rois=$LPFC
non_lpfc_runs && wm_rois=$LPFC,dlpfc
submit env ROIS="$wm_rois" WINDOW_MEAN_MATCH_ELECTRODES=true WINDOW_MEAN_N_PERM=1000 \
    bash submit_window_mean_groups_dcc.sh
submit env ROIS="$wm_rois" WINDOW_MEAN_MATCH_ELECTRODES=false WINDOW_MEAN_N_PERM=0 \
    bash submit_window_mean_groups_dcc.sh

if non_lpfc_runs; then
    echo "=== S-F3 power traces, task-responsive DLPFC"
    cd "$DCC/power"
    submit env CONDITIONS="stimulus_lwpc_block_balanced_conditions stimulus_lwps_block_balanced_conditions" \
        ELECTRODES=sig ROIS=dlpfc bash submit_specific_conditions_power_traces_dcc.sh
fi
# Everything below runs on all of a ROI's electrodes.
[ "$SIG_RUNS_ONLY" = 1 ] && { echo "Log: $LOG"; exit 0; }

echo "=== S-F4 within-block decoding, all lPFC electrodes"
# ROIS is required: without it run_decoding_dcc.py uses its own hard-coded ROIS_DICT.
cd "$DCC/decoding"
submit env CONDITIONS="stimulus_lwpc_block_balanced_conditions stimulus_lwps_block_balanced_conditions" \
    ELECTRODES=all ROIS="$LPFC" FEATURE_MODE=channels_x_time bash submit_specific_conditions_decoding_dcc.sh

fig5_rois=$LPFC
if non_lpfc_runs; then
    echo "=== S-F5 DLPFC segregation scores, then anatomy"
    cd "$DCC/stats"
    # ELECTRODES=all: the launcher's own default is sig.
    seg_env=(env ROIS=dlpfc ELECTRODES=all MAIN_EFFECTS=1 RT_ADJUST_HG=0 SHARED_SPLIT=0 EFFECT_MEASURE=cohens_d N_SPLITS=200)
    # One trial split per participant for the full run, as in submit_subject_set_rerun.sh.
    submit "${seg_env[@]}" SHARED_SPLIT=1 SCATTER_ONLY=0 bash submit_stability_flexibility_segregation_dcc.sh
    seg_ids=$LAST_IDS
    submit "${seg_env[@]}" SCATTER_ONLY=1 SCATTER_N_SPLITS=0 bash submit_stability_flexibility_segregation_dcc.sh
    seg_ids=$seg_ids:$LAST_IDS
    submit "${seg_env[@]}" SCATTER_ONLY=1 SCATTER_N_SPLITS=200 RT_ADJUST_HG=1 bash submit_stability_flexibility_segregation_dcc.sh
    seg_ids=$seg_ids:$LAST_IDS
    submit env DEPENDENCY="afterok:$seg_ids" ROI=dlpfc ELECTRODES=all ARM=continuous \
        ANAT_LEVEL=destrieux N_PERM=10000 bash submit_stability_flexibility_anatomy_dcc.sh
    dlpfc_anatomy_id=$LAST_IDS
    fig5_rois="$LPFC dlpfc"
fi

echo "=== reviewers: Figure 5 with the top 20 % LWPC and LWPS electrodes"
# Reads the lPFC anatomy that submit_subject_set_rerun.sh writes. If that anatomy
# job is still queued, give its id as LPFC_ANATOMY_JOB and this one waits for it.
RES="$DCC/stats/results/$EPOCHS"
cd "$DCC/stats"
for ROI in $fig5_rois; do
    dep=()
    [ "$ROI" = dlpfc ] && dep=(--dependency="afterok:$dlpfc_anatomy_id")
    [ "$ROI" = "$LPFC" ] && [ -n "${LPFC_ANATOMY_JOB:-}" ] && dep=(--dependency="afterok:$LPFC_ANATOMY_JOB")
    submit sbatch "${dep[@]}" --job-name="fig5_top_${ROI}_all${SUFFIX}" sbatch_fig5_top_sets_dcc.sh \
        --anatomy-dir "$RES/anatomy_a1_${ROI}_window_0.0to1.5s_all_shared_split${SUFFIX}/continuous" \
        --seg-dir "$RES/segregation_results/window_0.0to1.5s_all_${ROI}_proportion_cohens_d_fdr_bh_main_effects_shared_split${SUFFIX}" \
        --brain
done

echo "=== S-F6 coding axes: response-locked and occipital"
cd "$DCC/subspace"
coding_axes() {
    submit env ROIS="$LPFC" ELECTRODES=all EFFECT=main REMOVE_MEAN=0 RT_CONTROL=none SEED=0 \
        "$@" bash submit_coding_axes_dcc.sh
}
resp=(EPOCHS_ROOT_FILE="$EPOCHS_RESP" WINDOWS_TMIN=-1.0 TRAJ_AXES=-1.0:0.0,-1.0:-0.5,-0.5:0.0)
coding_axes "${resp[@]}" N_BLOCK_PERM=1000
coding_axes "${resp[@]}" N_BLOCK_PERM=1000 REMOVE_MEAN=1
coding_axes "${resp[@]}" N_BLOCK_PERM=1000 RT_CONTROL=adjust
coding_axes "${resp[@]}" RT_CONTROL=match
coding_axes "${resp[@]}" RT_CONTROL=random
if non_lpfc_runs; then
    coding_axes ROIS=occ
    coding_axes "${resp[@]}" ROIS=occ
fi

echo "=== reviewers: every-trial score selection (its power traces follow; see below)"
cd "$DCC/decoding"
submit sbatch --parsable sbatch_score_electrode_selection_dcc.sh --rois "$LPFC" --frac-select 1
echo "SELECTION_JOB=$LAST_IDS"
echo "SELECTION_JSON=$DCC/decoding/figs/$EPOCHS/score_selections/${LPFC}_all_sel1_top0.2_positive_0to1.5s_seed0$SUFFIX/score_selection.json"
echo "This cluster's sbatch ignores SBATCH_DEPENDENCY, so submit the score-set power"
echo "traces once the selection job has finished:"
echo "  BASELINE=${BASELINE:-fixed} SUBJECT_SET=$SUBJECT_SET LPFC=$LPFC bash dcc_scripts/submit_score_set_power_traces.sh <SELECTION_JSON>"
echo "Log: $LOG"
