#!/bin/bash
# Launcher: window-mean decoding in each ROI's task-significant, non-significant
# and all electrodes, at a matched electrode count (or each group whole, with
# WINDOW_MEAN_MATCH_ELECTRODES=false), with membership-permutation tests between
# the groups (Holm). One job per condition set.
#
#   bash submit_window_mean_groups_dcc.sh
#   ROIS=lpfc,dlpfc WINDOW_MEAN_N_PERM=2000 bash submit_window_mean_groups_dcc.sh
#   CONDITIONS="stimulus_lwpc_block_balanced_conditions" bash submit_window_mean_groups_dcc.sh
#   WINDOW_MEAN_MATCH_ELECTRODES=false bash submit_window_mean_groups_dcc.sh   # no size matching
#   WINDOW_MEAN_N_PERM=0 bash submit_window_mean_groups_dcc.sh   # bars and curve, no tests
#   WINDOW_MEAN_N_PERM=0 WINDOW_MEAN_CURVE_SUBSETS=0 WINDOW_MEAN_CHANCE_PERM=1000 \
#       bash submit_window_mean_groups_dcc.sh   # each whole group against chance
#   WINDOW_MEAN_N_PERM=0 WINDOW_MEAN_CURVE_SUBSETS=0 WINDOW_MEAN_ADDED_PERM=1000 \
#       bash submit_window_mean_groups_dcc.sh   # does adding nonsig to sig help?
#   ANOVA_LABELS_CSV=<labels.csv> bash submit_window_mean_groups_dcc.sh   # + univariate group
#
# Set the parameters below; the same names in the environment override them.
# Docs: docs/decoding.md §3.6.

if [ -n "$CONDITIONS" ]; then
    read -r -a CONDITION_LIST <<< "$CONDITIONS"
else
    CONDITION_LIST=(
        stimulus_congruency_conditions
        stimulus_switch_type_conditions
    )
fi

# Epochs dataset to decode.
# EPOCHS_ROOT_FILE from BASELINE=fixed|random (default fixed); an explicit
# EPOCHS_ROOT_FILE in the environment wins. See dcc_scripts/epochs_root.sh.
source "$(dirname "${BASH_SOURCE[0]}")/../epochs_root.sh"

# Comma-separated ROI names from src/analysis/config/rois.py (e.g. lpfc,dlpfc).
# Empty uses ROIS_DICT in run_decoding_dcc.py (dlpfc).
ROIS="${ROIS:-lpfc_no_insula,dlpfc}"

# Each electrode's HG is averaged over TMIN..TMAX (s), one feature per electrode.
WINDOW_MEAN_TMIN="${WINDOW_MEAN_TMIN:-0.0}"
WINDOW_MEAN_TMAX="${WINDOW_MEAN_TMAX:-1.5}"
# Pseudo-trial draws.
WINDOW_MEAN_BOOTSTRAPS="${WINDOW_MEAN_BOOTSTRAPS:-20}"
# Membership permutations for each pair of groups.
WINDOW_MEAN_N_PERM="${WINDOW_MEAN_N_PERM:-1000}"
# true decodes every group at the same electrode count (WINDOW_MEAN_N_MATCH);
# false decodes each group on all its electrodes. Results go to a tag ending in
# _unmatched, so both versions can sit side by side.
WINDOW_MEAN_MATCH_ELECTRODES="${WINDOW_MEAN_MATCH_ELECTRODES:-false}"
# Electrodes decoded per group. Empty uses the smallest group's size. Must be
# empty when WINDOW_MEAN_MATCH_ELECTRODES is false.
WINDOW_MEAN_N_MATCH="${WINDOW_MEAN_N_MATCH:-}"
# Accuracy-by-electrode-count curve: random subsets per count and bootstrap
# (counts 1, 2, 4, ... and every 20 up to each group's size). 0 skips it.
WINDOW_MEAN_CURVE_SUBSETS="${WINDOW_MEAN_CURVE_SUBSETS:-10}"
# Label permutations testing each group against chance (0 skips). The tag gets
# _chance<N>perm, so the run sits beside the one without it.
WINDOW_MEAN_CHANCE_PERM="${WINDOW_MEAN_CHANCE_PERM:-0}"
# Scrambled-electrode permutations testing whether adding the nonsig electrodes
# to the sig ones raises accuracy (0 skips). The tag gets _added<N>perm.
WINDOW_MEAN_ADDED_PERM="${WINDOW_MEAN_ADDED_PERM:-0}"

# Optional fourth group, 'univariate': the electrodes of a condition-mode labels
# table (segregation labels.csv or A1 anova_labels.csv) selected by
# ANOVA_LABEL_EFFECT. The default 'union' is congruency-only + switch-type-only
# + both, the Fig 2 brain-plot electrodes. Empty leaves the group out. With it,
# results go to figs/<EPOCHS>_subjects-<set>/anova_label_selections/<table>__effect-union__.../<condition>/window_mean_groups/.
# Use the table made on the same EPOCHS_ROOT_FILE and subject set, e.g.
#   ANOVA_LABELS_CSV="$PWD/../stats/results/$EPOCHS_ROOT_FILE/segregation_results/window_0.0to1.5s_sig_lpfc_no_insula_condition_cohens_d_fdr_bh_subjects-good/labels.csv"
ANOVA_LABELS_CSV="${ANOVA_LABELS_CSV:-}"
ANOVA_LABEL_EFFECT="${ANOVA_LABEL_EFFECT:-union}"
ANOVA_LABEL_CORRECTION="${ANOVA_LABEL_CORRECTION:-flags}"
if [ -n "$ANOVA_LABELS_CSV" ] && [ ! -f "$ANOVA_LABELS_CSV" ]; then
    echo "ANOVA_LABELS_CSV=$ANOVA_LABELS_CSV does not exist" >&2
    exit 1
fi
# Or the held-out version: a score_selection.json from
# score_electrode_selection_dcc.py --method labels (selected on 30 % of trials).
# ELECTRODE_SETS names its one set (default union). Every group is then decoded
# on the other trials only. Results go to
# figs/<EPOCHS>_subjects-<set>/score_selections/<selection>/<condition>/window_mean_groups/.
ELECTRODE_SETS_JSON="${ELECTRODE_SETS_JSON:-}"
ELECTRODE_SETS="${ELECTRODE_SETS:-union}"
if [ -n "$ELECTRODE_SETS_JSON" ] && [ -n "$ANOVA_LABELS_CSV" ]; then
    echo "set ANOVA_LABELS_CSV or ELECTRODE_SETS_JSON, not both" >&2
    exit 1
fi
if [ -n "$ELECTRODE_SETS_JSON" ] && [ ! -f "$ELECTRODE_SETS_JSON" ]; then
    echo "ELECTRODE_SETS_JSON=$ELECTRODE_SETS_JSON does not exist" >&2
    exit 1
fi

# Same truthy values as run_decoding_dcc.py's _env_bool.
case "${WINDOW_MEAN_MATCH_ELECTRODES,,}" in
    1|true|yes|on) MATCH_DESC="n_match=${WINDOW_MEAN_N_MATCH:-smallest group}" ;;
    *)
        if [ -n "$WINDOW_MEAN_N_MATCH" ]; then
            echo "WINDOW_MEAN_N_MATCH=$WINDOW_MEAN_N_MATCH needs WINDOW_MEAN_MATCH_ELECTRODES=true" >&2
            exit 1
        fi
        MATCH_DESC="unmatched (each group on all its electrodes)" ;;
esac

# Exported rather than listed in --export, which splits on commas (ROIS has
# them); --export=ALL passes them to the job.
export EPOCHS_ROOT_FILE ROIS WINDOW_MEAN_TMIN WINDOW_MEAN_TMAX \
    WINDOW_MEAN_BOOTSTRAPS WINDOW_MEAN_N_PERM WINDOW_MEAN_MATCH_ELECTRODES WINDOW_MEAN_N_MATCH \
    WINDOW_MEAN_CURVE_SUBSETS WINDOW_MEAN_CHANCE_PERM WINDOW_MEAN_ADDED_PERM ANOVA_LABELS_CSV ANOVA_LABEL_EFFECT ANOVA_LABEL_CORRECTION \
    ELECTRODE_SETS_JSON ELECTRODE_SETS

echo "Window-mean groups: epochs=$EPOCHS_ROOT_FILE"
if [ -n "$ELECTRODE_SETS_JSON" ]; then
    echo "  univariate group (held out): $ELECTRODE_SETS_JSON (set=$ELECTRODE_SETS)"
else
    echo "  univariate group: ${ANOVA_LABELS_CSV:-off}" \
         "${ANOVA_LABELS_CSV:+(effect=$ANOVA_LABEL_EFFECT, correction=$ANOVA_LABEL_CORRECTION)}"
fi
echo "  rois=${ROIS:-run script default}" \
     "window=${WINDOW_MEAN_TMIN}-${WINDOW_MEAN_TMAX}s" \
     "bootstraps=$WINDOW_MEAN_BOOTSTRAPS n_perm=$WINDOW_MEAN_N_PERM" \
     "$MATCH_DESC curve_subsets=$WINDOW_MEAN_CURVE_SUBSETS chance_perm=$WINDOW_MEAN_CHANCE_PERM added_perm=$WINDOW_MEAN_ADDED_PERM"

mkdir -p out
for COND in "${CONDITION_LIST[@]}"; do
    echo "Submitting window-mean group decoding: $COND"
    sbatch --job-name="dec_wmgroups_${COND}" \
        --export=ALL,CONDITION_NAME="$COND",WINDOW_MEAN_GROUPS=true \
        sbatch_decoding_dcc.sh
done
