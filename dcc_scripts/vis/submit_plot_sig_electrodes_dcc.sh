#!/bin/bash
# Submit selected LPFC electrode populations on one combined brain.
#
# Run from dcc_scripts/vis:
#     bash submit_plot_sig_electrodes_dcc.sh

# NOTE: sbatch --export uses commas to separate VAR=VALUE pairs, so a
# comma-containing value cannot be passed there -- "PLOT_SETS=a,b,c" is parsed
# as PLOT_SETS=a plus two bogus variable names, silently dropping b and c.
# Every variable below is therefore plain `export`ed into this shell and picked
# up by the job through --export=ALL.

# export PLOT_SETS="all_lpfc,task_relevant_lpfc,congruency_only_labels,switch_type_only_labels,both_labels"
export PLOT_SETS="congruency_only_labels,switch_type_only_labels,both_labels"
# LWPC only (red), LWPS only (blue), both (black); needs a proportion-mode labels table.
# export PLOT_SETS="lwpc_only_labels,lwps_only_labels,both_labels"
# export PLOT_SETS="task_relevant_lpfc"
# export PLOT_SETS="congruency_only_labels"
# export PLOT_SETS="all_lpfc,task_relevant_lpfc"

# Fig 2: every localized contact (bad ones included), then analyzed LPFC, then
# task-significant analyzed LPFC. PLOT_SETS order is draw order, so later sets
# draw on top.
# export PLOT_SETS="all_lpfc_elecs,sig_lpfc_elecs"
# export PLOT_SETS="all_recon_elecs"

export PLOT_SET_LABEL="lpfc_power_trace_sets"

export POWER_FIGS_BASE="/hpc/home/$USER/coganlab/$USER/GlobalLocal/dcc_scripts/power/figs"

# The epochs file every paper analysis uses (power traces, decoding, anatomy,
# coding axes): its sig_chans files define the task-significant electrodes, so
# Fig 2's counts match the analyses' (398 lPFC / 171 task-significant in all24).
# Until 2026-10-30 this pointed at the "..._0.5sec_within-1.0-0.0sec_base..."
# file, which gave 402 / 174.
# From BASELINE=fixed|random (default fixed); see dcc_scripts/epochs_root.sh.
source "$(dirname "${BASH_SOURCE[0]}")/../epochs_root.sh"
export ANOVA_EPOCHS_ROOT="$EPOCHS_ROOT_FILE"

# Subject set (src/analysis/config/subjects.py); a set other than all24 writes
# to figs_subjects-<set>/.  e.g.  SUBJECT_SET=good bash submit_plot_sig_electrodes_dcc.sh
export SUBJECT_SET=${SUBJECT_SET:-good}

export ANOVA_UNIT="electrode"

# Optional alternative electrode definition: the SOURCE A1 labels table. Set
# this when PLOT_SETS contains congruency_labels, switch_type_labels, an
# *_only_labels set, or both_labels. Do not point it at an
# anova_label_selections figures folder.
# export ANOVA_LABELS_CSV="/hpc/home/$USER/coganlab/$USER/GlobalLocal/dcc_scripts/stats/results/$ANOVA_EPOCHS_ROOT/anova_conjunction_window_0.0to1.5s_sig_lpfc_condition_none/anova_labels.csv"
# The permutation-test labels from the segregation runs (same S/F columns).
# The table's mode must match PLOT_SETS: congruency/switch_type sets need a
# CONDITION-mode table (S = congruency, F = switch type); lwpc/lwps sets need a
# PROPORTION-mode table (S = LWPC, F = LWPS). These sets are not filtered to
# SUBJECT_SET, so the table must come from a run on the same subject set.
# Main effects, task-significant lpfc_no_insula, good set (FDR: 26 congruency
# only / 16 switch only / 16 both):
export ANOVA_LABELS_CSV="/hpc/home/$USER/coganlab/$USER/GlobalLocal/dcc_scripts/stats/results/$ANOVA_EPOCHS_ROOT/segregation_results/window_0.0to1.5s_sig_lpfc_no_insula_condition_cohens_d_fdr_bh_subjects-good/labels.csv"
# LWPC/LWPS, same electrodes (FDR: 0 / 0 / 0):
# export ANOVA_LABELS_CSV="/hpc/home/$USER/coganlab/$USER/GlobalLocal/dcc_scripts/stats/results/$ANOVA_EPOCHS_ROOT/segregation_results/window_0.0to1.5s_sig_lpfc_no_insula_proportion_cohens_d_fdr_bh_main_effects_subjects-good/labels.csv"

# How the *_labels sets threshold that table: 'flags' = its saved flags (FDR for
# the permutation run, which leaves 0 LWPC / 0 LWPS electrodes), 'none' = raw
# p < .05, 'fdr_bh' = q < .05.
export ANOVA_LABELS_CORRECTION="flags"

mkdir -p out

echo "Submitting LPFC plot sets: $PLOT_SETS (subject set $SUBJECT_SET)"
echo "Labels source: $ANOVA_LABELS_CSV (correction: $ANOVA_LABELS_CORRECTION)"

sbatch --job-name="plot_lpfc_sets" \
    --export=ALL \
    sbatch_plot_sig_electrodes_dcc.sh
