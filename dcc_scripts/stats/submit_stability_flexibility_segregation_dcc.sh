#!/bin/bash
# Submit the stability vs. flexibility segregation analysis.
#
# Usage:
#   bash submit_stability_flexibility_segregation_dcc.sh            # real data
#   DATA_SOURCE=synthetic bash submit_stability_flexibility_segregation_dcc.sh   # dry-run
#   SCATTER_ONLY=1 bash submit_stability_flexibility_segregation_dcc.sh          # plan 2.5 scatter, no inference

# ---------------------------------------------------------------------------
# Epochs file (high-gamma, rescaled). Match one you actually have on disk.
# ---------------------------------------------------------------------------
# EPOCHS_ROOT_FILE="Stimulus_-1.0to1.5sec_0.5sec_within-1.0-0.0sec_base_decFactor_8_outliers_10_drop_thresh_perc_5.0_70.0-150.0_Hz_padLength_1.5s_filterbank_hilbert_stat_func_ttest_ind_equal_var_False_nan_policy_omit"
# EPOCHS_ROOT_FILE="Stimulus_-1.0to1.5sec_0.5sec_within-1.0-0.0sec_base_decFactor_8_outliers_10_drop_and_nan_thresh_perc_5.0_70.0-150.0_Hz_padLength_1.5s_filterbank_hilbert_stat_func_ttest_zmax_20"
# EPOCHS_ROOT_FILE from BASELINE=fixed|random (default fixed); an explicit
# EPOCHS_ROOT_FILE in the environment wins. See dcc_scripts/epochs_root.sh.
source "$(dirname "${BASH_SOURCE[0]}")/../epochs_root.sh"

# ---------------------------------------------------------------------------
# Analysis window (seconds relative to stimulus onset) and electrode set.
# ---------------------------------------------------------------------------
WINDOW_TMIN=0.0
WINDOW_TMAX=1.5
ELECTRODES=${ELECTRODES:-sig}   # 'all' or 'sig'
# NOTE: sbatch --export separates VAR=VALUE pairs with commas, so a
# comma-containing value cannot be passed in that list -- it would be truncated
# at the first comma. ROIS is therefore `export`ed here and reaches the job
# through --export=ALL instead.
export ROIS=${ROIS:-lpfc_no_insula} # comma-separated config ROI names, or 'all'

# Data source: 'real' loads epoched data; 'synthetic' validates the pipeline.
DATA_SOURCE=${DATA_SOURCE:-real}

# Contrast/electrode-label options.
CONTRAST_MODE=${CONTRAST_MODE:-proportion}   # proportion=LWPC/LWPS interactions; condition=congruency/switch main effects
FDR_CORRECTION=${FDR_CORRECTION:-fdr_bh}     # fdr_bh or none
EFFECT_MEASURE=${EFFECT_MEASURE:-cohens_d}    # cohens_d | mean_diff | cluster | peak_t
# 1 = regress out the pooled within-cell HG~RT slope per electrode before any
# split-half sensitivity is computed (requires EFFECT_MEASURE=cohens_d or mean_diff).
RT_ADJUST_HG=${RT_ADJUST_HG:-0}
# 1 = also score congruency/switch main effects on the same halves (output dir
# ends in _main_effects; ~2x scoring time); 0 = LWPC/LWPS only
MAIN_EFFECTS=${MAIN_EFFECTS:-1}
# 1 = one trial split per participant, shared by all its electrodes (output dir
# ends in _shared_split). Needed for local similarity (N4 doc §19.3).
SHARED_SPLIT=${SHARED_SPLIT:-0}
ALPHA=${ALPHA:-0.05}
MIN_ELEC=${MIN_ELEC:-3}

# Permutation counts (lower these for a quick test run).
# N_SPLITS=${N_SPLITS:-200}
# N_PERM_CORR=${N_PERM_CORR:-1000}
# N_PERM_LABEL=${N_PERM_LABEL:-1000}

N_SPLITS=${N_SPLITS:-200}
N_PERM_CORR=${N_PERM_CORR:-10000}
N_PERM_LABEL=${N_PERM_LABEL:-10000}

# Scatter-only (docs/analysis_plans.md#simplification-plan 2.5): assemble the trial
# table, score both contrasts per electrode, draw the subject-coloured joint
# scatter, stop. No splits, no permutations -- minutes instead of hours, and it
# is step 1 of the plan's order of operations. SCATTER_N_SPLITS>0 scores the
# sensitivities on disjoint trial halves instead of all trials.
SCATTER_ONLY=${SCATTER_ONLY:-0}
SCATTER_N_SPLITS=${SCATTER_N_SPLITS:-200}
mkdir -p out

echo "Submitting stability/flexibility segregation (source=$DATA_SOURCE, contrast=$CONTRAST_MODE, main_effects=$MAIN_EFFECTS, rt_adjust_hg=$RT_ADJUST_HG, fdr=$FDR_CORRECTION, scatter_only=$SCATTER_ONLY)"
sbatch --job-name="segreg_${DATA_SOURCE}" \
    --export=ALL,EPOCHS_ROOT_FILE="$EPOCHS_ROOT_FILE",WINDOW_TMIN="$WINDOW_TMIN",WINDOW_TMAX="$WINDOW_TMAX",ELECTRODES="$ELECTRODES",DATA_SOURCE="$DATA_SOURCE",N_SPLITS="$N_SPLITS",N_PERM_CORR="$N_PERM_CORR",N_PERM_LABEL="$N_PERM_LABEL",CONTRAST_MODE="$CONTRAST_MODE",EFFECT_MEASURE="$EFFECT_MEASURE",RT_ADJUST_HG="$RT_ADJUST_HG",MAIN_EFFECTS="$MAIN_EFFECTS",SHARED_SPLIT="$SHARED_SPLIT",FDR_CORRECTION="$FDR_CORRECTION",ALPHA="$ALPHA",MIN_ELEC="$MIN_ELEC",SCATTER_ONLY="$SCATTER_ONLY",SCATTER_N_SPLITS="$SCATTER_N_SPLITS" \
    sbatch_stability_flexibility_segregation_dcc.sh
