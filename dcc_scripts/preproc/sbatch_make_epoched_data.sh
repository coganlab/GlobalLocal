#!/bin/bash
#SBATCH --output=out/aligned_svm_ncv/slurm_%j.out
#SBATCH -e out/aligned_svm_ncv/slurm_%j.err
#SBATCH -p common,scavenger,coganlab-gpu
#SBATCH -c 6
#SBATCH --mem=75G
#SBATCH --time=48:00:00  # 48 hours (adjust based on your needs)

subject=$1
task=$2
times=$3
within_base_times=$4
baseline_event=$5
base_times_length=$6
pad_length=$7
LAB_root=$8
channels=$9
dec_factor=${10}
outlier_policy=${11}
outliers=${12}
max_abs_z=${13}
threshold_percent=${14}
passband=${15}
filter_method=${16}
method=${17}
fir_design=${18}
sig_test_measure=${19:-power}

# can't pass in stat_func because it's a function, sadly...manually set this in make_epoched_data_dcc.py

source $(conda info --base)/etc/profile.d/conda.sh

conda activate ieeg # make sure this works

# this will always use the default stat func of scipy.stats.ttest_ind
python /hpc/home/$USER/coganlab/$USER/GlobalLocal/src/analysis/preproc/make_epoched_data.py \
    --subjects "${subject}" \
    --task "${task}" \
    --times ${times} \
    --within_base_times ${within_base_times} \
    --baseline_event "${baseline_event}" \
    --base_times_length "${base_times_length}" \
    --pad_length "${pad_length}" \
    --LAB_root "${LAB_root}" \
    --channels "${channels}" \
    --dec_factor "${dec_factor}" \
    --outlier_policy "${outlier_policy}" \
    --outliers "${outliers}" \
    --max_abs_z "${max_abs_z}" \
    --threshold_percent "${threshold_percent}" \
    --passband ${passband} \
    --filter_method "${filter_method}" \
    --method "${method}" \
    --fir_design "${fir_design}" \
    --sig_test_measure "${sig_test_measure}"
