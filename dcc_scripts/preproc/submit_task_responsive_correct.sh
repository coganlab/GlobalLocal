#!/bin/bash
# Task-responsive electrodes from the correct trials only, one array task per
# participant (task_responsive_correct_dcc.py). TRIALS=all instead reruns the
# every-trial test (read by nothing; it measures how much the selection moves
# from the permutation draw alone). When the jobs finish:
#   python dcc_scripts/preproc/task_responsive_correct_dcc.py compare --subject-set good
#
# Usage, with the ieeg env active:
#   bash dcc_scripts/preproc/submit_task_responsive_correct.sh
#   TRIALS=all bash dcc_scripts/preproc/submit_task_responsive_correct.sh
set -eo pipefail
TRIALS=${TRIALS:-correct}
BASELINE=${BASELINE:-fixed}
SEED=${SEED:-0}
DCC="$(cd "$(dirname "$0")/.." && pwd)"
# Every participant in any set (all24 and good).
SUBJECTS=$(cd "$DCC/.." && python -c "
from src.analysis.config.subjects import SUBJECT_SETS as S
print(' '.join(sorted(set(S['all24']) | set(S['good']))))" 2>/dev/null)
read -r -a subs <<< "$SUBJECTS"
mkdir -p "$DCC/preproc/out"
sbatch --parsable --array=0-$((${#subs[@]} - 1)) -J "taskresp_$TRIALS" \
    -p common,scavenger -c 6 --mem=${MEM:-64G} --time=4:00:00 \
    -o "$DCC/preproc/out/taskresp_${TRIALS}_%A_%a.out" \
    --export=ALL,SUBS="$SUBJECTS",TRIALS="$TRIALS",BASELINE="$BASELINE",SEED="$SEED" \
    --wrap 'read -r -a s <<< "$SUBS"; python '"$DCC"'/preproc/task_responsive_correct_dcc.py test \
        --subject "${s[$SLURM_ARRAY_TASK_ID]}" --trials "$TRIALS" --baseline "$BASELINE" \
        --seed "$SEED" --n-jobs 6' \
    | sed 's/^/Submitted batch job /'
echo "${#subs[@]} participants: $SUBJECTS"
