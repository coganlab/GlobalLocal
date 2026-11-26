#!/bin/bash
# Redraw one coding-axes run ($1, relative to results/) with the current plotting code.
# Runs with figures_<date>/ subfolders get figures_2026-11-20/; others are redrawn in place.
r="dcc_scripts/subspace/results/${1#./}"
cd /hpc/group/coganlab/jz421/GlobalLocal
out=(); ls -d "$r"/figures_* >/dev/null 2>&1 && out=(--out-dir "$r/figures_2026-11-20")
log="$(dirname "$0")/logs/$(echo "$1" | md5sum | cut -c1-8).log"
if MPLBACKEND=Agg python dcc_scripts/subspace/redraw_figures.py --run-dir "$r" "${out[@]}" > "$log" 2>&1
then echo "OK   $1"; else echo "FAIL $1 (log $log)"; fi
