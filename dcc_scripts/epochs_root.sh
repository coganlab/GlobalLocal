# Sourced by every launcher: sets and exports EPOCHS_ROOT_FILE, the epochs the
# runs read and the results folder they write under.
#   BASELINE=fixed   -0.5 to 0 s pre-stimulus baseline (default)
#   BASELINE=random  0.5 s drawn per trial from within -1 to 0 s
# An EPOCHS_ROOT_FILE already in the environment wins. The names live in
# src/analysis/config/epochs.py.
EPOCHS_ROOT_FILE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && python3 -m src.analysis.config.epochs) \
    || { echo "epochs_root.sh: could not resolve EPOCHS_ROOT_FILE (BASELINE='${BASELINE:-}')" >&2; exit 1; }
export EPOCHS_ROOT_FILE
