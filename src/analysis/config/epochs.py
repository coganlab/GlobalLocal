"""Which epochs files the paper's analyses read, by baseline.

Both files come from the same high-gamma epoching (make_epoched_data.py) and
differ only in the window each trial is z-scored against:

    fixed   -0.5 to 0 s before the stimulus (the default: easier to interpret)
    random  0.5 s drawn per trial from within -1 to 0 s

On lpfc_no_insula, good set, the two give the same power-trace interaction
clusters, decoding clusters and coding-axes alignments (2026-11-19).

Task-responsive electrodes (the sig_chans files) come from the epoching's
test of high gamma against the baseline. The fixed epochs ran that test on
power (tag ``_sigtest_power``, 2026-11-24), the measure every analysis reads.
The random epochs still have the amplitude-envelope test, as do the fixed
epochs without the tag, which the analyses used up to 2026-11-24 (rerun
those with ``EPOCHS_ROOT_FILE``). Re-epoching the random baseline draws new
windows, since the draw is not seeded.

Launchers source dcc_scripts/epochs_root.sh, which reads this file, so the
toggle is ``BASELINE=fixed|random`` in the environment. An explicit
``EPOCHS_ROOT_FILE`` (any other epochs) still wins over both.
"""

import os

_STEM = ('Stimulus_-1.0to1.5sec_decFactor_8_outliers_10_drop_and_nan_thresh_perc_5.0_'
         '70.0-150.0_Hz_padLength_1.5s_filterbank_hilbert_stat_func_ttest_zmax_20')

# Stimulus-locked names; the response-locked files swap the leading 'Stimulus_'
# for 'Response_' (the baseline is still the pre-stimulus one).
EPOCHS_ROOT_FILES = {
    'fixed': _STEM + '_base_Stimulus_-0.5to0s_len0.5s_sigtest_power',
    'random': _STEM,
}
DEFAULT_BASELINE = 'fixed'


def resolve_epochs_root_file(baseline=None):
    """Return the epochs root file name the analyses should read.

    ``$EPOCHS_ROOT_FILE`` wins if set. Otherwise ``baseline`` (or
    ``$BASELINE``, then ``DEFAULT_BASELINE``) picks from ``EPOCHS_ROOT_FILES``.
    Raises ``ValueError`` for an unknown baseline, so a typo fails at
    submission instead of silently running the default.
    """
    explicit = (os.environ.get('EPOCHS_ROOT_FILE') or '').strip()
    if explicit:
        return explicit
    name = (baseline or os.environ.get('BASELINE') or '').strip() or DEFAULT_BASELINE
    if name not in EPOCHS_ROOT_FILES:
        raise ValueError(f"Unknown BASELINE {name!r}; choose from {sorted(EPOCHS_ROOT_FILES)}")
    return EPOCHS_ROOT_FILES[name]


if __name__ == '__main__':
    # For the shell launchers: print the resolved name, or fail loudly.
    print(resolve_epochs_root_file())
