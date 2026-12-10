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

Task-responsive electrodes can also come from the correct trials only
(``SIG_TRIALS=correct``, 2026-12-07): the same test, with the signal and the
baseline both restricted to correct trials. It reuses the saved epochs, so it
adds no epochs files. Its root is the epochs root plus a tag
(``_sigtest_correct``): the analyses read the epochs under the root without
the tag (``epochs_file_root``) and the sig_chans files from ``SIG_CHANS_DIR``
in the project (``sig_chans_dir``), so nothing is written to the data folder.
The tag also names the results folders, so those runs sit beside the
all-trial ones. dcc_scripts/preproc/task_responsive_correct_dcc.py makes the
files.

Launchers source dcc_scripts/epochs_root.sh, which reads this file, so the
toggles are ``BASELINE=fixed|random`` and ``SIG_TRIALS=all|correct`` in the
environment. An explicit ``EPOCHS_ROOT_FILE`` (any other epochs) still wins.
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

# Which trials the task-responsive test used -> the tag on the epochs root.
SIG_TRIALS_TAGS = {'all': '', 'correct': '_sigtest_correct'}
DEFAULT_SIG_TRIALS = 'all'
# The tagged sig_chans files, as <SIG_CHANS_DIR>/<subject>/sig_chans_<subject>_<root>.json.
SIG_CHANS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..',
                                             'dcc_scripts', 'preproc', 'results', 'sig_chans'))


def resolve_epochs_root_file(baseline=None, sig_trials=None):
    """Return the epochs root file name the analyses should read.

    ``$EPOCHS_ROOT_FILE`` wins if set. Otherwise ``baseline`` (or
    ``$BASELINE``, then ``DEFAULT_BASELINE``) picks from ``EPOCHS_ROOT_FILES``,
    and ``sig_trials`` (or ``$SIG_TRIALS``, then ``DEFAULT_SIG_TRIALS``) adds
    its tag from ``SIG_TRIALS_TAGS``. Raises ``ValueError`` for an unknown
    name, so a typo fails at submission instead of silently running the default.
    """
    explicit = (os.environ.get('EPOCHS_ROOT_FILE') or '').strip()
    if explicit:
        return explicit
    name = (baseline or os.environ.get('BASELINE') or '').strip() or DEFAULT_BASELINE
    if name not in EPOCHS_ROOT_FILES:
        raise ValueError(f"Unknown BASELINE {name!r}; choose from {sorted(EPOCHS_ROOT_FILES)}")
    trials = (sig_trials or os.environ.get('SIG_TRIALS') or '').strip() or DEFAULT_SIG_TRIALS
    if trials not in SIG_TRIALS_TAGS:
        raise ValueError(f"Unknown SIG_TRIALS {trials!r}; choose from {sorted(SIG_TRIALS_TAGS)}")
    return EPOCHS_ROOT_FILES[name] + SIG_TRIALS_TAGS[trials]


def _tag_of(root):
    return next((t for t in SIG_TRIALS_TAGS.values() if t and root.endswith(t)), '')


def epochs_file_root(root):
    """The root `root`'s epochs files are saved under: `root` without its
    sig-trials tag (the same as `root` for an untagged one)."""
    tag = _tag_of(root)
    return root[:-len(tag)] if tag else root


def sig_chans_dir(root, subject):
    """The folder holding `subject`'s sig_chans file for a tagged `root`, or
    None for an untagged one (whose file sits next to its epochs)."""
    return os.path.join(SIG_CHANS_DIR, subject) if _tag_of(root) else None


if __name__ == '__main__':
    # For the shell launchers: print the resolved name, or fail loudly.
    print(resolve_epochs_root_file())
