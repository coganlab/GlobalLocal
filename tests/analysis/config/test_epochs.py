"""The epochs the analyses read: which baseline, and which task-responsive test."""
import pytest

from src.analysis.config.epochs import EPOCHS_ROOT_FILES, resolve_epochs_root_file


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv('EPOCHS_ROOT_FILE', raising=False)
    monkeypatch.delenv('BASELINE', raising=False)
    monkeypatch.delenv('SIG_TRIALS', raising=False)


def test_default_is_fixed_baseline_with_power_tested_electrodes():
    # The paper's epochs: fixed -0.5..0 s baseline, task-responsive test on
    # power (make_epoched_data tags it _sigtest_power).
    root = resolve_epochs_root_file()
    assert root == EPOCHS_ROOT_FILES['fixed']
    assert root.endswith('_base_Stimulus_-0.5to0s_len0.5s_sigtest_power')


def test_explicit_epochs_root_file_wins(monkeypatch):
    # How the amplitude-tested runs are reproduced.
    amplitude_root = EPOCHS_ROOT_FILES['fixed'].removesuffix('_sigtest_power')
    monkeypatch.setenv('EPOCHS_ROOT_FILE', amplitude_root)
    monkeypatch.setenv('BASELINE', 'random')
    assert resolve_epochs_root_file() == amplitude_root


def test_unknown_baseline_fails(monkeypatch):
    monkeypatch.setenv('BASELINE', 'fixd')
    with pytest.raises(ValueError):
        resolve_epochs_root_file()


def test_sig_trials_tag_names_the_root_and_keeps_the_epochs(monkeypatch):
    # SIG_TRIALS=correct: same epochs, task-responsive electrodes from correct
    # trials; the tag names the results folders and the sig_chans files, which
    # live in the project rather than next to the epochs.
    from src.analysis.config.epochs import (SIG_CHANS_DIR, epochs_file_root,
                                            sig_chans_dir)
    monkeypatch.setenv('SIG_TRIALS', 'correct')
    root = resolve_epochs_root_file()
    assert root == EPOCHS_ROOT_FILES['fixed'] + '_sigtest_correct'
    assert epochs_file_root(root) == EPOCHS_ROOT_FILES['fixed']
    assert sig_chans_dir(root, 'D0057') == f'{SIG_CHANS_DIR}/D0057'
    # untagged roots are untouched
    assert epochs_file_root(EPOCHS_ROOT_FILES['fixed']) == EPOCHS_ROOT_FILES['fixed']
    assert sig_chans_dir(EPOCHS_ROOT_FILES['fixed'], 'D0057') is None


def test_unknown_sig_trials_fails(monkeypatch):
    monkeypatch.setenv('SIG_TRIALS', 'corect')
    with pytest.raises(ValueError):
        resolve_epochs_root_file()
