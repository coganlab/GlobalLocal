"""The shared task-responsive test (epoch_helpers.task_responsive_mask)."""
import numpy as np

from src.analysis.preproc.epoch_helpers import task_responsive_mask


def _data(rng, n_trials=60, n_ch=3, n_t=40, n_base=20):
    signal = rng.normal(size=(n_trials, n_ch, n_t))
    base = rng.normal(size=(n_trials, n_ch, n_base))
    return signal, base


def test_planted_response_on_one_channel_only():
    rng = np.random.default_rng(0)
    signal, base = _data(rng)
    signal[:, 1, 10:30] += 1.5            # channel 1 responds
    mask = task_responsive_mask(signal, base, n_jobs=1, seed=1)
    assert mask.shape == (3, 40)
    assert mask[1].any() and not mask[0].any() and not mask[2].any()


def test_trial_subset_uses_the_same_trials_on_both_sides():
    # Channel 0 responds only on the "correct" trials, channel 1 only on the
    # others: restricting to correct trials keeps 0 and drops 1.
    rng = np.random.default_rng(2)
    signal, base = _data(rng, n_trials=120)
    correct = np.arange(120) < 90
    signal[correct, 0, 10:30] += 1.5
    signal[~correct, 1, 10:30] += 3.0
    mask = task_responsive_mask(signal, base, trials=correct, n_jobs=1, seed=3)
    assert mask[0].any() and not mask[1].any()


def test_seed_makes_it_reproducible():
    rng = np.random.default_rng(4)
    signal, base = _data(rng)
    signal[:, 2, 5:15] += 0.6
    a = task_responsive_mask(signal, base, n_jobs=1, seed=7)
    b = task_responsive_mask(signal, base, n_jobs=1, seed=7)
    assert np.array_equal(a, b)
