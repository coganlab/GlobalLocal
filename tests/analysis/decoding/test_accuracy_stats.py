"""The true-vs-shuffle cluster test of the decoding figures (accuracy_stats.py)."""
import numpy as np
import pytest

from src.analysis.decoding.accuracy_stats import (
    find_significant_clusters_of_series_vs_distribution_based_on_percentile as clusters_above,
    get_max_perm_cluster_lengths_based_on_percentile as null_longest_runs)
from src.analysis.stats import coding_axes as ca


def _null(n_null=250, n_windows=37, seed=0):
    """Independent-across-windows null, the shape of the decoding shuffle traces."""
    return 0.5 + 0.03 * np.random.default_rng(seed).normal(size=(n_null, n_windows))


def test_null_holds_out_every_trace_once():
    """One longest run per null trace, each scored against the others' threshold."""
    null = _null(n_null=30, n_windows=10)
    runs = null_longest_runs(null, 95)

    assert len(runs) == 30
    for i in (0, 17, 29):
        others = np.percentile(np.delete(null, i, axis=0), 95, axis=0)
        above = np.r_[False, null[i] > others, False].astype(int)
        starts, ends = np.flatnonzero(np.diff(above) == 1), np.flatnonzero(np.diff(above) == -1)
        assert runs[i] == max(ends - starts, default=0)


def test_cluster_test_needs_no_seed():
    """Every null trace is used once, so repeat calls agree exactly."""
    null = _null()
    series = np.full(37, 0.5)
    series[10:22] = 0.6
    assert clusters_above(series, null) == clusters_above(series[None, :], null.copy()) == [(10, 21)]


def test_short_run_fails_and_long_run_survives():
    null = _null()
    series = np.full(37, 0.5)
    series[5] = 0.6                      # one window above threshold: too short
    series[20:30] = 0.6                  # ten windows: far longer than the null's runs
    assert clusters_above(series, null) == [(20, 29)]


def test_shared_windows_is_the_same_test():
    """The coding-axes test and the decoding test share one implementation."""
    null = _null(n_null=400, n_windows=12)
    cross = np.where((np.arange(12) >= 3) & (np.arange(12) <= 8), 0.7, 0.5)
    mask = np.zeros(12, bool)
    for start, end in clusters_above(cross, null):
        mask[start:end + 1] = True
    assert np.array_equal(ca.shared_windows(cross, null), mask)


def test_single_window_is_the_pointwise_test():
    null = _null(n_windows=1)
    assert clusters_above(np.array([0.7]), null) == [(0, 0)]
    assert clusters_above(np.array([0.5]), null) == []


def test_nan_window_ends_a_run():
    null = _null(n_windows=20)
    series = np.full(20, 0.7)
    series[10] = np.nan
    assert clusters_above(series, null) == [(0, 9), (11, 19)]


def test_null_of_one_trace_raises():
    with pytest.raises(ValueError, match='at least two'):
        null_longest_runs(np.zeros((1, 5)), 95)
