"""The identity-swap test of "not one code" and its single-code surrogate
(`coding_axes.swap_test`, `coding_axes.single_code` and `single_code_surrogate`;
docs/coding_axes.md §18).

Pinned:
  * with nobody swapped, the test's cosines are `coding_axis_cosines`' own;
  * the rescaling leaves every cosine unchanged;
  * separate codes give a cluster and a small window-averaged p, one code does not;
  * the surrogate keeps each participant's design, removes the real codes and
    plants one code whose two axes are as reliable as the real ones.
"""
import numpy as np
import pandas as pd

from src.analysis.stats import coding_axes as ca
from src.analysis.stats import stability_flexibility_segregation as sfs

from tests.analysis.stats.test_coding_axes import _trial_long, _scored


def _two_codes(shared, n_subj=8, n_elec=10, n_time=3, noise=1.0, seed=0):
    """Long table and its scored per-split table: congruency and switch codes
    that are one pattern (`shared=True`) or two orthogonal ones."""
    rng = np.random.default_rng(seed)
    c = rng.normal(0, 1.2, n_elec)
    s = c.copy() if shared else rng.normal(0, 1.2, n_elec)
    if not shared:
        s -= (s @ c) / (c @ c) * c                       # orthogonal to c
        s *= np.linalg.norm(c) / np.linalg.norm(s)
    df, times = _trial_long(c, s, n_subj=n_subj, n_elec=n_elec, n_time=n_time,
                            noise=noise, seed=seed)
    per, labels, means = _scored(df, times, n_splits=20, seed=seed)
    return per, labels, means


def test_unswapped_cosines_are_the_coding_axis_cosines():
    per, _, _ = _two_codes(shared=False)
    table, _, _ = ca.swap_test(per, n_perm=20)
    ref = ca.coding_axis_cosines(per)
    np.testing.assert_allclose(table['cross'], ref['cross'], atol=1e-12)
    np.testing.assert_allclose(table['cos_C'], ref['congruency_ceiling'], atol=1e-12)
    np.testing.assert_allclose(table['cos_T'], ref['switch_ceiling'], atol=1e-12)
    np.testing.assert_allclose(table['G'], ca.ceiling_gap(ref['cross'], ref['congruency_ceiling'],
                                                          ref['switch_ceiling']))


def test_rescaling_the_switch_effects_changes_nothing():
    per, _, _ = _two_codes(shared=False)
    scaled = per.assign(myA=per['myA'] * 7.0, myB=per['myB'] * 7.0)
    a, _, null_a = ca.swap_test(per, n_perm=50, seed=3)
    b, _, null_b = ca.swap_test(scaled, n_perm=50, seed=3)
    np.testing.assert_allclose(a['G'], b['G'])
    np.testing.assert_allclose(null_a, null_b)


def test_separate_codes_are_flagged_and_one_code_is_not():
    sep, _, _ = _two_codes(shared=False, seed=1)
    one, _, _ = _two_codes(shared=True, seed=1)
    windows = np.arange(3)
    t_sep, s_sep, _ = ca.swap_test(sep, summary_windows=windows, n_perm=500, seed=0)
    t_one, s_one, _ = ca.swap_test(one, summary_windows=windows, n_perm=500, seed=0)
    assert s_sep['p_mean'] < 0.01
    assert s_one['p_mean'] > 0.05
    assert t_sep['G'].mean() > 0.3 and abs(t_one['G'].mean()) < 0.15


def test_surrogate_keeps_the_design_and_plants_one_code():
    per, labels, means = _two_codes(shared=False, seed=2, noise=1.0)
    sim, hg = ca.single_code_surrogate(labels, means, ca.single_code(per),
                                       np.random.default_rng(0))
    # the design: each participant's cell counts are unchanged, and every
    # electrode of a trial keeps one label
    cols = ['subject', *ca.DESIGN_COLS]
    pd.testing.assert_series_equal(
        labels.groupby(cols).size().sort_index(), sim.groupby(cols).size().sort_index())
    assert (sim.groupby(['subject', 'trial'])['congruency'].nunique() == 1).all()
    # one code, as reliable as the real axes
    sim_per = sfs.main_effect_mean_diffs(sim, hg, n_splits=20, seed=5)
    real, simc = ca.coding_axis_cosines(per), ca.coding_axis_cosines(sim_per)
    np.testing.assert_allclose(simc['congruency_ceiling'], real['congruency_ceiling'], atol=0.12)
    np.testing.assert_allclose(simc['switch_ceiling'], real['switch_ceiling'], atol=0.12)
    assert (simc['alignment'] > 0.85).all() and (real['alignment'] < 0.3).all()
