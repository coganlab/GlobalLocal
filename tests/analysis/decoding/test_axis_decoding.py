"""Decoding along the coding axes with the shared part removed
(`axis_decoding`; docs/coding_axes.md §20).

Pinned:
  * the folds keep every design cell in every fold; the training shuffle keeps
    the other three factors and the counts;
  * one planted code: the whole axis decodes, the residual LDA falls to
    chance and the specific part to near it;
  * two orthogonal codes: the specific part decodes as well as the whole axis;
  * the shuffle null sits at chance.
"""
import numpy as np
import pytest

from src.analysis.decoding import axis_decoding as ad
from src.analysis.stats import stability_flexibility_segregation as sfs
from tests.analysis.stats.test_coding_axes import _trial_long


def _parts(shared, seed=0, n_subj=4, n_elec=10, noise=1.0):
    rng = np.random.default_rng(seed)
    c = rng.normal(0, 1.0, n_elec)
    if shared:
        s = c.copy()
    else:
        s = rng.normal(0, 1.0, n_elec)
        s -= (s @ c) / (c @ c) * c
        s *= np.linalg.norm(c) / np.linalg.norm(s)
    df, times = _trial_long(c, s, n_subj=n_subj, n_elec=n_elec, n_time=2, noise=noise,
                            n_trials=320, seed=seed)
    hg, _ = sfs.window_means(df['hg'].to_numpy(), times, 1, 1)
    return ad.participant_arrays(df.drop(columns='hg'), hg)


def test_folds_and_shuffle_keep_the_design():
    parts = _parts(shared=True)
    rng = np.random.default_rng(0)
    folds = ad._folds(parts, 5, rng)
    for p, f in zip(parts, folds):
        for q in range(16):
            assert set(f[p['cell'] == q]) == set(range(5))
        shuffled = ad._shuffle_within(p['cell'], 'congruency', rng)
        assert (shuffled & ~8 == p['cell'] & ~8).all()             # other factors kept
        assert np.bincount(shuffled, minlength=16).tolist() == \
            np.bincount(p['cell'], minlength=16).tolist()
        assert (shuffled != p['cell']).any()


def _accuracy(parts, **kw):
    acc = ad.decode(parts, n_repeats=2, seed=1, n_train=10, n_test=6, **kw)
    return {k: v.mean() for k, v in acc.items()}


def test_one_code_leaves_nothing_specific_to_decode():
    acc = _accuracy(_parts(shared=True))
    for v in ad.VARIABLES:
        # one direction carries both variables, so each is only partly
        # decodable on it (the other variable's levels overlap the classes)
        assert acc[(v, 'own')] > 0.7 and acc[(v, 'shared')] > 0.7
        assert acc[(v, 'lda_full')] > 0.7
        # noise in the training axes leaves the specific part a little above
        # chance even here: why the single-code surrogate is the reference
        assert acc[(v, 'specific')] < 0.62
        assert acc[(v, 'lda_residual')] < 0.62


def test_separate_codes_stay_decodable_from_their_specific_parts():
    acc = _accuracy(_parts(shared=False))
    for v in ad.VARIABLES:
        assert acc[(v, 'specific')] > 0.8
        assert acc[(v, 'specific')] == pytest.approx(acc[(v, 'own')], abs=0.05)
        # removing the bisector also removes part of each orthogonal axis
        assert 0.65 < acc[(v, 'lda_residual')] < acc[(v, 'lda_full')]
        assert acc[(v, 'other')] < 0.56


def test_shuffle_null_is_at_chance():
    null = ad.decode_null(_parts(shared=False), 'congruency', n_perm=6, seed=2,
                          n_train=10, n_test=6)
    assert set(null) == set(ad.METHODS)
    for m, draws in null.items():
        assert draws.shape == (6, 2)
        assert abs(draws.mean() - 0.5) < 0.06, m


def test_summarize_marks_windows_above_each_reference():
    rng = np.random.default_rng(0)
    observed = {('congruency', 'own'): 0.9 + 0.01 * rng.normal(size=(5, 6))}
    null = {'congruency': {'own': 0.5 + 0.02 * rng.normal(size=(200, 6))}}
    single = {('congruency', 'own'): 0.9 + 0.02 * rng.normal(size=(50, 6))}
    table, summary = ad.summarize(observed, null, single, summary_windows=[1, 2, 3])
    assert table['above_chance'].all() and not table['above_single'].any()
    assert summary['congruency/own']['p_mean_vs_chance'] == pytest.approx(1 / 201)
    assert summary['congruency/own']['p_mean_vs_single'] > 0.05
