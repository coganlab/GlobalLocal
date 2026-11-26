"""The block-permutation test of a context comparison (block_permutation.py)."""
from types import SimpleNamespace

import mne
import numpy as np
import pandas as pd
import pytest
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from src.analysis.config import experiment_conditions
from src.analysis.config.condition_registry import (
    get_block_permutation_settings, get_comparisons, get_context_comparison_kwargs)
from src.analysis.decoding.block_permutation import (
    MNE_OBJECT_TYPE, block_difference_traces, block_permutation_differences,
    block_permutation_test, permute_block_labels)

LWPC = 'stimulus_lwpc_block_balanced_conditions'
CONDITIONS = experiment_conditions.stimulus_congruency_by_block_conditions
N_TIMES = 40


def _subject_epochs(seed, n_channels=4, effect=1.5):
    """One subject's trials in all four blocks. Incongruent trials carry
    `effect` on every channel after sample 10, but only in the 25 %
    incongruent blocks, so congruency is decodable there and not in the 75 %
    blocks."""
    rng = np.random.default_rng(seed)
    rows = []
    for inc in (25, 75):
        for sw in (25, 75):
            n_i = 10 if inc == 25 else 30
            for k in range(40):
                rows.append(dict(congruency='i' if k < n_i else 'c',
                                 task_sequence='s' if k % 2 else 'r',
                                 incongruent_proportion=inc, switch_proportion=sw))
    md = pd.DataFrame(rows)
    data = rng.normal(size=(len(md), n_channels, N_TIMES))
    planted = ((md['congruency'] == 'i') & (md['incongruent_proportion'] == 25)).to_numpy()
    data[planted, :, 10:] += effect
    info = mne.create_info([f'CH{c}' for c in range(n_channels)], 100., 'eeg')
    epochs = mne.EpochsArray(data, info, tmin=-0.1, metadata=md, verbose=False)
    return {c: {MNE_OBJECT_TYPE: epochs[np.flatnonzero(md.eval(p['metadata_query']))]}
            for c, p in CONDITIONS.items()}


@pytest.fixture(scope='module')
def subjects():
    mne.set_log_level('ERROR')
    return {'S1': _subject_epochs(0), 'S2': _subject_epochs(1)}


def _cells(epochs):
    md = epochs.metadata
    return md.groupby(['congruency', 'task_sequence', 'switch_proportion']).size()


def test_real_labels_return_the_original_trials(subjects):
    out = permute_block_labels(subjects, CONDITIONS, 'incongruent_proportion',
                               ['congruency', 'task_sequence', 'switch_proportion'])
    for sub in subjects:
        for c in CONDITIONS:
            assert np.array_equal(out[sub][c][MNE_OBJECT_TYPE].get_data(),
                                  subjects[sub][c][MNE_OBJECT_TYPE].get_data())


def test_permutation_moves_only_the_block_label(subjects):
    strata = ['congruency', 'task_sequence', 'switch_proportion']
    out = permute_block_labels(subjects, CONDITIONS, 'incongruent_proportion', strata,
                               np.random.default_rng(3))
    moved = 0
    for sub in subjects:
        for c in CONDITIONS:
            before, after = subjects[sub][c][MNE_OBJECT_TYPE], out[sub][c][MNE_OBJECT_TYPE]
            # same count and the same mix of every other factor
            assert len(after) == len(before)
            pd.testing.assert_series_equal(_cells(after), _cells(before))
            moved += not np.array_equal(after.get_data(), before.get_data())
        # trials stay within their subject: the subject's pooled data is unchanged
        pooled = lambda d: np.sort(np.concatenate(
            [d[c][MNE_OBJECT_TYPE].get_data().ravel() for c in CONDITIONS]))
        assert np.array_equal(pooled(out[sub]), pooled(subjects[sub]))
    assert moved > 0


def test_conditions_outside_the_strata_raise(subjects):
    # task sequence is left out of the strata, and these conditions split on it
    by_sequence = {f'{c}_{s}': dict(metadata_query=f"{p['metadata_query']} and "
                                                   f"task_sequence == '{s}'")
                   for c, p in CONDITIONS.items() for s in 'rs'}
    data = {'S1': {f'{c}_{s}': {MNE_OBJECT_TYPE: subjects['S1'][c][MNE_OBJECT_TYPE][
        f"task_sequence == '{s}'"]} for c in CONDITIONS for s in 'rs'}}
    with pytest.raises(ValueError, match='trials after re-dealing'):
        for seed in range(20):   # some permutation will unbalance a cell
            permute_block_labels(data, by_sequence, 'incongruent_proportion',
                                 ['congruency', 'switch_proportion'],
                                 np.random.default_rng(seed))


def test_the_test_finds_planted_clusters_against_an_offset_null():
    rng = np.random.default_rng(0)
    n_perm, n_windows = 500, 40
    # an offset null, as when one block has fewer trials: zero is not chance
    null = rng.normal(-0.05, 0.01, size=(n_perm, n_windows))
    observed = rng.normal(-0.05, 0.01, size=n_windows)
    observed[10:16] += 0.05        # first decoded better
    observed[25:31] -= 0.05        # second decoded better
    table = block_permutation_test(observed, null)
    assert set(np.flatnonzero(table['cluster'] == 1)) == set(range(10, 16))
    assert set(np.flatnonzero(table['cluster'] == -1)) == set(range(25, 31))
    assert table['p'].between(0, 1).all()
    assert (table.loc[10:15, 'p'] <= 2 / (n_perm + 1)).all()
    # outside the planted runs the observed trace sits at the null's offset,
    # well below zero: tested against zero it would look like "second > first"
    assert (table.loc[:9, 'cluster'] == 0).all()


def _args(bootstraps=2):
    return SimpleNamespace(
        random_state=42, bootstraps=bootstraps, subjects=['S1', 'S2'], obs_axs=0, chans_axs=1,
        time_axs=-1, clf_model=LinearDiscriminantAnalysis(), n_splits=3, n_repeats=2,
        balance_method='subsample', balance_strata=True, explained_variance=0.9,
        window_size=10, step_size=10, n_shuffle_perms=50, sampling_rate=100,
        folds_as_samples=False, feature_mode='channels_x_time', condition_label=LWPC)


def test_decoding_the_planted_block_effect(subjects):
    """End to end on synthetic epochs: congruency is decoded better in the 25 %
    blocks after stimulus onset, and the permutations land near the null."""
    electrodes = {'lpfc': {s: [f'CH{c}' for c in range(4)] for s in subjects}}
    context = get_context_comparison_kwargs(LWPC)
    names = (context['condition_comparison_1'], context['condition_comparison_2'])
    comparisons = {n: get_comparisons(LWPC)[n] for n in names}
    perm = get_block_permutation_settings(LWPC)
    args = _args()
    traces, centres = block_permutation_differences(
        subjects, args, ['lpfc'], electrodes, comparisons, CONDITIONS, perm['column'],
        perm['strata'], [-1, 0, 1], seed=0, n_jobs=1)
    diffs = traces['lpfc']
    assert diffs.shape == (3, len(centres)) == (3, N_TIMES // 10)
    # windows after sample 10: 25 % decoded far better than 75 %
    assert (diffs[0, 1:] > 0.2).all()
    # the real labels go through the same path as block_difference_traces
    direct, _ = block_difference_traces(subjects, args, ['lpfc'], list(CONDITIONS),
                                        electrodes, comparisons)
    assert np.allclose(direct['lpfc'], diffs[0])
    # permuted labels spread the effect over both blocks
    assert (np.abs(diffs[1:, 1:]).mean() < diffs[0, 1:].mean())
