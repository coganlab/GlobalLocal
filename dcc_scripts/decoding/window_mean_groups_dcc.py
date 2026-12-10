"""Window-mean decoding in task-significant, non-significant and all electrodes
(and, given a labels table, the univariate effect electrodes),
at a matched electrode count (or each group whole, with
``WINDOW_MEAN_MATCH_ELECTRODES=false``), with membership-permutation tests between
them.

Called by ``decoding_dcc.main`` when ``args.window_mean_groups`` is on
(``WINDOW_MEAN_GROUPS=1`` through ``run_decoding_dcc.py``); the computation is
:mod:`src.analysis.decoding.window_mean_decoding`, this file loads, saves and
plots. Docs: ``docs/decoding.md`` §3.6.
"""
import json
import os

import numpy as np

from src.analysis.decoding.plots.electrode_curve import plot_accuracy_by_electrode_count
from src.analysis.decoding.plots.group_bars import plot_group_accuracy_bars
from src.analysis.decoding.window_mean_decoding import (
    accuracy_by_electrode_count, compare_electrode_groups, gain_from_added_electrodes,
    window_mean_dataset)
from src.analysis.utils.labeled_array_utils import (
    make_bootstrapped_roi_labeled_arrays_with_nan_trials_removed_for_each_channel)

# Spacing of the curve's linear grid, in electrodes (its log grid is 1, 2, 4, ...).
CURVE_STEP = 20


def electrode_groups(all_electrodes, sig_electrodes, roi, univariate=None):
    """``{'sig', 'nonsig', 'all'[, 'univariate']}`` -> set of
    ``'<subject>-<electrode>'`` names for one ROI: sig is the task-significant
    electrodes among all, nonsig the rest. ``univariate``, a set of
    ``(subject, electrode)`` pairs (e.g. every electrode with a congruency or
    switch-type main effect), adds that group, restricted to the ROI; it is left
    out when none of its electrodes are in the ROI."""
    every = {f"{s}-{e}" for s, es in all_electrodes.get(roi, {}).items() for e in es}
    sig = {f"{s}-{e}" for s, es in sig_electrodes.get(roi, {}).items() for e in es} & every
    groups = {'sig': sig, 'nonsig': every - sig, 'all': every}
    uni = {f"{s}-{e}" for s, e in (univariate or ())} & every
    if uni:
        groups['univariate'] = uni
    elif univariate is not None:
        print(f"[window-mean groups] {roi}: no univariate electrodes in this ROI, group left out")
    return groups


def univariate_group(args, rois, subjects_mne_objects):
    """The optional ``univariate`` group: ``(pairs, structure, source)``.

    * ``args.anova_labels_csv``: the table's ``anova_label_effect`` selection
      (correction, alpha, ROI from ``args.anova_label_*``), made on every trial,
      so every trial is decoded (circular for the table's own contrasts).
    * ``args.electrode_sets_json``: one set (``args.electrode_sets``, default
      ``union``) of a held-out selection (``score_electrode_selection_dcc.py``),
      and ``structure`` cut to the trials the selection did not use; every
      group is then decoded on those trials only.

    ``pairs`` is a set of ``(subject, electrode)``, ``source`` what goes in
    ``params.json``. Neither given: ``(None, subjects_mne_objects, None)``.
    """
    csv = getattr(args, 'anova_labels_csv', None)
    sets_json = getattr(args, 'electrode_sets_json', None)
    if csv and sets_json:
        raise ValueError("give the univariate group as anova_labels_csv or "
                         "electrode_sets_json, not both")
    if csv:
        from src.analysis.utils.anova_label_selection import (
            load_anova_label_electrodes, selected_pairs)
        pairs = selected_pairs(load_anova_label_electrodes(
            csv, effect=args.anova_label_effect, correction=args.anova_label_correction,
            alpha=args.anova_label_alpha, roi=args.anova_label_roi))
        return pairs, subjects_mne_objects, dict(
            labels_csv=str(csv), effect=args.anova_label_effect,
            correction=args.anova_label_correction, alpha=args.anova_label_alpha,
            roi=args.anova_label_roi, trials='all')
    if sets_json:
        from src.analysis.decoding.score_electrode_selection import held_out_electrode_sets
        names = getattr(args, 'electrode_sets', None) or ['union']
        if len(names) != 1:
            raise ValueError(f"window-mean groups take one univariate set; got {names}")
        sets, decode, sel = held_out_electrode_sets(sets_json, rois, subjects_mne_objects,
                                                    names=names)
        pairs = {(s, e) for by_sub in sets[names[0]].values()
                 for s, es in by_sub.items() for e in es}
        return pairs, decode, dict(
            electrode_sets_json=str(sets_json), set=names[0],
            method=sel.get('method', 'top'), frac_select=sel.get('frac_select'),
            trials='held out from selection' if sel.get('frac_select', 1) < 1 else 'all')
    return None, subjects_mne_objects, None


def run_window_mean_group_comparison(args, rois, condition_names, condition_comparisons,
                                     all_electrodes, sig_electrodes, subjects_mne_objects,
                                     save_dir):
    """Decode every comparison of the condition set from window means in each
    ROI's sig / nonsig / all electrodes and write, per comparison and ROI, into
    ``<save_dir>/window_mean_groups/<tag>/<comparison>/<roi>/``:
    ``accuracies.csv`` (group x bootstrap x repeat), ``summary.csv``,
    ``tests.csv`` (pairwise permutation p and Holm p), ``params.json`` and
    ``group_bars.png``/``.pdf``; with ``window_mean_curve_subsets`` > 0 also the
    accuracy-by-electrode-count curve, ``curve_accuracies.csv``,
    ``curve_summary.csv`` and ``electrode_curve.png``/``.pdf``.
    ``all_electrodes`` must already be filtered to the loaded epochs. Without
    electrode-count matching the tag ends in ``_unmatched``. With
    ``args.anova_labels_csv`` or ``args.electrode_sets_json`` set, a fourth
    group, ``univariate``, is decoded too (:func:`univariate_group`; a held-out
    selection also restricts every group to the held-out trials); matched, it
    then counts towards the smallest group's size."""
    univariate, subjects_mne_objects, univariate_source = univariate_group(
        args, rois, subjects_mne_objects)
    tmin, tmax = args.window_mean_tmin, args.window_mean_tmax
    n_boot = int(args.window_mean_bootstraps)
    curve_subsets = int(getattr(args, 'window_mean_curve_subsets', 0))
    chance_perm = int(getattr(args, 'window_mean_chance_perm', 0))
    added_perm = int(getattr(args, 'window_mean_added_perm', 0))
    match = getattr(args, 'window_mean_match_electrodes', True)
    if not match and args.window_mean_n_match is not None:
        raise ValueError("window_mean_n_match needs window_mean_match_electrodes; "
                         "unmatched, every group is decoded on all its electrodes")
    # '_univariate' (2026-11-30): a run with the univariate group lands beside
    # the one without it instead of overwriting it (the main-text curve has no
    # univariate line; the supplement's does).
    tag = (f"{args.condition_label}_{tmin:g}to{tmax:g}s_{n_boot}bts_"
           f"{args.window_mean_n_perm}perm_seed{args.random_state}"
           f"{'' if match else '_unmatched'}{'_univariate' if univariate else ''}"
           f"{f'_chance{chance_perm}perm' if chance_perm else ''}"
           f"{f'_added{added_perm}perm' if added_perm else ''}")
    out_root = os.path.join(save_dir, 'window_mean_groups', tag)

    # one pseudo-trial draw per bootstrap over ALL electrodes; each group is a
    # subset of its columns, so every group sees the same trials
    datasets = {(c, roi): [] for c in condition_comparisons for roi in rois}
    channels = {}
    for b in range(n_boot):
        arrays = make_bootstrapped_roi_labeled_arrays_with_nan_trials_removed_for_each_channel(
            rois=rois, subjects_data_objects=subjects_mne_objects,
            condition_names=condition_names, subjects=args.subjects,
            electrodes_per_subject_roi=all_electrodes, n_bootstraps=1,
            chans_axs=args.chans_axs, time_axs=args.time_axs,
            random_state=args.random_state + b, n_jobs=1)
        for roi, arrs in arrays.items():
            if not arrs:
                continue
            for comparison, strings in condition_comparisons.items():
                X, y, cats, chans = window_mean_dataset(
                    arrs[0], strings, time_range=(tmin, tmax),
                    balance_method=args.balance_method, balance_strata=args.balance_strata,
                    random_state=args.random_state + b)
                datasets[(comparison, roi)].append((X, y, cats))
                channels[(comparison, roi)] = chans
        print(f"[window-mean groups] bootstrap {b + 1}/{n_boot} built")

    for (comparison, roi), data in datasets.items():
        if not data:
            print(f"[window-mean groups] {comparison} / {roi}: no data, skipped")
            continue
        groups = electrode_groups(all_electrodes, sig_electrodes, roi, univariate)
        res = compare_electrode_groups(
            data, channels[(comparison, roi)], groups, n_match=args.window_mean_n_match,
            match_electrodes=match, n_perm=args.window_mean_n_perm, seed=args.random_state,
            n_jobs=args.n_jobs, clf=args.clf_model, explained_variance=args.explained_variance,
            n_splits=args.n_splits, n_repeats=args.n_repeats, n_chance_perm=chance_perm)
        out = os.path.join(out_root, comparison, roi)
        os.makedirs(out, exist_ok=True)
        res['accuracies'].to_csv(os.path.join(out, 'accuracies.csv'), index=False)
        res['summary'].to_csv(os.path.join(out, 'summary.csv'), index=False)
        res['tests'].to_csv(os.path.join(out, 'tests.csv'), index=False)
        if chance_perm:
            res['chance_tests'].to_csv(os.path.join(out, 'chance_tests.csv'), index=False)
            np.savez(os.path.join(out, 'chance_null.npz'), **res['chance_null'])
        if added_perm:
            # nonsig added to sig: does the whole ROI beat its task-responsive
            # electrodes by more than as many scrambled electrodes would?
            added = gain_from_added_electrodes(
                data, channels[(comparison, roi)], groups['sig'], groups['nonsig'],
                n_perm=added_perm, seed=args.random_state, n_jobs=args.n_jobs,
                clf=args.clf_model, explained_variance=args.explained_variance,
                n_splits=args.n_splits, n_repeats=args.n_repeats)
            added['test'].to_csv(os.path.join(out, 'added_test.csv'), index=False)
            np.save(os.path.join(out, 'added_null.npy'), added['null'])
            print(f"[window-mean groups] {comparison} / {roi}: nonsig added to sig\n"
                  f"{added['test'].to_string(index=False)}")
        with open(os.path.join(out, 'params.json'), 'w') as f:
            json.dump(dict(condition_label=args.condition_label, comparison=comparison, roi=roi,
                           time_range_s=[tmin, tmax], bootstraps=n_boot,
                           n_perm=args.window_mean_n_perm, chance_perm=chance_perm,
                           added_perm=added_perm,
                           match_electrodes=match,
                           n_match=res['n_match'],
                           group_sizes=res['group_sizes'], seed=args.random_state,
                           curve_subsets=curve_subsets, curve_step=CURVE_STEP,
                           classifier=args.clf_model_str,
                           explained_variance=args.explained_variance,
                           n_splits=args.n_splits, n_repeats=args.n_repeats,
                           epochs_root_file=args.epochs_root_file, subjects=args.subjects,
                           univariate=univariate_source),
                      f, indent=2)
        plot_group_accuracy_bars(res, os.path.join(out, 'group_bars'),
                                 title=f"{roi}: {comparison}, {tmin:g}-{tmax:g} s means"
                                       f"{'' if match else ', unmatched'}")
        if curve_subsets:
            curve = accuracy_by_electrode_count(
                data, channels[(comparison, roi)], groups, step=CURVE_STEP,
                n_subsets=curve_subsets, seed=args.random_state, n_jobs=args.n_jobs,
                clf=args.clf_model, explained_variance=args.explained_variance,
                n_splits=args.n_splits, n_repeats=args.n_repeats)
            curve['accuracies'].to_csv(os.path.join(out, 'curve_accuracies.csv'), index=False)
            curve['summary'].to_csv(os.path.join(out, 'curve_summary.csv'), index=False)
            plot_accuracy_by_electrode_count(
                curve, os.path.join(out, 'electrode_curve'),
                title=f"{roi}: {comparison}, {tmin:g}-{tmax:g} s means, "
                      f"{curve_subsets} random subsets x {n_boot} bootstraps per count")
        print(f"[window-mean groups] {comparison} / {roi}: "
              f"n_match = {res['n_match'] if match else 'off (each group whole)'}\n"
              f"{res['summary'].to_string(index=False)}\n{res['tests'].to_string(index=False)}\n"
              f"{res['chance_tests'].to_string(index=False)}")
