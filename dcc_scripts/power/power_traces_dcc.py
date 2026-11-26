
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

import sys
import os

# Get the absolute path to the directory containing the current script
try:
    current_file_path = os.path.abspath(__file__)
    current_script_dir = os.path.dirname(current_file_path)
except NameError:
    current_script_dir = os.getcwd()

# Navigate up two levels to get to the 'GlobalLocal' directory
project_root = os.path.abspath(os.path.join(current_script_dir, '..', '..'))

if project_root not in sys.path:
    sys.path.insert(0, project_root)

from ieeg.io import get_data
import mne
import numpy as np
import json

import matplotlib.pyplot as plt

from src.analysis.config import experiment_conditions
from src.analysis.config.plotting_parameters import plotting_parameters as plot_params
from src.analysis.config.condition_registry import (
    get_comparisons,
    get_conditions_obj,
    get_subtraction_pairs,
    get_anova_factors,
    get_anova_interactions,
)
import src.analysis.utils.general_utils as utils
from src.analysis.power.power_traces import (
    DIRECTION_TEST_SUBDIR,
    make_multi_channel_evokeds_for_all_conditions_and_rois,
    plot_power_traces_for_all_rois,
    plot_direction_test_traces,
    create_subtracted_evokeds_dict,
    time_perm_cluster_between_two_evokeds,
    process_windowed_data_for_anova,
    run_windowed_anova_cluster_correction,
    anova_results_to_interaction_results_for_plotting,
    plot_anova_interaction_results,
    run_within_electrode_windowed_anova_cluster_correction,
)

from src.analysis.vis.power_traces_anova_f_traces_vis import (
    plot_per_electrode_power_traces,
    plot_per_electrode_F_traces,
)

def main(args):
    # ------------------------------------------------------------------
    # 1. Resolve LAB_root
    # ------------------------------------------------------------------
    if args.LAB_root is None:
        HOME = os.path.expanduser("~")
        USER = os.path.basename(HOME)

        if os.name == 'nt':  # Windows
            LAB_root = os.path.join(HOME, "Box", "CoganLab")
        elif sys.platform == 'darwin':  # macOS
            LAB_root = os.path.join(HOME, "Library", "CloudStorage",
                                    "Box-Box", "CoganLab")
        else:  # Linux (cluster)
            if os.path.exists(f"/cwork/{USER}"):
                LAB_root = f"/cwork/{USER}"
            else:
                LAB_root = os.path.join(HOME, "CoganLab")
    else:
        LAB_root = args.LAB_root

    # ------------------------------------------------------------------
    # 2. Resolve conditions / comparisons / subtraction_pairs / anova
    #    config from the registry, driven by condition_label.
    # ------------------------------------------------------------------
    condition_label = args.condition_label
    conditions = get_conditions_obj(condition_label)
    condition_names = list(conditions.keys())
    condition_comparisons = get_comparisons(condition_label)
    subtraction_pairs = get_subtraction_pairs(condition_label)
    anova_factors = get_anova_factors(condition_label)
    anova_interactions = get_anova_interactions(condition_label)

    conditions_save_name = utils.get_conditions_save_name(
        conditions, experiment_conditions, len(args.subjects)
    )

    # ------------------------------------------------------------------
    # 3. Build save dir, electrodes, mne objects
    # ------------------------------------------------------------------
    config_dir = os.path.join(project_root, 'src', 'analysis', 'config')
    subjects_electrodestoROIs_dict = utils.make_or_load_subjects_electrodes_to_ROIs_dict(
        subjects=args.subjects, save_dir=config_dir,
        filename='subjects_electrodestoROIs_dict.json'
    )

    layout = get_data(args.task, root=LAB_root)
    
    if args.save_dir:
        save_dir = args.save_dir
    else:
        save_dir = os.path.join(layout.root, 'derivatives', 'freqFilt', 'figs',
                                f"{args.epochs_root_file}", f"anova_{args.anova_unit}")
        
    os.makedirs(save_dir, exist_ok=True)
    print(f"Save directory created or already exists at: {save_dir}")

    sig_chans_per_subject = utils.get_sig_chans_per_subject(
        args.subjects, args.epochs_root_file, task=args.task, LAB_root=LAB_root
    )

    rois = list(args.rois_dict.keys())
    all_electrodes_per_subject_roi, sig_electrodes_per_subject_roi = \
        utils.make_sig_electrodes_per_subject_and_roi_dict(
            args.rois_dict, subjects_electrodestoROIs_dict, sig_chans_per_subject
        )

    subjects_mne_objects = utils.create_subjects_mne_objects_dict(
        subjects=args.subjects, epochs_root_file=args.epochs_root_file,
        conditions=conditions, task=args.task,
        just_HG_ev1_rescaled=True, acc_trials_only=args.acc_trials_only
    )

    if args.electrodes == 'all':
        raw_electrodes = all_electrodes_per_subject_roi
        elec_string_to_add_to_filename = 'all_elecs'
    elif args.electrodes == 'sig':
        raw_electrodes = sig_electrodes_per_subject_roi
        elec_string_to_add_to_filename = 'sig_elecs'
    else:
        raise ValueError("electrodes input must be set to all or sig")

    electrodes = utils.filter_electrode_lists_against_subjects_mne_objects(
        rois, raw_electrodes, subjects_mne_objects
    )

    dropped_electrodes, _ = utils.find_difference_between_two_electrode_lists(
        raw_electrodes, electrodes
    )
    print("\n--- Summary of Dropped Electrodes ---")
    total_dropped = 0
    for roi, sub_dict in dropped_electrodes.items():
        if not sub_dict:
            continue
        print(f"ROI: {roi}")
        for sub, elec_list in sub_dict.items():
            if elec_list:
                print(f"  - Subject {sub}: Dropped {len(elec_list)} electrode(s)")
                total_dropped += len(elec_list)
    print(f"Total electrodes dropped across all subjects/ROIs: {total_dropped}")
    print("-------------------------------------\n")

    # ------------------------------------------------------------------
    # 3b. Optionally filter electrodes to those flagged in a prior
    #     within-electrode ANOVA run.
    # ------------------------------------------------------------------

    if getattr(args, 'anova_labels_csv', None):
        from src.analysis.utils.anova_label_selection import (
            load_anova_label_electrodes, selected_pairs)
        selection = load_anova_label_electrodes(
            args.anova_labels_csv, effect=args.anova_label_effect,
            correction=args.anova_label_correction, alpha=args.anova_label_alpha,
            roi=args.anova_label_roi)
        keep = selected_pairs(selection)
        for roi_name in rois:
            for sub, elec_list in electrodes[roi_name].items():
                electrodes[roi_name][sub] = [e for e in elec_list if (sub, e) in keep]
        remaining = sum(len(v) for d in electrodes.values() for v in d.values())
        if not remaining:
            raise ValueError("anova_labels.csv selection matched zero loaded electrodes; "
                             "check subject/electrode names, ROI, effect, and correction")
        print(f"[anova-labels] {remaining} electrodes remain for "
              f"{args.anova_label_effect} ({args.anova_label_correction})")

    # ------------------------------------------------------------------
    # 3b'. Optionally use one electrode set from a score-selection file
    #      (score_electrode_selection_dcc.py), on the trials that selection
    #      did not use, so the traces are not measured on the trials that
    #      chose the electrodes. docs/decoding.md §3.7.
    # ------------------------------------------------------------------
    if getattr(args, 'electrode_sets_json', None):
        if getattr(args, 'anova_labels_csv', None):
            raise ValueError("electrode_sets_json already defines the electrodes; it cannot "
                             "be combined with anova_labels_csv")
        from src.analysis.decoding.score_electrode_selection import held_out_electrode_sets
        sets, subjects_mne_objects, _ = held_out_electrode_sets(
            args.electrode_sets_json, rois, subjects_mne_objects, names=[args.electrode_set])
        electrodes = sets[args.electrode_set]
        remaining = sum(len(v) for d in electrodes.values() for v in d.values())
        if not remaining:
            raise ValueError(f"electrode set {args.electrode_set!r} matched zero loaded electrodes")
        print(f"[score-selection] {remaining} electrodes in set {args.electrode_set!r}, "
              f"decode-side trials only")

    # ------------------------------------------------------------------
    # 3c. Drop named electrodes.
    #     One electrode with a large excursion moves the across-electrode mean
    #     by excursion/n_electrodes, which for a ~170-electrode ROI is enough
    #     to put a visible feature on the trace and a cluster on the ANOVA.
    #     `diagnose_electrode_deviations.py` names the culprits; this is how
    #     you take them out. Entries are "CHAN" (all subjects) or "SUB:CHAN".
    # ------------------------------------------------------------------
    exclude = getattr(args, 'exclude_electrodes', None) or []
    if exclude:
        from src.analysis.utils.electrode_exclusion import (
            filter_out_excluded_electrodes)
        electrodes, n_dropped = filter_out_excluded_electrodes(electrodes, exclude)
        remaining = sum(len(v) for d in electrodes.values() for v in d.values())
        print(f"[exclude-electrodes] dropped {n_dropped} electrode(s) matching "
              f"{sorted(exclude)}; {remaining} remain")


    # ------------------------------------------------------------------
    # 4. Build evokeds for all conditions
    # ------------------------------------------------------------------
    evks_dict_elecs = make_multi_channel_evokeds_for_all_conditions_and_rois(
        subjects_mne_objects, args.subjects, rois, condition_names, electrodes
    )

    # ------------------------------------------------------------------
    # 5. Statistical testing
    # ------------------------------------------------------------------
    significant_clusters = {}
    interaction_clusters = {}
    interaction_results = None

    # N2 direction tests. `direction_panels` says what each of the three tests
    # plots (which evoked dict, which two traces, how to name the figure);
    # `direction_clusters` / `direction_p_values` / `direction_deltas` carry the
    # per-ROI result. Filled only by the interaction branch below; consumed by
    # the figure block in §7b and the save block in §8.
    direction_panels = {}
    direction_clusters = {}
    direction_p_values = {}
    direction_deltas = {}
    
    # a single condition (e.g., stimulus_all_conditions) has nothing to compare, so no test applies: plot the traces alone and record that no stats ran
    if len(condition_names) < 2:
        print(f"\n[stats] '{condition_label}' has one condition; skipping stats.")
        args.statistical_method = 'none'

    if args.statistical_method == 'time_perm_cluster':
        print("\nRunning statistical tests comparing TWO conditions")
        if len(condition_names) != 2:
            raise ValueError("Time perm cluster stats requires exactly two conditions.")

        p_values_dict = {}
        condition1_name, condition2_name = condition_names

        for roi in rois:
            print(f"-- Processing ROI: {roi} --")
            try:
                evoked_cond1_this_roi = evks_dict_elecs[condition1_name][roi]
                evoked_cond2_this_roi = evks_dict_elecs[condition2_name][roi]

                mask_roi, p_values = time_perm_cluster_between_two_evokeds(
                    evoked_cond1_this_roi, evoked_cond2_this_roi,
                    p_thresh=args.p_thresh_for_time_perm_cluster_stats,
                    p_cluster=args.p_cluster, n_perm=args.n_perm,
                    tails=args.tails, axis=0, stat_func=args.stat_func,
                    ignore_adjacency=None,
                    permutation_type=args.permutation_type,
                    vectorized=True, n_jobs=args.n_jobs, seed=None, verbose=True,
                )

                significant_clusters[roi] = mask_roi
                p_values_dict[roi] = p_values
            except KeyError:
                print(f"   Skipping ROI {roi}: Missing prepared evoked data for "
                      f"one or both conditions.")

    elif args.statistical_method == 'time_perm_cluster_interaction':
        # ---- Follow-up DIRECTION tests for a 2x2 design (LWPC / LWPS) ------
        # anova_lm reports F, and F = t^2 for a 1-df term, so the ANOVA says an
        # interaction EXISTS but not which way it goes. These three follow-ups
        # recover the sign, all on the (n_electrodes, n_times) unit the traces
        # already use:
        #  1. simple effect in the 25% block (i-c | 25%)
        #  2. simple effect in the 75% block (i-c | 75%)
        #  3. the interaction: test 1's difference wave against 2's
        #     = the difference-of-differences, oriented LOW minus HIGH.
        if not subtraction_pairs:
            raise ValueError(
                f"condition_label '{condition_label}' has no 'subtraction_pairs'; "
                f"the interaction follow-up needs two simple-effect pairs.")
            
        usable = [p for p in subtraction_pairs
                    if p[0] in evks_dict_elecs and p[1] in evks_dict_elecs]
        # Orientation is pinned LOW-first so a POSITIVE effect means the condition
        # effect SHRINKS in the high-proportion block (adaptation, matching
        # behavior). The registry lists high first -- select by name, don't rely
        # on list order.
        try:
            low_pair = next(p for p in usable if '25' in p[0])
            high_pair = next(p for p in usable if '75' in p[0])
        except StopIteration:
            raise ValueError(
                f"interaction follow-up needs one 25% and one 75% subtraction "
                f"pair; registry gave {usable}"
            )
        
        diffs = create_subtracted_evokeds_dict(
            evks_dict_elecs, [low_pair, high_pair], rois)
        low_name, high_name = '-'.join(low_pair), '-'.join(high_pair)
        print(f"\nInteraction follow-up: ({low_name}) vs ({high_name})")
        print("  positive delta = condition effect SHRINKS in the 75% block")

        # One entry per test. `evks`/`traces` are what the figure draws (and what
        # the test compares, which is the point -- the bar belongs to the traces
        # under it). `label` is the printed name, kept as-is so the slurm logs
        # stay greppable. `stem` goes in the filename.
        direction_panels = {
            'simple_low': {
                'label': f'simple_{low_name}', 'stem': low_name,
                'evks': evks_dict_elecs, 'traces': [low_pair[0], low_pair[1]],
                'title': f'{low_name} (simple effect, low-proportion block)',
            },
            'simple_high': {
                'label': f'simple_{high_name}', 'stem': high_name,
                'evks': evks_dict_elecs, 'traces': [high_pair[0], high_pair[1]],
                'title': f'{high_name} (simple effect, high-proportion block)',
            },
            'interaction': {
                'label': 'interaction', 'stem': 'low_minus_high',
                'evks': diffs, 'traces': [low_name, high_name],
                'title': f'({low_name}) vs ({high_name}) — positive = effect '
                         f'shrinks in the high-proportion block',
            },
        }
        direction_clusters = {k: {} for k in direction_panels}
        direction_p_values = {k: {} for k in direction_panels}
        direction_deltas = {k: {} for k in direction_panels}

        p_values_dict = {}
        for roi in rois:
            print(f"-- Processing ROI: {roi} --")
            d_low, d_high = diffs[low_name][roi], diffs[high_name][roi]
            if d_low is None or d_high is None:
                print(f"    Skipping ROI {roi}: missing evoked data.")
                continue

            for test_key, panel in direction_panels.items():
                test_name = panel['label']
                name1, name2 = panel['traces']
                e1 = panel['evks'][name1][roi]
                e2 = panel['evks'][name2][roi]
                if e1 is None or e2 is None:
                    continue
                mask, pvals = time_perm_cluster_between_two_evokeds(
                    e1, e2,
                    p_thresh=args.p_thresh_for_time_perm_cluster_stats,
                    p_cluster=args.p_cluster, n_perm=args.n_perm,
                    tails=args.tails, axis=0, stat_func=args.stat_func,
                    ignore_adjacency=None,
                    permutation_type=args.permutation_type,
                    vectorized=True, n_jobs=args.n_jobs, seed=None, verbose=True
                )
                # The signed effect the F discards. Report it next to the mask --
                # a cluster with no sign attached is what got us here.
                delta = (e1.data - e2.data).mean(axis=0)
                m = np.asarray(mask, bool).ravel()
                inside = (m.shape == delta.shape) and m.any()
                print(f"   [{test_name}] mean delta "
                    f"{'in sig cluster' if inside else 'over epoch (n.s.)'}: "
                    f"{(delta[m] if inside else delta).mean():+.5f}")

                # Kept per test so each one gets its own figure (§7b) and its
                # own npz (§8), instead of the interaction mask being the only
                # one that survives the run.
                direction_clusters[test_key][roi] = mask
                direction_p_values[test_key][roi] = pvals
                direction_deltas[test_key][roi] = delta

                if test_key == 'interaction':
                    interaction_clusters[roi] = mask
                    p_values_dict[roi] = pvals

    elif args.statistical_method == 'anova':
        # anova_interactions may legitimately be empty (single main-effect ANOVA);
        # we only require at least one factor to run the ANOVA.
        if not anova_factors:
            raise ValueError(
                f"condition_label '{condition_label}' has no 'anova_factors' "
                f"in the registry."
            )

        # Pull a representative evoked to get the full time vector
        ref_evk = next(
            (evks_dict_elecs[c][r] for c in condition_names for r in rois
             if evks_dict_elecs[c][r] is not None and evks_dict_elecs[c][r].data.shape[0] > 0),
            None,
        )
        if ref_evk is None:
            raise RuntimeError("No usable evoked data found for ANOVA path.")
        full_times = ref_evk.times

        windowed_data = process_windowed_data_for_anova(
            subjects_mne_objects, condition_names, rois, args.subjects,
            electrodes, window_size=args.window_size,
            step_size=args.step_size, sampling_rate=args.sampling_rate,
        )

        if args.anova_unit == 'roi':
            print(f"\nRunning across-electrode ANOVA cluster correction across "
                  f"{len(rois)} ROI(s) with {args.n_perm} permutations")
            anova_cluster_results, window_centers = run_windowed_anova_cluster_correction(
                windowed_data, conditions, anova_factors, rois, args.subjects,
                electrodes_per_subject_roi=electrodes,
                times=full_times,
                window_size=args.window_size, step_size=args.step_size,
                sampling_rate=args.sampling_rate,
                n_perm=args.n_perm,
                percentile=int(100 * (1 - args.p_thresh_for_time_perm_cluster_stats)),
                cluster_percentile=int(100 * (1 - args.p_cluster)),
                split_clusters_by_sign=args.split_clusters_by_sign,
                cluster_stat=getattr(args, 'cluster_stat', 'extent'),
                seed=42, n_jobs=args.n_jobs, verbose=True,
            )
            # The interaction mega-plot only makes sense for a factorial design;
            # for a single main-effect ANOVA there are no interactions to plot.
            if anova_interactions:
                interaction_results = anova_results_to_interaction_results_for_plotting(
                    anova_cluster_results, anova_interactions,
                )
            else:
                interaction_results = None

            # Bars for the trace figures, which otherwise get none in this mode:
            # a one-factor design's main effect goes on its condition traces, and
            # a design's single interaction goes on the difference waves (the
            # subtraction pairs are that interaction's two simple effects).
            for roi, by_effect in anova_cluster_results.items():
                if len(anova_factors) == 1:
                    significant_clusters[roi] = by_effect[f'C({anova_factors[0]})']['sample_mask']
                if interaction_results and len(anova_interactions) == 1:
                    info = interaction_results.get(roi, {}).get(anova_interactions[0]['name'])
                    if info is not None:
                        interaction_clusters[roi] = info['mask']
            within_elec_summary = None
            within_elec_skipped = None

        else:   # 'electrode'
            print(f"\nRunning within-electrode ANOVA cluster correction across "
                  f"{len(rois)} ROI(s) with {args.n_perm} permutations")
            # The run dir holds summary.csv and sig_electrodes_*.json, with the
            # BH-FDR taken across the ROI's electrodes, so runs on different ROI
            # definitions must not share it (same tag as the metadata json).
            run_label = f'{conditions_save_name}_{"-".join(rois)}'
            (anova_cluster_results, window_centers,
             within_elec_summary, within_elec_skipped) = \
                run_within_electrode_windowed_anova_cluster_correction(
                    windowed_data, conditions, anova_factors, rois, args.subjects,
                    electrodes_per_subject_roi=electrodes,
                    times=full_times,
                    window_size=args.window_size, step_size=args.step_size,
                    sampling_rate=args.sampling_rate,
                    n_perm=args.n_perm,
                    percentile=int(100 * (1 - args.p_thresh_for_time_perm_cluster_stats)),
                    cluster_percentile=int(100 * (1 - args.p_cluster)),
                    min_trials_per_cell=args.min_trials_per_cell,
                    split_clusters_by_sign=args.split_clusters_by_sign,
                    seed=42, n_jobs=args.n_jobs, verbose=True,
                    save_dir=save_dir, run_label=run_label,
                )
            # In within-electrode mode the 16-condition mega-plot doesn't make
            # sense (results are per-electrode, not ROI-aggregated). Skip it.
            interaction_results = None

            # Per-electrode power traces: one subplot per electrode, paginated.
            per_elec_pt_dir = os.path.join(save_dir, 'per_electrode_power_traces')
            os.makedirs(per_elec_pt_dir, exist_ok=True)
            print(f"\nPlotting per-electrode power traces to: {per_elec_pt_dir}")
            plot_per_electrode_power_traces(
                subjects_mne_objects, rois, condition_names,
                electrodes_per_subject_roi=electrodes,
                plotting_parameters=plot_params,
                save_dir=per_elec_pt_dir,
                error='sem',
            )
            plt.close('all')

            # Per-electrode F traces: one subplot per electrode, paginated,
            # one figure per (roi, effect). Reads the per-electrode npz files
            # written by the within-electrode ANOVA above.
            within_run_dir = os.path.join(save_dir, run_label)
            per_elec_f_dir = os.path.join(save_dir, 'per_electrode_F_traces')
            os.makedirs(per_elec_f_dir, exist_ok=True)
            print(f"\nPlotting per-electrode F traces to: {per_elec_f_dir}")
            if within_elec_summary is not None and not within_elec_summary.empty:
                effects = list(within_elec_summary['effect'].unique())
                for roi in rois:
                    for effect in effects:
                        plot_per_electrode_F_traces(
                            within_run_dir, roi, effect,
                            save_dir=per_elec_f_dir,
                            sample_window_centers=window_centers,
                        )
                        plt.close('all')
            else:
                print("[per-electrode F traces] no within-electrode summary; "
                      "skipping.")
            
    # ------------------------------------------------------------------
    # 6. Plotting
    # ------------------------------------------------------------------
    plot_power_traces_for_all_rois(
        evks_dict_elecs, rois, condition_names, conditions_save_name, plot_params,
        args.window_size, args.sampling_rate,
        # A one-factor design shows its main effect; a 2x2 (lwpc/lwps) shows
        # its interaction, the effect those four traces are plotted to show.
        significant_clusters=significant_clusters or interaction_clusters or None,
        save_dir=save_dir,
        error_type='sem',
        plot_style=args.plot_style,
        save_name_suffix=elec_string_to_add_to_filename,
    )

    # If we ran the ANOVA cluster correction, draw the 16-condition mega-plot
    # with 4 stacked interaction-cluster bars + one 4-trace plot per interaction.
    if interaction_results is not None:
        plot_anova_interaction_results(
            evks_dict_elecs, conditions, condition_names, conditions_save_name,
            rois, anova_interactions, interaction_results,
            plot_style=args.plot_style, save_dir=save_dir,
            save_name_suffix=elec_string_to_add_to_filename, error_type='sem',
        )

    # ------------------------------------------------------------------
    # 7. Subtraction-pair plotting (driven by registry)
    # ------------------------------------------------------------------
    if subtraction_pairs:
        # All names needed must be present in evks_dict_elecs
        usable_pairs = [p for p in subtraction_pairs
                        if p[0] in evks_dict_elecs and p[1] in evks_dict_elecs]
        if usable_pairs:
            subtracted_evks_dict_elecs = create_subtracted_evokeds_dict(
                evks_dict_elecs, usable_pairs, rois
            )
            sub_pair_names = ['-'.join(pair) for pair in usable_pairs]
            sub_save_name = (f"{condition_label}_subtractions_{len(args.subjects)}_subjects")
            plot_power_traces_for_all_rois(
                subtracted_evks_dict_elecs, rois, sub_pair_names, sub_save_name,
                plot_params, save_dir=save_dir,
                window_size=args.window_size, sampling_rate=args.sampling_rate,
                significant_clusters=interaction_clusters or None,
                error_type='sem',
                # Difference waves are smaller than the raw traces, so the entry
                # point may give them their own limits; absent that, same style.
                plot_style=getattr(args, 'subtraction_plot_style', None) or args.plot_style,
                save_name_suffix=elec_string_to_add_to_filename,
            )
        else:
            print("[subtraction] No usable subtraction pairs (condition keys "
                  "missing from evks_dict).")

    # ------------------------------------------------------------------
    # 7b. N2 direction-test figures — one per test, not one for the set.
    #
    # The subtraction figure above draws both difference waves with the
    # INTERACTION bar on them, so the two simple effects have no figure of
    # their own: you can see that the effect changed across blocks, but not
    # whether either block had an effect to begin with, which is step 1 of
    # reading N2. Each test gets its own figure here, carrying its own bar.
    # ------------------------------------------------------------------
    if direction_panels:
        print(f"\nPlotting N2 direction-test figures to: "
              f"{os.path.join(save_dir, DIRECTION_TEST_SUBDIR)}")
        plot_direction_test_traces(
            direction_panels, direction_clusters, rois,
            condition_label, len(args.subjects), plot_params,
            save_dir=save_dir,
            window_size=args.window_size, sampling_rate=args.sampling_rate,
            error_type='sem',
            plot_style=args.plot_style,
            save_name_suffix=elec_string_to_add_to_filename,
        )

    # ------------------------------------------------------------------
    # 8. Save results
    # ------------------------------------------------------------------

    for condition_name in condition_names:
        for roi in rois:
            evk = evks_dict_elecs[condition_name][roi]
            if evk is not None:
                np.savez(
                    os.path.join(
                        utils._subdir(save_dir, roi),
                        f'{conditions_save_name}_{condition_name}_{roi}_evoked.npz'
                    ),
                    data=evk.data, times=evk.times, ch_names=evk.ch_names
                )

    if significant_clusters:
        np.savez(
            os.path.join(utils._subdir(save_dir, roi),
                         f'{conditions_save_name}_significant_clusters.npz'),
            **significant_clusters
        )

    # The three N2 masks used to exist only on stdout and, for the interaction,
    # as a bar drawn on a figure. Persist them so a direction can be re-read,
    # re-plotted, or checked against the segregation scores without re-running.
    for test_key, by_roi in direction_clusters.items():
        for roi, mask in by_roi.items():
            np.savez(
                os.path.join(
                    utils._subdir(save_dir, roi),
                    f'{conditions_save_name}_{roi}_n2_direction_{test_key}_cluster.npz'
                ),
                mask=np.asarray(mask, bool),
                cluster_p_values=np.asarray(direction_p_values[test_key][roi]),
                # Signed, averaged over electrodes, per timepoint: positive
                # means the condition effect shrinks in the high-proportion
                # block. This is the number F throws away.
                delta=direction_deltas[test_key][roi],
                traces=np.array(direction_panels[test_key]['traces']),
            )

    if interaction_results is not None:
        # Persist as one file per ROI / interaction (masks + p values)
        for roi, by_inter in interaction_results.items():
            for inter_name, info in by_inter.items():
                np.savez(
                    os.path.join(
                        utils._subdir(save_dir, roi),
                        f'{conditions_save_name}_{roi}_{inter_name}_interaction_cluster.npz'
                    ),
                    mask=info['mask'],
                    t_obs=info['t_obs'],
                    cluster_p_values=info['cluster_p_values'],
                )
                
    if args.statistical_method == 'anova' and args.anova_unit == 'roi':
        try:
            anova_save_dir = os.path.join(save_dir, 'anova_F_traces')
            os.makedirs(anova_save_dir, exist_ok=True)
            for roi, by_effect in anova_cluster_results.items():
                for eff, info in by_effect.items():
                    safe_eff = eff.replace(':', '_x_').replace('C(', '').replace(')', '')
                    np.savez(
                        os.path.join(anova_save_dir,
                                    f'{conditions_save_name}_{roi}_{safe_eff}.npz'),
                        observed_F=info['observed_F'],
                        null_F=info['null_F'],
                        window_mask=info['window_mask'],
                        sample_mask=info['sample_mask'],
                        # F = t^2 for a 1-df term, so observed_F carries no sign.
                        # These three hold the direction it discards; all are already
                        # computed by run_windowed_anova_cluster_correction and were
                        # simply were written out.
                        signed_contrast=info['signed_contrast'], # positive values here currently read as congruency effect shrinks in the 25% incongruent block relative to the 75% incongruent block. Flip it when reading.
                        pos_window_mask=info['pos_window_mask'],
                        neg_window_mask=info['neg_window_mask']
                    )
        except NameError:
            pass

    metadata = {
        'condition_label': condition_label,
        'condition_names': condition_names,
        'rois': rois,
        'conditions_save_name': conditions_save_name,
        'sfreq': args.sampling_rate,
        'statistical_method': args.statistical_method,
        'anova_factors': anova_factors,
        'anova_interactions': [
            {'name': i['name'], 'factors': i['factors'],
             'label': i.get('label', i['name'])}
            for i in anova_interactions
        ] if anova_interactions else [],
        # Every entry-point setting (subjects, electrodes, n_perm, thresholds,
        # windows, ...), so the file records what produced the outputs beside it.
        'run_parameters': {k: v for k, v in vars(args).items()
                           if k not in ('plot_style', 'subtraction_plot_style')},
    }
    # One file per condition set and ROI set: runs of the same conditions on
    # other ROIs share save_dir and would otherwise overwrite it.
    with open(os.path.join(save_dir,
                           f'{conditions_save_name}_{"-".join(rois)}_metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2, default=str)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        pass
    else:
        print("This script should be called via run_power_traces_dcc.py")
        print("Direct command-line execution is not supported with complex parameters.")
        sys.exit(1)
