import sys
import os

try:
    current_file_path = os.path.abspath(__file__)
    current_script_dir = os.path.dirname(current_file_path)
except NameError:
    current_script_dir = os.getcwd()

project_root = os.path.abspath(os.path.join(current_script_dir, '..', '..'))

if project_root not in sys.path:
    sys.path.insert(0, project_root)

from ieeg.navigate import channel_outlier_marker, trial_ieeg, crop_empty_data, outliers_to_nan
from ieeg.io import raw_from_layout, get_data
from ieeg.calc.stats import time_perm_cluster
from ieeg.decoding.models import PcaLdaClassification
from ieeg.calc.oversample import MinimumNaNSplit

import mne
import numpy as np
import pandas as pd
import json
import pickle

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from joblib import Parallel, delayed
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from src.analysis.config import experiment_conditions
from src.analysis.config.condition_registry import (
    get_comparisons,
    get_display_name,
    get_trace_labels,
)

from src.analysis.utils.general_utils import (
    make_or_load_subjects_electrodes_to_ROIs_dict,
    load_subjects_electrodes_to_ROIs_dict,
    identify_bad_channels_by_trial_nan_rate,
    impute_trial_nans_by_channel_mean,
    create_subjects_mne_objects_dict,
    filter_electrode_lists_against_subjects_mne_objects,
    find_difference_between_two_electrode_lists,
    print_summary_of_dropped_electrodes,
    get_conditions_save_name,
    get_default_LAB_root,
    get_sig_chans_per_subject,
    make_sig_electrodes_per_subject_and_roi_dict,
)

from src.analysis.utils.labeled_array_utils import (
    put_data_in_labeled_array_per_roi_subject,
    remove_nans_from_labeled_array,
    remove_nans_from_all_roi_labeled_arrays,
    concatenate_conditions_by_string,
    get_data_in_time_range,
    make_bootstrapped_roi_labeled_arrays_with_nan_trials_removed_for_each_channel,
)

from src.analysis.decoding.decoding import (
    get_and_plot_confusion_matrix_for_rois_jim,
    Decoder,
    windower,
    get_confusion_matrices_for_rois_time_window_decoding_jim,
    compute_accuracies,
    plot_true_vs_shuffle_accuracies,
    plot_accuracies_with_multiple_sig_clusters,
    plot_accuracies_nature_style,
    make_pooled_shuffle_distribution,
    find_significant_clusters_of_series_vs_distribution_based_on_percentile,
    compute_pooled_bootstrap_statistics,
    do_time_perm_cluster_comparing_two_true_bootstrap_accuracy_distributions,
    do_mne_paired_cluster_test,
    get_pooled_accuracy_distributions_for_comparison,
    get_time_averaged_confusion_matrix,
    cluster_perm_paired_ttest_by_duration,
    run_two_one_tailed_tests_with_time_perm_cluster,
    extract_pooled_cm_traces,
    plot_cm_traces_nature_style,
    run_context_comparison_analysis,
    plot_cross_block_overlay,
)


from src.analysis.decoding.process_bootstrap import process_bootstrap
from src.analysis.decoding.run_visualization_debug import run_visualization_debug
from src.analysis.decoding.run_debug_cm_traces import run_debug_cm_traces
from src.analysis.decoding.run_aggregate_and_plot_time_averaged_cms import run_aggregate_and_plot_time_averaged_cms
from src.analysis.decoding.run_context_comparisons import run_all_context_comparisons

from src.analysis.decoding.anova_electrode_selection import (
    decoding_figure_title,
    electrode_set_counts,
    electrode_set_counts_for_roi,
    electrode_set_slug,
    short_decoding_figure_title,
)
from src.analysis.decoding.run_anova_electrode_selection import (
    build_anova_selected_electrode_sets,
)

from src.analysis.decoding.run_coupling_electrode_selection import (
    build_coupling_selected_electrode_sets,
)
'''
when adding a new condition to decoding -
1. update config/condition_registry.py

'''
def run_decoding_for_one_electrode_set(
    args,
    rois,
    condition_names,
    condition_comparisons,
    electrodes,
    subjects_mne_objects,
    base_save_dir,
    elec_string_to_add_to_filename,
    folds_info_str,
    electrode_set_name=None,
):
    """Run the whole bootstrap decoding battery on ONE electrode set.

    Pulled out of ``main`` so the same battery can be run several times over
    different electrode sets in a single job (LWPC-only, LWPS-only, overlap, …)
    without re-loading the epochs. With ``electrode_set_name=None`` this is
    exactly the pre-existing single-run behaviour, writing to the same
    directory as before.

    Every figure produced here is titled with **what is being decoded** and
    **which electrodes it was decoded from**, and every filename carries the
    condition label and the electrode-set slug, because with several sets in
    flight an untitled accuracy trace is unattributable.
    """
    if electrode_set_name:
        set_slug = electrode_set_slug(electrode_set_name)
        save_dir = os.path.join(base_save_dir, f"elecset_{set_slug}")
        elec_string_to_add_to_filename = f"{elec_string_to_add_to_filename}_elecset-{set_slug}"
        set_label = electrode_set_name
    else:
        save_dir = base_save_dir
        set_label = elec_string_to_add_to_filename
    os.makedirs(save_dir, exist_ok=True)

    def elec_desc(roi):
        """Per-ROI electrode-set description for figure titles."""
        n_elec, n_subs = electrode_set_counts_for_roi(electrodes, roi)
        return f"{set_label} electrodes (n = {n_elec}, {n_subs} subjects)"

    n_total, n_subs_total = electrode_set_counts(electrodes)
    print(f"\n{'='*20} DECODING ON ELECTRODE SET '{set_label}' "
          f"({n_total} electrodes, {n_subs_total} subjects) {'='*20}\n")
    print(f"  save_dir: {save_dir}")
    if n_total == 0:
        print(f"  ✗ Electrode set '{set_label}' is empty; skipping.")
        return None

    # get the confusion matrix using the downsampled version
    # add elec and subject info to filename 6/11/25
    other_string_to_add = (
        f"{elec_string_to_add_to_filename}_{str(len(args.subjects))}_subjects_{folds_info_str}_ev_{args.explained_variance}"
    )
    # append left out subject to file name for leave-one-subject out decoding debugging. Can delete after. 4/28/26.
    if getattr(args, 'held_out_subject', None):
        other_string_to_add += f"_loo-{args.held_out_subject}"

    time_window_decoding_results = {}

    print(f"\n{'='*20} STARTING PARALLEL BOOTSTRAPPING ({args.bootstraps} samples across {args.n_jobs} jobs) {'='*20}\n")

    if args.run_visualization_debug: # this needs to be pulled into its own function so that this can be a one liner.
        run_visualization_debug(args, rois, args.condition_label, electrodes, subjects_mne_objects, save_dir)

    # use joblib to run the bootstrap processing in parallel
    bootstrap_results_list = Parallel(n_jobs=args.n_jobs, verbose=10, backend='loky')(
        delayed(process_bootstrap)(
            bootstrap_idx,
            subjects_mne_objects,
            args,
            rois,
            condition_names,
            electrodes,
            condition_comparisons,
            save_dir
        ) for bootstrap_idx in range(args.bootstraps)
    )

    # reconstruct the main results dictionary from the list returned by the parallel jobs
    time_window_decoding_results = {i: result['time_window_results'] for i, result in enumerate(bootstrap_results_list) if result is not None}
    time_averaged_cms_list = [result['time_averaged_cms'] for result in bootstrap_results_list if result]

    ## Extract the 'cats_by_roi' dictionary from the first valid bootstrap result.
    ## This is necessary to get the correct labels for plotting the confusion matrices.
    cats_by_roi = {}
    first_valid_result = next((res for res in bootstrap_results_list if res), None)
    if first_valid_result:
        cats_by_roi = first_valid_result.get('cats_by_roi', {})

    # --- Step 1: Aggregate and Plot Time-Averaged CMs ---
    run_aggregate_and_plot_time_averaged_cms(
        time_averaged_cms_list, condition_comparisons, rois, cats_by_roi, args, save_dir,
        electrode_set_desc_fn=elec_desc,
        filename_suffix=elec_string_to_add_to_filename,
    )

    if not time_window_decoding_results:
        print("\n✗ Analysis failed: No bootstrap samples were successfully processed.")
        return None

    print(f"\n{'-'*20} PARALLEL BOOTSTRAPPING COMPLETE {'='*20}\n")

    # after all bootstraps complete, run pooled statistics
    all_bootstrap_stats = compute_pooled_bootstrap_statistics(
        time_window_decoding_results,
        args.bootstraps,
        condition_comparisons,
        rois,
        percentile=args.percentile,
        cluster_percentile=args.cluster_percentile,
        unit_of_analysis=args.unit_of_analysis
    )

    sub_str = str(len(args.subjects))
    sub_str_with_ids = "_".join([str(len(args.subjects))] + [s.strip().replace('D00', "").replace('D0', "") for s in args.subjects])

    # The condition label and the electrode set both live in the filename stem:
    # two runs of this job differ only in what was decoded and from where, so
    # both have to be recoverable from a file name alone.
    
    # Both of these are already in the anova_label_selections directory name
    # (..._effect-switch_type_only__correction-flags__...), so they cost ~39
    # bytes of the 255-byte filename limit and say nothing new.
    elec_str = elec_string_to_add_to_filename.replace('anova_csv_elecs', '')
    elec_str = elec_str.replace(f"_anova_{getattr(args, 'anova_label_effect', '')}", '').strip('_')
    elec_str = f"{elec_str}_" if elec_str else ""

    analysis_params_str = (
            f"job{args.slurm_job_id}_"
            f"{sub_str}_subs_{elec_str}{args.clf_model_str}_"
            f"{args.bootstraps}bts_{args.n_splits}splts_{args.n_repeats}rps_"
            f"{args.unit_of_analysis}_unit_ev_{args.explained_variance}"
        )

    master_results = {
        'stats': all_bootstrap_stats,
        'metadata': {
            'args': vars(args), # Save all arguments from the run
            'analysis_params_str': analysis_params_str,
            'electrode_set_name': electrode_set_name,
            'electrode_set_label': set_label,
            'electrodes': electrodes,
            'n_electrodes': n_total,
        },
        'comparison_clusters': {} # We will populate this in the loops below
    }

    # Legend labels for the true-vs-shuffle panels. The trace label comes from
    # the registry so the legend reads '25% incongruent' rather than
    # 'i_vs_c_at_inc25'.
    trace_labels = get_trace_labels(args.condition_label)
    shuffle_label = 'Shuffle'

    # then plot using the pooled statistics
    for condition_comparison in condition_comparisons.keys():
        for roi in rois:
            if roi in all_bootstrap_stats[condition_comparison]:
                stats = all_bootstrap_stats[condition_comparison][roi]
                time_window_centers = time_window_decoding_results[0][condition_comparison][roi]['time_window_centers']

                # extract the correct keys based on unit_of_analysis
                unit = stats['unit_of_analysis']
                true_label = trace_labels.get(
                    condition_comparison, str(condition_comparison).replace('_', ' '))

                plot_accuracies_with_multiple_sig_clusters(
                    time_points=time_window_centers,
                    accuracies_dict={
                        true_label: stats[f'{unit}_true_accs'], # use the full distribution
                        shuffle_label: stats[f'{unit}_shuffle_accs']
                    },
                    significance_clusters_dict={
                        'vs_shuffle': {
                            'clusters': stats['significant_clusters'],
                            'color': '#0173B2',
                            'kind': 'chance',
                        },
                    },
                    window_size=args.window_size,
                    step_size=args.step_size,
                    sampling_rate=args.sampling_rate,
                    comparison_name=f'true_v_shfle_{condition_comparison}',
                    roi=roi,
                    save_dir=os.path.join(save_dir, f"{condition_comparison}", f"{roi}"),
                    timestamp=args.timestamp,
                    p_thresh=args.percentile,
                    colors={true_label: '#0173B2', shuffle_label: '#949494'},
                    linestyles={true_label: '-', shuffle_label: '--'},
                    single_column=args.single_column,
                    show_legend=args.show_legend,
                    ylim=(0.3, 1.0),
                    show_chance_level=False, # The pooled shuffle line is the new chance level
                    title=short_decoding_figure_title(
                        f'{get_display_name(args.condition_label)}: {true_label}',
                        set_label),
                    show_sig_legend=True,
                    chance_bar_label='> shuffle',
                    filename_suffix=analysis_params_str
                )

    # pooled cm traces for debugging
    run_debug_cm_traces(
        time_window_decoding_results=time_window_decoding_results,
        condition_comparisons=condition_comparisons,
        rois=rois,
        cats_by_roi=cats_by_roi,
        args=args,
        save_dir=save_dir,
        analysis_params_str=analysis_params_str,
        electrode_set_desc_fn=elec_desc,
    )

    # run context comparisons comparing true vs. true decoding and also true vs. shuffle decoding for lwpc, lwps, etc.
    run_all_context_comparisons(
        args=args,
        time_window_decoding_results=time_window_decoding_results,
        all_bootstrap_stats=all_bootstrap_stats,
        master_results=master_results,
        rois=rois,
        save_dir=save_dir,
        analysis_params_str=analysis_params_str,
        electrode_set_desc_fn=elec_desc,
        electrode_set_label_fn=lambda roi: set_label,
    )

    # --- Save all results to a single file ---
    results_filename = f"{args.timestamp}_MASTER_RESULTS_{analysis_params_str}_{args.condition_label}.pkl"

    results_save_path = os.path.join(save_dir, results_filename)

    # Try to grab time_window_centers and add to metadata
    try:
        first_comp = list(time_window_decoding_results[0].keys())[0]
        first_roi = list(time_window_decoding_results[0][first_comp].keys())[0]
        twc = time_window_decoding_results[0][first_comp][first_roi]['time_window_centers']
        master_results['metadata']['time_window_centers'] = twc
    except Exception as e:
        print(f"Warning: Could not save time_window_centers to metadata. {e}")

    print(f"\n💾 Saving all statistical results to: {results_save_path}")
    with open(results_save_path, 'wb') as f:
        pickle.dump(master_results, f)

    print(f"\n✅ Analysis and saving complete for electrode set '{set_label}'.")
    return master_results


def main(args):
    # Determine LAB_root based on the operating system and environment
    if args.LAB_root is None:
        LAB_root = get_default_LAB_root()
    else:
        LAB_root = args.LAB_root
    print('LAB_root: ', LAB_root)
    
    config_dir = os.path.join(project_root, 'src', 'analysis', 'config')
    subjects_electrodestoROIs_dict = load_subjects_electrodes_to_ROIs_dict(save_dir=config_dir, filename='subjects_electrodestoROIs_dict.json')
    
    condition_names = list(args.conditions.keys()) # get the condition names as a list
    if args.save_dir:
        save_dir = args.save_dir
    else: 
        save_dir = os.path.join(LAB_root, 'BIDS-1.1_GlobalLocal', 'BIDS', 'derivatives', 'decoding', 'figs', f"{args.epochs_root_file}")
    os.makedirs(save_dir, exist_ok=True)
    print(f"Save directory created or already exists at: {save_dir}")

    # The block permutation's combine step reads the saved chunks; no epochs.
    if getattr(args, 'block_permutation', False) and getattr(args, 'block_perm_combine', False):
        from dcc_scripts.decoding.block_permutation_dcc import combine_block_permutation
        combine_block_permutation(args, save_dir)
        return

    sig_chans_per_subject = get_sig_chans_per_subject(args.subjects, args.epochs_root_file, task=args.task, LAB_root=LAB_root)

    rois = list(args.rois_dict.keys())
    all_electrodes_per_subject_roi, sig_electrodes_per_subject_roi = make_sig_electrodes_per_subject_and_roi_dict(args.rois_dict, subjects_electrodestoROIs_dict, sig_chans_per_subject)
      
    subjects_mne_objects = create_subjects_mne_objects_dict(subjects=args.subjects, epochs_root_file=args.epochs_root_file, conditions=args.conditions, task=args.task, just_HG_ev1_rescaled=True, acc_trials_only=args.acc_trials_only)
    
    import resource
    print(f"RSS after loading MNE objects: "
        f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2:.1f} GB", flush=True)

    # determine which electrodes to use (all electrodes or just the task-significant ones)
    if args.electrodes == 'all' or getattr(args, 'anova_labels_csv', None):
        raw_electrodes = all_electrodes_per_subject_roi 
        elec_string_to_add_to_filename = ('all_elecs' if not getattr(
            args, 'anova_labels_csv', None) else 'anova_csv_elecs')
    elif args.electrodes == 'sig':
        raw_electrodes = sig_electrodes_per_subject_roi
        elec_string_to_add_to_filename = 'sig_elecs'

    else:
        raise ValueError("electrodes input must be set to all or sig")
    
    # ADD THIS BLOCK to create a string for the sampling method
    folds_info_str = 'folds_as_samples' if args.folds_as_samples else 'repeats_as_samples'

    # filter electrodes to only the ones that exist in the epochs objects. This mismatch can arise due to dropping channels when making the epochs objects, because the subjects_electrodestoROIs_dict is made based on all the electrodes, with no dropping.
    electrodes = filter_electrode_lists_against_subjects_mne_objects(rois, raw_electrodes, subjects_mne_objects)
    
    print_summary_of_dropped_electrodes(raw_electrodes, electrodes)

    if getattr(args, 'feature_mode', 'channels_x_time') == 'channels':
        elec_string_to_add_to_filename += '_feat-channels'

    # --- Optional: window-mean decoding in sig / nonsig / all electrodes ---
    # Its own analysis, in place of the battery: every group decoded at a
    # matched size, pairs tested by membership permutation. See
    # window_mean_groups_dcc.py and docs/decoding.md §3.6.
    # anova_labels_csv or electrode_sets_json is allowed: it adds a 'univariate'
    # group (the table's or file's selection) beside sig / nonsig / all instead
    # of narrowing the electrodes; a held-out file also cuts the trials.
    if getattr(args, 'window_mean_groups', False):
        for flag in ('electrode_definition_split', 'anova_electrode_selection',
                     'coupling_electrode_selection'):
            if getattr(args, flag, None):
                raise ValueError(f"window_mean_groups compares the sig, nonsig and all electrodes "
                                 f"of the ROI; it cannot be combined with {flag}")
        from dcc_scripts.decoding.window_mean_groups_dcc import run_window_mean_group_comparison
        run_window_mean_group_comparison(
            args, rois, condition_names, get_comparisons(args.condition_label),
            filter_electrode_lists_against_subjects_mne_objects(
                rois, all_electrodes_per_subject_roi, subjects_mne_objects),
            sig_electrodes_per_subject_roi, subjects_mne_objects, save_dir)
        return

    # --- Optional: block-permutation test of the context comparison ---
    # Its own analysis, in place of the battery: the true decode repeated with
    # each participant's block labels permuted. See block_permutation_dcc.py and
    # docs/decoding.md §2.5.
    if getattr(args, 'block_permutation', False):
        for flag in ('anova_labels_csv', 'electrode_definition_split', 'anova_electrode_selection',
                     'coupling_electrode_selection', 'electrode_sets_json'):
            if getattr(args, flag, None):
                raise ValueError(f"block_permutation decodes the ROI's {args.electrodes} "
                                 f"electrodes; it cannot be combined with {flag}")
        from dcc_scripts.decoding.block_permutation_dcc import run_block_permutation_chunk
        run_block_permutation_chunk(args, rois, condition_names, electrodes,
                                    subjects_mne_objects, save_dir)
        return

    if getattr(args, 'anova_labels_csv', None):
        from src.analysis.utils.anova_label_selection import (
            load_anova_label_electrodes, selected_pairs)
        keep = selected_pairs(load_anova_label_electrodes(
            args.anova_labels_csv, effect=args.anova_label_effect,
            correction=args.anova_label_correction, alpha=args.anova_label_alpha,
            roi=args.anova_label_roi))
        for roi in rois:
            for sub, elec_list in electrodes[roi].items():
                electrodes[roi][sub] = [e for e in elec_list if (sub, e) in keep]
        remaining = sum(len(v) for d in electrodes.values() for v in d.values())
        if not remaining:
            raise ValueError("anova_labels.csv selection matched zero loaded electrodes; "
                             "check subject/electrode names, ROI, effect, and correction")
        elec_string_to_add_to_filename += f'_anova_{args.anova_label_effect}'
        print(f"[anova-labels] decoding with {remaining} electrodes selected for "
              f"{args.anova_label_effect} ({args.anova_label_correction})")

    # --- Optional: disjoint electrode-definition / decoding trial split ---
    # Avoids circularity between electrode selection and decoding accuracy by
    # (re)selecting electrodes on a held-out definition partition and decoding
    # only on the disjoint decode partition. Off by default. See
    # docs/analysis_guide.md §21.
    if getattr(args, 'electrode_definition_split', False):
        from src.analysis.decoding.trial_splitting import apply_electrode_definition_split
        print(f"\n{'='*20} DISJOINT ELECTRODE-DEFINITION / DECODING SPLIT "
              f"(frac_def={args.electrode_definition_split_frac}) {'='*20}\n")
        subjects_mne_objects, electrodes = apply_electrode_definition_split(
            subjects_mne_objects,
            electrodes,
            rois,
            frac_def=args.electrode_definition_split_frac,
            strata_cols=args.electrode_definition_split_strata,
            seed=args.electrode_definition_split_seed,
            alpha=args.electrode_definition_split_alpha,
        )
        for roi in rois:
            n_sel = sum(len(v) for v in electrodes.get(roi, {}).values())
            print(f"  [def-split] {roi}: {n_sel} electrodes selected on the definition partition")
        elec_string_to_add_to_filename += '_defsplit'

    condition_comparisons = get_comparisons(args.condition_label)

    # --- Optional: ANOVA-defined electrode sets on a held-out trial partition ---
    # The same split idea as `electrode_definition_split` above, but the selector
    # is the power-traces within-electrode windowed ANOVA with permutation
    # cluster correction rather than a responsiveness t-test — so the electrodes
    # decoded from are literally the ones the power-trace figures call
    # significant. Because selection can be run for several condition sets
    # (e.g. LWPC and LWPS), this yields *several* electrode sets — each label's
    # electrodes, each label's unique electrodes, their overlap, their union —
    # and the decoding battery below is run once per requested set.
    electrode_sets = None
    coupling_report = {}

    # --- Optional: electrode sets from a score-selection file ---
    # score_electrode_selection_dcc.py chose them on a held-out share of the
    # trials; decode the rest, once per set. docs/decoding.md §3.7.
    if getattr(args, 'electrode_sets_json', None):
        for flag in ('anova_labels_csv', 'electrode_definition_split', 'anova_electrode_selection',
                     'coupling_electrode_selection'):
            if getattr(args, flag, None):
                raise ValueError(f"electrode_sets_json already defines the electrodes and the "
                                 f"trial split; it cannot be combined with {flag}")
        from src.analysis.decoding.score_electrode_selection import held_out_electrode_sets
        electrode_sets, subjects_mne_objects, sel_params = held_out_electrode_sets(
            args.electrode_sets_json, rois, subjects_mne_objects,
            names=getattr(args, 'electrode_sets', None))
        elec_string_to_add_to_filename += (
            f"_scoresel-top{sel_params['top_frac']:g}{sel_params['sign']}")
    if getattr(args, 'anova_electrode_selection', False):
        if getattr(args, 'electrode_definition_split', False):
            # Both would split the trials, so the second split would run on a
            # structure that had already lost its held-out trials — the ANOVA
            # would be selecting on a fraction of a fraction, and the "70%
            # decode" in the file name would be a lie. Pick one.
            raise ValueError(
                "electrode_definition_split and anova_electrode_selection both "
                "hold out trials; enable only one. Use "
                "anova_electrode_selection for cluster-corrected ANOVA electrode "
                "sets, electrode_definition_split for the responsiveness t-test.")
        subjects_mne_objects, electrode_sets, selection_report = \
            build_anova_selected_electrode_sets(
                args=args,
                rois=rois,
                electrodes=electrodes,
                decode_subjects_mne_objects=subjects_mne_objects,
                save_dir=save_dir,
                LAB_root=LAB_root,
            )
        # A subject can be dropped entirely by the split (no trials left in some
        # condition); its electrodes have to go with it or the labelled-array
        # builder will look up a subject key that no longer exists.
        electrode_sets = {
            name: filter_electrode_lists_against_subjects_mne_objects(
                rois, elecset, subjects_mne_objects)
            for name, elecset in electrode_sets.items()
        }
        elec_string_to_add_to_filename += (
            f"_anovasel-{selection_report['frac_select']:g}"
        )

    # --- Optional: coupling-defined electrode sets (the PAC path's pairs) -----
    # Electrodes are split by whether they take part in at least one
    # significantly high gamma-envelope correlation pair, per
    # `src/analysis/pac/`'s high_corr CSVs. Because the bootstrap resamples
    # TRIALS and not electrodes, an unmatched coupled-vs-noncoupled decode would
    # measure set size rather than coupling — so the non-coupled side is not one
    # set but `coupling_n_draws` independent n-matched draws, and the comparison
    # is against the distribution over draws. See docs/analysis_guide.md §22.
    #
    # This block sits at MAIN's indentation on purpose. It was previously nested
    # inside the `anova_electrode_selection` branch above, which made the whole
    # coupling path unreachable: the coupling launcher does not set
    # ANOVA_ELECTRODE_SELECTION, so the branch was never entered, no coupled or
    # uncoupled_drawNN sets were built, and the job silently fell through to the
    # ordinary single-set decode below.
    if getattr(args, 'coupling_electrode_selection', False):
        if electrode_sets:
            raise ValueError(
                "coupling_electrode_selection and anova_electrode_selection both "
                "define the electrode sets; enable only one.")
        electrode_sets, coupling_report = build_coupling_selected_electrode_sets(
            args=args,
            rois=rois,
            electrodes=electrodes,
            subjects_electrodes_to_rois_dict=subjects_electrodestoROIs_dict,
            save_dir=save_dir,
            LAB_root=LAB_root,
        )
        elec_string_to_add_to_filename += f"_coupling-{coupling_report['pair_type']}"

    # Run the battery once per electrode set. With the option off this is a
    # single unnamed set — byte-for-byte the previous behaviour.
    if not electrode_sets:
        # Falling through to the single-set decode when a set-defining option was
        # requested is how the coupling path failed silently: the job ran to
        # completion and wrote a full battery of figures titled "in sig
        # electrodes", with no elecset_coupled/ or elecset_uncoupled_drawNN/
        # anywhere and nothing in the log to say why. Fail loudly instead.
        for flag in ('anova_electrode_selection', 'coupling_electrode_selection',
                     'electrode_sets_json'):
            if getattr(args, flag, False):
                raise RuntimeError(
                    f"{flag} is on but no electrode sets were built. The run would "
                    "otherwise fall through to an ordinary single-set decode over "
                    "every electrode and look like it succeeded.")
        run_decoding_for_one_electrode_set(
            args=args,
            rois=rois,
            condition_names=condition_names,
            condition_comparisons=condition_comparisons,
            electrodes=electrodes,
            subjects_mne_objects=subjects_mne_objects,
            base_save_dir=save_dir,
            elec_string_to_add_to_filename=elec_string_to_add_to_filename,
            folds_info_str=folds_info_str,
            electrode_set_name=None,
        )
        return

    print(f"\n{'='*20} RUNNING DECODING FOR {len(electrode_sets)} ELECTRODE SETS: "
          f"{list(electrode_sets)} {'='*20}\n")
    
    for set_name, elecset in electrode_sets.items():
        run_decoding_for_one_electrode_set(
            args=args,
            rois=rois,
            condition_names=condition_names,
            condition_comparisons=condition_comparisons,
            electrodes=elecset,
            subjects_mne_objects=subjects_mne_objects,
            base_save_dir=save_dir,
            elec_string_to_add_to_filename=elec_string_to_add_to_filename,
            folds_info_str=folds_info_str,
            electrode_set_name=set_name,
        )
        
    # With coupling sets, the per-set results are only half the analysis: the
    # question is coupled vs the DISTRIBUTION over matched control draws, which
    # needs all the sets in hand. Run it here so one job produces the answer.
    #
    # A fanned-out job holds only its own slice. Running the comparison there
    # would silently test the coupled trace against however many draws happened
    # to be on disk at that moment — a smaller null and a higher p-value floor
    # than the run was designed for, reported as if it were the real thing. So
    # a partial job decodes and stops; the aggregation is a separate step.
    if getattr(args, 'coupling_electrode_selection', False):
        if not coupling_report.get('is_complete_run', True):
            print(f"\n{'='*20} SLICE COMPLETE — COMPARISON DEFERRED {'='*20}\n")
            print(f"  this job decoded: {coupling_report['decoded_sets']}")
            print("  It holds only part of the run, so the coupled-vs-uncoupled "
                  "comparison is NOT run here.")
            print("  Once every slice has finished, aggregate them with:\n")
            print(f"    python dcc_scripts/decoding/run_coupling_comparison_dcc.py \\")
            print(f"        --save_dir {save_dir} \\")
            print(f"        --condition_label {args.condition_label} \\")
            print(f"        --rois {' '.join(rois)}\n")
            return

        from src.analysis.decoding.coupling_comparison import run_coupling_comparison
        try:
            run_coupling_comparison(
                base_save_dir=save_dir,
                args=args,
                condition_comparisons=list(condition_comparisons.keys()),
                rois=rois,
            )
        except Exception as exc:
            # The per-set decoding results are already saved; a failure to
            # aggregate them should not lose the expensive part of the job.
            print(f"\n✗ coupled-vs-uncoupled comparison failed: {exc}")
            print("  The per-set results are saved; re-run the comparison with "
                  "dcc_scripts/decoding/run_coupling_comparison_dcc.py")


                  
if __name__ == "__main__":
    # This block is only executed when someone runs this script directly
    # Since your run script calls main() directly, this block won't be executed
    # But we'll keep it minimal for compatibility
    
    # Check if being called with SimpleNamespace (from run script)
    import sys
    if len(sys.argv) == 1:
        # No command line arguments, must be imported and called from run script
        pass
    else:
        # Someone is trying to run this directly with command line args
        print("This script should be called via run_decoding.py")
        print("Direct command-line execution is not supported with complex parameters.")
        sys.exit(1)
