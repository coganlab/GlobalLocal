#!/usr/bin/env python
"""
Copy the current paper figure files into one folder per figure, for
downloading and assembling in Illustrator. Copies only; nothing is redrawn.
Rerun it after a pending job finishes: files that exist by then are added,
and every source that matched nothing is listed at the end (and in
MISSING.txt), so a gap is never silent.

    python dcc_scripts/vis/collect_figure_download.py --out figs_download_2026-11-30

The sources are the 2026-11-30 figure update (docs/figure_changes_2026-11-30.md):
power-sigtest epochs with the fixed -0.5-0 s baseline, good subject set,
lpfc_no_insula. ``FILES`` maps each destination folder to source globs,
relative to dcc_scripts/; a glob's files keep their names unless the entry
gives a prefix, which is added in front (to keep same-named files apart).
"""
import argparse
import glob
import os
import shutil
import sys

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.analysis.config.epochs import EPOCHS_ROOT_FILES

DCC = os.path.join(project_root, 'dcc_scripts')
E = EPOCHS_ROOT_FILES['fixed']
DEC = f'decoding/figs/{E}_subjects-good'
WMG = f'{DEC}/window_mean_groups'
# Runs given ANOVA_LABELS_CSV (the univariate line) save under the label
# selection's own folder, one per condition (run_decoding_dcc.py, SAVE_DIR).
UNI = (f'{DEC}/anova_label_selections/window_0.0to1.5s_sig_lpfc_no_insula_condition_cohens_d_fdr_bh_'
       'subjects-good__effect-union__correction-flags__alpha-0.05__roi-all__*')
BRAIN = 'vis/figs_subjects-good_2026-11-30'
PANELS = 'vis/paper_panels_lpfc_no_insula_fixed_2026-11-30'
AXES = (f'subspace/results/{E}/coding_axes/windows_0.0to1.5s_w64s16_all_lpfc_no_insula_mean_diff_'
        'splits200_perm1000x200_seed0_blocknull1000x200_bootelectrode_subjects-good/figures_2026-11-30')
ANAT = f'stats/results/{E}/anatomy_a1_lpfc_no_insula_window_0.0to1.5s_all_shared_split_subjects-good/continuous'
SCHEMA = 'subspace/figs/schematic_2026-11-30'
FMT = '{pdf,png}'          # expanded below; PDF for Illustrator, PNG to preview

# destination folder -> [(source glob, file-name prefix or '')]
FILES = {
    'Fig1_brain_coverage': [
        (f'{BRAIN}/coverage/brain_all_recon_elecs__all_lpfc_elecs__sig_lpfc_elecs.{FMT}', ''),
        (f'{BRAIN}/coverage/legend_all_recon_elecs__all_lpfc_elecs__sig_lpfc_elecs.{{pdf,png,svg}}', ''),
    ],
    'Fig2_brain_univariate_main_effects': [
        (f'{BRAIN}/univariate_main_effects_fdr/brain_congruency_only_labels__switch_type_only_labels__both_labels.{FMT}', ''),
        (f'{BRAIN}/univariate_main_effects_fdr/legend_*.{{pdf,png,svg}}', ''),
    ],
    # All-trials HG power trace on the task-significant electrodes, in their
    # green (added 2026-12-01; job 63067565)
    'Fig2_power_trace_all_trials': [
        (f'power/figs/{E}/anova_within_roi_subjects-good/lpfc_no_insula/'
         f'lpfc_no_insula_stimulus_all_conditions_23_subjects_sig_elecs_sem_shading.{FMT}', ''),
    ],
    # Example spectrogram, D0133 LFAI9 (axis labels padded 2026-12-01)
    'Fig2_example_spectrogram': [
        ('spec/figs/example_spectrogram_D0133_LFAI9_Stimulus_c+Stimulus_i_wavelet_-0.5to1.5s_vlim2.0dB.{pdf,png}', ''),
    ],
    'Fig2_decoding_by_electrode_count': [
        (f'{WMG}/stimulus_congruency_conditions_0to1.5s_20bts_0perm_seed42_unmatched/congruency/lpfc_no_insula/electrode_curve.{FMT}', 'congruency_'),
        (f'{WMG}/stimulus_switch_type_conditions_0to1.5s_20bts_0perm_seed42_unmatched/switchType/lpfc_no_insula/electrode_curve.{FMT}', 'task_seq_'),
    ],
    'Fig3_power_and_decoding': [
        (f'{PANELS}/fig3_*.{FMT}', ''),
        (f'{PANELS}/fig4_*.{FMT}', ''),
        (f'{PANELS}/paper_panels_config.json', ''),
    ],
    'Fig4_main_effects_coding_axes': [
        (f'{SCHEMA}/pipeline_schematic_main.{{pdf,png,svg}}', ''),
        (f'{SCHEMA}/pipeline_schematic_main_legend.{{pdf,png,svg}}', ''),
        (f'{SCHEMA}/pipeline_schematic_nobars_main.{{pdf,png,svg}}', ''),
        (f'{AXES}/coding_axis_cosines.{FMT}', ''),
        (f'{AXES}/trajectories_0.0-1.5s_below.{FMT}', ''),
        (f'{AXES}/trajectories_0.6-1.4s_below.{FMT}', ''),
        (f'{AXES}/trajectories_0.0-1.5s.{FMT}', ''),
        (f'{AXES}/trajectories_0.6-1.4s.{FMT}', ''),
        (f'{ANAT}/fig5_height_main_effects_scatter.{FMT}', ''),
    ],
    'Fig5_adaptation_coding_axes': [
        (f'{SCHEMA}/pipeline_schematic_adaptation.{{pdf,png,svg}}', ''),
        (f'{SCHEMA}/pipeline_schematic_adaptation_legend.{{pdf,png,svg}}', ''),
        (f'{SCHEMA}/pipeline_schematic_nobars_adaptation.{{pdf,png,svg}}', ''),
        (f'{ANAT}/fig5_height_scatter.{FMT}', ''),
        (f'{AXES}/proportion_trajectories_0.0-1.5s*.{FMT}', ''),
        (f'{AXES}/proportion_trajectories_0.6-1.4s*.{FMT}', ''),
        (f'{AXES}/proportion_differences_0.0-1.5s*.{FMT}', ''),
        (f'{AXES}/proportion_differences_0.6-1.4s*.{FMT}', ''),
        (f'{AXES}/block_separations_0.0-1.5s.{FMT}', ''),
        (f'{AXES}/block_separations_0.6-1.4s.{FMT}', ''),
        (f'{AXES}/block_separations_0.0-1.5s_changes*.{FMT}', ''),
        (f'{AXES}/block_separations_0.6-1.4s_changes*.{FMT}', ''),
    ],
    'Supplement/decoding_cross_effects': [
        (f'{PANELS}/sfig4_*.{FMT}', ''),
    ],
    'Supplement/electrode_count_with_univariate_line': [
        (f'{UNI}/stimulus_congruency_conditions/window_mean_groups/stimulus_congruency_conditions_0to1.5s_20bts_0perm_seed42_unmatched_univariate/congruency/lpfc_no_insula/electrode_curve.{FMT}', 'congruency_'),
        (f'{UNI}/stimulus_switch_type_conditions/window_mean_groups/stimulus_switch_type_conditions_0to1.5s_20bts_0perm_seed42_unmatched_univariate/switchType/lpfc_no_insula/electrode_curve.{FMT}', 'task_seq_'),
    ],
    'Supplement/electrode_count_matched_bars': [
        (f'{WMG}/stimulus_congruency_conditions_0to1.5s_20bts_1000perm_seed42/congruency/lpfc_no_insula/group_bars.{FMT}', 'congruency_'),
        (f'{WMG}/stimulus_switch_type_conditions_0to1.5s_20bts_1000perm_seed42/switchType/lpfc_no_insula/group_bars.{FMT}', 'task_seq_'),
    ],
    'Supplement/brain_lwpc_lwps_uncorrected': [
        (f'{BRAIN}/lwpc_lwps_uncorrected_p05/brain_lwpc_only_labels__lwps_only_labels__both_labels.{FMT}', ''),
        (f'{BRAIN}/lwpc_lwps_uncorrected_p05/legend_*.{{pdf,png,svg}}', ''),
    ],
    'Supplement/coding_axes': [
        (f'{AXES}/subspace_test.{FMT}', ''),
        (f'{AXES}/coding_axis_cosines_alignment.{FMT}', ''),
    ],
}


def expand(pattern):
    """``pattern`` with one {a,b,...} group expanded (glob has no braces)."""
    if '{' not in pattern:
        return [pattern]
    head, rest = pattern.split('{', 1)
    options, tail = rest.split('}', 1)
    return [p for o in options.split(',') for p in expand(head + o + tail)]


def collect(out):
    """Copy every source of `FILES` under ``out``; returns (n copied, missing globs)."""
    n, missing = 0, []
    for folder, entries in FILES.items():
        dest = os.path.join(out, folder)
        for pattern, prefix in entries:
            for variant in expand(pattern):
                found = sorted(glob.glob(os.path.join(DCC, variant)))
                if not found:
                    missing.append(f'{folder}: {variant}')
                for src in found:
                    os.makedirs(dest, exist_ok=True)
                    shutil.copy2(src, os.path.join(dest, prefix + os.path.basename(src)))
                    n += 1
    with open(os.path.join(out, 'MISSING.txt'), 'w') as f:
        f.write('\n'.join(missing) + ('\n' if missing else 'nothing missing\n'))
    return n, missing


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', required=True, help='destination folder (created if needed)')
    out = p.parse_args().out
    os.makedirs(out, exist_ok=True)
    n, missing = collect(out)
    print(f'copied {n} files to {out}')
    for m in missing:
        print(f'  missing: {m}')


if __name__ == '__main__':
    main()
