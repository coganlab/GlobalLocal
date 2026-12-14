#!/usr/bin/env python
"""
Copy the current paper figure files into one folder per figure, for
downloading and assembling in Illustrator. Copies only; nothing is redrawn.
Rerun it after a pending job finishes: files that exist by then are added,
and every source that matched nothing is listed at the end (and in
MISSING.txt), so a gap is never silent.

    python dcc_scripts/vis/collect_figure_download.py --out figs_download_2026-12-10

The sources are the 2026-11-30 figure update (docs/figure_changes_2026-11-30.md):
power-sigtest epochs with the fixed -0.5-0 s baseline, good subject set,
lpfc_no_insula. Everything that depends on the task-responsive selection comes
from the correct-trial selection (``E_SIG``, the paper's since 2026-12-07):
Fig 3's power and decoding panels (cross-effect decodings in the main figure
since 2026-12-09; power from the block-balanced runs since 2026-12-10,
paper_panels' `PAPER_DESIGN`), Fig 2's all-trials power trace, the brain plots (rerendered
2026-12-10) and the electrode-count runs (block-balanced condition sets since
2026-12-10). The all-lPFC coding axes and anatomy read ``E``: they do not
depend on the selection.

Since 2026-12-10 the folder also holds the supplementary mirrors on the other
electrode set (Fig 3 on all lPFC; Figs 4-5 on the task-responsive electrodes),
the both-sets table, and ``Numbers/``: the tables and summaries the paper's
means, CIs and p values are read from (no figures).

``FILES`` maps each destination folder to source globs, relative to
dcc_scripts/; a glob's files keep their names unless the entry gives a prefix,
which is added in front (to keep same-named files apart).
"""
import argparse
import glob
import os
import shutil
import sys

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.analysis.config.epochs import EPOCHS_ROOT_FILES, SIG_TRIALS_TAGS

DCC = os.path.join(project_root, 'dcc_scripts')
E = EPOCHS_ROOT_FILES['fixed']
E_SIG = E + SIG_TRIALS_TAGS['correct']     # the paper's task-responsive selection
DEC = f'decoding/figs/{E_SIG}_subjects-good'
WMG = f'{DEC}/window_mean_groups'
# Runs given ANOVA_LABELS_CSV (the univariate line) save under the label
# selection's own folder, one per condition (run_decoding_dcc.py, SAVE_DIR).
UNI = (f'{DEC}/anova_label_selections/window_0.0to1.5s_sig_lpfc_no_insula_condition_cohens_d_fdr_bh_'
       'subjects-good__effect-union__correction-flags__alpha-0.05__roi-all__*')
# block-balanced electrode-count runs (2026-12-10): curves with the chance and
# added-electrode tests (unmatched counts), and the matched-count bars
WMG_CURVE = '{w}/stimulus_{c}_block_balanced_conditions_0to1.5s_20bts_0perm_seed42_unmatched_chance1000perm_added1000perm/{k}/lpfc_no_insula'
WMG_MATCHED = '{w}/stimulus_{c}_block_balanced_conditions_0to1.5s_20bts_1000perm_seed42/{k}/lpfc_no_insula'
WMG_SETS = [('congruency', 'i_vs_c', 'congruency_'), ('switch_type', 's_vs_r', 'task_seq_')]
BRAIN = 'vis/figs_subjects-good_2026-12-10'          # correct-trial selection
PANELS = 'vis/paper_panels_lpfc_no_insula_fixed_sigtrials-correct'   # paper_panels.py --sig-trials correct
PANELS_ALL = PANELS + '_all-elecs'                                   # ... --electrodes all
AXES_RUN = {s: (f'subspace/results/{root}/coding_axes/windows_0.0to1.5s_w64s16_{s}_lpfc_no_insula_mean_diff_'
                'splits200_perm1000x200_seed0_blocknull1000x200_bootelectrode_subjects-good')
            for s, root in (('all', E), ('sig', E_SIG))}
AXES = AXES_RUN['all'] + '/figures_2026-11-30'
AXES_SIG = AXES_RUN['sig']
ANAT_RUN = {s: f'stats/results/{root}/anatomy_a1_lpfc_no_insula_window_0.0to1.5s_{s}_shared_split_subjects-good/continuous'
            for s, root in (('all', E), ('sig', E_SIG))}
ANAT = ANAT_RUN['all']
SEG = {s: f'stats/results/{root}/segregation_results/window_0.0to1.5s_{s}_lpfc_no_insula_proportion_cohens_d_fdr_bh_main_effects_shared_split_subjects-good'
       for s, root in (('all', E), ('sig', E_SIG))}
BLOCK_PERM = f'{DEC}/block_permutation'
SET_NAME = {'all': 'all_lpfc', 'sig': 'task_responsive'}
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
    # green (added 2026-12-01; correct-trial selection: job 63482072)
    'Fig2_power_trace_all_trials': [
        (f'power/figs/{E_SIG}/anova_within_roi_subjects-good/lpfc_no_insula/'
         f'lpfc_no_insula_stimulus_all_conditions_23_subjects_sig_elecs_sem_shading.{FMT}', ''),
    ],
    # Example spectrogram, D0133 LFAI9 (axis labels padded 2026-12-01)
    'Fig2_example_spectrogram': [
        ('spec/figs/example_spectrogram_D0133_LFAI9_Stimulus_c+Stimulus_i_wavelet_-0.5to1.5s_vlim2.0dB.{pdf,png}', ''),
    ],
    'Fig2_decoding_by_electrode_count': [
        (WMG_CURVE.format(w=WMG, c=c, k=k) + f'/electrode_curve.{FMT}', pre) for c, k, pre in WMG_SETS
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
    'Supplement/electrode_count_with_univariate_line': [
        (f'{UNI}/stimulus_congruency_conditions/window_mean_groups/stimulus_congruency_conditions_0to1.5s_20bts_0perm_seed42_unmatched_univariate/congruency/lpfc_no_insula/electrode_curve.{FMT}', 'congruency_'),
        (f'{UNI}/stimulus_switch_type_conditions/window_mean_groups/stimulus_switch_type_conditions_0to1.5s_20bts_0perm_seed42_unmatched_univariate/switchType/lpfc_no_insula/electrode_curve.{FMT}', 'task_seq_'),
    ],
    'Supplement/electrode_count_matched_bars': [
        (WMG_MATCHED.format(w=WMG, c=c, k=k) + f'/group_bars.{FMT}', pre) for c, k, pre in WMG_SETS
    ],
    'Supplement/electrode_count_whole_group_bars': [
        (WMG_CURVE.format(w=WMG, c=c, k=k) + f'/group_bars.{FMT}', pre) for c, k, pre in WMG_SETS
    ],
    # Fig 3 on all lPFC electrodes (power: its _all_elecs run; decoding: the
    # 'all' jobs in paper_panels' registries)
    'Supplement/Fig3_all_lpfc': [
        (f'{PANELS_ALL}/fig3_*.{FMT}', ''),
        (f'{PANELS_ALL}/fig4_*.{FMT}', ''),
        (f'{PANELS_ALL}/paper_panels_config.json', ''),
    ],
    # Figs 4-5 on the task-responsive electrodes (correct-trial selection)
    'Supplement/Fig4_task_responsive': [
        (f'{AXES_SIG}/coding_axis_cosines.{FMT}', ''),
        (f'{AXES_SIG}/trajectories_0.0-1.5s_below.{FMT}', ''),
        (f'{AXES_SIG}/trajectories_0.6-1.4s_below.{FMT}', ''),
        # side by side, as in Fig 4, so the supplement can reuse Fig 4's layout
        (f'{AXES_SIG}/trajectories_0.0-1.5s.{FMT}', ''),
        (f'{AXES_SIG}/trajectories_0.6-1.4s.{FMT}', ''),
        (f'{AXES_SIG}/subspace_test.{FMT}', ''),
        (f'{AXES_SIG}/coding_axis_cosines_alignment.{FMT}', ''),
        (f"{ANAT_RUN['sig']}/fig5_height_main_effects_scatter.{FMT}", ''),
    ],
    'Supplement/Fig5_task_responsive': [
        (f"{ANAT_RUN['sig']}/fig5_height_scatter.{FMT}", ''),
        (f'{AXES_SIG}/proportion_trajectories_0.0-1.5s*.{FMT}', ''),
        (f'{AXES_SIG}/proportion_differences_0.0-1.5s*.{FMT}', ''),
        (f'{AXES_SIG}/block_separations_0.0-1.5s.{FMT}', ''),
        (f'{AXES_SIG}/block_separations_0.0-1.5s_changes*.{FMT}', ''),
    ],
    # The ceiling-vs-cross (axis exchange) permutation test has no figure of
    # its own since 2026-12-10: its clusters are the cosine panels' 'Ceiling >
    # cross' bar, and its numbers are under Numbers/.
    'Supplement/brain_lwpc_lwps_uncorrected': [
        (f'{BRAIN}/lwpc_lwps_uncorrected_p05/brain_lwpc_only_labels__lwps_only_labels__both_labels.{FMT}', ''),
        (f'{BRAIN}/lwpc_lwps_uncorrected_p05/legend_*.{{pdf,png,svg}}', ''),
    ],
    'Supplement/coding_axes': [
        (f'{AXES}/subspace_test.{FMT}', ''),
        (f'{AXES}/coding_axis_cosines_alignment.{FMT}', ''),
    ],
    # decoding along the coding axes (Zac's analysis), both electrode sets,
    # with its caption, Methods and Results (docs/axis_decoding_supplement.md)
    'Supplement/axis_decoding': (
        [('../docs/axis_decoding_supplement.md', '')]
        + [(f'{AXES_RUN[s]}/axis_decoding/{f}', SET_NAME[s] + '_')
           for s in ('all', 'sig')
           for f in (f'axis_readouts.{FMT}',        # the supplementary figure (plot_axis_readouts.py)
                     f'axis_decoding.{FMT}', 'axis_decoding_summary.json', 'axis_decoding.csv',
                     'run_config.json')]),
    # every claim on both electrode sets (electrode_set_table.py; rerun it first)
    'Supplement/electrode_set_table': [
        ('vis/electrode_set_table_sigtrials-correct/electrode_set_table.{csv,md}', ''),
        ('vis/electrode_set_table_sigtrials-correct/params.json', ''),
    ],
}


# Numbers/: the tables and summaries the paper's numbers are read from, one
# folder per figure, the electrode set in each file's prefix
def _numbers():
    out = {
        'Numbers/Fig2_electrode_count': (
            [(WMG_CURVE.format(w=WMG, c=c, k=k) + f'/{f}', pre)
             for c, k, pre in WMG_SETS
             for f in ('summary.csv', 'chance_tests.csv', 'added_test.csv', 'curve_summary.csv', 'params.json')]
            + [(WMG_MATCHED.format(w=WMG, c=c, k=k) + f'/{f}', 'matched_' + pre)
               for c, k, pre in WMG_SETS for f in ('summary.csv', 'tests.csv', 'params.json')]),
        'Numbers/Fig3_power_decoding': (
            [('vis/paper_numbers_sigtrials-correct/report_*.txt', '')]
            + [(f'{BLOCK_PERM}/stimulus_{c}_block_balanced_conditions_{s}_elecs_lpfc_no_insula_*/{f}',
                f'{SET_NAME[s]}_{c}_')
               for s in ('sig', 'all')
               for c in ('lwpc', 'lwps', 'congruency_by_switch_prop', 'switch_type_by_inc_prop')
               for f in ('clusters_lpfc_no_insula.csv', 'test_lpfc_no_insula.csv', 'summary.json')]),
        'Numbers/electrode_set_table': [
            ('vis/electrode_set_table_sigtrials-correct/electrode_set_table.{csv,md}', ''),
            ('vis/electrode_set_table_sigtrials-correct/params.json', ''),
        ],
    }
    for s in ('all', 'sig'):
        run, pre = AXES_RUN[s], SET_NAME[s] + '_'
        out[f'Numbers/Fig4_5_coding_axes_{SET_NAME[s]}'] = (
            [(f'{run}/{f}', pre) for f in ('summary.json', 'subspace_summary.json', 'trajectory_summary.json',
                                           'block_summary.json', 'block_contrasts.csv', 'coding_axis_cosines.csv',
                                           'subspace_dimensions.csv', 'trajectories.csv')]
            + [(f'{run}/swap_test/{f}', pre) for f in ('swap_test_summary.json', 'swap_test.csv',
                                                      'swap_simulations.csv')]
            + [(f'{run}/adaptation_direction/adaptation_direction.csv', pre)]
            + [(run.replace('seed0_blocknull1000x200_', f'seed0_{v}_') + '/summary.json', f'{pre}control_{v}_')
               for v in ('remove_mean', 'resp_regressed', 'rt_adjust')]
            + [(run.replace('seed0_blocknull1000x200_', f'seed{k}_{v}10_') + '/summary.json',
                f'{pre}control_{v}10_seed{k}_') for v in ('rt_match', 'rt_random') for k in range(5)])
        out[f'Numbers/anatomy_{SET_NAME[s]}'] = (
            [(f'{ANAT_RUN[s]}/{f}', pre) for f in ('summary.txt', 'overlap_controls.csv',
                                                    'overlap_controls_main_effects.csv', 'overlap_loso.csv',
                                                    'delta_tracking.csv', 'local_similarity_contrasts.csv',
                                                    'score_anatomy.json', 'fig5b_bars.csv')]
            + [(f'{SEG[s]}/summary.txt', pre + 'segregation_'), (f'{SEG[s]}/labels.csv', pre + 'segregation_')])
    return out


FILES.update(_numbers())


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
