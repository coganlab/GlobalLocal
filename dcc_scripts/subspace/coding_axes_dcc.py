#!/usr/bin/env python
"""
DCC core for the coding axes and the cosine between them (docs/analysis_plans.md,
subspace plan §3.1-3.3): each electrode's congruency and switch-type effect in
every A4 decoding window on shared split halves, compared across electrodes by
the cosine, against a label-shuffle null and a split-half ceiling. On the same
axes, halves and shuffles: the subspace test (§3.4), the condition
trajectories (§4) and adaptation as block-split separations (§6).

Writes to `args.save_dir`:
    per_split_windows.csv   the coding axes: congruency in `mxA`/`mxB`, switch type
                            in `myA`/`myB` (mean differences, HG units), one row
                            per electrode x split x window, with the window grid
    null_cross.npz          the raw cross cosine under each shuffle,
                            (n_perm, windows) per factor
    coding_axis_cosines.csv per window: cross, ceilings, alignment, Pearson
                            versions, bootstrap CIs, null band, p, the marks
                            (`coding_axes.compare_coding_axes`)
    summary.json            the alignment over the reliable windows with its CI,
                            the marked windows
    coding_axis_cosines.png the §3.2 figure
    run_config.json         every parameter and seed that produced the above
    responsiveness.csv      with the gain control (`regress_responsiveness`): each
                            electrode's mean |HG|, regressed out of every axis
                            (`coding_axes.regress_out`); steps 5-7 are skipped
    rt_*.csv                with an RT control: the HG-on-RT slopes ('adjust'), or
                            the per-participant RT differences before and after
                            and their summary ('match', 'random')

  subspace test (§3.4, `coding_subspaces.compare_subspaces`):
    subspace_test.csv       per (measure, k, component): principal-angle cosines
                            and alignment indices, cross / ceilings / normalized,
                            bootstrap CIs, null thresholds, p, the marks
    subspace_dimensions.csv per variable and dimension: held-out variance against
                            the null, which dimensions are kept (sets k)
    subspace_summary.json   k per variable, the primary k, its θ₁ and alignment
                            indices with CIs
    null_subspace.npz       per factor: the cross values, the shuffled variable's
                            ceilings and per-dimension held-out variance per shuffle
    subspace_test.png       the §3.4 figure

  trajectories (§4, `coding_trajectories.condition_trajectories`):
    trajectories.csv        per axis window, centred / uncentred, cell and window:
                            x, y in oblique coordinates (along the congruency and
                            switch axes), and bootstrap CIs for centred
    trajectory_fractions.csv  the share of the centred cells' variance in the plane,
                            raw and noise-corrected, per window and overall
    trajectory_summary.json electrodes used, per axis window the cosine of its axes
                            and the overall fractions with CIs
    trajectories_<axes>.png the §4 figure per axis window (centred cells), and
                            trajectories_<axes>_uncentred.png
    trajectories_orthonormal.csv  the same cells in Gram-Schmidt coordinates
                            (congruency first); figures trajectories_<axes>[_uncentred]_orthonormal.png

  adaptation (§6, `coding_trajectories.block_separations`), on the same axes:
    block_separations.csv   per axis window, variable, axis (its own, the other's),
                            proportion block and window: the held-out separation's
                            oblique coordinate along that axis, with bootstrap CI
                            (window -1 = mean)
    block_contrasts.csv     per axis window, variable, axis and window: the change
                            in separation with incProp, with switchProp (low -
                            high) and own - other, with bootstrap CIs (and p
                            against the shuffled blocks, with N_BLOCK_PERM)
    block_summary.json      the overall (window -1) contrasts with CIs (and p)
    null_block.npz          with N_BLOCK_PERM: the shuffled-blocks draws of every
                            block contrast and proportion change
                            (`coding_trajectories.block_null`)
    block_separations_<axes>.png  the §6 figure per axis window
    block_*_projection.*, block_separations_<axes>_projection.png  the same as
                            dot products with the unit axes (the main analysis
                            before 2026-11-28)

  adaptation as trajectories (§6, `coding_trajectories.proportion_trajectories`):
    proportion_trajectories.csv  per axis window, set (variable x proportion),
                            condition (e.g. i25) and window: the held-out mean on
                            the congruency and switch axes (oblique), with CIs
    proportion_changes.csv  per axis window, set, axis and window: the change in
                            separation (25 % - 75 %) along that axis, with CIs
    proportion_summary.json the overall (window -1) changes with CIs
    proportion_trajectories_<axes>.png  the 2 x 2 figure per axis window

Driven by `run_coding_axes_dcc.py` (wrapped by `sbatch_coding_axes_dcc.sh`);
call `main(args)` with a populated argument namespace.
"""

import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

import sys
import os
import json

# ---------------------------------------------------------------------------
# PATH SETUP (mirrors the other dcc_scripts entrypoints)
# ---------------------------------------------------------------------------
try:
    current_file_path = os.path.abspath(__file__)
    current_script_dir = os.path.dirname(current_file_path)
except NameError:
    current_script_dir = os.getcwd()

project_root = os.path.abspath(os.path.join(current_script_dir, '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

if os.path.exists("/hpc/home"):
    USER = os.environ.get('USER')
    sys.path.append(f"/hpc/home/{USER}/coganlab/{USER}/GlobalLocal/IEEG_Pipelines/")

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use('Agg')          # headless / cluster
import matplotlib.pyplot as plt

from src.analysis.stats import stability_flexibility_segregation as sfs
from src.analysis.stats import coding_axes as ca
from src.analysis.utils.resampling import BOOT_UNITS
from src.analysis.stats import coding_subspaces as cs
from src.analysis.stats import coding_trajectories as ct
from src.analysis.utils.general_utils import resolve_lab_root, resolve_electrodes_to_keep
from dcc_scripts.stats.stability_flexibility_segregation_dcc import (
    assemble_long_df, make_synthetic_df, _window_indices)
from dcc_scripts.subspace.subspace_figures import (
    plot_coding_axes, plot_subspace_test, plot_trajectories, plot_block_separations,
    plot_proportion_trajectories, plot_proportion_differences, time_axis_label, true_runs, INK,
    MUTED, NAMES)

# The two scores' names per `effect`, for the figures.
VARIABLE_NAMES = {'main': (NAMES['congruency'], NAMES['switch']), 'interaction': ('LWPC', 'LWPS')}


def load_time_courses(args, LAB_root):
    """The long table with each trial's HG time course over
    [windows_tmin, windows_tmax] s, and the time (s) of each of its samples."""
    if args.data_source == 'synthetic':
        n_time = int(round((args.windows_tmax - args.windows_tmin)
                           * args.synthetic_sfreq)) + 1
        df = make_synthetic_df(rho_true=args.synthetic_rho, effect_measure='cluster',
                               n_time=n_time)
        return df, args.windows_tmin + np.arange(n_time) / args.synthetic_sfreq

    from src.analysis.utils.general_utils import load_epochs_per_subject
    subjects_epochs = load_epochs_per_subject(
        subjects=args.subjects, epochs_root_file=args.epochs_root_file,
        task=args.task, LAB_root=LAB_root, acc_trials_only=args.acc_trials_only)
    # One time axis for everyone, or the same window index would mean different
    # times in different participants.
    if len({tuple(ep.times) for ep in subjects_epochs.values()}) > 1:
        raise ValueError("participants' epochs have different time axes")
    times = next(iter(subjects_epochs.values())).times
    s, e = _window_indices(times, args.windows_tmin, args.windows_tmax)
    keep = resolve_electrodes_to_keep(args, LAB_root)
    df = assemble_long_df(subjects_epochs, args.windows_tmin, args.windows_tmax,
                          electrodes_to_keep=keep, time_courses=True)
    return df, times[s:e]


# Reference-palette categorical slots 1-6, in fixed order: one per run.
RUN_COLORS = ('#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300')
_RT_NAMES = {'adjust': 'RT adjusted', 'match': 'RT matched', 'random': 'random subset'}


def run_label(config):
    """A short name for a run from its run_config.json: the region, then any
    control, e.g. 'lpfc', 'lpfc, remove_mean', 'lpfc, RT matched', 'occ'."""
    rois = config.get('rois', 'all')
    parts = ['+'.join(rois) if isinstance(rois, list) else str(rois)]
    if config.get('remove_mean'):
        parts.append('remove_mean')
    if config.get('regress_responsiveness'):
        parts.append('responsiveness regressed')
    if config.get('rt_control', 'none') != 'none':
        parts.append(_RT_NAMES[config['rt_control']])
    return ', '.join(parts)


def load_run(run_dir):
    """``(config, table, summary)`` of one coding-axes output directory: its
    run_config.json, coding_axis_cosines.csv and summary.json."""
    with open(os.path.join(run_dir, 'run_config.json')) as f:
        config = json.load(f)
    with open(os.path.join(run_dir, 'summary.json')) as f:
        summary = json.load(f)
    table = pd.read_csv(os.path.join(run_dir, 'coding_axis_cosines.csv'))
    return config, table, summary


def plot_coding_axes_controls(runs, out_path, time_label=time_axis_label()):
    """The main result and its §3.3 controls in one figure; `runs` is a list of
    ``(label, table)`` with `table` a run's coding_axis_cosines.csv.

    (a) the raw cross cosine of each run; (b) its alignment (cross / ceiling)
    with the participant-bootstrap CI, on reliable windows only, so runs whose
    ceilings differ are compared as shares of their own ceiling (A4's
    "retained" logic); (c) one row per run: a thin line over its reliable
    windows and a thick one where something is shared (cross above both
    shuffle nulls, cluster-corrected). Each run's own figure has its ceilings
    and null band."""
    if len(runs) > len(RUN_COLORS):
        raise ValueError(f"at most {len(RUN_COLORS)} runs per figure; got {len(runs)}")
    fig, (a, b, c) = plt.subplots(
        3, 1, figsize=(9.0, 7.5), sharex=True,
        gridspec_kw=dict(height_ratios=[3, 3, 0.35 * len(runs) + 0.5], hspace=0.15))
    for color, (label, table) in zip(RUN_COLORS, runs):
        t = table['window_center'].to_numpy()
        reliable = table['reliable'].to_numpy(bool)
        a.plot(t, table['cross'], color=color, lw=2, label=label)
        b.fill_between(t, table['alignment_lo'].where(reliable),
                       table['alignment_hi'].where(reliable), color=color, alpha=0.15, lw=0)
        b.plot(t, table['alignment'].where(reliable), color=color, lw=2, label=label)
    half = np.median(np.diff(runs[0][1]['window_center'])) / 2
    for i, (color, (label, table)) in enumerate(zip(RUN_COLORS, runs)):
        t = table['window_center'].to_numpy()
        y = len(runs) - 1 - i
        for start, end in true_runs(table['reliable']):
            c.hlines(y, t[start] - half, t[end] + half, color=color, lw=1)
        if 'shared' in table:
            for start, end in true_runs(table['shared']):
                c.hlines(y, t[start] - half, t[end] + half, color=color, lw=5)
    for ax in (a, b, c):
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8)
    for ax in (a, b):
        ax.axhline(0, color=MUTED, lw=0.8, zorder=0)
    b.axhline(1, color=MUTED, lw=0.8, ls=':', zorder=0)
    a.set_ylabel('cross cosine', fontsize=9, color=INK)
    b.set_ylabel('alignment\n(cross / ceiling)', fontsize=9, color=INK)
    c.set_yticks(range(len(runs)))
    c.set_yticklabels([label for label, _ in runs][::-1], fontsize=8)
    c.set_ylim(-0.7, len(runs) - 0.3)
    c.spines['left'].set_visible(False)
    c.tick_params(axis='y', length=0)
    c.set_title('thin: reliable windows; thick: shared (cross > null)',
                fontsize=8, color=MUTED, loc='left')
    c.set_xlabel(time_label, fontsize=9, color=INK)
    a.legend(frameon=False, fontsize=7.5, loc='upper left', bbox_to_anchor=(1.01, 1))
    fig.savefig(out_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def main_effect_extras(args, labels, hg_windows, axis_hg, axis_labels, grid, seeds,
                       time_label):
    """Steps 5-7, defined on the congruency and switch main-effect axes only:
    the condition trajectories (§4, oblique and Gram-Schmidt coordinates), the
    block-split separations (§6, oblique coordinates and projections) and the proportion
    trajectories (§6). Writes their tables and figures to `args.save_dir` and
    prints their summaries."""
    # 5. the trajectories (§4): axes and cells on the coding axes' own halves,
    #    in oblique coordinates (the main figure) and Gram-Schmidt ones (true
    #    distances; the main figure before 2026-11-28), for comparison
    traj, fractions, traj_summary = ct.condition_trajectories(
        labels, hg_windows, axis_hg, axis_labels=axis_labels, n_splits=args.n_splits,
        seed=seeds['halves'], remove_mean=args.remove_mean, coordinates='oblique',
        n_boot=args.n_boot, boot_unit=args.boot_unit, alpha=args.alpha, boot_seed=seeds['trajectory_bootstrap'])
    traj = traj.merge(grid, on='window')
    fractions = fractions.merge(grid, on='window', how='left')
    traj.to_csv(os.path.join(args.save_dir, 'trajectories.csv'), index=False)
    fractions.to_csv(os.path.join(args.save_dir, 'trajectory_fractions.csv'), index=False)
    with open(os.path.join(args.save_dir, 'trajectory_summary.json'), 'w') as f:
        json.dump(traj_summary, f, indent=2)
    traj_ortho, _, _ = ct.condition_trajectories(
        labels, hg_windows, axis_hg, axis_labels=axis_labels, n_splits=args.n_splits,
        seed=seeds['halves'], remove_mean=args.remove_mean, coordinates='orthonormal',
        n_boot=args.n_boot, boot_unit=args.boot_unit, alpha=args.alpha, boot_seed=seeds['trajectory_bootstrap'])
    traj_ortho = traj_ortho.merge(grid, on='window')
    traj_ortho.to_csv(os.path.join(args.save_dir, 'trajectories_orthonormal.csv'), index=False)
    for label in axis_labels:
        for tab, coordinates, tag in ((traj, 'oblique', ''),
                                      (traj_ortho, 'orthonormal', '_orthonormal')):
            for cells, suffix in (('centred', ''), ('uncentred', '_uncentred')):
                plot_trajectories(tab, fractions, traj_summary['axes'][label], label,
                                  os.path.join(args.save_dir,
                                               f'trajectories_{label}{suffix}{tag}.png'),
                                  cells=cells, coordinates=coordinates, time_label=time_label)

    # 6. adaptation as block-split separations (§6, supplement): the
    #    trajectories' axes, halves and electrodes. The shuffled-blocks null
    #    (one pass feeds steps 6 and 7) only when asked for: it rescores the
    #    trajectory sums once per draw.
    block_null = None
    if args.n_block_perm:
        print(f"block null: shuffling the proportion blocks ({args.n_block_perm} permutations, "
              f"{args.n_block_null_splits} splits each)")
        block_null = ct.block_null(labels, hg_windows, axis_hg, n_perm=args.n_block_perm,
                                   n_splits=args.n_block_null_splits, seed=seeds['block_null'],
                                   remove_mean=args.remove_mean)
        np.savez(os.path.join(args.save_dir, 'null_block.npz'), **block_null)
    block_summaries = {}
    for coordinates, tag in ct.BLOCK_COORDINATES.items():
        seps, cons, block_summaries[tag] = ct.block_separations(
            labels, hg_windows, axis_hg, axis_labels=axis_labels, n_splits=args.n_splits,
            seed=seeds['halves'], remove_mean=args.remove_mean, coordinates=coordinates,
            n_boot=args.n_boot, boot_unit=args.boot_unit, alpha=args.alpha, boot_seed=seeds['block_bootstrap'],
            null=block_null)
        seps = seps.merge(grid, on='window', how='left')
        cons = cons.merge(grid, on='window', how='left')
        seps.to_csv(os.path.join(args.save_dir, f'block_separations{tag}.csv'), index=False)
        cons.to_csv(os.path.join(args.save_dir, f'block_contrasts{tag}.csv'), index=False)
        with open(os.path.join(args.save_dir, f'block_summary{tag}.json'), 'w') as f:
            json.dump(block_summaries[tag], f, indent=2)
        for label in axis_labels:
            plot_block_separations(seps, cons, label,
                                   os.path.join(args.save_dir,
                                                f'block_separations_{label}{tag}.png'),
                                   time_label=time_label)

    # 7. adaptation as trajectories (§6): each variable's two levels in the 25 %
    #    and 75 % blocks of each proportion, on the trajectories' axes and halves
    ptraj, pchanges, prop_summary = ct.proportion_trajectories(
        labels, hg_windows, axis_hg, axis_labels=axis_labels, n_splits=args.n_splits,
        seed=seeds['halves'], remove_mean=args.remove_mean, n_boot=args.n_boot,
        boot_unit=args.boot_unit, alpha=args.alpha, boot_seed=seeds['proportion_bootstrap'],
        null=block_null)
    ptraj = ptraj.merge(grid, on='window')
    pchanges = pchanges.merge(grid, on='window', how='left')
    ptraj.to_csv(os.path.join(args.save_dir, 'proportion_trajectories.csv'), index=False)
    pchanges.to_csv(os.path.join(args.save_dir, 'proportion_changes.csv'), index=False)
    with open(os.path.join(args.save_dir, 'proportion_summary.json'), 'w') as f:
        json.dump(prop_summary, f, indent=2)
    for label in axis_labels:
        plot_proportion_trajectories(
            ptraj, pchanges, label,
            os.path.join(args.save_dir, f'proportion_trajectories_{label}.png'))
        plot_proportion_differences(
            ptraj, label, os.path.join(args.save_dir, f'proportion_differences_{label}.png'))

    for label, s in traj_summary['axes'].items():
        print(f"trajectories, axes {label}: plane holds {s['plane_fraction']:.3f} of the "
              f"centred cells' variance (chance {s['plane_fraction_chance']:.3f}), "
              f"{s['plane_fraction_signal']:.2f} of the signal")
    def fmt(d):
        return (f"{d['estimate']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]"
                + (f" p={d['p']:.3f}" if 'p' in d else ''))

    for tag, block_summary in block_summaries.items():
        for label, by_var in block_summary['axes'].items():
            for var, s in by_var.items():
                own = s['own_proportion']
                other = 'switchProp' if own == 'incProp' else 'incProp'
                for where, d in (('own axis', s), ('other axis', s['other_axis'])):
                    print(f"block separations{' (projections)' if tag else ''}, axes {label}, "
                          f"{var} on its {where}: "
                          + ' | '.join(f"{con} {fmt(d[con])}"
                                       for con in (own, other, 'own_minus_other')))
    for label, s in prop_summary['axes'].items():
        for name, v in s['sets'].items():
            print(f"proportion trajectories, axes {label}, {name} ({'own' if v['own'] else 'cross'}): "
                  + ' | '.join(f"along {a} {fmt(v[a])}" for a in ('congruency', 'switch')))


def main(args):
    effect = getattr(args, 'effect', 'main')
    # callers that do not set it get the paper's main-text unit (electrodes
    # within participant; 'participant' is the reviewer version, 2026-11-13)
    args.boot_unit = getattr(args, 'boot_unit', 'electrode')
    if args.boot_unit not in BOOT_UNITS:
        raise ValueError(f"boot_unit must be one of {BOOT_UNITS}, not {args.boot_unit!r}")
    LAB_root = resolve_lab_root(args.LAB_root)
    df, times = load_time_courses(args, LAB_root)
    print(f"assembled df: {len(df)} rows | {df.subject.nunique()} subjects | "
          f"{df.electrode.nunique()} electrodes | {len(times)} samples over "
          f"[{times[0]:.3f}, {times[-1]:.3f}] s")

    # Each trial's window means, and its mean over each trajectory axis window
    # (§4); the time courses are not needed after this.
    hg_windows, grid = sfs.window_means(df['hg'].to_numpy(), times,
                                        args.window_size, args.step_size)
    axis_hg = ct.axis_window_means(df['hg'].to_numpy(), times, args.traj_axes)
    axis_labels = [f'{tmin}-{tmax}s' for tmin, tmax in args.traj_axes]
    # The gain control: each electrode's responsiveness, mean |HG| over all of
    # its trials and samples in the analysis span (the anatomy's covariate,
    # `sfs.add_responsiveness`), regressed out of the real axes and of every
    # null draw alike (`ca.regress_out`).
    regress_resp = getattr(args, 'regress_responsiveness', False)
    responsiveness = None
    if regress_resp:
        responsiveness = sfs.add_responsiveness(
            pd.DataFrame({'electrode': df['electrode'].unique()}), df).set_index('electrode')['resp']

    def control(per_split):
        return per_split if responsiveness is None else ca.regress_out(per_split, responsiveness)

    labels = df.drop(columns='hg')
    del df
    print(f"{len(grid)} windows of {args.window_size} samples every {args.step_size}")

    # Seeds, all derived from one so a run is reproducible from `args.seed`.
    seeds = dict(halves=args.seed, null_congruency=args.seed + 1,
                 null_switchType=args.seed + 2, bootstrap=args.seed + 3,
                 rt_match=args.seed + 4, subspace_bootstrap=args.seed + 5,
                 trajectory_bootstrap=args.seed + 6, block_bootstrap=args.seed + 7,
                 proportion_bootstrap=args.seed + 8, block_null=args.seed + 9)
    os.makedirs(args.save_dir, exist_ok=True)
    if responsiveness is not None:
        responsiveness.rename('responsiveness').to_csv(
            os.path.join(args.save_dir, 'responsiveness.csv'))

    # 0. the RT control (§3.3), before anything is scored, so the real axes, every
    #    null draw and the trajectories see the same trials and HG.
    n_win = hg_windows.shape[1]
    labels, controlled, rt_report = ca.rt_control(
        labels, np.column_stack([hg_windows, axis_hg]), mode=args.rt_control,
        n_bins=args.rt_match_bins, seed=seeds['rt_match'])
    hg_windows, axis_hg = controlled[:, :n_win], controlled[:, n_win:]
    if 'rt_adjust_slopes' in rt_report:                  # the analysis windows only
        slopes = rt_report['rt_adjust_slopes']
        rt_report['rt_adjust_slopes'] = slopes[slopes['window'] < n_win]
    for name, frame in rt_report.items():
        frame.to_csv(os.path.join(args.save_dir, f'{name}.csv'), index=False)
    if args.rt_control != 'none':
        print(f"RT control '{args.rt_control}': {len(labels)} rows | "
              f"{labels.electrode.nunique()} electrodes")
        for name, frame in rt_report.items():
            if name.endswith('_summary'):
                print(frame.round(3).to_string(index=False))

    # 1. the coding axes (§3.1) -- proportion blocks weighted equally (W_MAIN), as
    #    in the main-effect anatomy; one split per participant shared by all of its
    #    electrodes, which the cross-electrode cosines need. With the gain
    #    control, these (and per_split_windows.csv) are the residual axes.
    per = control(sfs.main_effect_mean_diffs(labels, hg_windows, n_splits=args.n_splits,
                                             seed=seeds['halves'], remove_mean=args.remove_mean,
                                             effect=effect))
    per = per.merge(grid, on='window')
    per.to_csv(os.path.join(args.save_dir, 'per_split_windows.csv'), index=False)

    # 2. the shuffle nulls (§3.2), one factor at a time; each shuffle is scored
    #    once and feeds both the cosine null and the subspace null (§3.4)
    null, sub_null = {}, {}
    for factor in ca.NULL_FACTORS:
        print(f"null: shuffling {factor} ({args.n_perm} permutations, "
              f"{args.n_null_splits} splits each)")
        cross, records = [], []
        for per_null in ca.null_draws(
                labels, hg_windows, factor, n_perm=args.n_perm, n_splits=args.n_null_splits,
                seed=seeds[f'null_{factor}'], remove_mean=args.remove_mean, effect=effect):
            per_null = control(per_null)
            cross.append(ca.cross_cosine(per_null))
            records.append(cs.subspace_null_stats(per_null, factor, k_max=args.k_max))
        null[factor] = np.array(cross)
        sub_null[factor] = cs.stack_null(records)
    np.savez(os.path.join(args.save_dir, 'null_cross.npz'),
             window=grid['window'].to_numpy(), **null)
    np.savez(os.path.join(args.save_dir, 'null_subspace.npz'),
             **{f'{f}_{key}': v for f, d in sub_null.items() for key, v in d.items()})

    # 3. cosines, ceilings, alignment, bootstrap, marks
    table, summary = ca.compare_coding_axes(
        per, null=null, n_boot=args.n_boot, boot_unit=args.boot_unit, seed=seeds['bootstrap'],
        alpha=args.alpha)
    table.to_csv(os.path.join(args.save_dir, 'coding_axis_cosines.csv'), index=False)
    with open(os.path.join(args.save_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    time_label = time_axis_label(args.epochs_root_file)
    plot_coding_axes(table, os.path.join(args.save_dir, 'coding_axis_cosines.png'),
                     time_label=time_label,
                     title=None if effect == 'main' else 'LWPC vs LWPS coding axes')

    # 4. the subspace test (§3.4): the windows' axes stacked into effect matrices
    sub_table, sub_dims, sub_summary = cs.compare_subspaces(
        per, null=sub_null, k_max=args.k_max, n_boot=args.n_boot, boot_unit=args.boot_unit,
        seed=seeds['subspace_bootstrap'], alpha=args.alpha)
    sub_table.to_csv(os.path.join(args.save_dir, 'subspace_test.csv'), index=False)
    sub_dims.to_csv(os.path.join(args.save_dir, 'subspace_dimensions.csv'), index=False)
    with open(os.path.join(args.save_dir, 'subspace_summary.json'), 'w') as f:
        json.dump(sub_summary, f, indent=2)
    plot_subspace_test(sub_table, sub_dims, os.path.join(args.save_dir, 'subspace_test.png'),
                       k=sub_summary['k'],
                       names=VARIABLE_NAMES[effect])

    # 5-7. trajectories, block separations, proportion trajectories: built on the
    #      main-effect axes, so skipped when scoring the interactions. Skipped
    #      under the gain control too: they rebuild their own axes from the
    #      trials and would repeat the uncontrolled run.
    if effect == 'main' and not regress_resp:
        main_effect_extras(args, labels, hg_windows, axis_hg, axis_labels, grid, seeds,
                           time_label)

    config = dict(
        timestamp=args.timestamp, data_source=args.data_source,
        epochs_root_file=args.epochs_root_file, task=args.task,
        acc_trials_only=args.acc_trials_only, subjects=args.subjects,
        electrodes=args.electrodes,
        rois=(list(args.rois_dict) if args.rois_dict else 'all'),
        windows_tmin=args.windows_tmin, windows_tmax=args.windows_tmax,
        window_size=args.window_size, step_size=args.step_size,
        effect_measure='mean_diff', contrast_mode='proportion', effect=effect,
        shared_split=True, remove_mean=args.remove_mean,
        regress_responsiveness=bool(regress_resp),
        rt_control=args.rt_control, rt_match_bins=args.rt_match_bins,
        n_splits=args.n_splits, n_perm=args.n_perm, n_null_splits=args.n_null_splits,
        n_boot=args.n_boot, boot_unit=args.boot_unit, alpha=args.alpha,
        n_block_perm=args.n_block_perm, n_block_null_splits=args.n_block_null_splits,
        k_max=args.k_max, traj_axes=[list(w) for w in args.traj_axes],
        trajectory_coordinates='oblique', block_coordinates='oblique',
        seed=args.seed, seeds=seeds,
        n_subjects=int(labels.subject.nunique()),
        n_electrodes=int(labels.electrode.nunique()),
        windows=grid.to_dict('records'))
    with open(os.path.join(args.save_dir, 'run_config.json'), 'w') as f:
        json.dump(config, f, indent=2, default=lambda o: o.item())

    print(f"alignment over {summary['n_reliable_windows']} reliable windows: "
          f"{summary['alignment_reliable_mean']} (CI {summary['alignment_reliable_ci']})")
    print(f"shared windows: {summary['shared_windows']} | not one code: "
          f"{summary['not_one_code_windows']}")
    print(f"subspace test: k = {sub_summary['k']}, primary k = {sub_summary['primary_k']}")
    if sub_summary['theta_1']:
        t1 = sub_summary['theta_1']
        print(f"  theta_1 at the primary k: {t1['cross_deg']:.1f} deg (cosine {t1['cross']:.3f}), "
              f"{t1['normalized']:.2f} of the ceiling | shared: {t1.get('shared')} | "
              f"not one code: {t1['not_one_code']}")
    print(f"wrote {args.save_dir}")
    return table, summary
