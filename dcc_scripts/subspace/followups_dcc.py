#!/usr/bin/env python
"""
DCC cores for three follow-ups to a coding-axes run (docs/coding_axes.md
§18-20). Each uses the same data, electrodes and settings as the run whose
directory is `args.save_dir` (run_coding_axes_dcc.py builds it from the same
environment variables), reads that run's saved outputs, and writes into a
subfolder of it:

  swap_test/             (§18, `run_swap_test`) "Were the two codes one?" by
                         exchanging the axes' identities, on the run's
                         per_split_windows.csv; with N_SIM > 0 also on that
                         many single-code surrogates (loads the epochs)
      swap_test.csv, swap_test_summary.json, null_swap.npz, swap_test.png
      swap_simulations.csv, swap_simulations.npz   the surrogates

  adaptation_direction/  (§19, `run_adaptation_direction`) the direction of
                         LWPC and LWPS in the coding plane against the shared,
                         whole-code and specific benchmarks; p from the run's
                         null_block.npz
      adaptation_direction.csv, adaptation_direction_summary.json

  axis_decoding/         (§20, `run_axis_decoding`) each variable decoded from
                         its axis's specific part, the shared part, and with
                         the shared part removed, against chance and against
                         single-code surrogates
      axis_decoding.csv, axis_decoding_summary.json, axis_decoding.npz,
      axis_decoding.png

`run_config.json` in each subfolder records every setting and seed.
Driven by run_coding_axes_dcc.py with ANALYSIS=swap_test,
adaptation_direction or axis_decoding.
"""
import os
import sys
import json
import time

try:
    current_script_dir = os.path.dirname(os.path.abspath(__file__))
except NameError:
    current_script_dir = os.getcwd()
project_root = os.path.abspath(os.path.join(current_script_dir, '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.analysis.stats import stability_flexibility_segregation as sfs
from src.analysis.stats import coding_axes as ca
from src.analysis.stats import coding_trajectories as ct
from src.analysis.decoding import axis_decoding as ad
from src.analysis.utils.general_utils import resolve_lab_root
from dcc_scripts.subspace.coding_axes_dcc import load_time_courses
from dcc_scripts.subspace.subspace_figures import (plot_swap_test, plot_axis_decoding,
                                                   plot_coding_axes, swap_clusters,
                                                   time_axis_label)

# Seeds of the follow-ups, offsets from the run's SEED beyond those
# coding_axes_dcc.main uses (0-9), so no draw repeats one of the run's.
SEED_OFFSETS = dict(swap=10, swap_sims=11, decoding=12, decoding_null_congruency=13,
                    decoding_null_switchType=14, decoding_sims=15)


def _json(obj, path):
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2, default=lambda o: o.item() if hasattr(o, 'item') else str(o))


def _out_dir(args, name):
    d = os.path.join(args.save_dir, name)
    os.makedirs(d, exist_ok=True)
    return d


def _run_file(args, name):
    path = os.path.join(args.save_dir, name)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found: run the coding-axes job with the same "
                                f"settings first")
    return path


def load_windows(args):
    """``(labels, hg_windows, axis_hg, axis_labels, grid)`` exactly as
    coding_axes_dcc.main builds them (window means, trajectory axis means,
    then the RT control)."""
    df, times = load_time_courses(args, resolve_lab_root(args.LAB_root))
    hg_windows, grid = sfs.window_means(df['hg'].to_numpy(), times, args.window_size,
                                        args.step_size)
    axis_hg = ct.axis_window_means(df['hg'].to_numpy(), times, args.traj_axes)
    labels = df.drop(columns='hg')
    del df
    n_win = hg_windows.shape[1]
    labels, controlled, _ = ca.rt_control(labels, np.column_stack([hg_windows, axis_hg]),
                                          mode=args.rt_control, n_bins=args.rt_match_bins,
                                          seed=args.seed + 4)
    axis_labels = [f'{tmin}-{tmax}s' for tmin, tmax in args.traj_axes]
    print(f"loaded {labels.subject.nunique()} participants, {labels.electrode.nunique()} "
          f"electrodes, {n_win} windows")
    return labels, controlled[:, :n_win], controlled[:, n_win:], axis_labels, grid


def _shared_windows(args):
    """The windows shared under both label-shuffle nulls (the run's `shared`
    column): where the follow-ups average over time."""
    table = pd.read_csv(_run_file(args, 'coding_axis_cosines.csv'))
    return table.loc[table['shared'].astype(bool), 'window'].to_numpy(), table


# ---------------------------------------------------------------------------
# §18 the identity-swap test
# ---------------------------------------------------------------------------

def _one_swap_simulation(labels, hg_windows, code, shared, i, seed, args):
    rng = np.random.default_rng(seed)
    sim, hg = ca.single_code_surrogate(labels, hg_windows, code, rng)
    per = sfs.main_effect_mean_diffs(sim, hg, n_splits=args.n_splits,
                                     seed=int(rng.integers(2 ** 31)),
                                     remove_mean=args.remove_mean)
    table, summary, _ = ca.swap_test(per, summary_windows=shared, n_perm=args.n_swap_perm,
                                     seed=int(rng.integers(2 ** 31)), alpha=args.alpha)
    return dict(sim=i, seed=int(seed), any_cluster=summary['any_cluster'],
                cluster_windows=' '.join(map(str, summary['cluster_windows'])),
                mean_G=summary.get('mean_G'), p_mean=summary.get('p_mean')), table


def run_swap_test(args):
    out = _out_dir(args, 'swap_test')
    seed = args.seed + SEED_OFFSETS['swap']
    shared, cos_table = _shared_windows(args)
    per = pd.read_csv(_run_file(args, 'per_split_windows.csv'))
    grid = per.drop_duplicates('window')[['window', 'window_tmin', 'window_tmax',
                                          'window_center']]
    table, summary, null = ca.swap_test(per, summary_windows=shared, n_perm=args.n_swap_perm,
                                        seed=seed, alpha=args.alpha)
    table = table.merge(grid, on='window')
    table['reliable'] = cos_table['reliable'].to_numpy()
    table['shared'] = table['window'].isin(shared)
    table.to_csv(os.path.join(out, 'swap_test.csv'), index=False)
    np.savez(os.path.join(out, 'null_swap.npz'), G=null, window=table['window'].to_numpy())
    plot_swap_test(table, os.path.join(out, 'swap_test.png'),
                   time_label=time_axis_label(args.epochs_root_file), shared=table['shared'])
    # the paper shows this test as the cosine figure's ceiling > cross bar (since
    # 2026-12-10), so redraw that figure in the run folder with the clusters
    plot_coding_axes(cos_table, _run_file(args, 'coding_axis_cosines.png'),
                     time_label=time_axis_label(args.epochs_root_file),
                     not_one_code=swap_clusters(os.path.join(out, 'swap_test.csv'), cos_table))
    print(f"swap test: G > null in windows {summary['cluster_windows']}; mean G over the "
          f"shared windows {summary.get('mean_G')}, p = {summary.get('p_mean')}")

    config = dict(analysis='swap_test', run_dir=args.save_dir, n_perm=args.n_swap_perm,
                  seed=seed, alpha=args.alpha, n_sim=args.n_sim, n_splits=args.n_splits)
    if args.n_sim:
        sim_seed = args.seed + SEED_OFFSETS['swap_sims']
        labels, hg_windows, _, _, _ = load_windows(args)
        code = ca.single_code(per)
        del per
        seeds = np.random.default_rng(sim_seed).integers(2 ** 31, size=args.n_sim)
        t0 = time.time()
        results = Parallel(n_jobs=args.n_jobs, verbose=5)(
            delayed(_one_swap_simulation)(labels, hg_windows, code, shared, i, int(s), args)
            for i, s in enumerate(seeds))
        print(f"{args.n_sim} simulations in {time.time() - t0:.0f} s")
        sims = pd.DataFrame([r for r, _ in results])
        sims.to_csv(os.path.join(out, 'swap_simulations.csv'), index=False)
        np.savez(os.path.join(out, 'swap_simulations.npz'),
                 **{c: np.stack([t[c].to_numpy() for _, t in results])
                    for c in ('cross', 'cos_C', 'cos_T', 'G', 'cluster')},
                 observed_cos_C=table['cos_C'].to_numpy(),
                 observed_cos_T=table['cos_T'].to_numpy())
        n = len(sims)
        flagged = int(sims['any_cluster'].sum())
        mean_flagged = int((sims['p_mean'] < args.alpha).sum())
        summary['simulations'] = dict(
            n=n, seed=sim_seed, cluster_rate=flagged / n, n_cluster=flagged,
            mean_test_rate=mean_flagged / n, n_mean_test=mean_flagged,
            sim_cos_C=np.mean([t['cos_C'].to_numpy() for _, t in results], 0).tolist(),
            sim_cos_T=np.mean([t['cos_T'].to_numpy() for _, t in results], 0).tolist(),
            observed_cos_C=table['cos_C'].tolist(), observed_cos_T=table['cos_T'].tolist(),
            sim_cross=np.mean([t['cross'].to_numpy() for _, t in results], 0).tolist())
        config['sim_seed'] = sim_seed
        print(f"single-code surrogates: a cluster in {flagged}/{n} ({100 * flagged / n:.1f} %); "
              f"window-averaged p < {args.alpha} in {mean_flagged}/{n}")
    _json(summary, os.path.join(out, 'swap_test_summary.json'))
    _json(config, os.path.join(out, 'run_config.json'))
    return table, summary


# ---------------------------------------------------------------------------
# §19 the direction of each adaptation
# ---------------------------------------------------------------------------

def run_adaptation_direction(args):
    out = _out_dir(args, 'adaptation_direction')
    labels, hg_windows, axis_hg, axis_labels, _ = load_windows(args)
    null_path = os.path.join(args.save_dir, 'null_block.npz')
    null = dict(np.load(null_path)) if os.path.exists(null_path) else None
    if null is None:
        print("no null_block.npz: every row is reported (no permutation p)")
    # the seeds of the run's block separations (coding_axes_dcc.main), so the
    # components and their CIs are block_contrasts.csv's own
    table, summary = ct.adaptation_directions(
        labels, hg_windows, axis_hg, axis_labels=axis_labels, n_splits=args.n_splits,
        seed=args.seed, remove_mean=args.remove_mean, n_boot=args.n_boot, alpha=args.alpha,
        boot_seed=args.seed + 7, null=null, boot_unit=args.boot_unit)
    table.to_csv(os.path.join(out, 'adaptation_direction.csv'), index=False)
    _json(summary, os.path.join(out, 'adaptation_direction_summary.json'))
    _json(dict(analysis='adaptation_direction', run_dir=args.save_dir, seed=args.seed,
               boot_seed=args.seed + 7, n_boot=args.n_boot, boot_unit=args.boot_unit,
               alpha=args.alpha, null=null_path if null is not None else None,
               traj_axes=[list(w) for w in args.traj_axes]),
          os.path.join(out, 'run_config.json'))

    # check against the run: the components are its block contrasts
    cons_path = os.path.join(args.save_dir, 'block_contrasts.csv')
    if os.path.exists(cons_path):
        cons = pd.read_csv(cons_path)
        cons = cons[cons['window'] == -1]
        for _, r in table.iterrows():
            own_axis = ct.AXES_OF[r['variable']]
            for comp, axis in (('own_component', own_axis[0]), ('other_component', own_axis[1])):
                ref = cons[(cons['axes'] == r['axes']) & (cons['variable'] == r['variable'])
                           & (cons['axis'] == axis) & (cons['contrast'] == r['proportion'])]
                if len(ref) and not np.isclose(ref['estimate'].item(), r[comp], atol=1e-9):
                    print(f"WARNING: {r['adaptation']} {comp} {r[comp]:.6f} differs from "
                          f"block_contrasts.csv's {ref['estimate'].item():.6f}")
    with pd.option_context('display.width', 200, 'display.max_columns', 30):
        print(table[['axes', 'adaptation', 'own_component', 'p_own', 'other_component', 'rho',
                     'rho_lo', 'rho_hi', 'r_own', 'r_other', 'k', 'benchmark_shared',
                     'benchmark_whole', 'benchmark_specific', 'classification']].round(3))
    return table, summary


# ---------------------------------------------------------------------------
# §20 decoding along the axes with the shared part removed
# ---------------------------------------------------------------------------

def _one_decoding_simulation(labels, hg_windows, code, seed, kw):
    rng = np.random.default_rng(seed)
    sim, hg = ca.single_code_surrogate(labels, hg_windows, code, rng)
    acc = ad.decode(ad.participant_arrays(sim, hg), seed=int(rng.integers(2 ** 31)), **kw)
    return {key: v.mean(0) for key, v in acc.items()}


def run_axis_decoding(args):
    out = _out_dir(args, 'axis_decoding')
    shared, _ = _shared_windows(args)
    labels, hg_windows, _, _, grid = load_windows(args)
    if args.remove_mean:
        raise ValueError("axis decoding does not implement REMOVE_MEAN")
    parts = ad.participant_arrays(labels, hg_windows)
    kw = dict(n_folds=args.dec_folds, n_train=args.dec_train, n_test=args.dec_test,
              explained_variance=args.explained_variance)
    seeds = {k: args.seed + v for k, v in SEED_OFFSETS.items() if k.startswith('decoding')}

    t0 = time.time()
    observed = ad.decode(parts, n_repeats=args.dec_repeats, seed=seeds['decoding'],
                         n_jobs=args.n_jobs, **kw)
    print(f"observed: {args.dec_repeats} repeats in {time.time() - t0:.0f} s")
    null = {}
    for v in ad.VARIABLES:
        t0 = time.time()
        null[v] = ad.decode_null(parts, v, n_perm=args.dec_perm,
                                 seed=seeds[f'decoding_null_{v}'], n_jobs=args.n_jobs, **kw)
        print(f"null ({v}): {args.dec_perm} permutations in {time.time() - t0:.0f} s")
    single = None
    if args.n_sim:
        code = ca.single_code(pd.read_csv(_run_file(args, 'per_split_windows.csv')))
        sim_seeds = np.random.default_rng(seeds['decoding_sims']).integers(2 ** 31,
                                                                           size=args.n_sim)
        t0 = time.time()
        runs = Parallel(n_jobs=args.n_jobs, verbose=5)(
            delayed(_one_decoding_simulation)(labels, hg_windows, code, int(s),
                                              dict(kw, n_repeats=args.sim_repeats))
            for s in sim_seeds)
        single = {key: np.stack([r[key] for r in runs]) for key in runs[0]}
        print(f"{args.n_sim} single-code surrogates in {time.time() - t0:.0f} s")

    table, summary = ad.summarize(observed, null, single, summary_windows=shared,
                                  alpha=args.alpha)
    table = table.merge(grid, on='window')
    table.to_csv(os.path.join(out, 'axis_decoding.csv'), index=False)
    arrays = {f'observed/{v}/{m}': a for (v, m), a in observed.items()}
    arrays.update({f'null/{v}/{m}': a for v, d in null.items() for m, a in d.items()})
    if single is not None:
        arrays.update({f'single/{v}/{m}': a for (v, m), a in single.items()})
    np.savez(os.path.join(out, 'axis_decoding.npz'), **arrays)
    summary = dict(methods=summary, summary_windows=shared.tolist(),
                   n_electrodes=int(sum(len(p['electrodes']) for p in parts)),
                   n_subjects=len(parts))
    _json(summary, os.path.join(out, 'axis_decoding_summary.json'))
    _json(dict(analysis='axis_decoding', run_dir=args.save_dir, seeds=seeds,
               n_repeats=args.dec_repeats, n_perm=args.dec_perm, n_sim=args.n_sim,
               sim_repeats=args.sim_repeats, alpha=args.alpha, **kw),
          os.path.join(out, 'run_config.json'))
    plot_axis_decoding(table, os.path.join(out, 'axis_decoding.png'),
                       time_label=time_axis_label(args.epochs_root_file))
    for key, s in summary['methods'].items():
        print(key, {k: round(v, 3) for k, v in s.items()})
    return table, summary


ANALYSES = dict(swap_test=run_swap_test, adaptation_direction=run_adaptation_direction,
                axis_decoding=run_axis_decoding)
