#!/usr/bin/env python
"""The both-electrode-sets table: every paper claim on the task-responsive
lPFC electrodes and on all lPFC electrodes, with the set the main text uses
and why.

    python electrode_set_table.py [--sig-trials correct] [--out-dir DIR]

One row per claim. Columns: section, analysis, measure, main-text set, reason,
task-responsive, all lPFC. A cell whose results are not there yet reads
"pending"; rerun the script as jobs finish. Writes `electrode_set_table.csv`,
`electrode_set_table.md` and `params.json` (the selection, the folders and
jobs every cell was read from) to `--out-dir` (default
`electrode_set_table_sigtrials-<s>/` next to this script).

Main-text set, as decided 2026-12-09: power traces, decoding and per-electrode
labels on the task-responsive electrodes (averaging over unresponsive
electrodes would dilute the task effects); anatomy and coding axes on all lPFC
(the whole region's coverage). Each set's other-set results go to the
supplement, which this table summarizes.

Sources (good set, lpfc_no_insula, fixed baseline; `E` = the power epochs
root, `E_SIG` = `E` + the selection's tag):
- power: `power/figs/<E_SIG>/anova_within_roi{,_all_elecs}_subjects-good`,
  the runs of paper_panels' `PAPER_DESIGN` (block-balanced since 2026-12-10)
  (`report_task_responsive_numbers.power_results`);
- decoding: the paper_panels jobs per electrode set
  (`report_task_responsive_numbers.decoding_results` for the main effects;
  the block-permutation runs' `clusters_<roi>.csv` / `summary.json` for the
  25 % vs 75 % contrasts, which do not need the results file);
- labels: `stats/results/<E_SIG>/segregation_results/` condition runs, and
  the proportion runs under `<E_SIG>` (sig) and `<E>` (all; selection-free);
- anatomy: `stats/results/<root>/anatomy_a1_lpfc_no_insula_window_0.0to1.5s_<set>_shared_split_subjects-good/continuous/`
  with root `<E_SIG>` for sig and `<E>` for all;
- coding axes and controls: `subspace/results/<root>/coding_axes/windows_0.0to1.5s_w64s16_<set>_lpfc_no_insula_mean_diff_splits200_perm1000x200_seed<k>_<variant>bootelectrode_subjects-good/`,
  same roots, with the follow-ups in its `swap_test/`, `adaptation_direction/`
  and `axis_decoding/`.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DCC = os.path.abspath(os.path.join(HERE, '..'))
sys.path.insert(0, os.path.dirname(DCC))
sys.path.insert(0, HERE)

import paper_panels as pp  # noqa: E402
import report_task_responsive_numbers as rtn  # noqa: E402
from src.analysis.config.epochs import resolve_epochs_root_file  # noqa: E402

ROI = pp.ROI
SET = rtn.SET
SETS = ('sig', 'all')
PENDING = 'pending'
# coding-axes windows: 64 samples every 16 at 256 Hz from 0 s, centred
WINDOW_CENTER = lambda i: 0.125 + 0.0625 * i  # noqa: E731

POWER_REASON = 'task effects are carried by responsive electrodes; averaging in the rest dilutes them'
ANATOMY_REASON = 'needs the whole region\'s coverage'
SIG, ALL = 'task-responsive', 'all lPFC'


# ---------------------------------------------------------------- formatting
def fmt_p(p):
    return 'p < 0.001' if p < 0.001 else f'p = {p:.3f}'


def fmt_spans(spans):
    return '; '.join(f'{a:.2f}–{b:.2f} s' for a, b in spans) if spans else 'no cluster'


def fmt_ci(est, ci):
    return f'{est:.2f} [{ci[0]:.2f}, {ci[1]:.2f}]'


def window_spans(windows):
    """Runs of consecutive coding-axes window indices as centre-time spans."""
    mask = np.zeros(21, bool)
    mask[list(windows)] = True
    return rtn.spans(mask, np.array([WINDOW_CENTER(i) for i in range(21)]))


def cell(fn, *args):
    """``fn(*args)``, or 'pending' when its results file is not there yet
    (other errors are bugs and are raised)."""
    try:
        return fn(*args)
    except FileNotFoundError:
        return PENDING


# ------------------------------------------------------------------ readers
def read_json(*parts):
    with open(os.path.join(*parts)) as f:
        return json.load(f)


def power_cells(root):
    """{electrode set: power_results} (the second element of each pair is the
    folder, recorded in params)."""
    out = {}
    for s in SETS:
        folder = os.path.join(DCC, 'power', 'figs', root,
                              f"anova_within_roi{'_all_elecs' if s == 'all' else ''}{SET}")
        out[s] = (cell(rtn.power_results, folder), folder)
    return out


def power_text(res, kind, term):
    if res == PENDING:
        return PENDING
    if kind == 'main':
        return fmt_spans(res['main'][term])
    row = res['interactions'][term]
    text = fmt_spans(row['spans'])
    if row['effect_25'] is not None:
        text += f" (effect 25 % {row['effect_25']:.2f} vs 75 % {row['effect_75']:.2f})"
    return text


def block_perm_text(dec_dir, condition, electrodes):
    run = os.path.join(dec_dir, 'block_permutation',
                       f'{condition}_{electrodes}_elecs_{ROI}_{pp.BLOCK_PERM_TAG}')
    clusters = read_json(run, 'summary.json')['rois'][ROI]
    if not clusters:
        return 'no cluster'
    return '; '.join(f"{c['direction']} {c['start_s']:.2f}–{c['end_s']:.2f} s ({fmt_p(c['min_p'])})"
                     for c in clusters)


def main_decoding_text(res):
    if res is None:
        return PENDING
    return f"{fmt_spans(res['chance'])} (peak {res['peak'][0]:.2f} at {res['peak'][1]:.2f} s)"


def label_text(cond_csv, prop_csv, kind):
    if kind == 'base':
        c = pd.read_csv(cond_csv)
        s, f = c.S.astype(bool), c.F.astype(bool)
        return (f'congruency {s.sum()}, task seq. {f.sum()}, both {(s & f).sum()} '
                f'of {len(c)} (FDR)')
    p = pd.read_csv(prop_csv)
    return (f'FDR {(p.q_cong < .05).sum()} / {(p.q_switch < .05).sum()}; uncorrected '
            f'{(p.p_cong < .05).sum()} / {(p.p_switch < .05).sum()} of {len(p)}')


def overlap_text(path, control='pre-specified'):
    row = pd.read_csv(path).set_index('control').loc[control]
    return f"r = {row['corr']:.2f}, {fmt_p(row['p'])} ({int(row.n_electrodes)} el., {int(row.n_subjects)} pts)"


def tracking_text(cont):
    row = pd.read_csv(os.path.join(cont, 'delta_tracking.csv')).set_index('comparison').loc['dm vs delta']
    return f"r = {row['corr']:.2f}, {fmt_p(row['p'])}"


def local_text(cont):
    row = pd.read_csv(os.path.join(cont, 'local_similarity_contrasts.csv')).set_index('score').loc['LWPC − LWPS']
    return f'{row.near_minus_far:.2f}, {fmt_p(row.p_greater_electrode)}'


def anatomy_test_text(cont, which):
    d = read_json(cont, 'score_anatomy.json')
    d = d if which == 'parcel' else d['coordinates']['all']
    return f"F = {d['F']:.2f}, {fmt_p(d['p'])}"


def axes_text(run, what):
    if what == 'alignment':
        d = read_json(run, 'summary.json')
        return (f"{fmt_ci(d['alignment_reliable_mean'], d['alignment_reliable_ci'])} "
                f"({d['n_reliable_windows']}/21 windows reliable)")
    if what == 'shared':
        return fmt_spans(window_spans(read_json(run, 'summary.json')['shared_windows']))
    if what == 'subspace':
        d = read_json(run, 'subspace_summary.json')
        t = d['theta_1']
        return (f"{t['cross_deg']:.0f}°, normalized "
                f"{fmt_ci(t['normalized'], [t['normalized_lo'], t['normalized_hi']])}"
                f" (k = {d['primary_k']}{', capped' if d.get('primary_k_capped') else ''})")
    if what == 'plane':
        a = read_json(run, 'trajectory_summary.json')['axes']['0.0-1.5s']
        return fmt_ci(a['plane_fraction_signal'], a['plane_fraction_signal_ci'])
    if what == 'swap':
        d = read_json(run, 'swap_test', 'swap_test_summary.json')
        return (f"{fmt_p(d['p_mean'])}; cluster {fmt_spans(window_spans(d['cluster_windows']))}"
                if d['any_cluster'] else f"{fmt_p(d['p_mean'])}; no cluster")
    if what.startswith('axis_decoding'):
        var = what.split(':')[1]
        m = read_json(run, 'axis_decoding', 'axis_decoding_summary.json')['methods'][f'{var}/other']
        # lower tail against the 100 single-code surrogates (+1 / 101)
        p_lo = 1 - m['p_mean_vs_single'] + 1 / 101
        return f"{m['mean_accuracy']:.3f} vs single code {m['single_mean_accuracy']:.3f}, {fmt_p(p_lo)}"
    if what.startswith('block'):
        var, key = what.split(':')[1:]
        b = read_json(run, 'block_summary.json')['axes']['0.0-1.5s'][var][key]
        return f"{fmt_ci(b['estimate'], b['ci'])}, {fmt_p(b['p'])}"
    if what == 'direction':
        d = pd.read_csv(os.path.join(run, 'adaptation_direction', 'adaptation_direction.csv'))
        r = d[(d['axes'] == '0.0-1.5s') & (d['adaptation'] == 'LWPS')].iloc[0]
        return f'ρ = {fmt_ci(r.rho, [r.rho_lo, r.rho_hi])} ({r.classification})'
    raise ValueError(what)


def control_text(run_of, variant):
    if variant == 'rt_match':
        n = lambda kind: [read_json(run_of(f'seed{k}_{kind}10_'), 'summary.json')['n_reliable_windows']
                          for k in range(5)]
        return f"{'/'.join(map(str, n('rt_match')))} reliable windows vs {'/'.join(map(str, n('rt_random')))} random"
    d = read_json(run_of(f'seed0_{variant}_'), 'summary.json')
    shared = window_spans(d['shared_windows'])
    return (f"{fmt_ci(d['alignment_reliable_mean'], d['alignment_reliable_ci'])}; "
            f"shared {fmt_spans(shared)}")


# --------------------------------------------------------------------- table
def build(sig_trials):
    e = resolve_epochs_root_file(baseline='fixed', sig_trials='all')
    e_sig = resolve_epochs_root_file(baseline='fixed', sig_trials=sig_trials)
    root_of = {'sig': e_sig, 'all': e}       # anatomy and coding axes
    dec_dir = os.path.join(DCC, 'decoding', 'figs', e_sig + SET)
    seg = lambda root, name: os.path.join(DCC, 'stats', 'results', root, 'segregation_results', name)
    cont = {s: os.path.join(DCC, 'stats', 'results', root_of[s],
                            f'anatomy_a1_{ROI}_window_0.0to1.5s_{s}_shared_split{SET}', 'continuous')
            for s in SETS}
    axes_run = lambda s, variant='seed0_blocknull1000x200_': os.path.join(
        DCC, 'subspace', 'results', root_of[s], 'coding_axes',
        f'windows_0.0to1.5s_w64s16_{s}_{ROI}_mean_diff_splits200_perm1000x200_{variant}bootelectrode{SET}')

    jobs = {s: cell(rtn.jobs, sig_trials, s) for s in SETS}
    main_dec = {s: (rtn.decoding_results(dec_dir, {k: v for k, v in jobs[s].items() if isinstance(v, list)})
                    if jobs[s] != PENDING else {}) for s in SETS}
    power = power_cells(e_sig)

    rows = []

    def add(section, analysis, measure, main_set, reason, values):
        rows.append({'section': section, 'analysis': analysis, 'measure': measure,
                     'main-text set': main_set, 'reason': reason,
                     SIG: values['sig'], ALL: values['all']})

    for kind, term, name in [('main', 'congruency', 'Congruency'), ('main', 'switchType', 'Task sequence'),
                             ('int', 'congruency_x_incongruentProportion', 'LWPC'),
                             ('int', 'switchType_x_switchProportion', 'LWPS'),
                             ('int', 'congruency_x_switchProportion', 'Congruency × switch proportion'),
                             ('int', 'switchType_x_incongruentProportion', 'Task seq. × incongruent proportion')]:
        add('3.2 power (Fig. 3)', name, 'ANOVA cluster (permutation, cluster-corrected)', SIG, POWER_REASON,
            {s: power_text(power[s][0], kind, term) for s in SETS})

    for name, label in [('fig4_congruency_main_effect', 'Congruency'), ('fig4_switch_main_effect', 'Task sequence')]:
        add('3.3 decoding (Fig. 3)', label, '> chance cluster (peak accuracy)', SIG, 'to match the power traces',
            {s: main_decoding_text(main_dec[s].get(name)) for s in SETS})
    for condition, label in [('stimulus_lwpc_block_balanced_conditions', 'LWPC'),
                             ('stimulus_lwps_block_balanced_conditions', 'LWPS'),
                             ('stimulus_congruency_by_switch_prop_block_balanced_conditions',
                              'Congruency by switch proportion'),
                             ('stimulus_switch_type_by_inc_prop_block_balanced_conditions',
                              'Task seq. by incongruent proportion')]:
        add('3.3 decoding (Fig. 3)', label, '25 % vs 75 % block permutation cluster (min p)', SIG,
            'to match the power traces', {s: cell(block_perm_text, dec_dir, condition, s) for s in SETS})

    cond_csv = {s: os.path.join(seg(e_sig, f'window_0.0to1.5s_{s}_{ROI}_condition_cohens_d_fdr_bh{SET}'),
                                'labels.csv') for s in SETS}
    prop_csv = {s: os.path.join(seg(root_of[s], f'window_0.0to1.5s_{s}_{ROI}_proportion_cohens_d_fdr_bh_'
                                                f'main_effects_shared_split{SET}'), 'labels.csv') for s in SETS}
    add('3.4 labels', 'Base-effect electrodes', 'selective electrodes', SIG, 'per-electrode tests need responsive electrodes',
        {s: cell(label_text, cond_csv[s], prop_csv[s], 'base') for s in SETS})
    add('3.4 labels', 'Adaptation electrodes', 'LWPC / LWPS selective electrodes', SIG,
        'per-electrode tests need responsive electrodes',
        {s: cell(label_text, cond_csv[s], prop_csv[s], 'adapt') for s in SETS})

    for label, measure, fn in [
            ('LWPC–LWPS overlap', 'split-half Spearman r',
             lambda c: overlap_text(os.path.join(c, 'overlap_controls.csv'))),
            ('Congruency–task seq. overlap', 'split-half Spearman r',
             lambda c: overlap_text(os.path.join(c, 'overlap_controls_main_effects.csv'))),
            ('LWPC–LWPS overlap, base effects partialled', 'partial r',
             lambda c: overlap_text(os.path.join(c, 'overlap_controls.csv'), '+ base effects, same half')),
            ('Matched minus crossed', 'r(congruency − switch, LWPC − LWPS)', tracking_text),
            ('Local similarity of LWPC − LWPS', 'nearest − farthest bin', local_text),
            ('Parcel test (balance)', 'partial F', lambda c: anatomy_test_text(c, 'parcel')),
            ('Coordinate test (balance)', 'partial F', lambda c: anatomy_test_text(c, 'coordinates'))]:
        add('3.4 anatomy (Fig. 5)', label, measure, ALL, ANATOMY_REASON, {s: cell(fn, cont[s]) for s in SETS})

    for label, measure, what in [
            ('Coding-axes alignment', 'cross / ceiling, mean of reliable windows [95 % CI]', 'alignment'),
            ('Shared-axis cluster', 'cluster-corrected windows', 'shared'),
            ('Subspace angle', 'first principal angle; normalized cosine [CI]', 'subspace'),
            ('Coding plane', 'fraction of reproducible signal [CI]', 'plane'),
            ('Swap test (not one code)', 'mean over shared windows', 'swap'),
            ('Congruency on the task-seq. axis', 'accuracy vs single-code surrogates (lower tail)',
             'axis_decoding:congruency'),
            ('Task seq. on the congruency axis', 'accuracy vs single-code surrogates (lower tail)',
             'axis_decoding:switchType'),
            ('LWPS block separation', 'own axis, 25 − 75 % [CI], block permutation', 'block:switchType:switchProp'),
            ('LWPS, own − other proportion', 'difference [CI], block permutation', 'block:switchType:own_minus_other'),
            ('LWPC block separation', 'own axis, 25 − 75 % [CI], block permutation', 'block:congruency:incProp'),
            ('LWPS direction', 'direction ratio [CI]', 'direction')]:
        add('3.4 coding axes (Fig. 4–5)', label, measure, ALL, ANATOMY_REASON,
            {s: cell(axes_text, axes_run(s), what) for s in SETS})

    for label, variant in [('Mean subtracted', 'remove_mean'), ('Responsiveness regressed', 'resp_regressed'),
                           ('RT regressed', 'rt_adjust'), ('RT-matched subsets', 'rt_match')]:
        add('3.4 coding-axes controls', label, 'alignment [CI]; shared cluster' if variant != 'rt_match'
            else 'reliable windows per draw (5 draws)', ALL, ANATOMY_REASON,
            {s: cell(control_text, lambda v, s=s: axes_run(s, v), variant) for s in SETS})

    params = dict(sig_trials=sig_trials, epochs_root=e, epochs_root_selection=e_sig,
                  roi=ROI, subject_set=SET.lstrip('_'),
                  power={s: power[s][1] for s in SETS}, power_design=pp.PAPER_DESIGN,
                  decoding_dir=dec_dir,
                  decoding_jobs=jobs, block_permutation_tag=pp.BLOCK_PERM_TAG,
                  labels={'condition': cond_csv, 'proportion': prop_csv}, anatomy=cont,
                  coding_axes={s: axes_run(s) for s in SETS},
                  n_pending=sum(r[c] == PENDING for r in rows for c in (SIG, ALL)))
    return pd.DataFrame(rows), params


def to_markdown(df):
    cols = list(df.columns)
    lines = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    lines += ['| ' + ' | '.join(str(v) for v in r) + ' |' for r in df.itertuples(index=False)]
    return '\n'.join(lines) + '\n'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--sig-trials', default='correct', choices=rtn.SELECTIONS)
    p.add_argument('--out-dir', default=None)
    a = p.parse_args()
    out = a.out_dir or os.path.join(HERE, f'electrode_set_table_sigtrials-{a.sig_trials}')
    os.makedirs(out, exist_ok=True)
    df, params = build(a.sig_trials)
    df.to_csv(os.path.join(out, 'electrode_set_table.csv'), index=False)
    with open(os.path.join(out, 'electrode_set_table.md'), 'w') as f:
        f.write(f'Electrode sets: task-responsive (selection: {a.sig_trials} trials) and all lPFC '
                f'(lpfc_no_insula, good set). "pending" = results not in yet.\n\n' + to_markdown(df))
    with open(os.path.join(out, 'params.json'), 'w') as f:
        json.dump(params, f, indent=2)
    print(to_markdown(df))
    print(f"{params['n_pending']} pending cells; written to {out}")


if __name__ == '__main__':
    main()
