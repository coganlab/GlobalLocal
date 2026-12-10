#!/usr/bin/env python
"""Print the Results numbers that depend on the task-responsive electrodes
(paper_draft §3.2, §3.3, §3.4 first paragraph, §3.6), for one selection.

    python report_task_responsive_numbers.py [--sig-trials all|correct]
        [--electrodes sig|all] [--jobs-json jobs.json]

Reads the finished runs, good set, `lpfc_no_insula`, fixed-baseline power epochs
(`config.epochs`), the selection's root naming every folder:
- Fig 3 power: interaction and main-effect cluster spans (the ANOVA runs'
  `sample_mask`), the cluster-window effect per block (mean over electrodes of
  the per-electrode mean over the cluster samples), and how many electrodes
  have the larger effect in the 25 % blocks;
- electrode-level labels: the condition- and proportion-mode segregation runs;
- Fig 3 decoding: above-chance spans, peaks (t > 0) and the block-permutation
  spans with their minimum p, through paper_panels' own panel functions;
- the cross-decoding supplement (A4): spans, peaks and "retained", the
  transfer's mean above-chance accuracy over its ceiling's significant windows
  divided by the ceiling's.

Decoding results files are named by job; the jobs per selection are
paper_panels' `DECODING_JOBS` and `MAIN_EFFECT_DECODING_JOBS` (the same runs the
figures draw), or a json file in the form of `jobs()`. Times are window or
sample centres in s.
"""
import argparse
import glob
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
from src.analysis.config.epochs import resolve_epochs_root_file  # noqa: E402

ROI = pp.ROI
SET = '_subjects-good'
SELECTIONS = sorted({k[2] for k in pp.DECODING_JOBS if k[:2] == ('fixed', 'good')})


def jobs(sig_trials, electrodes='sig'):
    """The figure's decoding jobs for one selection and electrode set (fixed
    baseline, good set): ``{panel: job}`` for the context panels,
    ``{panel: [job, comparison]}`` for the main effects."""
    key = ('fixed', 'good', sig_trials, electrodes)
    return {**pp.DECODING_JOBS[key],
            **{k: list(v) for k, v in pp.MAIN_EFFECT_DECODING_JOBS.get(key, {}).items()}}
# (condition set, interaction term, (cells: hard 25, easy 25, hard 75, easy 75))
POWER_TERMS = [
    ('stimulus_lwps_conditions', 'switchType_x_switchProportion', ('s25', 'r25', 's75', 'r75')),
    ('stimulus_lwpc_conditions', 'congruency_x_incongruentProportion', ('i25', 'c25', 'i75', 'c75')),
    ('stimulus_congruency_by_switch_proportion_conditions', 'congruency_x_switchProportion',
     ('i_in_25switchBlock', 'c_in_25switchBlock', 'i_in_75switchBlock', 'c_in_75switchBlock')),
    ('stimulus_switch_type_by_incongruent_proportion_conditions', 'switchType_x_incongruentProportion',
     ('s_in_25incongruentBlock', 'r_in_25incongruentBlock', 's_in_75incongruentBlock',
      'r_in_75incongruentBlock')),
]
MAIN_TERMS = [('stimulus_lwpc_conditions', 'congruency'), ('stimulus_lwps_conditions', 'switchType')]


def spans(mask, t):
    """(start, end) times of each run of True in `mask`."""
    m = np.diff(np.r_[0, np.asarray(mask, int), 0])
    return [(round(float(t[a]), 2), round(float(t[b - 1]), 2))
            for a, b in zip(np.where(m == 1)[0], np.where(m == -1)[0])]


def power_results(run):
    """One windowed-ANOVA run's Fig 3 numbers: ``n`` electrodes; ``main``
    {term: spans}; ``interactions`` {term: dict(spans, effect_25, effect_75,
    n_larger_25)} (effects None without a cluster), the effect being the mean
    over electrodes of each electrode's mean over the cluster samples."""
    ev = lambda cs, cell: np.load(glob.glob(os.path.join(
        run, ROI, f'{cs}_23_subjects_Stimulus_{cell}_{ROI}_evoked.npz'))[0])
    times = ev(POWER_TERMS[0][0], POWER_TERMS[0][2][0])["times"]
    f_trace = lambda cs, term: np.load(os.path.join(
        run, 'anova_F_traces', f'{cs}_23_subjects_{ROI}_{term}.npz'))['sample_mask'].astype(bool)
    out = dict(n=ev(POWER_TERMS[0][0], POWER_TERMS[0][2][0])['data'].shape[0],
               main={term: spans(f_trace(cs, term), times) for cs, term in MAIN_TERMS},
               interactions={})
    for cs, term, (h25, e25, h75, e75) in POWER_TERMS:
        mask = f_trace(cs, term)
        row = dict(spans=spans(mask, times), effect_25=None, effect_75=None, n_larger_25=None)
        if mask.any():
            d25 = (ev(cs, h25)['data'] - ev(cs, e25)['data'])[:, mask].mean(1)
            d75 = (ev(cs, h75)['data'] - ev(cs, e75)['data'])[:, mask].mean(1)
            row.update(effect_25=float(d25.mean()), effect_75=float(d75.mean()),
                       n_larger_25=int((d25 > d75).sum()))
        out['interactions'][term] = row
    return out


def power(root, folder=f'anova_within_roi{SET}'):
    res = power_results(os.path.join(DCC, 'power', 'figs', root, folder))
    print(f'Fig 3 power ({res["n"]} electrodes)')
    for term, sp in res['main'].items():
        print(f'  main effect {term}: {sp}')
    for term, row in res['interactions'].items():
        line = f'  {term}: {row["spans"]}'
        if row['effect_25'] is not None:
            line += (f'  effect 25 % {row["effect_25"]:.3f}, 75 % {row["effect_75"]:.3f}; '
                     f'larger in 25 % in {row["n_larger_25"]}/{res["n"]}')
        print(line)


def labels(root):
    seg = os.path.join(DCC, 'stats', 'results', root, 'segregation_results')
    cond = pd.read_csv(os.path.join(
        seg, f'window_0.0to1.5s_sig_{ROI}_condition_cohens_d_fdr_bh{SET}', 'labels.csv'))
    prop = pd.read_csv(os.path.join(
        seg, f'window_0.0to1.5s_sig_{ROI}_proportion_cohens_d_fdr_bh_main_effects{SET}', 'labels.csv'))
    s, f = cond.S.astype(bool), cond.F.astype(bool)
    print(f'Electrode labels ({len(cond)} electrodes, {cond.subject.nunique()} participants): '
          f'congruency {s.sum()}, switch {f.sum()}, both {(s & f).sum()}; '
          f'LWPC/LWPS FDR {(prop.q_cong < .05).sum()}/{(prop.q_switch < .05).sum()}, '
          f'uncorrected {(prop.p_cong < .05).sum()}/{(prop.p_switch < .05).sum()}, '
          f'both {((prop.p_cong < .05) & (prop.p_switch < .05)).sum()}')


def decoding_results(dec_dir, jobs):
    """Each decoding job's Fig 3 numbers, {name: dict} (None when its results
    file is not there yet). Main effects (``[job, comparison]``): ``chance``
    spans and ``peak`` (accuracy, time). Context comparisons (``job``): ``test``
    (block permutation or the results file's), per block ``peaks``
    {label: (accuracy, time)}, ``clusters`` {row label: spans} and the block
    permutation's minimum p per direction ``min_p`` {+1/-1: p}."""
    out = {}
    for name, job in jobs.items():
        j, comparison = (job if isinstance(job, list) else (job, None))
        found = glob.glob(os.path.join(dec_dir, f'*_MASTER_RESULTS_job{j}_*.pkl'))
        if not found:
            out[name] = None
            continue
        master = pp.load_master_results(found[0])
        if comparison:
            t, acc, sig = pp.main_effect_decoding_panel(master, comparison)
            m, w = np.asarray(acc[next(iter(acc))]).mean(0), t > 0
            out[name] = dict(chance=spans(sig['vs_chance']['clusters'], t),
                             peak=(float(m[w].max()), float(t[w][m[w].argmax()])))
            continue
        panel, test = pp.with_block_permutation(pp.context_comparison_panel(master, ROI),
                                                master, dec_dir)
        t = np.asarray(panel['time_points'], float)
        w = t > 0
        peaks = {lab: (float(np.asarray(a).mean(0)[w].max()),
                       float(t[w][np.asarray(a).mean(0)[w].argmax()]))
                 for lab, a in panel['accuracies_dict'].items() if lab != 'Shuffle'}
        clusters = {e.get('label') or key: spans(e['clusters'], t)
                    for key, e in panel['significance_clusters_dict'].items()}
        args = master['metadata']['args']
        table = os.path.join(dec_dir, 'block_permutation',
                             f"{args['condition_label']}_{args.get('electrodes', 'sig')}_elecs_{ROI}_"
                             f'{pp.BLOCK_PERM_TAG}', f'test_{ROI}.csv')
        min_p = {}
        if os.path.exists(table):
            tb = pd.read_csv(table)
            min_p = {int(c): float(tb[tb.cluster == c].p.min()) for c in (1, -1) if (tb.cluster == c).any()}
        out[name] = dict(test=test.split(' (')[0], peaks=peaks, clusters=clusters, min_p=min_p)
    return out


def decoding(root, jobs):
    print('Fig 3 decoding')
    for name, res in decoding_results(os.path.join(DCC, 'decoding', 'figs', root + SET), jobs).items():
        if res is None:
            print(f'  {name}: no results file for job {jobs[name]}')
        elif 'chance' in res:
            print(f'  {name}: > chance {res["chance"]}, peak {res["peak"][0]:.2f} at {res["peak"][1]:.2f}')
        else:
            print(f'  {name} [{res["test"]}]')
            for lab, (a, at) in res['peaks'].items():
                print(f'    {lab}: peak {a:.2f} at {at:.2f}')
            for lab, sp in res['clusters'].items():
                print(f'    {lab}: {sp}')
            print('    block permutation, min p per direction:',
                  {k: round(v, 3) for k, v in res['min_p'].items()})


def cross_decoding(root):
    run = glob.glob(os.path.join(DCC, 'decoding', 'results', root + SET,
                                 f'cross_decoding_{ROI}_sig_none_boot5x5_shuf200_pca0.9_percentile',
                                 'stimulus_main_effect_conditions'))
    if not run:
        print('Cross-decoding: no run')
        return
    traces = np.load(os.path.join(run[0], 'accuracy_traces.npz'))
    info = json.load(open(os.path.join(run[0], 'cross_decoding.json')))['label_transfer']['all']
    mean = lambda d: traces[f'labeltransfer_all_{d}_true'].mean(1)
    n = len(mean('stab_to_stab'))
    t = -1.0 + (np.arange(n) * 16 + 32) / 256     # 64-sample windows every 16 samples
    print('Cross-decoding (A4)')
    for d, ceiling in [('stab_to_stab', None), ('flex_to_flex', None),
                       ('stab_to_flex', 'flex_to_flex'), ('flex_to_stab', 'stab_to_stab')]:
        sig = np.asarray(info[d]['significant_windows'], bool)
        m, w = mean(d), t > 0
        line = (f'  {d}: {spans(sig, t)}, peak {m[w].max():.3f} at {t[w][m[w].argmax()]:.2f}, '
                f'pre-stimulus windows {sig[t < 0].sum()}')
        if ceiling:
            cw = np.asarray(info[ceiling]['significant_windows'], bool)
            line += (f', retained {(m[cw] - .5).mean() / (mean(ceiling)[cw] - .5).mean():.0%}, '
                     f'ceiling > cross in {np.sum(info[d]["below_ceiling_windows"])} windows')
        print(line)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--sig-trials', default='correct', choices=SELECTIONS)
    p.add_argument('--electrodes', default='sig', choices=('sig', 'all'),
                   help="sig: the task-responsive electrodes (everything below); all: every lPFC "
                        "electrode, Fig 3 power and decoding only (the supplementary mirror)")
    p.add_argument('--jobs-json', default=None, help='decoding jobs, in the form of jobs()')
    a = p.parse_args()
    root = resolve_epochs_root_file(baseline='fixed', sig_trials=a.sig_trials)
    job_list = json.load(open(a.jobs_json)) if a.jobs_json else jobs(a.sig_trials, a.electrodes)
    print(f'{root}\nelectrodes: {a.electrodes}\n')
    if a.electrodes == 'all':
        # run_power_traces_dcc.py writes the all-electrodes run to its own folder
        power(root, folder=f'anova_within_roi_all_elecs{SET}')
        decoding(root, job_list)
        return
    power(root)
    labels(root)
    decoding(root, job_list)
    cross_decoding(root)


if __name__ == '__main__':
    main()
