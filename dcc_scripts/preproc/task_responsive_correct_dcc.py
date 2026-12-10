#!/usr/bin/env python
"""Task-responsive electrodes from the correct trials only (2026-12-07).

The epoching's test (make_epoched_data.py; `epoch_helpers.task_responsive_mask`)
compares each channel's high-gamma power over -1 to 1.5 s with its baseline
windows on every trial. Here the same test runs on the correct trials only,
the signal and the baseline both, reading the saved power epochs and baselines
(nothing is re-filtered, and nothing is written to the data folder). The
baseline epochs carry no metadata, so trials are matched by order, which is
checked against the event samples.

    python task_responsive_correct_dcc.py test --subject D0057 [--trials correct|all]
    python task_responsive_correct_dcc.py compare [--subject-set good]

`test` writes `sig_chans_<subject>_<root>.json` and `<root>_mat.npy` under
`config.epochs.SIG_CHANS_DIR/<subject>/`, where `<root>` is the epochs root
plus the trials' tag (`_sigtest_correct`); analyses read them with
`SIG_TRIALS=correct`. `--trials all` reruns the every-trial test under the tag
`_sigtest_all_rerun` (read by nothing), so `compare` can show how much the
selection moves from the permutation draw alone. A sidecar json records the
trial counts, seed and source root.

`compare` writes `comparison_<root>_<set>.csv` (one row per analyzed
electrode: lPFC or not, task-responsive on every trial, on correct trials,
and on the every-trial rerun) and prints the counts.
"""
import argparse
import json
import os
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import mne
import numpy as np
import pandas as pd

from src.analysis.config.epochs import (EPOCHS_ROOT_FILES, SIG_CHANS_DIR, SIG_TRIALS_TAGS,
                                        sig_chans_dir)
from src.analysis.config.rois import rois_dict
from src.analysis.config.subjects import SUBJECT_SETS
from src.analysis.preproc.epoch_helpers import task_responsive_mask
from src.analysis.utils.general_utils import (get_analyzed_chans_per_subject, get_default_LAB_root,
                                              get_sig_chans_per_subject,
                                              load_subjects_electrodes_to_ROIs_dict,
                                              make_sig_electrodes_per_subject_and_roi_dict,
                                              save_sig_chans)

TAGS = {'correct': SIG_TRIALS_TAGS['correct'], 'all': '_sigtest_all_rerun'}
LPFC = 'lpfc_no_insula'


def epochs_dir(subject, lab_root):
    return os.path.join(lab_root, 'BIDS-1.1_GlobalLocal', 'BIDS', 'derivatives', 'freqFilt',
                        'figs', subject)


def run_test(subject, root, trials, seed, n_jobs, lab_root):
    d = epochs_dir(subject, lab_root)
    signal = mne.read_epochs(os.path.join(d, f'{subject}_{root}_HG_ev1_power-epo.fif'),
                             verbose=False)
    base = mne.read_epochs(os.path.join(d, f'{subject}_{root}_HG_base_power-epo.fif'),
                           verbose=False)
    meta = pd.read_csv(os.path.join(d, f'{subject}_{root}_HG_ev1_power_metadata.csv'))
    # The baseline window of trial k must come from trial k: same count, and
    # the same distance in samples from every stimulus to its baseline epoch.
    offsets = signal.events[:, 0] - base.events[:, 0] if len(signal) == len(base) else None
    if offsets is None or len(meta) != len(signal) or np.ptp(offsets) != 0 \
            or signal.ch_names != base.ch_names:
        raise RuntimeError(f'{subject}: signal and baseline epochs do not line up trial by trial')
    keep = (meta['accuracy'] == 1).to_numpy() if trials == 'correct' else np.ones(len(meta), bool)
    # A seed per subject, so a job array gives the same masks as one serial run.
    subject_seed = (seed + zlib.crc32(subject.encode())) % 2**32
    mask = task_responsive_mask(signal.get_data(), base.get_data(), trials=keep,
                                n_jobs=n_jobs, seed=subject_seed)

    out_root = root + TAGS[trials]
    out = os.path.join(SIG_CHANS_DIR, subject)
    os.makedirs(out, exist_ok=True)
    save_sig_chans(out_root, mask, signal.ch_names, subject, out)
    np.save(os.path.join(out, f'{out_root}_mat.npy'), mask)
    with open(os.path.join(out, f'{out_root}_params.json'), 'w') as f:
        json.dump(dict(subject=subject, source_root=root, trials=trials,
                       n_trials=int(keep.sum()), n_trials_total=int(len(keep)),
                       n_channels=len(signal.ch_names), n_sig=int(mask.any(1).sum()),
                       seed=int(subject_seed), base_seed=seed,
                       test='epoch_helpers.task_responsive_mask'), f, indent=2)
    print(f'{subject}: {keep.sum()}/{len(keep)} trials, {mask.any(1).sum()}/{len(signal.ch_names)} '
          f'channels task-responsive ({trials})')


def compare(root, subject_set, lab_root):
    subjects = SUBJECT_SETS[subject_set]
    analyzed = get_analyzed_chans_per_subject(subjects, root, LAB_root=lab_root)
    current = get_sig_chans_per_subject(subjects, root, LAB_root=lab_root)
    correct = get_sig_chans_per_subject(subjects, root + TAGS['correct'], LAB_root=lab_root)
    rerun = {}
    for s in subjects:
        p = os.path.join(SIG_CHANS_DIR, s, f'sig_chans_{s}_{root}{TAGS["all"]}.json')
        rerun[s] = set(json.load(open(p))['sig_chans']) if os.path.exists(p) else None
    # lPFC as every analysis defines it (the same dictionary and helper).
    elec_rois = load_subjects_electrodes_to_ROIs_dict(
        save_dir=os.path.join(PROJECT_ROOT, 'src', 'analysis', 'config'),
        filename='subjects_electrodestoROIs_dict.json')
    lpfc, _ = make_sig_electrodes_per_subject_and_roi_dict({LPFC: rois_dict[LPFC]}, elec_rois, current)
    rows = []
    for s in subjects:
        lpfc_elecs = set(lpfc[LPFC].get(s, []))
        for ch in analyzed[s]:
            rows.append(dict(subject=s, channel=ch, lpfc=ch in lpfc_elecs,
                             sig_all=ch in current[s], sig_correct=ch in correct[s],
                             sig_all_rerun=(ch in rerun[s]) if rerun[s] is not None else np.nan))
    df = pd.DataFrame(rows)
    out = os.path.join(SIG_CHANS_DIR, f'comparison_{root}{TAGS["correct"]}_{subject_set}.csv')
    df.to_csv(out, index=False)

    def counts(d):
        r = dict(analyzed=len(d), sig_all=int(d.sig_all.sum()), sig_correct=int(d.sig_correct.sum()),
                 both=int((d.sig_all & d.sig_correct).sum()),
                 only_all=int((d.sig_all & ~d.sig_correct).sum()),
                 only_correct=int((~d.sig_all & d.sig_correct).sum()))
        if d.sig_all_rerun.notna().all():
            rr = d.sig_all_rerun.astype(bool)
            r.update(rerun_flips=int((d.sig_all != rr).sum()))
        return r

    summary = pd.DataFrame({'all electrodes': counts(df), LPFC: counts(df[df.lpfc])}).T
    print(summary.to_string())
    print(f'\nper subject ({LPFC}):')
    per = df[df.lpfc].groupby('subject').apply(lambda d: pd.Series(counts(d)))
    print(per.to_string())
    print(f'\n{out}')


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('test')
    t.add_argument('--subject', required=True)
    t.add_argument('--trials', choices=TAGS, default='correct')
    t.add_argument('--seed', type=int, default=0)
    t.add_argument('--n-jobs', type=int, default=6)
    c = sub.add_parser('compare')
    c.add_argument('--subject-set', default='good', choices=SUBJECT_SETS)
    for q in (t, c):
        q.add_argument('--baseline', default='fixed', choices=EPOCHS_ROOT_FILES)
        q.add_argument('--lab-root', default=None)
    a = p.parse_args()
    lab_root = a.lab_root or get_default_LAB_root()
    root = EPOCHS_ROOT_FILES[a.baseline]
    if a.cmd == 'test':
        run_test(a.subject, root, a.trials, a.seed, a.n_jobs, lab_root)
    else:
        compare(root, a.subject_set, lab_root)


if __name__ == '__main__':
    main()
