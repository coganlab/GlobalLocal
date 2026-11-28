#!/usr/bin/env python
"""
DCC core for the stability vs. flexibility segregation analysis.

Assembles the long-format single-trial high-gamma table the analysis expects
from this project's epoched data, runs the joint-distribution analysis
(`src/analysis/stats/stability_flexibility_segregation.py`), and writes results
+ a summary figure to disk.

Driven by `run_stability_flexibility_segregation_dcc.py` (which is wrapped by
`sbatch_stability_flexibility_segregation_dcc.sh`). Not meant to be run directly
on the cluster; call `main(args)` with a populated argument namespace.

The analysis input `df` is long format, one row per (electrode, trial):
    subject, electrode, hg, congruency in {'c','i'}, switchType in {'s','r'}
We build it by window-averaging HG_ev1_power_rescaled over [tmin, tmax] and reading
`congruency` and `task_sequence` (-> switchType) from the epochs metadata. The
table also carries `trial` (the epoch index, shared by all of a subject's
electrodes), `rt` and `acc`, which the A6 brain-behavior job needs.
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
from src.analysis.stats import segregation_scatter as scat
from src.analysis.utils.general_utils import resolve_lab_root, resolve_electrodes_to_keep
STAB, FLEX = "#2c7fb8", "#d95f0e"


def apply_rt_adjustment(df, enabled=False, effect_measure='cohens_d'):
    """Return the analysis table and, when requested, its HG-on-RT slopes.

    The adjustment deliberately happens here, before either scatter scoring or
    ``run_joint_distribution_analysis`` calls ``compute_sensitivities_per_split``.
    Keeping it at the orchestration boundary also makes every downstream N4/F5
    score (LWPC/LWPS and the optional main effects) use the same adjusted HG.
    """
    if not enabled:
        return df, None
    if effect_measure not in sfs.SCALAR_EFFECT_MEASURES or df['hg'].dtype == object:
        raise ValueError("RT_ADJUST_HG requires EFFECT_MEASURE=cohens_d or mean_diff "
                         "(scalar, window-mean HG)")
    if 'rt' not in df.columns or not np.isfinite(
            pd.to_numeric(df['rt'], errors='coerce')).any():
        raise ValueError("RT_ADJUST_HG requires finite reaction times in the long "
                         "table; check the epochs metadata")

    # Import locally: the brain-behavior module imports the core segregation
    # statistics, while this DCC wrapper is also used by that analysis.
    from src.analysis.stats.stability_flexibility_brain_behavior import rt_adjust_hg
    adjusted, slopes = rt_adjust_hg(df)
    return adjusted, slopes



# ---------------------------------------------------------------------------
# long-format assembly from epoched data
# ---------------------------------------------------------------------------
def _window_indices(times, tmin, tmax):
    idx = np.where((times >= tmin) & (times <= tmax))[0]
    if idx.size == 0:
        raise ValueError(f"analysis window [{tmin}, {tmax}]s falls outside the "
                         f"epoch times [{times[0]:.3f}, {times[-1]:.3f}]s")
    return idx[0], idx[-1] + 1


def _proportion_col(md, name):
    """Read a proportion column from metadata as float, NaN if absent."""
    if name in md.columns:
        return pd.to_numeric(md[name], errors='coerce').to_numpy()
    return np.full(len(md), np.nan)


# metadata column aliases -- the event-name parser emits the first of each tuple,
# but a metadata CSV attached upstream may already use a short name.
_RT_COLS = ('reaction_time', 'RT', 'rt')
_ACC_COLS = ('accuracy', 'acc')
_SWITCH_COLS = ('task_sequence', 'switchType')


def _first_col(md, names):
    """The first of `names` that is a metadata column, or None."""
    for n in names:
        if n in md.columns:
            return n
    return None


def _numeric_col(md, names):
    """The first of `names` present in the metadata, as float; NaN if none is."""
    col = _first_col(md, names)
    if col is None:
        return np.full(len(md), np.nan)
    return pd.to_numeric(md[col], errors='coerce').to_numpy()


def assemble_long_df(subjects_epochs, tmin, tmax, electrodes_to_keep=None,
                     effect_measure='cohens_d', time_courses=None):
    """Build the (electrode, trial) long table from per-subject Epochs.

    hg          = HG_ev1_power_rescaled over [tmin, tmax]s. With effect_measure=
                  'cohens_d' (default) this is the window MEAN (one scalar /
                  trial / channel); with 'cluster' it is the per-trial time
                  COURSE over the window (a 1-D array), so the analysis can use
                  the aggregate cluster statistic instead of the window mean.
                  `time_courses=True` asks for the time courses whatever the
                  measure (the per-window scoring averages each window itself,
                  `compute_sensitivities_per_window`); None follows
                  `effect_measure`. Time-course rows with any non-finite sample
                  are dropped, where window means use nanmean.
    congruency  = metadata 'congruency'      ('c' / 'i')
    switchType  = metadata 'task_sequence'   ('s' / 'r'); 'n' (first-of-block) dropped
    incongruent_proportion / switch_proportion
                = metadata block proportions (for contrast_mode='proportion')
    electrode   = f"{subject}-{channel}"  (unique across subjects)
    trial       = the epoch's index within its subject. Every electrode of a
                  subject carries the same index for the same trial, so a trial
                  split can be shared by all of them (the per-participant
                  reliability in `stability_flexibility_brain_behavior` needs
                  that), and it matches `trial` in the A6 single-trial table.
    rt, acc     = metadata reaction time (ms) and accuracy, NaN when the metadata
                  has neither ('reaction_time'/'RT'/'rt', 'accuracy'/'acc'). A6
                  scores behavior from them and removes the RT-linked part of HG.
    """
    # Both time-resolved measures need the per-trial time COURSE. 'peak_t'
    # was previously excluded here, so it silently received window means and
    # collapsed to a single-bin t -- losing exactly the duration-invariance
    # it exists to provide.
    cluster = (effect_measure in ('cluster', 'peak_t') if time_courses is None
               else bool(time_courses))
    frames = []
    for sub, epochs in subjects_epochs.items():
        md = epochs.metadata
        if md is None or 'congruency' not in md.columns or 'task_sequence' not in md.columns:
            # only needed as a fallback; deferred so metadata that is already
            # complete never forces the (heavy) mne-backed import.
            from src.analysis.utils.epoch_metadata_utils import make_metadata_from_event_names
            md = make_metadata_from_event_names(epochs)

        cong = md['congruency'].to_numpy().astype(str)
        sw = md[_first_col(md, _SWITCH_COLS)].to_numpy().astype(str)
        inc_prop = _proportion_col(md, 'incongruent_proportion')
        sw_prop = _proportion_col(md, 'switch_proportion')
        trial = np.arange(len(md))
        rt = _numeric_col(md, _RT_COLS)
        acc = _numeric_col(md, _ACC_COLS)

        times = epochs.times
        s_idx, e_idx = _window_indices(times, tmin, tmax)
        data = epochs.get_data()                       # (n_trials, n_channels, n_times)
        win = data[:, :, s_idx:e_idx]                  # (n_trials, n_channels, n_win)
        hg_mean = np.nanmean(win, axis=2)              # (n_trials, n_channels)
        ch_names = list(epochs.ch_names)

        keep_trials = np.isin(sw, ['s', 'r']) & np.isin(cong, ['c', 'i'])
        if electrodes_to_keep is not None:
            wanted = electrodes_to_keep.get(sub, set())
            ch_idx = [i for i, ch in enumerate(ch_names) if ch in wanted]
        else:
            ch_idx = list(range(len(ch_names)))

        for ci in ch_idx:
            fr = pd.DataFrame(dict(
                subject=sub,
                electrode=f"{sub}-{ch_names[ci]}",
                trial=trial[keep_trials],
                congruency=cong[keep_trials],
                switchType=sw[keep_trials],
                incongruent_proportion=inc_prop[keep_trials],
                switch_proportion=sw_prop[keep_trials],
                rt=rt[keep_trials],
                acc=acc[keep_trials]))
            if cluster:
                # store each trial's windowed time course as an object cell
                tc = win[keep_trials, ci, :]           # (n_kept, n_win)
                col = np.empty(len(fr), dtype=object)
                for i in range(len(fr)):
                    col[i] = tc[i]
                fr['hg'] = col
            else:
                fr['hg'] = hg_mean[keep_trials, ci]
            frames.append(fr)

    if not frames:
        raise RuntimeError("assembled 0 electrodes - check subjects / ROI filter / window")
    df = pd.concat(frames, ignore_index=True)
    if cluster:
        df = df[df['hg'].apply(lambda a: np.all(np.isfinite(a)))].reset_index(drop=True)
    else:
        df = df.dropna(subset=['hg'])
    return df


def make_synthetic_df(rho_true=0.4, n_subj=10, seed=0, gain_sd=0.5,
                      effect_measure='cohens_d', n_time=20):
    """Ground-truth-controlled synthetic data for validating the pipeline/paths.

    Carries `incongruent_proportion` / `switch_proportion` columns and injects a
    congruency x proportion (LWPC) and switch x switch-proportion (LWPS)
    INTERACTION, so contrast_mode='proportion' has recoverable signal. When
    effect_measure='cluster', emits per-trial HG *time courses* (the effect
    injected into the middle of the window) instead of scalar window means."""
    # Both time-resolved measures need the per-trial time COURSE. 'peak_t'
    # was previously excluded here, so it silently received window means and
    # collapsed to a single-bin t -- losing exactly the duration-invariance
    # it exists to provide.
    cluster = effect_measure in ('cluster', 'peak_t')
    rng = np.random.default_rng(seed)
    cov = np.array([[0.4**2, rho_true*0.16], [rho_true*0.16, 0.4**2]])
    rows = []
    for s in range(n_subj):
        n_tr = int(rng.integers(280, 420))
        cong = rng.choice(['c', 'i'], n_tr)
        sw = rng.choice(['s', 'r'], n_tr)
        inc_prop = rng.choice([25.0, 75.0], n_tr)
        sw_prop = rng.choice([25.0, 75.0], n_tr)
        # RT (ms) from its own stream, so adding it changed none of the HG draws:
        # slower on incongruent and switch trials, as in the behaviour.
        rt = (np.random.default_rng((seed, s)).normal(700, 120, n_tr)
              + 60 * (cong == 'i') + 80 * (sw == 's'))
        for e in range(int(rng.integers(15, 26))):
            gain = rng.lognormal(0, gain_sd)
            bx, by = rng.multivariate_normal([0, 0], cov)
            # bx: congruency effect modulated by incongruent proportion (LWPC
            # interaction); by: switch effect modulated by switch proportion
            # (LWPS). Condition mode recovers bx/by via the main effect,
            # proportion mode via the interaction. bx/by are zero-mean, so the
            # modulation runs in BOTH directions across electrodes — the
            # definition must detect the interaction either way, since the sign
            # of the block-proportion modulation is not assumed.
            base = (bx * (cong == 'i') * (1.0 + (inc_prop == 75.0))
                    + by * (sw == 's') * (1.0 + (sw_prop == 75.0)))
            fr = dict(subject=f"S{s:02d}", electrode=f"S{s:02d}-e{e}",
                      trial=np.arange(n_tr),      # shared by the subject's electrodes
                      rt=rt, congruency=cong, switchType=sw,
                      incongruent_proportion=inc_prop, switch_proportion=sw_prop)
            frame = pd.DataFrame(fr)
            if cluster:
                tc = rng.normal(0, 1, (n_tr, n_time)) * gain
                w = slice(n_time // 4, 3 * n_time // 4)
                tc[:, w] += (gain * base)[:, None]
                col = np.empty(n_tr, dtype=object)
                for i in range(n_tr):
                    col[i] = tc[i]
                frame['hg'] = col
            else:
                frame['hg'] = gain * base + rng.normal(0, 1, n_tr) * gain
            rows.append(frame)
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------------------
# serialization helpers
# ---------------------------------------------------------------------------
def _json_safe(o):
    if isinstance(o, dict):
        return {k: _json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_safe(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def save_results(out, save_dir):
    """Write electrodes/labels/continuous tables + correlation/conjunction JSON."""
    os.makedirs(save_dir, exist_ok=True)
    out['electrodes'].to_csv(os.path.join(save_dir, 'electrodes.csv'), index=False)
    out['labels'].to_csv(os.path.join(save_dir, 'labels.csv'), index=False)
    # main-effect electrodes (S = congruency, F = switch type), balanced over
    # the proportion blocks; same columns as labels.csv, so the plotting and
    # decoding label loaders read it as they read a labels.csv
    if 'main_effect_labels' in out:
        out['main_effect_labels'].to_csv(os.path.join(save_dir, 'labels_main_effects.csv'),
                                         index=False)
    out['continuous'].to_csv(os.path.join(save_dir, 'continuous.csv'), index=False)
    # The per-split effects (xA, xB, yA, yB per electrode per split). Big but
    # cheap to store, and it is the only thing the split-half NOISE CEILING can
    # be recomputed from -- the anatomy job's continuous arm reads it back
    # (PER_SPLIT_CSV) rather than re-scoring hours of epochs.
    if 'per_split' in out:
        out['per_split'].to_csv(os.path.join(save_dir, 'per_split.csv'), index=False)

    with open(os.path.join(save_dir, 'correlation.json'), 'w') as f:
        json.dump(_json_safe(out['correlation']), f, indent=2)

    # The old split-averaged estimator, kept as a diagnostic only: it averages
    # the sensitivities over splits before correlating, which forfeits the
    # disjoint-half correction. Written out so the two can be compared, NOT for
    # inference. See docs/analysis_plans.md#simplification-plan 2.2.
    if 'correlation_split_averaged' in out:
        with open(os.path.join(save_dir, 'correlation_split_averaged.json'), 'w') as f:
            json.dump(_json_safe(out['correlation_split_averaged']), f, indent=2)

    if 'main_effect_correlation' in out:
        with open(os.path.join(save_dir, 'correlation_main_effects.json'), 'w') as f:
            json.dump(_json_safe(out['main_effect_correlation']), f, indent=2)

    k = out['conjunction']
    conj_json = dict(
        mh_odds_ratio=k['mh_odds_ratio'],
        cmh_pvalue=k['cmh'].pvalue, cmh_statistic=k['cmh'].statistic,
        homogeneity_pvalue=k['homogeneity'].pvalue,
        homogeneity_statistic=k['homogeneity'].statistic,
        pooled_table=k['pooled_table'],
        pooled_fisher_or=k['pooled_fisher_or'], pooled_fisher_p=k['pooled_fisher_p'])
    if 'or_95ci' in k:
        conj_json['mh_or_95ci'] = list(k['or_95ci'])
    with open(os.path.join(save_dir, 'conjunction.json'), 'w') as f:
        json.dump(_json_safe(conj_json), f, indent=2)
    k['per_subject'].to_csv(os.path.join(save_dir, 'conjunction_per_subject.csv'), index=False)


def write_summary(out, save_dir, meta):
    c, k = out['correlation'], out['conjunction']
    a = 0.05
    cont_dir = "shared core" if c['corr'] > 0 else "segregated"
    cont_sig = "significant" if c['p'] < a else "n.s."
    cat_dir = "shared core" if k['mh_odds_ratio'] > 1 else "segregated"
    cat_sig = "significant" if k['cmh'].pvalue < a else "n.s."
    lines = [
        "=" * 68,
        "STABILITY vs FLEXIBILITY SEGREGATION - SUMMARY",
        "=" * 68,
    ]
    for key, val in meta.items():
        lines.append(f"{key:>22}: {val}")
    lines += [
        "-" * 68,
        f"CONTINUOUS  ({c['method']}): corr = {c['corr']:+.4f}  p = {c['p']:.4g}",
        f"            n_electrodes = {c['n_electrodes']}  n_subjects = {c['n_subjects']}",
        f"            -> {cont_dir} ({cont_sig})",
    ]
    if 'reliability_x' in c:
        rx, ry = c['reliability_x'], c['reliability_y']
        cc = c.get('corr_noise_corrected', float('nan'))
        # A null correlation is only interpretable against the ceiling: if the
        # two effects are not reliably measured in the first place, corr ~ 0
        # says nothing about whether they are independent.
        ceiling_ok = (rx > 0.2 and ry > 0.2)
        lines += [
            f"     ceiling: reliability_x = {rx:+.4f}  reliability_y = {ry:+.4f}",
            f"              noise-corrected corr = {cc:+.4f}"
            f"   ({c.get('n_electrodes_dropped', 0)} elec dropped)",
            "              -> " + ("effects reliably measured; a null corr is "
                                   "informative" if ceiling_ok else
                                   "LOW RELIABILITY - a null corr is NOT evidence "
                                   "of independence"),
        ]
    if 'correlation_split_averaged' in out:
        a = out['correlation_split_averaged']
        lines += [f"  diagnostic: split-averaged (biased) corr = {a['corr']:+.4f}"
                  f"  p = {a['p']:.4g}   [not for inference]"]
    if 'main_effect_correlation' in out:
        m = out['main_effect_correlation']
        lines += [f"MAIN EFFECTS (congruency vs switch, same halves): corr = "
                  f"{m['corr']:+.4f}  p = {m['p']:.4g}   reliability_x = "
                  f"{m['reliability_x']:+.4f}  reliability_y = {m['reliability_y']:+.4f}",
                  "     compare with the LWPC/LWPS corr only next to both levels' "
                  "reliabilities"]
    if 'main_effect_labels' in out:
        ml = out['main_effect_labels']
        lines += [f"MAIN-EFFECT LABELS (labels_main_effects.csv, {len(ml)} electrodes): "
                  f"congruency {int(ml.S.sum())} / switch type {int(ml.F.sum())} / "
                  f"both {int((ml.S & ml.F).sum())}"]
    lines += [
        "-" * 68,
        f"CATEGORICAL (CMH): MH odds ratio = {k['mh_odds_ratio']:.4f}",
        f"            CMH p = {k['cmh'].pvalue:.4g}  homogeneity p = {k['homogeneity'].pvalue:.4g}",
        f"            -> {cat_dir} ({cat_sig})",
        "=" * 68,
        "Reading: corr<=0 / OR<1 -> segregation ; corr>0 / OR>1 -> shared core",
    ]
    txt = "\n".join(str(x) for x in lines)
    with open(os.path.join(save_dir, 'summary.txt'), 'w') as f:
        f.write(txt + "\n")
    print(txt)


# ---------------------------------------------------------------------------
# the joint scatter (docs/analysis_plans.md#simplification-plan 2.5)
# ---------------------------------------------------------------------------
def make_joint_scatter(elec, save_dir, contrast_mode='proportion',
                       effect_measure=None, correlation=None,
                       stem='segregation_joint_scatter'):
    """Write the per-electrode joint scatter + its leverage diagnostics.

    The scatter is descriptive: it correlates the sensitivities as given, with
    no responsiveness residualisation, no within-subject centring and no
    permutation. `correlation` (the pipeline's `out['correlation']`) is only
    annotated onto the figure, so a reader can see the corrected estimate beside
    the raw one -- they will differ, and the corrected one is the inferential
    claim.

    Writes <stem>.png, <stem>_diagnostics.json and <stem>_per_subject.csv.
    """
    os.makedirs(save_dir, exist_ok=True)
    note = None
    if correlation:
        note = (f"pipeline estimate (disjoint halves, responsiveness-residualised, "
                f"within-subject): corr = {correlation['corr']:+.4f}  "
                f"p = {correlation['p']:.4g}")
        if 'reliability_x' in correlation:
            note += (f"   [rel_x = {correlation['reliability_x']:+.3f}, "
                     f"rel_y = {correlation['reliability_y']:+.3f}]")

    fig_path = os.path.join(save_dir, f'{stem}.png')
    fig, diag = scat.plot_joint_scatter(
        elec, save_path=fig_path, contrast_mode=contrast_mode,
        effect_measure=effect_measure, annotate=note)
    plt.close(fig)

    with open(os.path.join(save_dir, f'{stem}_diagnostics.json'), 'w') as f:
        json.dump(_json_safe(scat.diagnostics_to_json(diag)), f, indent=2)
    diag['per_subject'].to_csv(
        os.path.join(save_dir, f'{stem}_per_subject.csv'), index=False)

    print(f"joint scatter: r = {diag['corr']:+.4f} ({diag['method']}) over "
          f"{diag['n_electrodes']} electrodes / {diag['n_subjects']} subjects")
    for flag in diag['flags']:
        print(f"  ! {flag}")
    return diag


# ---------------------------------------------------------------------------
# summary figure
# ---------------------------------------------------------------------------
def make_summary_plots(out, save_dir, n_perm_plot=2000, seed=1):
    from scipy.stats import spearmanr
    elec, cont = out['electrodes'], out['continuous']
    labels, k = out['labels'], out['conjunction']
    c = out['correlation']

    fig, ax = plt.subplots(2, 3, figsize=(16, 9))

    # A: raw joint distribution
    ax[0, 0].scatter(elec.x, elec.y, s=14, alpha=.5, color="#444")
    ax[0, 0].axhline(0, color='k', lw=.6); ax[0, 0].axvline(0, color='k', lw=.6)
    ax[0, 0].set(title="Raw per-electrode (x, y)",
                 xlabel="x = stability d", ylabel="y = flexibility d")

    # B: residualized within-subject
    ax[0, 1].scatter(cont.x_resid, cont.y_resid, s=14, alpha=.5, color="#444")
    ax[0, 1].axhline(0, color='k', lw=.6); ax[0, 1].axvline(0, color='k', lw=.6)
    ax[0, 1].set(title=f"Residualized + within-subject centered\n"
                       f"corr={c['corr']:+.3f}, p={c['p']:.3g}",
                 xlabel="x_resid", ylabel="y_resid")

    # C: within-subject permutation null
    if len(cont) > 2:
        xr, yr = cont.x_resid.to_numpy(), cont.y_resid.to_numpy()
        subj = cont.subject.to_numpy()
        groups = [np.where(subj == s)[0] for s in np.unique(subj)]
        rng = np.random.default_rng(seed)
        null = np.empty(n_perm_plot)
        for i in range(n_perm_plot):
            yp = yr.copy()
            for idx in groups:
                yp[idx] = yr[rng.permutation(idx)]
            null[i] = spearmanr(xr, yp)[0]
        ax[0, 2].hist(null, bins=40, color="#bbb")
        ax[0, 2].axvline(c['corr'], color="#d7191c", lw=2,
                         label=f"observed {c['corr']:+.3f}")
        ax[0, 2].legend()
    ax[0, 2].set(title=f"Within-subject null (p={c['p']:.3g})",
                 xlabel="correlation", ylabel="# permutations")

    # D: selectivity classes
    both = int(((labels.S == 1) & (labels.F == 1)).sum())
    so = int(((labels.S == 1) & (labels.F == 0)).sum())
    fo = int(((labels.S == 0) & (labels.F == 1)).sum())
    ne = int(((labels.S == 0) & (labels.F == 0)).sum())
    ax[1, 0].bar(["neither", "S only", "F only", "both"], [ne, so, fo, both],
                 color=["#ccc", STAB, FLEX, "#31a354"])
    ax[1, 0].set(title="Electrode selectivity classes", ylabel="# electrodes")

    # E: pooled 2x2
    pooled = np.asarray(k['pooled_table'])
    im = ax[1, 1].imshow(pooled, cmap="Blues")
    ax[1, 1].set_xticks([0, 1]); ax[1, 1].set_xticklabels(["F=1", "F=0"])
    ax[1, 1].set_yticks([0, 1]); ax[1, 1].set_yticklabels(["S=1", "S=0"])
    for (i, j), v in np.ndenumerate(pooled):
        ax[1, 1].text(j, i, int(v), ha="center", va="center",
                      color="white" if v > pooled.max()/2 else "black", fontsize=13)
    ax[1, 1].set(title=f"Pooled 2x2 (MH OR={k['mh_odds_ratio']:.2f}, "
                       f"p={k['cmh'].pvalue:.3g})")

    # F: per-subject P(F|S) vs base rate
    ps = k['per_subject'].copy()
    denom = (ps.both + ps.stab_only).replace(0, np.nan)
    ps['p_both_given_S'] = ps.both / denom
    tot = ps[['both', 'stab_only', 'flex_only', 'neither']].sum(1)
    ps['p_F_overall'] = (ps.both + ps.flex_only) / tot
    ax[1, 2].scatter(ps.p_F_overall, ps.p_both_given_S, s=40, color="#31a354")
    top = np.nanmax([ps.p_F_overall.max(), ps.p_both_given_S.max(), 0.05]) * 1.1
    ax[1, 2].plot([0, top], [0, top], 'k--', lw=1, label="independence")
    ax[1, 2].set(title="Per subject: P(F | S) vs base-rate P(F)",
                 xlabel="P(F) overall", ylabel="P(F | S)",
                 xlim=(0, top), ylim=(0, top)); ax[1, 2].legend()

    fig.tight_layout()
    fig_path = os.path.join(save_dir, 'segregation_summary.png')
    fig.savefig(fig_path, dpi=140, bbox_inches='tight')
    plt.close(fig)
    print(f"saved figure: {fig_path}")


# ---------------------------------------------------------------------------
# QC / diagnostics figure (the step-by-step panels from the tutorial notebook)
# ---------------------------------------------------------------------------
def _scalar_hg(df):
    """A view of df with scalar hg (window mean) so the raw-HG diagnostic panels
    work whether hg holds scalars (cohens_d) or time courses (cluster)."""
    if df['hg'].dtype == object:
        d = df.copy()
        d['hg'] = d['hg'].apply(lambda a: np.nanmean(a))
        return d
    return df


def make_diagnostic_plots(out, df, save_dir, contrast_mode='condition',
                          effect_measure='cohens_d'):
    """Save the notebook's QC panels so a production run also shows *why* the
    corrections were needed and that they did their job. Complements
    segregation_summary.png; writes segregation_diagnostics.png.

    Panels:
      row 0  data structure (unequal trials/electrodes, gain-driven HG spread)
      row 1  gain confound (responsiveness -> |x|,|y|) + naive-vs-disjoint corr
      row 2  residualization stages: raw -> resp-residualized -> +within-subj
      row 3  per-electrode permutation p's + FDR q-value conjunction scatter
    """
    from scipy.stats import pearsonr
    elec, cont, labels = out['electrodes'], out['continuous'], out['labels']
    dfx = _scalar_hg(df)     # scalar-hg view for the raw-HG spread panel

    def _corr(a, b):
        m = np.isfinite(a) & np.isfinite(b)
        return pearsonr(a[m], b[m])[0] if m.sum() > 2 else np.nan

    fig, ax = plt.subplots(4, 3, figsize=(16, 18))

    # --- row 0: data structure ------------------------------------------------
    tr = df.groupby('subject').size()
    ax[0, 0].bar(tr.index.astype(str), tr.values, color="#555")
    ax[0, 0].set(title="Trials per subject", xlabel="subject", ylabel="# trials")
    ax[0, 0].tick_params(axis='x', labelrotation=90, labelsize=7)

    ne = df.groupby('subject')['electrode'].nunique()
    ax[0, 1].bar(ne.index.astype(str), ne.values, color="#777")
    ax[0, 1].set(title="Electrodes per subject", xlabel="subject", ylabel="# electrodes")
    ax[0, 1].tick_params(axis='x', labelrotation=90, labelsize=7)

    gstd = dfx.groupby('electrode')['hg'].std()
    ax[0, 2].hist(gstd.dropna().values, bins=30, color="#999")
    ax[0, 2].set(title="Per-electrode HG std\n(varies with gain / SNR)",
                 xlabel="HG std", ylabel="# electrodes")

    # --- row 1: gain confound + estimator check -------------------------------
    for a, col, color, name in [(ax[1, 0], 'x', STAB, "|x| stability"),
                                (ax[1, 1], 'y', FLEX, "|y| flexibility")]:
        m = np.isfinite(elec['resp']) & np.isfinite(elec[col])
        rr, cc = elec.loc[m, 'resp'].to_numpy(), elec.loc[m, col].abs().to_numpy()
        a.scatter(rr, cc, s=15, alpha=.5, color=color)
        if m.sum() > 2:
            b1, b0 = np.polyfit(rr, cc, 1)
            xs = np.linspace(rr.min(), rr.max(), 50)
            a.plot(xs, b0 + b1 * xs, color='k', lw=1.2)
        a.set(title=f"responsiveness -> {name}",
              xlabel="responsiveness (resp)", ylabel=name)

    naive = sfs.naive_sensitivities(df, contrast_mode=contrast_mode,
                                    effect_measure=effect_measure)
    r_naive = _corr(naive['x'].to_numpy(), naive['y'].to_numpy()) if len(naive) else np.nan
    r_disj = _corr(elec['x'].to_numpy(), elec['y'].to_numpy())
    ax[1, 2].bar(["naive\n(same trials)", "disjoint\n(pipeline)"],
                 [r_naive, r_disj], color=["#bbb", "#31a354"])
    ax[1, 2].axhline(0, color='k', lw=.6)
    for xi, v in enumerate([r_naive, r_disj]):
        if np.isfinite(v):
            ax[1, 2].text(xi, v, f"{v:+.3f}", ha='center',
                          va='bottom' if v >= 0 else 'top')
    ax[1, 2].set(title="corr(x, y): shared trial noise removed\n"
                       "by the disjoint-half estimator",
                 ylabel="Pearson corr(x, y)")

    # --- row 2: residualization stages ---------------------------------------
    stages = [(elec, 'x', 'y', "1. raw x, y"),
              (cont, 'x1', 'y1', "2. after responsiveness residualization"),
              (cont, 'x_resid', 'y_resid', "3. + within-subject centering")]
    for a, (src, cx, cy, ttl) in zip(ax[2], stages):
        if cx in src.columns and cy in src.columns and len(src):
            a.scatter(src[cx], src[cy], s=15, alpha=.5, color="#444")
        a.axhline(0, color='k', lw=.6); a.axvline(0, color='k', lw=.6)
        a.set(title=ttl, xlabel=cx, ylabel=cy)

    # --- row 3: per-electrode permutation p's + FDR q conjunction ------------
    ax[3, 0].hist(labels['p_cong'].dropna(), bins=20, color=STAB, alpha=.7)
    ax[3, 0].set(title="congruency permutation p", xlabel="p_cong", ylabel="# elec")
    ax[3, 1].hist(labels['p_switch'].dropna(), bins=20, color=FLEX, alpha=.7)
    ax[3, 1].set(title="switch permutation p", xlabel="p_switch", ylabel="# elec")

    sc = ax[3, 2].scatter(labels['q_cong'], labels['q_switch'], s=18, alpha=.6,
                          c=(labels['S'] + 2 * labels['F']), cmap="viridis")
    ax[3, 2].axvline(0.05, color='k', ls='--', lw=1)
    ax[3, 2].axhline(0.05, color='k', ls='--', lw=1)
    ax[3, 2].set(title="FDR q-values (dashed = alpha)",
                 xlabel="q_cong (stability)", ylabel="q_switch (flexibility)",
                 xlim=(-.02, 1.02), ylim=(-.02, 1.02))

    fig.tight_layout()
    fig_path = os.path.join(save_dir, 'segregation_diagnostics.png')
    fig.savefig(fig_path, dpi=140, bbox_inches='tight')
    plt.close(fig)
    print(f"saved figure: {fig_path}")


# ---------------------------------------------------------------------------
# orchestrator
# ---------------------------------------------------------------------------
def build_long_df(args, LAB_root, effect_measure='cohens_d'):
    """Assemble the (electrode, trial) long table from whichever data source the
    args ask for. Shared by the full run and the scatter-only fast path."""
    if args.data_source == 'synthetic':
        print("DATA SOURCE: synthetic (pipeline / path validation)")
        return make_synthetic_df(rho_true=args.synthetic_rho,
                                 effect_measure=effect_measure)

    print("DATA SOURCE: real epoched data")
    from src.analysis.utils.general_utils import load_epochs_per_subject
    subjects_epochs = load_epochs_per_subject(
        subjects=args.subjects, epochs_root_file=args.epochs_root_file,
        task=args.task, LAB_root=LAB_root, acc_trials_only=args.acc_trials_only)
    keep = resolve_electrodes_to_keep(args, LAB_root)
    return assemble_long_df(subjects_epochs, args.window_tmin, args.window_tmax,
                            electrodes_to_keep=keep, effect_measure=effect_measure)


def run_scatter_only(args, LAB_root, contrast_mode, effect_measure):
    """The plan's step 1 on its own: assemble the table, score both contrasts per
    electrode, draw the joint scatter, stop.

    No splits, no permutations, no categorical arm -- minutes rather than hours,
    which is the point of looking at the scatter before committing to the
    inference. `args.scatter_n_splits > 0` swaps the naive sensitivities for
    split-averaged disjoint-half ones (slower, but shared trial noise removed).
    """
    df = build_long_df(args, LAB_root, effect_measure=effect_measure)
    df, rt_slopes = apply_rt_adjustment(
        df, enabled=getattr(args, 'rt_adjust_hg', False),
        effect_measure=effect_measure)
    print(f"assembled df: {len(df)} rows | {df.subject.nunique()} subjects | "
          f"{df.electrode.nunique()} electrodes")

    n_splits = int(getattr(args, 'scatter_n_splits', 0) or 0)
    how = f"{n_splits} disjoint-half splits" if n_splits else "naive, all trials"
    print(f"scoring sensitivities ({how})")
    elec = scat.sensitivities_for_scatter(
        df, contrast_mode=contrast_mode, effect_measure=effect_measure,
        alpha=args.alpha, n_splits=n_splits)

    os.makedirs(args.save_dir, exist_ok=True)
    # the long table too: it carries `trial`, so it is the quick way to give an
    # older run a table that shared splits can use (docs/n4_continuous_anatomy.md §19.5)
    (df.drop(columns=['hg']) if df['hg'].dtype == object else df).to_csv(
        os.path.join(args.save_dir, 'long_df.csv'), index=False)
    if rt_slopes is not None:
        rt_slopes.to_csv(os.path.join(args.save_dir, 'rt_adjustment_slopes.csv'),
                         index=False)
    elec.to_csv(os.path.join(args.save_dir, 'scatter_sensitivities.csv'), index=False)
    diag = make_joint_scatter(elec, args.save_dir, contrast_mode=contrast_mode,
                              effect_measure=effect_measure)
    caveat = ("" if n_splits else
              " x and y share trials here, so the tilt is an UPPER bound; the "
              "disjoint-half estimator is what removes shared trial noise.")
    print(f"\nSCATTER ONLY: no inference was run.{caveat}")
    return dict(electrodes=elec, scatter_diagnostics=diag)


def main(args):
    LAB_root = resolve_lab_root(args.LAB_root)

    # analysis options (default to the original behaviour)
    contrast_mode = getattr(args, 'contrast_mode', 'condition')
    effect_measure = getattr(args, 'effect_measure', 'cohens_d')
    main_effects = getattr(args, 'main_effects', False)

    print(f"LAB_root: {LAB_root}")
    print(f"contrast_mode: {contrast_mode} | effect_measure: {effect_measure}")
    os.makedirs(args.save_dir, exist_ok=True)

    if getattr(args, 'scatter_only', False):
        return run_scatter_only(args, LAB_root, contrast_mode, effect_measure)

    # 1. build the long-format df -------------------------------------------------
    df = build_long_df(args, LAB_root, effect_measure=effect_measure)

    # Remove the within-design-cell RT-linked component before any split is
    # drawn. Thus both halves, all four F5 maps, and every downstream anatomy
    # test are based on adjusted HG rather than adjusting already-made scores.
    df, rt_slopes = apply_rt_adjustment(
        df, enabled=getattr(args, 'rt_adjust_hg', False),
        effect_measure=effect_measure)

    print(f"assembled df: {len(df)} rows | {df.subject.nunique()} subjects | "
          f"{df.electrode.nunique()} electrodes")
    # cluster mode stores per-trial time courses in `hg`; keep the CSV readable
    # by dropping that (array) column, the metadata columns are what matters here
    long_csv = df.drop(columns=['hg']) if df['hg'].dtype == object else df
    long_csv.to_csv(os.path.join(args.save_dir, 'long_df.csv'), index=False)
    if rt_slopes is not None:
        rt_slopes.to_csv(os.path.join(args.save_dir, 'rt_adjustment_slopes.csv'),
                         index=False)

    # 2. run the analysis ---------------------------------------------------------
    out = sfs.run_joint_distribution_analysis(
        df, responsiveness=args.responsiveness,
        n_splits=args.n_splits, n_perm_corr=args.n_perm_corr,
        n_perm_label=args.n_perm_label, alpha=args.alpha, min_elec=args.min_elec,
        contrast_mode=contrast_mode, effect_measure=effect_measure,
        fdr_correction=getattr(args, 'fdr_correction', 'fdr_bh'),
        main_effects=main_effects, shared_split=getattr(args, 'shared_split', False))

    # 3. persist ------------------------------------------------------------------
    save_results(out, args.save_dir)
    make_joint_scatter(out['electrodes'], args.save_dir,
                       contrast_mode=contrast_mode, effect_measure=effect_measure,
                       correlation=out['correlation'])
    make_summary_plots(out, args.save_dir)
    make_diagnostic_plots(out, df, args.save_dir, contrast_mode=contrast_mode,
                          effect_measure=effect_measure)
    write_summary(out, args.save_dir, meta=dict(
        data_source=args.data_source, task=args.task,
        epochs_root_file=args.epochs_root_file,
        n_subjects_requested=len(args.subjects),
        window=f"[{args.window_tmin}, {args.window_tmax}]s",
        electrodes=args.electrodes,
        rois=(list(args.rois_dict.keys()) if args.rois_dict else 'all'),
        contrast_mode=contrast_mode, effect_measure=effect_measure,
        rt_adjust_hg=getattr(args, 'rt_adjust_hg', False),
        main_effects=main_effects,
        shared_split=getattr(args, 'shared_split', False),
        n_splits=args.n_splits, n_perm_corr=args.n_perm_corr,
        n_perm_label=args.n_perm_label,
        fdr_correction=getattr(args, 'fdr_correction', 'fdr_bh'),
        save_dir=args.save_dir))
    return out
