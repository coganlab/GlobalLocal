# Results log

Newest entry first. One entry per batch of cluster jobs: what finished, what it
showed, what it means for the paper, and what to do with it. Details live in
the owning docs linked from each block.

---

## 2026-11-30: figures updated to the reviewer comments; block permutation in Fig 3

Drafted by Claude; not yet reviewed. Full record:
[`figure_changes_2026-11-30.md`](figure_changes_2026-11-30.md); download
folder `figs_download_2026-11-30/`.

**Result that changes the text:** Fig 3's decoding bars now use the
block-permutation test (1000) instead of the results file's contrast test.
On the power-sigtest epochs: LWPC 25 % I > 75 % I **0.75–1.38 s**
(old test 0.56–1.38 s); LWPS 25 % S > 75 % S **0.94–1.25 s** (old 0.50–1.38 s);
the old pre-stimulus 75 % S > 25 % S bar (−0.69–0.06 s) has no block-permutation
cluster. Power: LWPC 0.56–1.50 s, LWPS 0.50–1.50 s, no cross-effect cluster;
main effects congruency 0.19–1.50 s, task sequence 0.44–1.50 s (137
electrodes). LWPC/LWPS electrodes: 0 after FDR; 18 / 9 at uncorrected p < .05
(3 both).

**Jobs (all COMPLETED 2026-11-30; panels redrawn 2026-12-01):** main-effect
decoding, block-balanced (new condition sets), 63013961/62: i vs c > chance
0.44–1.38 s, s vs r 0.75–1.38 s. Block permutation of the two cross-effect
decoding sets, 63013963–66: no cluster in either. Electrode-count curves with
the univariate line, 63014061/62 (univariate group 63 electrodes).
2026-12-01: the all-trials power trace (task-significant electrodes) rerun in
the task-significant green, job 63067565 (same settings as 62606186).
**Rendered:** brains on `lpfc_no_insula` (coverage, univariate, LWPC/LWPS
uncorrected), 63014007–09, COMPLETED.

---

## 2026-11-25: decoding nulls raised to 1000 (submitted, results pending)

Drafted by Claude; not yet reviewed.

**Why:** one permutation count across the paper. `N_SHUFFLE_PERMS` 50 → 200
per bootstrap, so the chance test has 5 × 200 = 1000 null traces (was 250);
the pooled shuffle follows. `submit_block_permutation_dcc.sh` defaults to
1000 permutations (was 500). The 2026-11-24 power block-permutation sets
(LWPC, LWPS, sig, lpfc_no_insula) already have 1000, none missing, so they
were not resubmitted.

**What ran:** the six power-rerun decodings again, same settings as
62606116–19 and 62606166–67 (good set, fixed baseline power epochs,
`lpfc_no_insula`, `channels_x_time`): sig electrodes LWPC, LWPS and both
cross-factor block-balanced sets, jobs 62691794–62691797; all electrodes LWPC
and LWPS, 62691798–62691799. Log
`dcc_scripts/out/decoding_1000perm_rerun_20261125_115752.log`. Expect about
4× the earlier 1.5 h per job. The true traces should match the earlier runs
exactly (same seeds); only the null and the `> shuffle` bars can move.

**Coding axes, same day:** the shuffled-blocks null of the block contrasts
(`N_BLOCK_PERM`) 500 → 1000 in `submit_subject_set_rerun.sh` and
`submit_subject_set_supplement.sh` (the cosine shuffle null was already 1000
per factor). `run_coding_axes_dcc.py` now names every block null except the
original 500 × 20 in its folder, so the reruns land beside the 500 runs
instead of overwriting them. Resubmitted with the settings of 62606134 and
62606174–76: paper run (stimulus, lpfc_no_insula, 1000 × 200, folder
`…_blocknull1000x200_…`) 62692134; response-locked main, remove_mean and
RT-adjust (1000 × 20, `…_blocknull1000x20_…`) 62692135–62692137. Log
`dcc_scripts/out/coding_axes_blocknull1000_rerun_20261125_120055.log`. The
cosines, bootstrap and shuffle test are unchanged by construction; only the
block-contrast clusters can move. The figures need redrawing from the new
folders.

---

## 2026-11-25: decoding true-vs-shuffle cluster null made leave-one-out (code only, no jobs)

Drafted by Claude; not yet reviewed.

**Why:** the decoding chance test built its null of longest runs from 100
held-out shuffle traces drawn at random with replacement, about 82 distinct
traces of the 250. That wastes most of the null and makes the critical run
length depend on the seed. The block-permutation and coding-axes tests already
held out every null trace once.

**Code:** `get_max_perm_cluster_lengths_based_on_percentile` holds out every
null trace once; `find_significant_clusters_of_series_vs_distribution_based_on_percentile`
no longer takes `n_cluster_perms` or `random_state`, and neither does
`compute_pooled_bootstrap_statistics`. `coding_axes.shared_windows` now calls
the same function, so all three time-resolved tests share one implementation.
The coupled-vs-uncoupled exceedance test (`coupling_comparison.compare_one`)
also goes leave-one-out over its control draws. Tests:
`tests/analysis/decoding/test_accuracy_stats.py`.

**What it means for existing results:** every decoding run before today drew
its `> shuffle` bars with the old rule. Coding-axes and block-permutation
results are unchanged (same rule, now the same code).

**Rescore of the 2026-11-24 power reruns (same day):** all six finished
before the change (jobs 62606116–19 sig electrodes, 62606166–67 all
electrodes; LWPC, LWPS and both cross-factor block-balanced sets).
`dcc_scripts/decoding/rescore_decoding_clusters.py` rescored them from their
saved traces. As a check on its inputs, the old rule (100 draws, seed 42)
first reproduced all 12 stored masks exactly. **Result: no window changed in
any of the 12 tests,** so the figures stand as drawn. The pickles now carry
`metadata['cluster_null'] = 'leave_one_out'`; the originals are in
`dcc_scripts/decoding/results/backup_pre_loo_null_20261125/`. Older runs
(superseded epochs) were not rescored.

---

## 2026-11-24: every analysis rerun on high-gamma power (submitted, results pending)

Drafted by Claude; not yet reviewed.

**Why:** two steps used the high-gamma amplitude envelope instead of power.
(1) The task-responsive test in `make_epoched_data.py` compared `HG_ev1` with
`HG_base`. (2) The single-epoch loader behind segregation (congruency, switch
type, LWPC, LWPS labels and the Figure 5 scores), anatomy, coding axes, timing,
brain-behavior, both conjunctions, cross-decoding and score selection returned
`HG_ev1_rescaled`. Power traces, decoding, the block permutation test and the
electrode-level ANOVA already read `HG_ev1_power_rescaled`; they change only
through their task-responsive electrode set.

**Code:** `make_epoched_data.py --sig_test_measure power` (the default; output
names tagged `_sigtest_power`); `load_epochs_per_subject` (was
`load_HG_ev1_rescaled_per_subject`) returns power; `BASELINE=fixed` in
`src/analysis/config/epochs.py` now points to the tagged epochs. The
amplitude-tested epochs and every earlier result folder are untouched.

**What ran:** re-epoching of the 23 good-set participants, fixed −0.5 to 0 s
baseline (jobs 62593582–62593607; D0102 failed in `time_perm_cluster`'s
permutation batching on the response-locked test and passed on resubmission,
62603753). Then `submit_subject_set_rerun.sh` (62606106–62606146, log
`dcc_scripts/out/subject_set_rerun_good_lpfc_no_insula_20261124_124715.log`),
`submit_subject_set_supplement.sh` with `LPFC_ANATOMY_JOB=62606131`
(62606160–62606181, log `..._supplement_good_lpfc_no_insula_20261124_124741.log`),
F2c `stimulus_all_conditions` power trace (62606186), and the score-set power
traces after selection job 62606181 (62621844–62621857). Results go to folders named for
the `_sigtest_power` epochs, so they sit next to the amplitude runs.

**Task-responsive electrodes, amplitude vs power test** (good set, fixed baseline):

| | Stimulus: amplitude / power / both | Response: amplitude / power / both |
|---|---|---|
| All channels | 1681 / 1513 / 1467 | 1973 / 1788 / 1758 |
| lPFC without insula | 153 / 137 (19 participants) / 136 | 175 / 157 (18) / 154 |
| DLPFC | 127 / 115 / 114 | 141 / 127 / 125 |
| Occipital | 73 / 65 / 63 | 74 / 71 / 70 |

The power set is about 10 % smaller and nearly nested in the amplitude set.
D0133 LFAI9 (Figure 2b example) stays task-responsive.

**Not rerun:** the random-baseline robustness epochs keep the amplitude test
(their baseline draw is not seeded, so re-epoching would change the windows).

**For the paper:** Methods, electrode selection: "HG amplitude envelope" →
"HG power" in both paragraphs. Fill in electrode counts from these runs.

---

## 2026-11-19: no LWPC- or LWPS-selective electrodes (existing outputs, no jobs)

Drafted by Claude; not yet reviewed.

**What ran:** no cluster jobs. The per-electrode labels already saved by the
segregation runs (`labels.csv`), A1 runs (`anova_labels.csv`) and power-trace
ANOVA runs (`summary.csv`) were counted to decide whether a brain figure of
LWPC, LWPS and LWPC ∩ LWPS electrodes belongs in the paper.

**Result** (full table and reasoning:
[`analysis_plans.md`, per-electrode LWPC/LWPS labels](analysis_plans.md#per-electrode-lwpclwps-labels-none-reported-2026-11-19)):

| Good set, current epochs, permutation test | Electrodes | FDR LWPC / LWPS / both | p < .05 LWPC / LWPS / both |
|---|---|---|---|
| All lPFC (the paper's population) | 371 (20 participants) | 1 / 0 / 0 | 34 / 22 / 5 |
| Task-significant lPFC | 152 (19) | 0 / 0 / 0 | 22 / 14 / 5 |
| Task-significant lPFC without insula | 130 (19) | 0 / 0 / 0 | 18 / 12 / 5 |
| *Main effects, same 130 electrodes* | 130 (19) | *congruency 42 / switch 32 / both 16* | *48 / 43 / 23* |

No electrode carries both adaptations after FDR correction under any
definition. The uncorrected counts are above the 5 % expected by chance for
LWPC, but 11 of the 18 in the no-insula set come from two participants (D0116,
D0134). The older definitions with more hits (A1 ANOVA on the old epochs, 4
LWPC / 11 LWPS; power-trace ANOVA, 1 / 4) owe most of their LWPS electrodes to
D0144, which the good set excludes for its missing block D.

**For the paper:** electrode-level results cover task-responsive electrodes
only. Report that none was selective for LWPC or LWPS after FDR, with the test
in the Methods. Draft text is in [`paper_draft.md`](paper_draft.md) §2.5
("Per-electrode tests") and §3.4. The all-lPFC FDR survivor (D0063-RASF16) is
not task-responsive and is not reported. No brain figure of LWPC/LWPS
electrodes. The brain figure shows the FDR-thresholded main-effect groups from
the good-set condition-mode run (26 congruency only, 16 switch only, 16 both).

**Files:** `dcc_scripts/stats/results/<E>/segregation_results/window_0.0to1.5s_{all,sig}_{lpfc,lpfc_no_insula}_proportion_cohens_d_fdr_bh_main_effects_subjects-good/labels.csv`,
with `<E>` the `..._ttest_zmax_20` epochs root.

---

## 2026-11-17: F4 decoding contrasts retested by block permutation (jobs 61972544–47)

Drafted by Claude; not yet reviewed.

**What ran:** the new block-permutation test of the LWPC and LWPS context
comparisons (`docs/decoding.md` §2.5). 500 permutations per set, sig
electrodes, dlpfc and lpfc, good set, the Figure 4 decoding settings. Each
participant's block label was shuffled among trials that share the other three
design factors, and the true decode was repeated. All 50 array tasks and both
combines completed, with no permutations missing. Smoke test 61972075: the
real-label trace matches Figure 4's to 7 × 10⁻⁸.

**Why:** the old A-vs-B test treated 25 CV repeats × bootstraps of the same
trials as independent samples, so its p-values shrink with `N_REPEATS`. The
paper's F4 claim needs a test whose null does not depend on that.

**Result** ([`decoding.md` §2.5](decoding.md#25-block-permutation-test-of-the-context-comparison-2026-11-17)):

| | Old test | Block permutation |
|---|---|---|
| LWPC lpfc, 25 % I > 75 % I | 0.56–1.38 s | 0.62–1.38 s |
| LWPC dlpfc | 0.56–1.38 s | 0.81–1.38 s |
| LWPS lpfc, 25 % S > 75 % S | 0.31–1.38 s | 0.69–1.38 s |
| LWPS dlpfc | 0.38–1.38 s | 0.75–1.38 s |

Both effects hold in the predicted direction. Their onsets move later, most for
LWPS (0.31 → 0.69 s in lpfc).

**For the paper:** use these clusters for the F4 contrast bars and any onset
quoted in the text. The Methods paragraph (§2.4 of `paper_draft.md`) now
describes this test. `paper_panels.py` still draws the old bars from the
pickles' `comparison_clusters`; it needs to read `clusters_<roi>.csv` instead.

**Files:** `dcc_scripts/decoding/figs/<EPOCHS>_subjects-good/block_permutation/stimulus_lwp{c,s}_block_balanced_conditions_sig_elecs_dlpfc-lpfc_5bts_5splts_5rps_channels_x_time_seed42/`.

---

## 2026-11-17: coding-axes cluster test switched to run length (rescore, no jobs)

Drafted by Claude; not yet reviewed.

**What ran:** no cluster jobs. `rescore_clusters.py` rescored the cluster
tests of all 100 saved coding-axes runs from their saved nulls, after
`coding_axes.shared_windows` changed from cluster mass to run length (the
decoding figures' statistic). Changed figures were redrawn.

**Why:** one cluster statistic across the paper's time-resolved tests. The
old reason for mass (a length test "can never pass" on this null) does not
hold for the real nulls: the null's longest run has a 95th percentile of 4 of
21 windows, and no draw spans the stretch.

**Result** ([`coding_axes.md` §16](coding_axes.md#16-cluster-statistic-run-length-not-mass-2026-11-17)):
- **Paper's main run unchanged:** shared 0.56–1.38 s under both statistics.
  Decoding (60508450–53) also gives identical clusters under either.
- **One new cluster in a paper run:** unique-axis block contrasts, switch type,
  0.6–1.4 s axis, own − other, positive at 0.44–0.75 s. The window-averaged
  block p-values in F4d are untouched.
- **Controls:** sig lPFC `rt_random10` seed 0 loses its shared stretch; a few
  matched-subset, response `remove_mean` and occipital runs gain stretches,
  all in windows without a reliable code.

**For the paper:** the Methods now describe the cosine test with the decoding
sentence. Nothing in the results text changes.

**Files:** change list `dcc_scripts/subspace/results/cluster_length_rescore_2026-11-17.csv`;
mass-based originals in `dcc_scripts/subspace/results/_backup_mass_clusters_2026-11-17/`.

---

## 2026-11-10: power traces in the four-way design (job 61509912)

Drafted by Claude; not yet reviewed.

**What ran:** the windowed ANOVA with cluster correction, on the full 16-cell
design (`CONDITIONS=stimulus_experiment_conditions`). Good set, task-significant
lPFC (152 electrodes), 500 permutations. COMPLETED in 23 min. No electrodes
were dropped.

**Why:** to match the behavioral four-way ANOVA. In the three-way designs, the
cross terms carry half of any congruency × switch-type interaction
([`analysis_plans.md` › Power-trace ANOVA design](analysis_plans.md#power-trace-anova-design-two-way-three-way-or-four-way-2026-11-10)).

**Result** (full table in §6 of that section):
- **LWPC and LWPS hold**, in the adaptation direction, over nearly the same
  windows as in the three-way:
  - LWPC: 0.50–1.50 s
  - LWPS: 0.75–1.50 s
- **Congruency × switch proportion** is now significant from 0.69 to 1.31 s,
  with a smaller congruency effect in 75 % S blocks. The three-way's trial mix
  had hidden it.
- **Switch type × incongruent proportion** has only a pre-stimulus cluster
  (−0.50 to 0.25 s). That's a baseline difference, not an adaptation.
- **Congruency × switch type** shows no cluster.

**What to do (revised later on 2026-11-10):**
- The paper reports the pooled two-ways (below).
  - `dcc_scripts/vis/paper_panels/` has the pooled panels.
  - The three-way and four-way panels are in `paper_panels_three_way/` and
    `paper_panels_four_way/`.
- The cross-effects are shown from the pooled two-ways, with no claim of
  independence.
- If a reviewer asks about the cross-effects or why the neural and behavioral
  designs differ, the four-way result above is the answer.

**Pooled two-ways (jobs 61512114–20, added later on 2026-11-10):** the four
4-cell pooled sets, same electrodes and settings. All COMPLETED, 17–29 min,
with no electrodes dropped.
- **LWPC and LWPS hold**, over the same windows as the other designs:
  - LWPC: 0.50–1.50 s
  - LWPS: 0.62–1.50 s
- **No cross-effect cluster.**
- Post-stimulus, congruency × switch proportion is −0.005 here, against
  +0.025 in the three-way and +0.037 in the four-way. Details:
  [`analysis_plans.md` › Power-trace ANOVA design](analysis_plans.md#power-trace-anova-design-two-way-three-way-or-four-way-2026-11-10)
  §6.
- These runs wrote the first ROI-named metadata files
  (`…_23_subjects_lpfc_metadata.json`).

**Found along the way:** the run metadata JSON is named without its ROI. A
dlpfc run on 2026-10-30 therefore overwrote the lpfc three-way runs' metadata
(`stimulus_lwp{c,s}_block_balanced_conditions_23_subjects_metadata.json` now
says `rois: ["dlpfc"]`). The lpfc result files themselves are intact.
Fixed the same day: `power_traces_dcc.py` now writes
`…_<rois>_metadata.json`, with every entry-point setting under
`run_parameters`.

---

## 2026-11-10: lPFC coverage on the good set; F4 decoding on good; sig anatomy and RT-adjusted scoring submitted

Drafted by Claude; not yet reviewed. **Partial:** the jobs below are running.

### Which good participants have lPFC electrodes

Counted with `resolve_electrodes_to_keep` (the selection every `ELECTRODES=all`
/ `sig` run uses), `ROIS=lpfc`, `SUBJECT_SET=good` (23 participants):

| Set | n | Participants | Electrodes |
|---|---|---|---|
| any lPFC electrode (anatomy, coding axes) | 20 | D0057, D0059, D0063, D0065, D0069, D0090, D0094, D0102, D0103, D0107A, D0110, D0116, D0121, D0133, D0134, D0137, D0138, D0139A, D0145, D0146 | 390 analyzed (371 enter the anatomy) |
| task-significant lPFC electrode (F2–F4) | 19 | the 20 above minus **D0069** (one lPFC electrode, not significant) | 152 |
| no lPFC electrode | 3 | D0077, D0100, D0130 | 0 |

Restricting an electrode-pooled analysis to these participants changes none of
its numbers (participants without electrodes contribute nothing); it matters
only for participant-level analyses such as behavior (F1). The behavior rerun
on the 20 or 19 is for the user to run.

### dec (F4, S5b) on the good set: completes the 2026-10-29 entry

- **Status:** 60508450–53 COMPLETED 2026-10-30 (34–38 h). Folder
  `decoding/figs/<epochs>_subjects-good/`, 23 participants requested,
  task-significant electrodes.
- **Result** (read off the job's comparison figures, lPFC):

  | Decoder | good | all24 |
  |---|---|---|
  | LWPC: congruency, 25% I > 75% I | ~0.5 s to epoch end | ~0.5 s to epoch end |
  | LWPS: switch type, 25% S > 75% S | ~0.3 s to epoch end | ~0.5 s to epoch end |
  | congruency × switch proportion | 25% S > 75% S, ~0.6–1.1 s | |
  | switch type × incongruent proportion | 25% I > 75% I at −0.4 to 0.3 s, then 75% I > 25% I | |

- **Interpretation:** both adaptation decoders hold. The switch type ×
  incongruent proportion contrast starts before stimulus onset, which the
  proportion manipulation acting on the trial cannot produce; check trial
  counts and baseline before using it.
- **Paper panels:** `paper_panels.py` read the all24 jobs regardless of
  `--subject-set`; it now takes them from `DECODING_JOBS` per set, and the
  panels were redrawn on good (`dcc_scripts/vis/paper_panels/`). The two
  `sfig4_*` panels have overlapping, partly wrong significance labels
  (`figure_editing_guide.md` §11.7).

### Anatomy controls on the good set (what exists, what was submitted)

The HG control (responsiveness, mean |HG|, regressed out) is built into every
overlap and coordinate test (`split_resolved_corr`, `_nuisance_design`); there
is no switch to turn it off. So the good-set all-lPFC anatomy (2026-10-29) is
already "HG-controlled", for the main effects (congruency–switch r = 0.237)
and the adaptations (LWPC–LWPS r = 0.106). Its `overlap_controls.csv` adds,
for LWPC–LWPS only: nonlinear responsiveness 0.103, RT coupling 0.091, and
everything together (with MNI and base effects) 0.041, p = 0.078.

Submitted 2026-11-10, `SUBJECT_SET=good`, `ROIS=lpfc`, `MAIN_EFFECTS=1`,
`EFFECT_MEASURE=cohens_d`, 200 splits:

| Job | What | Output (`stats/results/<epochs>/…`) |
|---|---|---|
| 61504193 | all lPFC, RT removed from HG before scoring (HG + RT control, both effects) | `segregation_results/window_0.0to1.5s_all_lpfc_…_main_effects_rt_adjusted_subjects-good` |
| 61504276 | sig lPFC, main-effects scoring | `…_sig_lpfc_…_main_effects_subjects-good` |
| 61504277 | sig, scatter-only long table (§19 input) | `…_sig_lpfc_…_scatter_only_splits0_subjects-good` |
| 61504278 | sig, RT-adjusted scatter-only (§19 RT input) | `…_sig_lpfc_…_rt_adjusted_scatter_only_splits200_subjects-good` |
| 61504279 | sig, RT removed before scoring | `…_sig_lpfc_…_main_effects_rt_adjusted_subjects-good` |
| 61504280 | sig anatomy with §15/16/19, held on 61504276–78 | `anatomy_a1_lpfc_window_0.0to1.5s_sig_subjects-good` |

`submit_stability_flexibility_segregation_dcc.sh` now honours `ELECTRODES`
from the environment (it was fixed to `all`).

**Results** (all six COMPLETED, 3–18 min). Separate-half r, 10,000
within-participant permutations, responsiveness regressed out in every row:

| | all lPFC | sig lPFC |
|---|---|---|
| electrodes / participants in the overlap | 370 / 19 | 148 / 16 (participants need ≥ 3 electrodes) |
| LWPC–LWPS | 0.106, p = 0.0001 | 0.073, p = 0.086 |
| LWPC–LWPS, RT removed before scoring | 0.098, p = 0.0002 | 0.071, p = 0.096 |
| congruency–switch | 0.237, p = 0.0001 (noise-corrected 0.83) | 0.150, p = 0.006 (0.58) |
| congruency–switch, RT removed before scoring | 0.133, p = 0.0002 (0.71) | 0.061, p = 0.23 (0.32) |
| height (MNI z) slope of the balance | −0.0087/mm, p = 0.0028 | −0.0080/mm [−0.018, +0.002], p = 0.22 |

The sig anatomy's confound table (LWPC–LWPS, 148 / 16): nonlinear
responsiveness 0.063 (p = 0.14), RT coupling 0.068 (p = 0.11), base effects
0.026 (p = 0.51), all together 0.032 (p = 0.45); leave one participant out
0.051–0.089, p 0.047–0.26.

- **Interpretation:** in the task-significant subset the adaptation overlap
  and the height gradient are no longer significant: the point estimates are
  about 70 % (overlap) and 90 % (slope) of the all-lPFC ones, on 40 % of the
  electrodes and 16 of 19 participants, so this is what lost power predicts;
  it is not evidence against the all-lPFC result. The base effects still
  overlap in sig (p = 0.006). RT removal leaves the adaptation overlap
  unchanged in both sets and roughly halves the base-effect overlap, as in
  all24 (N4 §18.10).
- **Effect on the paper's story:** relevant to the open question of using sig
  electrodes everywhere: F5 a–c would then report a non-significant overlap
  and gradient. Keeping all lPFC for F5 a–c (pre-specified) keeps both.
- **Recommendation:** supplement (decided 2026-11-10): the RT-adjusted
  anatomy and both confound-control tables go to S-N4.

**Submitted after these** (code approved 2026-11-10):

| Job | What | Output |
|---|---|---|
| 61512141 / 61512143 | anatomy on the RT-adjusted scores, all / sig (`RT_ADJUST_HG=1`; folder now gets `_rt_adjusted`, §19 inputs all RT-adjusted) | `anatomy_a1_lpfc_window_0.0to1.5s_{all,sig}_rt_adjusted_subjects-good/` |
| 61512142 / 61512144 | §19 section 5 on the existing all / sig good anatomy: confound controls for LWPC–LWPS and, new, for congruency–switch | `anatomy_a1_lpfc_window_0.0to1.5s_{all,sig}_subjects-good/continuous/section19_controls_2026-11-10/` (`overlap_controls_main_effects.csv`) |

New anatomy runs on a main-effects segregation run write both control tables
themselves (`overlap_controls.csv`, `overlap_controls_main_effects.csv`).

---

## 2026-10-30: anatomy vs coding-axes overlap; block-projection null submitted

Drafted by Claude; not yet reviewed. **Partial:** the block-null runs are
still running.

Jobs: `overlap_measures` 60565385 COMPLETED (10 min); `coding_axes_real`
60598899–904 (all24: stimulus- and response-locked, main / `remove_mean` /
`rt_adjust`) and 60598938–40 (`SUBJECT_SET=good`, stimulus-locked, the same
three), all with `N_BLOCK_PERM=500`, submitted 2026-10-30, running.

### Short version

1. **The anatomy and the coding axes agree on the main effects.** The
   congruency–switch similarity, noise-corrected, is 0.65–0.86 under every
   combination of scoring (raw difference or Cohen's d) and comparison
   (cosine, Pearson, within-participant centring); d with within-participant
   centring gives 0.79, the anatomy's own noise-corrected r. An earlier
   estimate of 0.42 used mismatched inputs (a task-significant r with all-lPFC
   reliabilities).
2. **Early-window axes cannot test the congruency question.** With axes from
   0.1–0.5 s (cos(c, s) ≈ 0) every block change is near 0, including switch's
   (+0.01 [−0.21, 0.19]), because no reliable code exists then. These outputs
   were already in the 10-22 folders. Late axes (0.6–1.4 s) reproduce the main
   result: congruency × incProp along switch +0.33 [0.16, 0.52], switch ×
   switchProp along switch +0.88 [0.34, 1.61].
3. **New in the coding-axes job** (not yet in results): a shuffled-blocks null
   for every block contrast and proportion change
   (`coding_trajectories.block_null`; `N_BLOCK_PERM`, default 0 = off), and each
   separation projected on the other variable's axis too (`axis` column), so
   congruency's change on switch's unique axis is reported directly.

### overlap_measures: raw vs d, cosine vs r

- **Status:** COMPLETED. `dcc_scripts/subspace/overlap_measures.py` on the
  all-lPFC main-effects segregation run's `long_df.csv` (0–1.5 s window means;
  200 per-electrode splits, seed 0). Output
  `stats/results/<epochs>/segregation_results/window_0.0to1.5s_all_lpfc_proportion_cohens_d_fdr_bh_main_effects/overlap_measures/`.
- **Result** (398 electrodes, 22 participants; alignment = cross / ceiling):

  | Scores | cosine | Pearson | within participant |
  |---|---|---|---|
  | mean difference | 0.77 [0.58, 1.03] | 0.72 | 0.86 [0.65, 1.21] |
  | Cohen's d | 0.70 [0.53, 0.93] | 0.65 | 0.79 [0.60, 1.05] |

- **Effect on the paper's story:** F5 and F6 measure the same thing for the
  main effects, so the anatomy–subspace question has no conflict to resolve
  there (`paper_draft.md` §1.1, 2026-10-29 narrative).
- **Recommendation:** one Methods/Results sentence; the table for reviewers.

### Downloads

Figure package for choosing and redrawing panels (every current candidate
figure, with a README of figure, panel, source and draft caption):
`/hpc/home/jz421/paper_figures/paper_figures_2026-10-30.zip` (24 MB, 80
figures). It holds the 10-22 coding-axes figures; the block-null runs will
overwrite those in place with p values added.

```bash
scp jz421@dcc-login.oit.duke.edu:/hpc/home/jz421/paper_figures/paper_figures_2026-10-30.zip ~/Downloads/
```

---

## 2026-10-29: rerun on the quality-checked subject set (`SUBJECT_SET=good`)

Drafted by Claude; not yet reviewed. **Partial:** decoding (F4) and six of the
ten RT-matched / random coding-axes seeds are still running; this entry will be
completed when they finish.

Jobs: 60508448–60508470 (23) and 60508606 (anatomy, resubmitted), all
submitted by `dcc_scripts/submit_subject_set_rerun.sh`, log
`dcc_scripts/out/subject_set_rerun_good_20261029_095756.log` (commit e63d0a6
plus uncommitted changes). Settings are the paper runs' recorded ones; every
output folder ends in `_subjects-good`, so the all24 results are untouched.

**The set** (`src/analysis/config/subjects.py`, `good`, 23 participants):
all24 minus D0144 (missing block D) and D0117 (accuracy 0.63: correct over
task trials in `combinedData.csv`, first trial of each block dropped, as in the
behavioral notebook; the equal-cell-weight `acc_mean` in
`ieeg_behavioral_subject_level_effects.csv` is a different measure and gives
0.61), plus D0130. D0071 (abnormal high-gamma traces) was already out. **D0130 has no
frontal electrodes** (parietal, temporal, occipital and subcortical contacts
only), so for every lPFC analysis the change is just dropping D0117 (11 lPFC
electrodes) and D0144 (16).

### Short version

1. **Every main-text claim checked so far holds**, with slightly larger effects
   in most places.
2. **F3:** both adaptation clusters remain, in the behavioral direction. The
   congruency × switch-proportion cluster that the all24 run had is gone.
3. **F5 a–c:** overlap, height gradient and its participant-level tests all
   hold. The parcel test weakens to p = 0.047.
4. **F5 d–e:** alignment, shared windows, θ₁ and plane fraction are unchanged.
   One fewer "not one code" window. RT matching removes the codes again
   (seeds 0–2).

### pwr (F3): windowed ANOVA, block-balanced sets, task-responsive lPFC

- **Status:** 60508448–49 COMPLETED (18–19 min). Folder
  `power/figs/<epochs>/anova_within_roi_subjects-good/`.
- **Result:** 152 task-responsive lPFC electrodes from 19 participants (all24:
  171 from 21). Significant clusters, window centres; "−" means the condition
  effect is smaller in high-proportion blocks, the behavioral direction:

  | Term | all24 | good |
  |---|---|---|
  | congruency × incongruent proportion (LWPC) | − 0.56–1.38 s | − 0.69–1.38 s |
  | switch type × switch proportion (LWPS) | − 0.56–1.38 s | − 0.75–1.38 s |
  | congruency × switch proportion | − 0.56–1.06 s | none |
  | switch type × incongruent proportion | none | none |

- **Interpretation:** both adaptation effects hold. Their clusters start a
  window or two later, which is not an onset difference (cluster tests do not
  localize in time). The traces of the lost cross-effect cluster look almost
  identical; it fell below threshold.
- **Effect on the paper's story:** F3 now matches its framing: both adaptation
  effects present and both cross-effects absent. Report n = 152 / 19.
- **Recommendation: main text,** as planned.

### segreg + sf_anatomy (F5 a–c): all-lPFC scores and continuous anatomy

- **Status:** 60508454–56 COMPLETED (3–19 min); 60508457 FAILED (it started
  before its inputs existed: this cluster's `sbatch` ignores
  `SBATCH_DEPENDENCY`, so the hold never applied); resubmitted with
  `--dependency` as 60508606, COMPLETED (8 min). Folders
  `stats/results/<epochs>/segregation_results/*_subjects-good/` and
  `anatomy_a1_lpfc_window_0.0to1.5s_all_subjects-good/`.
- **Result:** 370 electrodes from 19 participants enter the overlap (all24:
  397 / 21); the anatomy has 371 electrodes from 20.

  | Test | all24 | good |
  |---|---|---|
  | LWPC–LWPS overlap (separate halves) | r = 0.097, p = 0.0001 | r = 0.106, p = 0.0001 |
  | congruency–switch overlap | r = 0.224 | r = 0.237 |
  | split-half reliability, LWPC / LWPS | 0.069 / −0.094 | 0.095 / −0.110 |
  | z slope of the balance | −0.0077/mm [−0.0124, −0.0032], p = 0.0074 | −0.0087/mm [−0.0140, −0.0039], p = 0.0028 |
  | z slope, weighted sign-flip (participants) | p = 0.041 | p = 0.033 |
  | z slope, random-slope mixed model | p = 0.037 | p = 0.043 |
  | z slope, leave one participant out | p 0.002–0.099 | p 0.001–0.055 |
  | overlap, participants weighted (n − 3) | r = 0.098, p = 0.031 | r = 0.105, p = 0.029 |
  | overlap, participants unweighted | p = 0.35 | p = 0.34 |
  | matched − crossed (Test 1) | r = 0.088, p = 0.0005 | r = 0.082, p = 0.0022 |
  | parcel test, adaptation balance | F = 1.90, p = 0.010 | F = 1.69, p = 0.047 |
  | parcel test, base-effect balance | F = 1.70, p = 0.017 | F = 1.51, p = 0.037 |

- **Interpretation:** the overlap and the height gradient do not depend on
  D0117 or D0144; the gradient's worst leave-one-out p even improves. The parcel
  test loses most, as an omnibus over 19 parcels would when 27 electrodes go.
- **Effect on the paper's story:** none for F5 a–c. The parcel sentence in
  §3.4 needs the new p, which is now borderline.
- **Recommendation: main text,** as planned; quote the parcel test as
  borderline.

### coding_axes_real (F5 d–e, S5): all dlPFC + lPFC

- **Status:** main, `remove_mean`, `rt_adjust`, `rt_match10` seeds 0–2 and
  `rt_random10` seed 0 COMPLETED (26–33 min); 60508464, 66–70 (the other
  seeds) still running.
- **Result:** 371 electrodes from 20 participants (all24: 398 / 22).

  | Run | all24 | good |
  |---|---|---|
  | main: alignment over reliable windows | 0.69 [0.57, 0.89], 15 windows | 0.72 [0.59, 0.97], 15 windows |
  | main: shared windows | 0.56–1.38 s | 0.56–1.38 s |
  | main: "not one code" windows | 5 (6, 11–14) | 4 (11–14) |
  | main: θ₁ | 63°, 0.74 [0.66, 0.93] of ceiling, shared | 63°, 0.75 [0.67, 0.94], shared |
  | main: plane signal fraction; cos(c, s) | 0.52; 0.38 | 0.53; 0.38 |
  | `remove_mean` alignment | 0.67 | 0.72 |
  | `rt_adjust` alignment | 0.58 | 0.61 |
  | `rt_match10` reliable windows, seeds 0/1/2 | 1 / 3 / 3 | 0 / 3 / 3 |
  | `rt_random10` seed 0 reliable windows | 9 | 9 |

- **Interpretation:** the geometry is unchanged. "Not one code" rests on one
  fewer window, and the alignment CI now reaches 0.97, so "partly aligned"
  is a little less firmly separated from "one code".
- **Effect on the paper's story:** none, pending the remaining seeds.
- **Recommendation: main text,** as planned; update the n.

### dec (F4, S5b): within-block decoding

60508450–53 COMPLETED 2026-10-30; results in the 2026-11-10 entry.

### Oddities

- **F3 baseline vs the draft.** The all24 congruency × switch-proportion
  cluster is in the saved task-responsive-electrode figure
  (`lpfc_..._24_subjects_2way_congruency_x_switchProportion_sig_elecs_sem_shading.png`,
  2026-10-08), not only in the all-electrode run, yet `paper_draft.md` §1.4 F3
  says there is no cluster off the diagonal. Check which figure the draft
  describes.
- The all24 `anova_F_traces/*.npz` carry no electrode-set tag, so a sig run
  and an all run overwrite each other; the 10-08 files are whichever ran last.

### Downloads

Manifest: `/hpc/home/jz421/download_manifests/2026-10-29_good_subjects.txt`
(586 files, 203 MB: figures, csv, json, txt, pdf, pkl and npz from the finished
`_subjects-good` folders). Left out: `per_split*.csv` and `long_df.csv`.
Regenerate when decoding finishes.

```bash
rsync -avz --files-from=:/hpc/home/jz421/download_manifests/2026-10-29_good_subjects.txt \
  jz421@dcc-login.oit.duke.edu:/hpc/group/coganlab/jz421/GlobalLocal/dcc_scripts/ \
  ~/GlobalLocal_results/
```

---

## 2026-10-22 (evening): proportion trajectories, raw-axis trajectories, unique-axis separations

Drafted by Claude; not yet reviewed.

Jobs: `coding_axes_real` 59312137–59312142 (stimulus-locked) and
59312143–59312148 (response-locked), 12, all COMPLETED, exit 0, in 15–64 min.
An earlier batch, 59305401–59305413 (12, all COMPLETED), had only the proportion
trajectories and was overwritten by this one. Owning doc:
[`coding_axes.md`](coding_axes.md) §13 (method §1.2–1.3, figures §6.3).

### Short version

1. **Switch adaptation is specific in both senses.** The switch separation
   changes with switch proportion and not incongruent proportion, and the
   change lies along the switch axis, not the congruency axis: +0.70
   [0.23, 1.30] along switch, +0.02 along congruency, stimulus-locked. It holds
   under `remove_mean`, RT regression (+0.46 [0.12, 0.86]) and on the unique
   switch axis, and before the response.
2. **Congruency adaptation is not along the congruency axis.** The extra
   congruency separation in 25 % incongruent blocks lies along the switch axis
   (+0.32 [0.16, 0.47]), not the congruency axis (+0.21 [−0.02, 0.41]). The
   same holds under RT regression and before the response. The prediction was
   the reverse.
3. **The response-locked frame looks like a clean double dissociation**
   (congruency × incProp along congruency +0.52 [0.20, 0.85]), **but that part
   is after the response**: −0.09 before the response under RT regression.
4. **Reruns reproduce §12:** cosines and subspace byte-identical; trajectories
   and block separations to < 10⁻⁹.

### coding_axes_real: proportion trajectories, raw axes, unique axes (both frames, main and five controls)

- **Status:** all twelve COMPLETED; settings as 2026-10-22 (afternoon),
  `RT_CONTROL=none` explicit, the RT regression run included (59312139,
  59312145). New outputs per folder: `proportion_trajectories.csv`,
  `proportion_changes.csv`, `proportion_summary.json`,
  `proportion_trajectories_<axes>.png`, `trajectories_raw.csv`,
  `trajectories_<axes>[_uncentred]_raw.png`, `block_*_unique.*`.
- **Result:** see the short version; tables in `coding_axes.md` §13.2–13.3.
  The cross sets are near 0, except congruency × switchProp along the switch
  axis under `remove_mean` (+0.15 [0.04, 0.28]) and before the response (+0.40).
- **Interpretation:** the switch half of the predicted dissociation holds in
  its strongest form so far: right proportion, right axis, robust to the
  controls. The congruency half does not hold as stated. Congruency's
  incProp-related change is real (raw-axis +0.33), but in the population it
  rides along the switch direction, and the switch axis also picks up some
  congruency × switchProp change. Two readings remain open: a shared direction
  tracking block-level difficulty or surprise, or an artifact of splitting a
  partly out-of-plane change between two oblique axes.
- **Effect on the paper's story:** strengthens the switch-specific claim of
  the §6 supplement (`paper_draft.md` §1.5, §3.4). Argues against claiming a
  population-level double dissociation for congruency. Adds a possible finding
  (congruency adaptation on the switch axis) that needs a null before it can be
  mentioned.
- **Recommendation: supplement.** Panel d of `proportion_trajectories` (switch ×
  switchProp) with its cross panel c is the figure to show. Hold the
  congruency panels until (1) a shuffle null exists for the along-axis
  components (shuffle the proportion labels within participant and cell), and
  (2) the plot is redrawn with early-window axes (0.1–0.5 s, cos(c, s) ≈ 0),
  where the oblique split is not needed. Not main text.

### Oddities

- Response-locked, congruency × incProp along congruency flips sign around the
  response under RT regression (−0.09 before, +0.49 after). The post-response
  windows include feedback and the next trial (§11.1).
- Stimulus-locked occipital: switch × switchProp along the congruency axis is
  +0.09 [0.0001, 0.20], borderline, in a region with no reliable per-window
  code.
- `rt_match10` / `rt_random10` disagree with each other again (e.g. congruency
  × switchProp along congruency −0.42 match vs +0.21 random); not interpreted.

### Proposed `paper_draft.md` edits (not applied)

1. **§1.5 Supplement row from the 2026-10-22 (afternoon) entry, replace the
   result cell with:** "The switch separation changes with switch proportion,
   not incongruent proportion, and along the switch axis only (+0.70
   [0.23, 1.30]; survives `remove_mean`, RT regression and unique axes);
   congruency's incProp change lies along the switch axis, not its own; also
   weakly in occipital | Pending a shuffle null."
2. **§3.4 sentence (only if the null holds):** "> At the population level, the
   switch separation was larger in mostly-repeat than mostly-switch blocks,
   and the difference lay along the switch coding axis, not the congruency
   axis (Supplementary **[S?]**)."

### Downloads

Manifest: `/hpc/home/jz421/download_manifests/2026-10-22_evening.txt` (538
files, 110 MB: every figure, csv, json and null npz written by this batch in the
twelve folders; it supersedes `2026-10-22.txt`). Left out: the
`per_split_windows.csv` tables (1.8 GB, unchanged).

```bash
rsync -avz --files-from=:/hpc/home/jz421/download_manifests/2026-10-22_evening.txt \
  jz421@dcc-login.oit.duke.edu:/hpc/group/coganlab/jz421/GlobalLocal/dcc_scripts/ \
  ~/GlobalLocal_results/
```

---

## 2026-10-22: block-split adaptation in the coding axes (subspace plan §6)

Drafted by Claude; not yet reviewed.

Jobs: `coding_axes_real` 59283148–59283153 (stimulus-locked) and
59283438–59283443 (response-locked), 12, all COMPLETED, exit 0, in 16–62 min.
Owning doc: [`coding_axes.md`](coding_axes.md) §12 (method §1.3, figure
§6.3); plan: [`analysis_plans.md`](analysis_plans.md) subspace plan §6.

### Short version

1. **Switch: the predicted pattern holds.** Projected on the switch axis, the
   switch separation is larger in low- than high-switch-proportion blocks and
   does not change with incongruent proportion: own − other +0.80
   [0.31, 1.47] stimulus-locked, +0.69 [0.10, 1.33] response-locked. It
   survives `remove_mean`, and survives RT adjustment stimulus-locked (+0.52
   [0.13, 1.04]).
2. **Congruency: no clean specificity.** The congruency separation is larger
   in low-incProp blocks (+0.33 [0.08, 0.57]), but not reliably more than it
   changes with switchProp (own − other +0.21 [−0.17, 0.62]), and the two are
   equal under RT adjustment. The response-locked own − other (+0.61) comes
   from post-response windows with no reliable code.
3. **Two reasons for caution on switch**: one block (low incProp, high
   switchProp) has almost no switch separation and carries much of the effect,
   and occipital cortex shows the same switch pattern (+0.39 [0.03, 0.68]).
4. **Reruns reproduce §10–11 byte for byte.** New besides §6: stimulus-locked
   occipital (no reliable window) and the stimulus-locked `rt_adjust` subspace
   test and trajectories.

### coding_axes_real: §6 block separations, stimulus- and response-locked, main and five controls

- **Status:** all twelve COMPLETED. Same settings and seeds as the 2026-10-15
  and 2026-10-16 runs (stimulus-locked 0–1.5 s; response-locked −1.0 to 1.5 s
  with −1.0–0 s axes; all lPFC or occipital; seed 0). Submitted with
  `RT_CONTROL=none` explicitly, because commit ff91524 changed the submit
  script's default to `adjust`. They overwrote the seed-0 folders. Every
  pre-existing output is byte-identical except `run_config.json` (timestamp,
  new `block_bootstrap` seed).
- **Result:** see the short version. Full table, per-block separations and
  timing in `coding_axes.md` §12.2. Stimulus-locked, the switch effect starts
  at about 0.625 s. The congruency effect appears only in the last one or two
  windows, past the median RT.
- **Interpretation:** at the population level, the switch code's adaptation is
  specific to switch proportion. This is the trajectory form of Test 1, and it
  agrees for switch. The congruency code changes with incongruent proportion,
  but the data do not show that this change is specific. Neither half is
  lPFC-specific: occipital shows the switch pattern, with weak codes.
- **Effect on the paper's story:** adds a supplementary population-level
  version of Test 1 (`paper_draft.md` §1.4 F5 panel b, §3.4) for switch only.
  It does not support a "double dissociation in the population geometry"
  claim, because the congruency half is missing.
- **Recommendation: supplement, switch half only, after two checks.**
  (1) Trial counts per cell in the low-incProp, high-switchProp block, and
  whether behavioural switch costs are smallest there. (2) A label-shuffle
  null for own − other (shuffle switchProp within participant, cell and
  incProp). Today only bootstrap CIs exist, and the per-window marks are
  uncorrected. Do not put it in the main text.

### Oddities

- The low-incProp, high-switchProp block has a near-zero switch separation in
  both frames (0.12 against 0.32–1.10), which implies an incProp × switchProp
  interaction on the switch separation. Unexplained.
- Stimulus-locked occipital has no reliable window in the per-window cosine
  test, yet the time-pooled subspace test finds one reproducible dimension per
  variable (θ₁ 77°, shared). Pooling 21 windows gives the subspace test more
  power than any single window.
- `rt_match10` / `rt_random10` (10–11 participants) and response-locked
  occipital disagree with each other on the block contrasts; not interpreted
  (trajectory signal fractions unreadable; `coding_axes.md` §11.8).

### Not documented here

- `dec_a0e0_*` 58738829–58738834: TIMEOUT (2026-10-15 to 10-19 starts), not
  inspected.
- Submitted 2026-10-22 13:15–13:23, outside this batch: `fig5_top_*` 59288971–59288974 FAILED
  (13:15), not inspected. `scoresel_sel1` 59288978 COMPLETED. `pwr_a0e0_*`
  59288979–59289022 CANCELLED, resubmitted as 59289276–59289287 (running /
  pending). `dec_wmgroups_*` 59289268–59289269 running.
- Interactive: 58782513, 59145395, 59279561 (Jupyter).

### Proposed `paper_draft.md` edits (not applied)

1. **§1.5 Supplement, new row:** "Block-split adaptation along the coding
   axes ([`coding_axes.md`](coding_axes.md) §12) | The switch separation
   changes with switch proportion and not incongruent proportion (own − other
   +0.80 [0.31, 1.47]; survives `remove_mean` and RT adjustment); congruency
   shows no specific change; also in occipital | Pending the
   low-incProp/high-switchProp check and a shuffle null."
2. **§3.4, after the Test 1 sentence (only if the checks pass):** "> Projected
   onto the population switch axis, the switch separation was larger in
   mostly-repeat than mostly-switch blocks and did not depend on incongruent
   proportion (Supplementary **[S?]**); the corresponding effect for
   congruency was not specific."

### Downloads

Manifest: `/hpc/home/jz421/download_manifests/2026-10-22.txt` (310 files,
53 MB: figures, csv, json and null npz files of the twelve folders). Left out:
the twelve `per_split_windows.csv` tables (1.8 GB together), which are
unchanged from the earlier runs and can be regenerated.

```bash
rsync -avz --files-from=:/hpc/home/jz421/download_manifests/2026-10-22.txt \
  jz421@dcc-login.oit.duke.edu:/hpc/group/coganlab/jz421/GlobalLocal/dcc_scripts/ \
  ~/GlobalLocal_results/
```

---

## 2026-10-16: coding axes, response-locked

Drafted by Claude; not yet reviewed.

Jobs: `coding_axes_real` 58783103–58783108 (6), all COMPLETED, exit 0, in
17–58 min. Owning doc: [`coding_axes.md`](coding_axes.md) §11. The controls
figure (`coding_axes_controls.png` / `.csv`) was made the same day from these
six runs.

### Short version

1. **The codes and their shared part are present before the response,
   strongest 0.4–0.75 s before it, fading toward it, and gone after it.** All
   lPFC: shared from −0.875 to −0.06 s, alignment 0.59 [0.42, 0.83] (0.75–0.78
   at its peak); θ₁ 61° at 0.76 [0.70, 0.93] of its ceiling, as
   stimulus-locked.
2. **RT matching removes the codes in this frame too** (3 reliable windows
   against 8 in the random subset; neither variable has a reproducible
   dimension). `rt_adjust` again keeps the sharing (0.52).
3. **On the A4 response-locked reading table this is closest to the latency
   signature, but not cleanly**: sharing lasts to the last pre-response window,
   and the ramp's peak height differs by cell. Supports "tied to RT, present
   before the response", not "a timing artifact".
4. **Occipital: no reliable code at all** (83 electrodes, 14 participants), so
   no answer on lPFC specificity.

### coding_axes_real (response-locked): main, remove_mean, rt_adjust, rt_match10, rt_random10, occ

- **Status:** all six COMPLETED. `Response_-1.0to1.5sec_…_zmax_20` epochs,
  windows −1.0 to 1.5 s (37, 0 = response), trajectory axes −1.0–0, −1.0–−0.5
  and −0.5–0 s, all lPFC (398 / 22) or all occipital (83 / 14), seed 0, 200
  splits, 1000 × 20 shuffles, 2000 bootstraps, `K_MAX` 3. 58783106–08 started
  after today's block-separation edits and also wrote `block_*` files;
  58783103–05 did not. The cosine and subspace code was the same for all six
  (coding_axes.md §11.1).
- **Result:**
  - Main: 16 reliable windows (−0.875 to +0.06 s), cross 0.25 against a
    ceiling of 0.41, **alignment 0.59 [0.42, 0.83]**, shared −0.875 to
    −0.06 s, not one code −0.81 to −0.125 s and 0.0–0.06 s. Nothing reliable
    after +0.06 s. Subspace: k = 3 / 3 (capped), θ₁ 0.48 (61°) against 0.64,
    **0.76 [0.70, 0.93]**, shared, not one code; alignment index 0.56
    [0.50, 0.85] (C → S), 0.58 [0.47, 0.91] (S → C). At k = 1, θ₁ 0.735 against
    0.72 stimulus-locked. Trajectories (−1.0–0 s axes): signal fraction 0.44
    [0.33, 0.59]; cos(c, s) 0.37 for early-half axes vs 0.30 late; switch
    moves along the congruency axis by 52–76 % as much as congruency does.
  - `remove_mean`: 0.45 [0.25, 0.67], shared −0.875 to −0.06 s; θ₁ 0.74
    [0.67, 0.89].
  - `rt_adjust`: 0.52 [0.30, 0.80], shared −0.75 to −0.25 s, ceilings about
    halved; θ₁ 0.79 [0.72, 1.00], shared.
  - `rt_match10` / `rt_random10` (seed 0): RT gaps −0.35 / −0.38 ms after
    matching (p = 0.86), 170 / 182 ms kept in the random subset; 47 % of
    trials each. Matched: 3 reliable windows, ceiling 0.14, k = 0 / 0.
    Random: 8 windows, ceiling 0.24, alignment 0.36 [−0.04, 0.93], shared
    −0.75 to −0.375 s; θ₁ 0.51, not shared at the primary k = 2.
  - Occipital: 0 reliable windows, k = 0 / 0.
  - Descriptive, computed for this entry from existing outputs: where the codes
    are shared, each code's electrode pattern has a cosine of 0.55–0.68 with
    the within-cell HG-on-RT slope pattern, in both frames (no null).
- **Interpretation:** Response locking does not make the codes vanish. It
  makes them cleaner and puts them, with their sharing, in the second before
  the response, fading as the response approaches. That is the latency
  signature's shape (A4 table, [`decoding.md`](decoding.md) §13.4): at a fixed
  time before the response the slow cells, above all incongruent-switch, sit
  higher on a common ramp. Matching removing the codes again, and the
  shared pattern resembling the within-cell RT pattern, point the same way.
  Two things keep me from calling it a pure timing shift. The sharing
  persists to the last pre-response window. And the ramp peaks highest in
  the slowest cell, which a shifted fixed waveform would not do and activity
  growing with time on task would. The regression/matching disagreement
  survives response locking, so it more likely lies in how the two controls
  work than in stimulus alignment. Random-subset seed 0 is again the weak
  draw, so match vs random on the *sharing* can't be read from one seed.
  Settling checks: response-locked RT seeds 1–4; a latency-only model run
  through the same job; a split-half RT-axis test with a null
  ([`coding_axes.md`](coding_axes.md) §11.7).
- **Effect on the paper's story:** **Supports** the "tied to RT" clause of F5
  d–e and **adds** "present before the response"
  ([`paper_draft.md`](paper_draft.md) §1.1 last clause, §1.4 F5 "What would
  change it", §3.4 last bracket, §4 "Base-effect codes" bracket). The geometry
  numbers (θ₁ about 0.75 of its ceiling) are unchanged, so "partly aligned"
  stands. Note that the two pre-written decision rules disagree: paper_draft
  §1.4 reads codes that persist before the response as "present before the
  response", while decoding.md §13.4 reads sharing that sits early and fades
  as latency. The data meet both descriptions, so the wording below uses both.
  No regional claim (occipital has no code).
- **Recommendation:** **Supplement (S5)** for the response-locked figures:
  `coding_axes_controls.png` plus the main run's `coding_axis_cosines.png`.
  Add **one main-text sentence** in §3.4 beside d–e. Keep d–e
  stimulus-locked. **Rerun first** before any sentence comparing matched with
  random subsets in response time: seeds 1–4 (8 jobs, ~50 min each, 8 cores /
  64 GB). The occipital result cannot be reported as a region control; a
  stimulus-locked occipital run is still missing.

### Oddities

- `block_separations*` / `block_*` exist only in the `rt_match10`,
  `rt_random10` and `occ` folders: their jobs started after the
  block-separation code was saved (09:12–09:15). Not interpreted; those runs'
  trajectories are unreadable (10–11 participants under the subsets).
- Every log has "Mean of empty slice" warnings from
  `stability_flexibility_segregation_dcc.py:181`, as in the stimulus-locked
  runs (21–22 per log there). Not a failure.
- In the `rt_match10` and `occ` runs the raw plane fraction sits below its own
  bootstrap CI (0.035 vs [0.037, 0.116]; 0.070 vs [0.073, 0.208]). That is a
  small-sample bias of the bootstrap in unreadable runs.
- `subspace_summary.json` and `summary.json` report `seed` 3 / 5. These are
  the derived bootstrap seeds; the run seed is 0 (`run_config.json`).

### Not documented here

- 58783375 (`coding_axes_real`, COMPLETED 09:54): a stimulus-locked all-lPFC
  (`ROIS=lpfc`) `rt_adjust` rerun, not in this request.
- Still running or pending: `dec_a0e0_*_feat-channels` 58738829–58738830
  (running), 58738831–58738834 (pending, `AssocGrpMemLimit`).
- Finished on 2026-10-15/16 but not written up yet: `pwr_a0e0_*`
  58739128–58739143, `dec_scoresel_*` 58739251–58739254, `dec_wmgroups_*`
  58739922–23, 58739928–29, 58757457–58, `sf_anatomy_a1_real` 58741204–07,
  58741689, 58741692, 58741779, 58741783 (FAILED, not inspected).
- Interactive and outside the repo: 58782513, 58752835 (Jupyter); 58739111
  (`svd_debug`, `claude_debug/`).

### Proposed `paper_draft.md` edits (not applied)

1. **§1.1, the candidate sentence's bracket** "[, tied to RT: the
   response-locked run decides this clause (§1.7)]" →
   ", tied to RT and present before the response".
2. **§1.2 "What changed", new row:** "**Response-locked coding axes**
   (2026-10-16; [`coding_axes.md`](coding_axes.md) §11) | The codes and their
   sharing sit in the second before the response (shared −0.875 to −0.06 s,
   alignment 0.59 [0.42, 0.83]; θ₁ 0.76 [0.70, 0.93] of its ceiling), fade
   toward it and are gone after it; RT matching again removes them (seed 0).
   Closest to the latency signature, not cleanly. 'Tied to RT, present before
   the response'; not 'response-related'. Occipital: no reliable code."
3. **§3.4, replacing "[Response-locked result, once run (§1.7).]":** "> Aligned
   to the response instead, both codes and their alignment were present
   before the response, strongest 0.4–0.75 s before it (alignment 0.59
   [0.42, 0.83] over the reliable windows; shared from 0.88 to 0.06 s before
   the response), and absent after it; RT matching again removed the codes
   (Supplementary **[S5]**)."
4. **§4 "Base-effect codes", replacing "[After the response-locked run: whether
   they persist before the response.]":** "> They were present in the second
   before the response and faded as it approached, the pattern expected if
   slower trials sit further along a common ramp of activity; whether that is
   response timing or a process that takes longer on slow trials, these data
   do not say."
5. **§1.4 F5, "What would change it", response-locked bullet, append:** "Run
   2026-10-16: the codes persist before the response and fade toward it, and
   matching still removes them; the clause becomes 'tied to RT, present before
   the response' ([`coding_axes.md`](coding_axes.md) §11.7)."
6. **§1.5 S5 row, append:** "the response-locked controls figure and main
   cosine panel (coding_axes.md §11)". Status cell: "response-locked run
   2026-10-16 (seed 0); response-locked RT seeds 1–4 and a stimulus-locked
   occipital run still to do".
7. **§1.7 checklist:** tick "Response-locked coding-axes run" (the x labels
   now read "s from response"). Under "Occipital coding axes", note that the
   response-locked occipital run has no reliable code and a stimulus-locked
   one is still missing. Add "[ ] Response-locked `rt_match10`/`rt_random10`,
   `SEED=1..4`".

### Downloads

Manifest: `/hpc/home/jz421/download_manifests/2026-10-16.txt` (139 files,
~46 MB: figures, csv, json and null npz files of the six folders, plus the
controls figure and table). Left out: the six `per_split_windows.csv` tables (420–423 MB each for
lPFC, 88 MB for occipital). They can be regenerated and are only needed to
recompute the cosines.

---

## 2026-10-15 (afternoon and evening): coding-axes RT seeds, subspace test, trajectories

Drafted by Claude; not yet reviewed.

Jobs: `coding_axes_real` 58740222–58740241 (20), 58741497–58741498 (2),
58758317–58758318 (2), 58759949 (1), all COMPLETED in 14–39 min. Owning doc:
[`coding_axes.md`](coding_axes.md) §10.3–10.8.

### For the PI meeting (2026-10-16): what changed since the morning entry

1. **The subspace test confirms "partly shared" over the whole trial.** In all
   lPFC the first principal angle between the congruency and switch subspaces
   is 63°, at 0.74 [0.66, 0.93] of its ceiling. It is shared (p = 0.001 against
   both shuffles) and not one code. Each code is essentially one electrode
   pattern, and the shared part is a single direction.
2. **The trajectories show it directly.** On held-out trials, switch moves
   along the congruency axis by about 60 % as much as congruency does. The c–s
   plane holds about half the reproducible condition-dependent signal (0.52;
   0.69 in sig lPFC).
3. **RT matching removing the codes holds over five seeds, and it is not the
   halved sample.** Matched: 1–6 reliable windows, ceilings 0.10–0.16. Random
   subsets of the same size: 9–12 windows, ceilings 0.22–0.28, sharing kept
   (median alignment 0.79). The morning's weak random subset (0.36) was the
   seed-0 draw. This replaces item 3 of the morning entry.

Question to raise: given item 3, should the late shared component (and the
late codes generally) be framed as RT/response-related, with a response-locked
run as the next step?

### coding_axes_real: RT seeds, subspace test, trajectories

- **Status:** RT matching and random subsets at seeds 1–4 and at 5 bins, for
  all and sig lPFC (58740222–41). Main all and sig reruns with the subspace
  test and trajectories (58741497–98). Seed-0 `rt_match10`/`rt_random10` all
  lPFC rerun with the current code (58758317–18; cosine numbers identical to
  the morning runs). `remove_mean` all lPFC rerun the same way (58759949).
- **Result:**
  - Subspace test. All lPFC: k = 3 (congruency) / 2 (switch), primary k = 2,
    θ₁ 0.45 (63°) against ceiling 0.61, normalized 0.74 [0.66, 0.93];
    alignment index 0.58 [0.46, 0.89] (C → S) and 0.54 (S → C). Sig lPFC:
    primary k = 1, θ₁ 59°, 0.69 [0.57, 0.86]. Dimension 1 carries 16–21 % of
    the held-out sum of squares; dimensions 2–3 about 1 % each. `remove_mean`
    (all lPFC): θ₁ 66°, 0.69 [0.51, 0.87] at k = 1, against 0.72 without it.
  - Trajectories: plane signal fraction 0.52 [0.40, 0.63] (all), 0.69 (sig).
    Axes from 0.1–0.5 s carry ≈1 %.
  - RT, all lPFC, 10 bins, five seeds: matched 1–6 reliable windows, one
    variable with k = 0 in every seed. Random 9–12 windows, alignment
    0.36–0.88 (median 0.79), θ₁ shared in 4 of 5 seeds (not seed 0). Sig lPFC is the same picture. Matching removed the RT gaps in
    every seed (≤ 2 ms left).
- **Interpretation:** The geometry claim is now solid in the unmatched data:
  one shared direction at about 0.7–0.75 of the noise ceiling, and the rest
  separate. The RT result is no longer a sampling worry. With RT equated
  across the four cells, the late congruency and switch mean-difference codes
  themselves mostly disappear, not only their shared part. It still disagrees
  with `rt_adjust` (sharing kept, 0.58) and with A4's matched decoders.
  Late stimulus-locked HG that lasts until the response would explain the
  pattern, but that is untested.
- **Effect on the paper's story:** **Supports** F5 d "partly shared, not a
  uniform rise", now with a trial-wide test and a picture
  ([`paper_draft.md`](paper_draft.md) §1.4 F5 d; §3.6). **Weakens** any
  process-specific reading of the late codes: the RT result now looks real.
  Plan §7's first row ("what they share is a common slowing component") is
  the closest wording, but the data say more than that.
- **Recommendation:** **Main text for the geometry** (F5 d: cosine panel plus
  the trajectory plane; subspace numbers in the text), **supplement for the
  RT seeds table**. Before writing the RT sentence: (1) a response-locked run;
  (2) trial counts per participant × block × condition in the matched
  subsets; (3) the occipital control and the controls figure, still not run.

---

## 2026-10-15

Drafted by Claude; not yet reviewed.

Jobs: everything submitted by jz421 on 2026-10-15 (`sacct -u jz421 -X -S
2026-10-15T00:00`). This entry covers the families that had finished; the rest
are listed under "Still outstanding".

### For the PI meeting (2026-10-16): the short version

1. **Task-significant electrodes carry more of each base effect than the
   others.** At a matched electrode count, sig electrodes decode congruency and
   switch type better than nonsig ones in lPFC and DLPFC (by 0.17–0.24
   accuracy, p = 0.001 in all four). Nonsig electrodes still decode well above
   chance (0.58–0.67). Keeping all lPFC as the anatomy set is still defensible,
   but we can't argue that the extra electrodes are as informative as the sig
   ones.
2. **The congruency and switch coding axes are partly shared, late in the
   trial, and not as a common shift.** All lPFC: the cross cosine beats the
   shuffle null from 0.56 s on, at about 0.7 of the noise ceiling (alignment
   0.69 [0.57, 0.89]). It is unchanged by `remove_mean` (0.67). This is the same
   picture as A4, now with a null and a ceiling.
3. **Open problem: RT matching removes the codes themselves**, not only the
   sharing: after matching, almost no window has a reliable congruency or
   switch axis, while the random-subset control keeps them. This is stronger
   than A4's RT result and the two disagree in kind. It needs seeds and a
   cell-count check before anyone draws a conclusion from it. *(Updated in the
   afternoon/evening entry above: five seeds confirm it, and the weak random
   subset was the seed-0 draw.)*
4. **Top-20 % score sets are built** (positive, negative, absolute; lPFC and
   DLPFC). The decoding on them is still queued. The LWPC/LWPS scores on 30 %
   of trials are close to noise level, so expect weak separation between sets.
5. **The channel-feature decoding (`dec_a0e0`) has not produced anything yet.**
   Three attempts failed (SVD non-convergence, then two rounds of OOM at
   225 GB); the 500 GB rerun is running.

Questions to raise: Is the RT-matching loss of the codes a reason to frame the
late shared component as RT/response-related (the A4 reading), and should we
add a response-locked version? Is "sig carries more per electrode" worth a
supplement panel, or one Methods sentence?

### dec_wmgroups: window-mean decoding in sig, nonsig and all electrodes

Owning doc: [`decoding.md` › 2026-10-13 analyses](decoding.md#the-2026-10-13-decoding-analyses-long-version) §2.6
(pointer in [`decoding.md`](decoding.md) §3.6).

- **Status:** 2 jobs, both COMPLETED (58726163 congruency, 2 h 03 min;
  58726164 switch type, 3 h 12 min). ROIs lPFC and DLPFC, 0–1.5 s means, 20
  bootstraps, 1000 membership permutations, seed 42.
- **Result:** At matched count (lPFC 171, DLPFC 121 electrodes per group),
  sig > all > nonsig in every case. lPFC congruency 0.86 / 0.79 / 0.67, switch
  type 0.83 / 0.76 / 0.66; DLPFC congruency 0.82 / 0.74 / 0.64, switch type
  0.81 / 0.70 / 0.58 (chance 0.50). All 12 pairwise differences have Holm
  p ≤ 0.004; sig − nonsig is 0.17–0.24 against a null range of about ±0.09.
- **Interpretation:** Per electrode, task-significant electrodes carry more of
  each base effect. Nonsig electrodes are not empty. The analysis was meant to
  test "nonsig decodes at least as well as sig", which would justify using all
  electrodes on data grounds; that reading is ruled out.
- **Effect on the paper's story:** Neither supports nor weakens a Results claim
  directly. It bears on the electrode-set choice in F5
  ([`paper_draft.md`](paper_draft.md) §1.4 F5, and §2.5 Methods). All lPFC was
  pre-specified as primary and stays so, but the stated reason can't be that
  nonsig electrodes are equally informative. Covers the base effects only, not
  LWPC/LWPS.
- **Recommendation:** **Supplement** (one bar panel, e.g. in S-N4) plus one
  Methods sentence. Not main text: it is a design justification, not a
  finding about adaptation.

### sbatch_score_electrode_selection: top / negative / absolute 20 % sets

Owning doc: [`decoding.md` › 2026-10-13 analyses](decoding.md#the-2026-10-13-decoding-analyses-long-version) §3.5
(pointer in [`decoding.md`](decoding.md) §3.7).

- **Status:** 3 jobs COMPLETED, ~10 min each (58726651 positive, 58726655
  negative, 58726659 absolute), `--rois lpfc,dlpfc`, 30 % selection, top 20 %,
  0–1.5 s, seed 0. This is step 1 only; the decoding on these sets
  (`dec_scoresel_*`) is still pending and no power-trace run was submitted.
- **Result:** 80-electrode sets in lPFC (of 398, 22 participants) and
  56-electrode sets in DLPFC (of 277), each drawing on 11–20 participants; one
  participant supplies up to 25 % of a positive set (41 % in the DLPFC
  negative `lwps` set). Positive LWPC ∩ LWPS overlap is 13 / 80 in lPFC,
  slightly under the 16 expected for independent sets; LWPC–LWPS r on the
  selection trials is 0.05 (lPFC) and 0.00 (DLPFC).
- **Interpretation:** The sets are built correctly. Positive and negative sets
  are disjoint, and the absolute sets are the union of the two tails. The
  adaptation scores on 30 % of trials have a spread close to what sampling
  noise alone gives (a rough estimate, in the owning doc), so the `lwpc` and
  `lwps` sets will be partly chosen by noise and their held-out effects will
  shrink.
- **Effect on the paper's story:** None yet. Bears on the "does the top-LWPC
  set carry LWPC but not LWPS" question, which is not in
  [`paper_draft.md`](paper_draft.md) yet.
- **Recommendation:** **Exclude for now**: a selection step has no result of
  its own. Report the set sizes and participant counts with the step-2
  decoding when it finishes. Before reading step 2, compute each score's
  30 % vs 70 % reliability.

### coding_axes_real: congruency vs switch coding axes over time

Owning doc: [`coding_axes.md`](coding_axes.md) §10.

- **Status:** 11 jobs COMPLETED, 10–20 min each (58726994–58727165 and
  58727101): all lPFC main; DLPFC main; all lPFC with `remove_mean`,
  `rt_adjust`, `rt_match10`, `rt_random10`; task-significant lPFC main plus the
  same four controls. Not run: occipital control, controls figure.
- **Result:** All lPFC (398 electrodes, 22 participants): shared from 0.56 to
  1.38 s, cross 0.27 vs ceiling 0.37, alignment **0.69 [0.57, 0.89]**, "not
  one code" at 0.50 and 0.81–1.00 s. DLPFC 0.66 [0.52, 0.85]; sig 0.61
  [0.48, 0.78]. `remove_mean` 0.67; `rt_adjust` 0.58 [0.37, 0.96]. RT matching:
  1 (all) and 0 (sig) reliable windows, so the codes are gone; the random
  subset keeps 9–11 reliable windows, with alignment 0.36 and sharing only
  after 1.06 s.
- **Interpretation:** The two codes are partly shared after ~0.55 s, as the
  plan and A4 predicted, and the sharing is a pattern rather than a shift
  common to all electrodes. Nothing can be said about the early period: no
  window before 0.5 s has a reliable mean-difference code in the main run, so
  "separable early" is untested here. The RT-matching result means the
  congruency and switch mean differences in HG largely disappear when RT is
  equated across the four cells. Taken at face value, the late codes, shared or
  not, are mostly RT-linked. Because the single random-subset draw also moves
  the result a lot, and A4's matched decoders still decoded, I'm not confident
  in this reading yet.
- **Effect on the paper's story:** **Supports** the F5 panel-d claim "partly
  shared, emerging late, not a uniform rise"
  ([`paper_draft.md`](paper_draft.md) §1.4 F5 d; §3.6), and gives the plan's
  geometry figure its first number. **Weakens** any reading of the late shared
  component as process-specific. It also puts at risk the separate (non-shared)
  part being cognitive rather than RT, if the matching result holds. Does not
  support "separable early".
- **Recommendation:** **Rerun first.** Needed before it goes into F5 d or
  S5: (1) `rt_match`/`rt_random` with 3–5 seeds; (2) per-participant ×
  block × condition trial counts in the matched subset; (3) the occipital run;
  (4) `plot_coding_axes_controls.py`. If the main result holds and the RT
  question is settled, the main all-lPFC panel can sit beside A4 in F5 d as
  the null-and-ceiling version of the same claim.

### Failures

| Family | Jobs | Cause | Resubmitted? |
|---|---|---|---|
| `dec_a0e0_*_feat-channels` (channel-feature decoding, no ANOVA table, 6 conditions), attempt 1 | 58724122–58724126 FAILED; 58724121 CANCELLED | `LinAlgError: SVD did not converge` in the decoder fit for the pooled shuffle null (loky worker), after 17–30 min | Yes, see below |
| same, attempt 2 (DLPFC) | 58725544–58725549 | OUT_OF_MEMORY at 225 GB, right after loading (~20 GB RSS) in the first PCA fit, or while building the visualization debug arrays | Yes |
| same, attempt 3 (DLPFC + lPFC) | 58725697–58725702 | OUT_OF_MEMORY at 225 GB while building the first bootstrap's / visualization arrays | Yes: **58738829–58738834** (500 GB, 50 CPUs), running/pending, **outstanding**. Whether the SVD failure recurs is unknown: attempts 2–3 never reached that step |
| `sf_anatomy_a1_real` (A3/N4 anatomy; sig lPFC, sig DLPFC, all DLPFC, all lPFC) | 58726853, 58726855, 58726860, 58726861 | **Not an analysis failure.** Each log ends with "✓ Analysis completed successfully!" and the figures and tables were written. The job's exit code 1 comes from `xvfb-run` cleanup: its own Xvfb server had already exited, so `kill $XVFBPID` failed under `set -e` and `xvfb-run` returned 1 instead of Python's 0. All four jobs ran at once on the same node (dcc-coganlab-gpu-ferc-s-aa32-29) and all report display `:99`, so a display-number collision is the likely reason the Xvfb servers died early (not verified). The two sig runs also skipped the §19 RT-adjusted follow-up (`RT_LONG_DF_CSV not found`). | No. The outputs were not reviewed in this entry; check the brain renders are not blank before using them |

Owning doc for the `dec_a0e0` failures:
[`decoding.md` › 2026-10-13 analyses](decoding.md#the-2026-10-13-decoding-analyses-long-version) §1.7.

### Still outstanding (not documented)

- `dec_a0e0_*_feat-channels` rerun: 58738829–58738834 (2 running, 4 pending).
- `pwr_a0e0_*` power traces: 58739128–58739143 (2 running, 14 pending).
- `dec_scoresel_*` decoding on the score sets: 58739251–58739254 (pending).

Not documented on purpose: 58721702 (Jupyter session), 58739111 (`svd_debug`,
outside the repo in `claude_debug/`). Also not covered here: the cancelled
`dec_scoresel_*` attempts 58739124–58739127 and 58739210–58739213 (cancelled
before starting, superseded by 58739251–54).

### Proposed `paper_draft.md` edits (not applied)

1. **§1.2 "What changed", new row:** "**Coding axes run** (2026-10-15;
   [`coding_axes.md`](coding_axes.md) §10) | F5 d: the congruency and switch
   coding axes are partly shared from +0.56 s (alignment 0.69 [0.57, 0.89] of
   the split-half ceiling, all lPFC), unchanged by `remove_mean` (0.67). Agrees
   with A4. No reliable code before 0.5 s, so it says nothing about early
   separation. RT matching removes the codes themselves; needs seeds before
   any claim."
2. **§1.4 F5, panel d, "Key numbers" cell, append:** "coding-axes alignment
   0.69 [0.57, 0.89], shared 0.56–1.38 s (coding_axes.md §10)". **Status cell,
   append:** "coding axes run 2026-10-15; RT-matching seeds and occipital
   pending".
3. **§3.6, after the `remove_mean` sentence, a candidate sentence (once the
   seeds are in):** "> The per-electrode coding axes gave the same picture
   with a split-half ceiling and a label-shuffle null: the congruency and
   switch-type axes were aligned beyond chance from +0.56 s, at 0.69 (95 % CI
   0.57–0.89) of the ceiling, and not fully (the CI excluded 1 at 0.81–1.00 s).
   Removing each participant's mean activity left this unchanged (0.67)."
4. **§2.5 Methods (electrode set), one sentence:** "At a matched electrode
   count, task-significant electrodes decoded congruency and switch type
   better than the remaining electrodes (window-mean decoding, 0–1.5 s;
   accuracy difference 0.17–0.24 in lPFC and DLPFC, membership-permutation
   p = 0.001), although the remaining electrodes also decoded both above chance
   (0.58–0.67); we nonetheless analyze all lPFC electrodes, as specified
   before analysis."
5. **§1.5 Supplement, S-N4 row, append:** "the sig / nonsig / all window-mean
   decoding bars (decoding.md › 2026-10-13 analyses §2.6)".

### Downloads

Manifest: `/hpc/home/jz421/download_manifests/2026-10-15.txt` (95 files,
~16 MB: the window-mean-group and score-selection outputs, and every
coding-axes figure, csv, json and null file). Left out: the eleven
`per_split_windows.csv` tables of the coding-axes runs (100–240 MB each; five
are over 200 MB). They can be regenerated and are only needed to recompute
the cosines.
