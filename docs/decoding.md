# Decoding and cross-decoding: how to run them and how to read them

The run-and-read guides for every decoding job, in seven self-contained parts.

| Part | What it covers | Was |
|---|---|---|
| [Decoding job](#decoding-job) | The ordinary time-resolved decoding job: choosing the electrodes, what is decoded per condition set, every output, and how to read the true-vs-shuffle and block-comparison figures | `decoding.md` |
| [A4 cross-decoding](#a4-cross-decoding) | Train on congruency, test on switch type (and the reverse): the `anova` / `csv` / `power_traces` / `none` electrode definitions, every knob, the outputs, the task-transfer positive controls, and the control battery with its 2026-10-01 results (§13.8) | `a4_cross_decoding.md` |
| [N3b block transfer](#n3b-block-transfer) | Train in one kind of block, test in another: the design choices, what was built, and how to run it | `n3b_block_transfer.md` |
| [Cross-decoding controls](#cross-decoding-controls) | What to run, in what order, when a transfer comes back uninformative, and what each outcome lets you say | `cross_decoding_controls.md` |
| [RT matching](#rt-matching) | The standalone util that subsamples trials to equal RT distributions, its random-subset control, and how to plug it into any analysis | new |
| [Overall-activity control](#overall-activity-control) | Is a decode or transfer carried by a uniform rise in activity or by the pattern across electrodes: `remove_mean` / `mean_only`, how to read them, and their limits | new |
| [2026-10-13 decoding analyses, long version](#the-2026-10-13-decoding-analyses-long-version) | Channels as features, window-mean decoding in sig / non-sig / all electrodes with the electrode-count curves, and the top-20 % score sets on held-out trials: commands, code and statistics | `new_analyses_walkthrough.md` §0–§3, §6 |

A4 and N3b are two modes of the same job
(`dcc_scripts/decoding/stability_flexibility_cross_decoding_dcc.py`). The
ordinary job shares the decoder with them, but not the statistics.

Each part keeps its own section numbers. A bare § inside a part refers to that
part's own sections.

Why the jobs are built the way they are: [`analysis_guide.md`](analysis_guide.md)
§7 (the decoder), §17 (A4) and §21 (the circularity controls). Where the results
sit in the paper: [`analysis_plans.md`](analysis_plans.md).

---

## Decoding job

*Decoding — the time-resolved decoding job: how to run it and how to read it*

**What this document is.** A standalone walkthrough of the ordinary decoding job
(`submit_specific_conditions_decoding_dcc.sh` → `run_decoding_dcc.py` →
`decoding_dcc.py`): what it decodes, the ways to choose the electrodes it decodes
from (no table, a saved A1 table, an ANOVA on held-out trials, and the other
launchers), every parameter that changes the answer, the exact commands, every
file it writes, and how to read them.

It is the run-and-read companion to [`analysis_guide.md`](analysis_guide.md) §7
(the module layout and the `Decoder` class) and §21 (the circularity controls, in
depth). For training on one contrast and testing on another, see
[A4 cross-decoding](#a4-cross-decoding); that job shares the decoder but
not the statistics described here.

If you read only one section, read [§3 Choosing the electrodes](#3-choosing-the-electrodes):
the shipped submit script decodes from a saved ANOVA table by default, and turning
that off needs a file edit.

---

### 0. The short version

```bash
cd dcc_scripts/decoding
export EPOCHS_ROOT_FILE=Stimulus_-1.0to1.5sec_decFactor_8_outliers_10_drop_and_nan_thresh_perc_5.0_70.0-150.0_Hz_padLength_1.5s_filterbank_hilbert_stat_func_ttest_zmax_20

# 1. decode in each population of a saved A1 table (the shipped default:
#    both / congruency_only / switch_type_only x congruency / switch type = 6 jobs)
bash submit_specific_conditions_decoding_dcc.sh

# 2. one population, other condition sets
ANOVA_LABEL_EFFECT=both \
CONDITIONS="stimulus_lwpc_block_balanced_conditions stimulus_lwps_block_balanced_conditions" \
    bash submit_specific_conditions_decoding_dcc.sh

# 3. no table: every task-significant lPFC electrode.
#    First set ANOVA_LABELS_CSVS=("") in submit_specific_conditions_decoding_dcc.sh (§3.1)
CONDITIONS="stimulus_lwpc_block_balanced_conditions" bash submit_specific_conditions_decoding_dcc.sh

# 4. electrodes defined by the windowed ANOVA on 30% of trials, decoded on the other 70%
bash submit_decoding_with_anova_electrode_selection_dcc.sh
```

The results land in `dcc_scripts/decoding/figs/<EPOCHS_ROOT_FILE>/...` (§6). The
figures to look at are `true_v_shfle_<comparison>` (is the contrast decodable?)
and, for condition sets that have one, the context comparison (is it more
decodable in one block type than the other?).

---

### 1. Where the code lives

| Role | File |
|---|---|
| **Job submitter** (one job per condition set × table × population) | `dcc_scripts/decoding/submit_specific_conditions_decoding_dcc.sh` |
| Other launchers, same job | `submit_decoding_with_anova_electrode_selection_dcc.sh`, `submit_decoding_with_electrode_definition_split_dcc.sh`, `submit_decoding_with_coupling_electrode_sets_dcc.sh`, `submit_loo_decoding_dcc.sh` |
| **Cluster wrapper** (5 cores, 225 GB, 48 h) | `dcc_scripts/decoding/sbatch_decoding_dcc.sh` |
| **The knobs**: Python constants, plus a few environment variables | `dcc_scripts/decoding/run_decoding_dcc.py` |
| **The job**: load → electrodes → bootstraps → stats → figures → pickle | `dcc_scripts/decoding/decoding_dcc.py` (`main`, `run_decoding_for_one_electrode_set`) |
| **What gets decoded** for each condition set | `src/analysis/config/condition_registry.py` (`comparisons`, `pooled_shuffle`, `context_comparison`) |
| One bootstrap: pseudo-trials → decode → accuracies | `src/analysis/decoding/process_bootstrap.py` |
| Sliding-window decode per ROI | `src/analysis/decoding/roi_confusion.py` (`get_confusion_matrices_for_rois_time_window_decoding_jim`) |
| Pooling across bootstraps, the percentile cluster test | `src/analysis/decoding/accuracy_stats.py` (`compute_pooled_bootstrap_statistics`) |
| The two-condition comparison (e.g. LWPC) | `src/analysis/decoding/context_comparison.py` (`run_context_comparison_analysis`) |
| Its block-permutation test (§2.5) | `src/analysis/decoding/block_permutation.py`; job side `dcc_scripts/decoding/block_permutation_dcc.py`, launcher `submit_block_permutation_dcc.sh` |
| Saved-table selection | `src/analysis/utils/anova_label_selection.py` |
| Re-plotting from the saved pickle | `src/analysis/decoding/plots/replot.py` (`replot_master_results`, `replot_all`) |

#### The call path

```
submit_specific_conditions_decoding_dcc.sh    loops tables x populations x CONDITIONS
 └ sbatch_decoding_dcc.sh
    └ run_decoding_dcc.py                      constants + env vars -> args, SAVE_DIR
       └ decoding_dcc.main(args)
          ├ create_subjects_mne_objects_dict   HG epochs per subject x condition (correct trials)
          ├ electrodes: ROI x (sig | all), filtered against what survived epoching
          ├ optional: saved-table filter (csv), held-out split, ANOVA sets, coupling sets
          └ run_decoding_for_one_electrode_set   (once, or once per electrode set)
             ├ joblib over BOOTSTRAPS: process_bootstrap
             │   ├ pseudo-trials: per electrode, drop NaN trials, subsample to the ROI's
             │   │  minimum trial count per condition
             │   ├ time-averaged confusion matrix per comparison
             │   ├ sliding-window decode per comparison: true + shuffle
             │   └ pooled shuffle null (registry 'pooled_shuffle')
             ├ time-averaged confusion matrices, summed over bootstraps
             ├ compute_pooled_bootstrap_statistics: true vs shuffle, percentile clusters
             ├ true_v_shfle_<comparison> figures, CM-trace figures
             ├ context comparison (registry 'context_comparison'): two traces, paired
             │  cluster tests both ways, difference figure
             └ <timestamp>_MASTER_RESULTS_<params>_<condition>.pkl
```

---

### 2. What the job computes

#### 2.1 What is decoded

`CONDITION_NAME` (one per job; the submit script's `CONDITIONS` list) names an
entry of `condition_registry.py`. That entry says which conditions to load and
what to decode:

- **`comparisons`** — one decode each. A comparison is a list of classes, each a
  list of condition-name substrings; e.g. `i_vs_c_at_inc25` is
  `[['Stimulus_i_MC_MR', 'Stimulus_i_MC_MS'], ['Stimulus_c_MC_MR', 'Stimulus_c_MC_MS']]`.
- **`pooled_shuffle`** — an extra shuffle-only decode that pools the classes over
  the block levels, used as the null in the context figure.
- **`context_comparison`** — which two comparisons to set against each other
  (e.g. congruency in 25%- vs 75%-incongruent blocks), with colours and labels.

The condition sets you will use most:

| `CONDITION_NAME` | Comparisons | Context comparison |
|---|---|---|
| `stimulus_congruency_conditions` | `congruency` (c vs i, all trials) | – |
| `stimulus_switch_type_conditions` | `switchType` (r vs s, all trials) | – |
| `stimulus_lwpc_block_balanced_conditions` | `i_vs_c_at_inc25`, `i_vs_c_at_inc75` | `LWPC_block_balanced` |
| `stimulus_lwps_block_balanced_conditions` | `s_vs_r_at_sw25`, `s_vs_r_at_sw75` | `LWPS_block_balanced` |
| `stimulus_congruency_by_switch_prop_block_balanced_conditions` | `i_vs_c_at_sw25`, `i_vs_c_at_sw75` | `congruency_by_switch_prop_block_balanced` |
| `stimulus_switch_type_by_inc_prop_block_balanced_conditions` | `s_vs_r_at_inc25`, `s_vs_r_at_inc75` | `switch_type_by_inc_prop_block_balanced` |
| `stimulus_lwpc_conditions` / `stimulus_lwps_conditions` | six pairs of `c25`/`c75`/`i25`/`i75` (or `s`/`r`) cells | `LWPC` / `LWPS` |
| `stimulus_task_by_congruency_conditions` / `_by_switch_type_` | task within congruent / incongruent (repeat / switch) trials, and the reverse | `task_by_congruency` / `task_by_switch_type` |
| `stimulus_block_pairwise_conditions` / `stimulus_block_multiclass_conditions` | block A–D pairwise / 4-class | – |

**Use the `_block_balanced` sets for the within-block contrasts.** Each of their
classes is the union of two physical block types, and each block type is
subsampled to the smaller one before they are pooled (`balance_strata=True`), so a
tonic block difference cannot ride into the contrast. The 4-cell sets
(`stimulus_lwpc_conditions` etc.) pool raw BIDS events, so the two classes come
from a 3:1 vs 1:3 mix of block types.

> **Gotcha: `stimulus_experiment_conditions` and `stimulus_main_effect_conditions`
> have no `comparisons`.** They exist for A4 and the ANOVAs. Submitted here, the
> job loads everything and decodes nothing.

#### 2.2 One bootstrap

Each of `BOOTSTRAPS` (5) samples, in parallel:

1. **Pseudo-trials.** For every electrode, trials with NaNs are dropped; the
   minimum remaining trial count per condition across the ROI's electrodes is
   found; and every electrode is independently subsampled to that count. Trial *k*
   of electrode A and trial *k* of electrode B are therefore different physical
   trials, even in the same patient: the decoder sees no trial-level covariance
   between electrodes ([`analysis_guide.md`](analysis_guide.md) §7).
2. **Balance.** For each comparison, sub-conditions within a class are subsampled
   to equal size (`balance_strata`), then the classes are subsampled to equal size
   (`BALANCE_METHOD='subsample'`). Chance is 1 / number of classes: 0.5 for every
   set here except the 4-class block decode.
3. **Decode.** PCA keeping `EXPLAINED_VARIANCE` (0.90) → the classifier
   (`MODEL_CHOICE`, LDA), in windows of `WINDOW_SIZE` (64) samples every
   `STEP_SIZE` (16). `N_SPLITS` (5)-fold CV, `N_REPEATS` (5) times; the confusion
   matrices of the folds in a repeat are summed, giving one accuracy trace per
   repeat.
4. **Shuffle.** The same, with the training labels permuted and the model refit,
   `N_SHUFFLE_PERMS` (200) times: 200 null traces (50 before 2026-11-25).
5. **Pooled shuffle.** For condition sets with `pooled_shuffle`, a further 200 null
   traces on the classes pooled over block levels.
6. **Time-averaged confusion matrix** for each comparison (no windows).

#### 2.3 Statistics

With `UNIT_OF_ANALYSIS='repeat'`, the pooled samples per comparison × ROI are
`BOOTSTRAPS × N_REPEATS` = 25 true traces and `BOOTSTRAPS × N_SHUFFLE_PERMS` = 1000
shuffle traces, the paper's permutation count (250 before 2026-11-25).

- **True vs shuffle** (`compute_pooled_bootstrap_statistics`): a window is a
  candidate when the **mean** true accuracy exceeds the `PERCENTILE` (95th)
  percentile of the 1000 shuffle values at that window. Runs of consecutive
  candidate windows form clusters, and a cluster survives if it is longer than the
  `CLUSTER_PERCENTILE` (95th) percentile of the longest runs found when **each**
  of the 1000 shuffle traces is held out once and tested against the other 999.
  No random draws, so no seed; this is the same code as `coding_axes.shared_windows`
  and the block-permutation test. (Before 2026-11-25 it drew `N_CLUSTER_PERMS` (100)
  held-out traces at random with replacement, about 82 distinct ones; runs before
  then used that rule.) The surviving windows are the `> shuffle` bar on every figure.
- **Condition A vs condition B** (`run_context_comparison_analysis`): the 25 true
  traces of each comparison go into two one-tailed `time_perm_cluster` tests
  (A > B, then B > A), with `STAT_FUNC='ttest'`, `PERMUTATION_TYPE='independent'`,
  `P_THRESH_FOR_TIME_PERM_CLUSTER_STATS=0.025`, `P_CLUSTER=0.025` and
  `N_CLUSTER_PERMS` (100) permutations. **For the paper's LWPC and LWPS claims
  use the block-permutation test (§2.5) instead**; this one is kept on the
  battery's figures as a quick look.

> **What the samples are.** The 25 samples are CV repeats and bootstraps of the
> same trials, not subjects, so every p-value here is a within-dataset reliability
> check. For A vs B that is worse than conservative: the t-test treats the 25
> traces as independent, so its p-value shrinks as `N_REPEATS` or `BOOTSTRAPS`
> grows, with no new data. §2.5 replaces it. `submit_loo_decoding_dcc.sh` (§5.5)
> is the check that no single subject carries a result.

#### 2.4 What one sample is: `FEATURE_MODE`

By default a decoder sample is one (pseudo-)trial and its features are every
channel × time point in the window (`FEATURE_MODE=channels_x_time`). With
`FEATURE_MODE=channels`, each **trial at one time point** is a sample, with the
channels as the features:

- Inside each window, `(trials, channels, w)` becomes `(trials × w, channels)`,
  and each training label is repeated `w` times.
- The folds are still cut **by trial**, before that expansion, so all of a
  trial's time points sit on one side of the split. If the folds were cut
  over trial × time samples, neighbouring (autocorrelated) time points of one
  trial would fall in both train and test, and accuracy would be inflated.
- A test trial is scored by averaging its `w` time points' decision scores
  (a soft vote) and taking the best class. The confusion matrix therefore
  still counts trials, so the statistics in §2.3 and the figures are unchanged.
- The shuffle permutes labels per trial, before the expansion.
- The pseudo-trial caveat is the same as in §2.2. Electrodes from different
  patients come from different trials, but they are time-locked, so a
  (pseudo-trial, time point) vector is a pseudo-population state at that time.

The decoder then asks a different question: is there a **spatial pattern**
that separates the classes throughout the window? Differences in a response's
time course within the window no longer count. PCA (`EXPLAINED_VARIANCE`) runs
in channel space, with at most n_channels components.

```bash
FEATURE_MODE=channels CONDITIONS="stimulus_congruency_conditions" \
    bash submit_specific_conditions_decoding_dcc.sh
```

Or set `FEATURE_MODE` near the top of
`submit_specific_conditions_decoding_dcc.sh`; the environment value overrides
it. File and job names get `_feat-channels`. Needs a classifier with
`decision_function` (LDA, linear SVC).

`FEATURE_MODE` reaches the sliding-window decode and its pooled shuffle, so the
accuracy traces, their cluster test and the LWPC/LWPS context comparisons all
use channel features. The time-averaged confusion matrices still flatten
channels × time over the epoch, though their file names also get
`_feat-channels`. Jobs that build their own decoder (A4 cross-decoding, the
TFR-cluster job, §3.6) ignore it. Because PCA and LDA are linear, averaging a
trial's decision scores equals scoring its window-mean channel vector; the
mode differs from window-mean decoding in training, which fits single time
points. The code walk-through and the statistics are in
[2026-10-13 long version](#the-2026-10-13-decoding-analyses-long-version) §1.

**State-space trajectories in channel space.** With `FEATURE_MODE=channels` and
`RUN_VISUALIZATION_DEBUG = True` (a constant at line 138 of `run_decoding_dcc.py`,
with no environment variable: edit it in your clone and push), the visualisation
step also writes `channel_pca_3d_trajectory_<roi>` and
`..._condition_mean_removed` (`plots/trajectories.py`,
`channel_pca_trajectories`):

1. Each condition's mean is averaged in the decoding windows, giving one
   channel vector per condition and window.
2. PCA is fit on those vectors, so each PC is a pattern across channels.
3. Each condition's path is its window vectors projected onto the top PCs.

The older `pca_3d_trajectory` instead fits PCA on channels × time features,
where each PC is a whole spatiotemporal pattern. That is why its first PCs
explain little of the variance. It also takes its time axis from
`FIRST_TIME_POINT` (−1.5), which is 0.5 s off for the −1.0 s epochs; the
channel-space plot reads the times from the data. In high gamma, PC1 of the
plain version is mostly the response all conditions share. The
`condition_mean_removed` version subtracts that shared response first, so its
PCs describe how the conditions differ.

The trajectories are descriptive: the PCs and the projections come from the
same trials, with no cross-validation, and nothing in them is tested. With two
conditions the mean-removed paths are mirror images through the origin (the
two states are ±half their difference). The held-out version is §4 of the
[subspace trajectory plan](analysis_plans.md#subspace-trajectory-plan), which is
not built.

#### 2.5 Block-permutation test of the context comparison (2026-11-17)

**The question.** Is a contrast decoded better in one block type than the other,
e.g. congruency in the 25 %- vs the 75 %-incongruent blocks (LWPC), or switch
type in the 25 %- vs the 75 %-switch blocks (LWPS)? The paper claims both, in the
direction of the power traces (F4).

**Why not the §2.3 A-vs-B test.** Its 25 samples per block are CV repeats and
pseudo-trial draws of the same trials. A t-test across them gets more
significant the more of them are run. The window-mean group comparison (§3.6)
dropped that test for the same reason; this is the same fix applied to blocks.

**The null.** "The block a trial came from does not change how well the
contrast is decoded." For each permutation, in each participant, the block
label (`incongruent_proportion` for LWPC, `switch_proportion` for LWPS) is
shuffled among trials that share every other design factor (LWPC: congruency,
task sequence, switch proportion; LWPS: task sequence, congruency, incongruent
proportion). The column and strata are the registry's `block_permutation`
entry. Every condition keeps its trial count and its mix of the other factors.
Only which block a trial belongs to is random. The same shuffle applies to all
of a participant's electrodes, because the label belongs to the trial.

**The statistic.** Mean accuracy of the first comparison minus the second, per
window, averaged over `BOOTSTRAPS` (5) pseudo-trial draws × `N_REPEATS` (5) CV
repeats. This is the battery's own decode (`process_bootstrap` with
`shuffles=False`), with the same seeds. The real labels (permutation −1) go
through the same path, so they reproduce the figure's difference trace exactly,
and the observed and null statistics are computed identically.

**The test.** Two-sided, α = 0.05, with α/2 per tail. Each tail uses
`coding_axes.shared_windows`, the rule of every time-resolved test in the paper:
a window is a candidate where the observed difference passes the null's 97.5th
(or 2.5th) percentile, and a run of candidates counts when it is longer than the
97.5th percentile of the null draws' longest runs. Pointwise p doubles the
smaller tail. **The null need not be centred on zero.** The two blocks' decodes
differ in more than the label. For example, in the good set there are fewer
incongruent trials in the 25 %-incongruent blocks, so those blocks decode from
fewer pseudo-trials (24 vs 36 per class in job 60508450's dlpfc). The permutation keeps
those counts, so the null carries the same handicap and the test does not
mistake it for an effect.

**What it does not do.**
- The test is conditional on these electrodes and these trials. It removes the
  pseudo-replication but does not make the test participant-level. The
  leave-one-subject-out runs (§5.5) are still that check.
- Trials are shuffled one at a time, not as whole blocks. Anything that differs
  slowly between blocks, such as time on task or drift, counts as part of the
  effect. Permuting whole blocks would remove that, but each participant has
  only a few blocks per type, too few for a useful null.

**How to run it.**

```bash
cd dcc_scripts/decoding
bash submit_block_permutation_dcc.sh                       # LWPC and LWPS, 1000 permutations
CONDITIONS="stimulus_lwpc_block_balanced_conditions" BLOCK_PERM_N=2000 \
    bash submit_block_permutation_dcc.sh
BLOCK_PERM_COMBINE_ONLY=1 bash submit_block_permutation_dcc.sh   # redo the combine
```

Per condition set, the script submits an array of `BLOCK_PERM_N / BLOCK_PERM_COUNT`
tasks (default 1000 / 20 = 50, the paper's permutation count; 500 / 20 = 25 before
2026-11-25; 5 cores, 64 GB each). Task *k* decodes permutations
*k*·20 … *k*·20 + 19, and task 0 also decodes the real labels. A combine job
(`BLOCK_PERM_COMBINE=1`, 1 core, no epochs) waits for the array (`afterany`) and
writes the test. If a task failed, the combine still runs and reports the
missing permutations in `summary.json`; rerun those tasks with
`sbatch --array=<k> …`, then `BLOCK_PERM_COMBINE_ONLY=1`. The defaults are the
Figure 4 runs' settings: `ROIS=dlpfc,lpfc` (in that order, which sets the
pseudo-trial seeds), `ELECTRODES=sig`, the `good` subjects, and every decoding
constant in `run_decoding_dcc.py`. One permutation decodes 2 comparisons × 2
ROIs × 5 bootstraps × 5 repeats at 37 windows, with no shuffles. The 2026-11-17
smoke test (job 61972075: one task, the real labels plus one permutation) took
17 min including loading, and peaked at 31 GB. Its real-label trace matched
Figure 4's LWPC difference (job 60508450) to 7 × 10⁻⁸ in both ROIs.

**Outputs**, in
`figs/<EPOCHS>_subjects-good/block_permutation/<condition>_<sig|all>_elecs_<rois>_<B>bts_<S>splts_<R>rps_<feature mode>_seed<seed>/`:

| File | Contents |
|---|---|
| `chunk_<first>-<last>.npz` | one array task's difference traces (`ids`, `centres`, `diff_<roi>`: permutations × windows; id −1 is the real labels) |
| `params.json` | every setting the statistic depends on |
| `test_<roi>.csv` | per window: `time_s`, observed `difference`, the null's `null_lo` / `null_mid` / `null_hi` (2.5, 50, 97.5 %), pointwise `p`, `cluster` (+1 first > second, −1 second > first) |
| `clusters_<roi>.csv` | one row per cluster: direction, first and last window centre, windows, smallest pointwise p |
| `difference_<roi>.png`/`.pdf` | the observed difference over the null band, solid bar for first > second, dashed for the reverse |
| `summary.json` | the clusters of every ROI, `n_perm`, missing permutations |

**Results (2026-11-17; arrays 61972544 LWPC and 61972546 LWPS, combines
61972545 and 61972547; 500 permutations each, none missing).** Sig electrodes,
good set, the Figure 4 settings. Windows are labelled by their centres.

| | Old A-vs-B test (§2.3, jobs 60508450–51) | Block permutation |
|---|---|---|
| LWPC lpfc, 25 % I > 75 % I | 0.56–1.38 s | **0.62–1.38 s** (13 windows) |
| LWPC dlpfc | 0.56–1.38 s | **0.81–1.38 s** (10) |
| LWPS lpfc, 25 % S > 75 % S | 0.31–1.38 s | **0.69–1.38 s** (12) |
| LWPS dlpfc | 0.38–1.38 s | **0.75–1.38 s** (11) |

- **Both claims hold**, in the direction of the power traces. No window goes
  the other way, and nothing passes before stimulus onset.
- **The onsets are later**, by 0.06 s (LWPC lpfc) to 0.38 s (LWPS lpfc). The
  null's central 95 % band is about ±0.12–0.18 in accuracy. The old test's
  spread was over CV repeats of the same trials and was much narrower, so it
  passed smaller early differences.
- **LWPS lpfc, 0.50–0.56 s:** two windows pass pointwise (p = 0.012, 0.020),
  but 0.62 s does not (p = 0.06). Two windows are shorter than the null's
  critical run length, so the cluster starts at 0.69 s.
- **The null's offset is small.** Its median is between −0.04 and +0.01 in every
  window. It is most negative in LWPC lpfc around 0.6–0.8 s (−0.03 to −0.04),
  where the 25 %-I blocks' fewer pseudo-trials cost accuracy under the null.
- Minor: the window threshold is the null's 97.5th percentile, but the pointwise
  p uses the +1 correction. So a window just over the threshold can show p up to
  about 0.052 (LWPS lpfc 0.75 s).

Figures and tables: the folders in **Outputs** above, `difference_lpfc.png` first.

---

### 3. Choosing the electrodes

Two levels decide what is decoded:

1. **The ROIs** — `ROIS_DICT` in `run_decoding_dcc.py` (lPFC only as shipped).
   Override from the environment with `ROIS=lpfc,occ` (names from
   `src/analysis/config/rois.py`; a misspelling raises). Every ROI is decoded
   separately, in the same job.
2. **The electrodes inside each ROI** — one of the routes below.

| Route | Electrodes decoded | How to select it | Output root |
|---|---|---|---|
| **sig / all** (no table) | the ROI's task-significant electrodes, or all of them | `ANOVA_LABELS_CSVS=("")` in the submit script; `ELECTRODES` in `run_decoding_dcc.py` | `figs/<EPOCHS>/` |
| **csv** (shipped default) | every ROI electrode in one population of a saved A1 table | `ANOVA_LABELS_CSV`, `ANOVA_LABEL_EFFECT` | `figs/<EPOCHS>/anova_label_selections/<table>__effect-<pop>__…/<CONDITION>/` |
| **ANOVA sets on held-out trials** | the power-traces windowed-ANOVA sets (lwpc, lwps, …) from 30% of trials, decoded on the other 70% | `submit_decoding_with_anova_electrode_selection_dcc.sh` | `figs/<EPOCHS>/elecset_<set>/` |
| **responsiveness on held-out trials** | electrodes that respond on half the trials, decoded on the other half | `submit_decoding_with_electrode_definition_split_dcc.sh` | `figs/<EPOCHS>/`, `_defsplit` in the names |
| **coupling sets** | electrodes in a significant gamma-envelope correlation pair, against n-matched non-coupled draws | `submit_decoding_with_coupling_electrode_sets_dcc.sh` | `figs/<EPOCHS>/elecset_coupled/`, `elecset_uncoupled_drawNN/` |
| **window-mean groups** (§3.6) | sig, nonsig and all electrodes, each at a matched count, decoded from 0–1.5 s means, compared by membership permutation | `submit_window_mean_groups_dcc.sh` | `figs/<EPOCHS>/window_mean_groups/` |
| **top-fraction sets on held-out trials** (§3.7) | each score's top 20 % (LWPC, LWPS, congruency, switch type) chosen on 30 % of trials, decoded on the other 70 % | `score_electrode_selection_dcc.py`, then `submit_decoding_with_score_electrode_sets_dcc.sh` | `figs/<EPOCHS>/score_selections/<selection>/<CONDITION>/elecset_<set>/` |

The job refuses ANOVA sets combined with either the responsiveness split or
coupling sets. A saved-table filter is applied before any of the held-out routes,
so an `ANOVA_LABELS_CSV` left in the environment narrows them too (§3.1).

#### 3.1 No table: the task-significant (or all) electrodes

This is "decode from the region", with no selection on the decoded effect.

- **`ELECTRODES`** is a constant in `run_decoding_dcc.py` (`'all'` as shipped; there
  is no environment variable). `sig` keeps the electrodes whose high gamma beats
  their pre-stimulus baseline, read from
  `sig_chans_<subject>_<EPOCHS_ROOT_FILE>.json`; `all` keeps every ROI electrode.
  That significance test says nothing about congruency or switching, so decoding
  those from `sig` electrodes is not circular.
- **To run it**, the submit script's table list must be empty. Uncomment the line
  after the array in `submit_specific_conditions_decoding_dcc.sh`:

  ```bash
  ANOVA_LABELS_CSVS=("")
  ```

  Then `bash submit_specific_conditions_decoding_dcc.sh` submits one job per
  condition set.

> **Gotcha: the environment cannot switch the table off.** `ANOVA_LABELS_CSV=`
> (empty) is ignored and the listed table is used. And do not keep an
> `ANOVA_LABELS_CSV` exported in your shell: every launcher passes
> `--export=ALL`, so the other launchers (§5) would silently filter to it too.

- **Filenames** carry `sig_elecs` or `all_elecs`.

#### 3.2 csv: a saved A1 table

```bash
ANOVA_LABELS_CSV=$REPO/dcc_scripts/stats/results/$EPOCHS_ROOT_FILE/anova_conjunction_window_0.0to1.5s_sig_lpfc_condition_none \
ANOVA_LABEL_EFFECT=congruency_only \
    bash submit_specific_conditions_decoding_dcc.sh
```

- **What it does:** loads **every** electrode of the ROI (`ELECTRODES` is ignored),
  then keeps the `(subject, electrode)` pairs the table puts in the chosen
  population. If nothing is left, the job stops with an error rather than decode
  an empty set.
- **`ANOVA_LABELS_CSV`** is the table (`anova_labels.csv`) or its folder, and
  replaces the script's `ANOVA_LABELS_CSVS` list. The list holds one
  condition-mode table as shipped; add lines to it to loop over several.
- **Populations** (`ANOVA_LABEL_EFFECT`, one per job): the table's `S` and `F`
  flags define them.

  | Name | Electrodes | Mode |
  |---|---|---|
  | `congruency` / `lwpc` | S = 1 (includes `both`) | condition / proportion |
  | `switch_type` / `lwps` | F = 1 (includes `both`) | condition / proportion |
  | `congruency_only` / `lwpc_only` | S = 1, F = 0 | condition / proportion |
  | `switch_type_only` / `lwps_only` | F = 1, S = 0 | condition / proportion |
  | `both` | S = 1 and F = 1 | either |
  | `union` | S = 1 or F = 1 | either |

  As shipped, the script submits `both`, `congruency_only` and
  `switch_type_only` for each table and condition set.
- **`ANOVA_LABEL_CORRECTION`** (`flags` default, `none`, `fdr_bh`) and
  **`ANOVA_LABEL_ALPHA`** (0.05): `flags` uses the table's own 0/1 flags; `none`
  re-thresholds its raw p at alpha; `fdr_bh` its q.
- **Output:** `figs/<EPOCHS>/anova_label_selections/<table folder>__effect-<population>__correction-<c>__alpha-<a>__roi-all__<hash>/<CONDITION_NAME>/`.
  The table's own folder name (window, electrodes, mode, correction) is kept in
  the path.

> **Gotcha: population names are not checked against the table's mode here.**
> Both A1 modes store their two effects in the same `S`/`F` columns, so
> `congruency_only` on a proportion-mode table silently selects the LWPC-only
> electrodes, under a folder named `effect-congruency_only`. (The A4 job refuses
> this; this job does not.) Match the names to the `_condition_`/`_proportion_`
> in the table's folder.

> **Gotcha: `ANOVA_LABEL_EFFECTS` (plural) in the environment is ignored.** The
> script assigns that array itself. Use `ANOVA_LABEL_EFFECT` (one name) from the
> environment, or edit the array. Emptying the array
> (`ANOVA_LABEL_EFFECTS=()`) makes the script submit every population of the
> table's mode (read off its folder name).

> **Gotcha: selection and decoding share trials.** The table was fit on the same
> trials this job decodes. Decoding congruency from `congruency_only` electrodes
> is inflated by that selection and is descriptive only; decoding switch type from
> them is not selected on. For numbers with no overlap, use §3.3.

#### 3.3 ANOVA sets on held-out trials

```bash
bash submit_decoding_with_anova_electrode_selection_dcc.sh
FRAC_SELECT=0.3 N_PERM=500 SETS=lwpc_only,lwps_only,overlap \
    bash submit_decoding_with_anova_electrode_selection_dcc.sh
```

One job per decoded condition set (`CONDITIONS`, default `stimulus_lwpc_conditions`
and `stimulus_lwps_conditions`). Each job splits every subject's trials on
`metadata.trial_count`, runs the power-traces windowed ANOVA with permutation
cluster correction on the `FRAC_SELECT` (30%) side for each `SEL_LABELS` set,
builds `lwpc`, `lwps`, `lwpc_only`, `lwps_only`, `overlap`, `union`, and decodes
each requested set on the other 70%, into `elecset_<set>/`. `N_PERM` (per
electrode) is the cost driver. The selection report and the ANOVA runs go to
`figs/<EPOCHS>/electrode_selection/`.

Full description, output tree and caveats: [`analysis_guide.md`](analysis_guide.md) §21.3.

#### 3.4 Responsiveness on held-out trials

```bash
bash submit_decoding_with_electrode_definition_split_dcc.sh
FRAC_DEF=0.6 SEED=1 STRATA=congruency,task_sequence,block_type \
    bash submit_decoding_with_electrode_definition_split_dcc.sh
```

Splits each subject's trials `FRAC_DEF` (0.5) / rest, re-selects responsive
electrodes (window vs baseline t-test, BH across channels at `ALPHA`) on the first
part, and decodes the rest. The candidates are the `ELECTRODES` set, so with the
shipped `sig` the upstream significance list (computed on all trials) still
applies first.

> **Gotcha: pass `STRATA=congruency,task_sequence,block_type`.** The default
> `congruency,switchType,blockType` names two columns the metadata does not have,
> so the split is stratified on congruency alone ([`analysis_guide.md`](analysis_guide.md) §21.2).

#### 3.5 Coupling sets

`submit_decoding_with_coupling_electrode_sets_dcc.sh` decodes the electrodes that
take part in a significant gamma-envelope correlation pair (the PAC path's
`high_corr_*.csv`), against `N_DRAWS` n-matched draws of non-coupled electrodes,
and compares the coupled trace with the distribution over draws. Its header
explains the knobs; run `report_coupling_counts.py` first, and
`run_coupling_comparison_dcc.py` after a run split over several jobs.

#### 3.6 Window-mean decoding in sig / nonsig / all electrodes

```bash
bash submit_window_mean_groups_dcc.sh                      # congruency and switch type
ROIS=lpfc,dlpfc WINDOW_MEAN_N_PERM=2000 bash submit_window_mean_groups_dcc.sh
WINDOW_MEAN_MATCH_ELECTRODES=false bash submit_window_mean_groups_dcc.sh   # no size matching
```

Without `ROIS` the job uses `run_decoding_dcc.py`'s `ROIS_DICT`, which ships
as `dlpfc`. `ROIS`, `EPOCHS_ROOT_FILE` and the `WINDOW_MEAN_*` parameters can
also be set near the top of `submit_window_mean_groups_dcc.sh`; the
environment overrides them. The code walk-through and the statistics are in
[2026-10-13 long version](#the-2026-10-13-decoding-analyses-long-version) §2.

**What it asks.** Do the task-significant electrodes (`sig`), the rest
(`nonsig`) and all of them (`all`) decode the contrast equally well, with no
time features?

**How it decodes:**
- Each electrode's HG is averaged over `WINDOW_MEAN_TMIN`–`TMAX` (0–1.5 s), so a
  trial is one vector of electrode means.
- Accuracy grows with the number of electrodes, so every group is decoded at
  the same size, `n_match`. By default that's the smallest group's size; set
  `WINDOW_MEAN_N_MATCH` to change it.
- Each group's `n_match` electrodes are drawn at random, afresh in each of
  `WINDOW_MEAN_BOOTSTRAPS` (20) pseudo-trial draws. Every group's draw comes from
  the same pseudo-trials.
- `WINDOW_MEAN_MATCH_ELECTRODES=false` turns the matching off: each group is
  decoded on all its electrodes (leave `WINDOW_MEAN_N_MATCH` empty). The bars
  then favour the bigger groups, but the test below still deals pseudo-groups
  of the real sizes, so it compares each group with random groups of its own
  size. Results go to a tag ending in `_unmatched`.

**How groups are compared.** By membership permutation, not by an ANOVA over
bootstraps:
- The bootstraps and CV repeats re-use the same trials. A test across them
  gets more significant the more of them you run.
- Instead, the two groups' electrodes are pooled and dealt back into groups of
  the original sizes, keeping any overlap, and the matched decode is repeated
  `WINDOW_MEAN_N_PERM` (1000) times.
- The p is two-sided, with a floor of 1/(n_perm+1). Unmatched, the null is
  centred on the size difference, so p doubles the smaller tail (floor
  2/(n_perm+1)). Holm-adjusted p is reported across the three pairs.
- The null is "which group an electrode belongs to does not matter".
- For `sig` vs `all`, each permutation draws a pseudo-`sig` from `all`.

**Output.** `figs/<EPOCHS>/window_mean_groups/<condition>_<window>_<n>bts_<n>perm_seed<seed>[_unmatched]/<comparison>/<roi>/`:
- `accuracies.csv` (group × bootstrap × repeat, true and shuffled-label);
- `summary.csv`;
- `tests.csv` (difference, p, Holm p, the null's 95 % range);
- `params.json`;
- `group_bars.png`/`.pdf`: bars are means, whiskers are ± 1 SD over
  bootstraps × repeats, dots are bootstrap means, white dashes are chance, and
  brackets give the Holm p (matched runs only; unmatched, the p compares each
  group with random groups of its own size, not the bars shown, so it stays in
  `tests.csv`).
- `curve_accuracies.csv`, `curve_summary.csv`, `electrode_curve.png`/`.pdf`:
  the accuracy-by-electrode-count curve (below).

**The electrode-count curve.** Each group is decoded on random subsets of 1,
2, 4, … electrodes (left panel, log axis) and of every 20 electrodes (right
panel, linear axis), up to its full size. `WINDOW_MEAN_CURVE_SUBSETS` (10)
independent random subsets are drawn per count and bootstrap; 0 skips the
curve. Lines are means, bands ± 1 SD over bootstraps × subsets. A
group's last point is its unmatched bar, and the `all` line at `n_sig`
electrodes is the "random electrodes of the same size" that the sig-vs-all
test compares against. Descriptive only: no test runs on the curve. To add it
to a finished run without redoing the permutations,
`WINDOW_MEAN_N_PERM=0 bash submit_window_mean_groups_dcc.sh` (the tag then says
`0perm`). Cost: about 12,000 decodes per contrast and ROI, roughly 10 min on
5 cores.

**A fourth group: the univariate electrodes (added 2026-11-19, for Fig 2).**
`ANOVA_LABELS_CSV=<condition-mode labels.csv>` adds a group `univariate`: the
table's `ANOVA_LABEL_EFFECT` selection, by default `union` (congruency-only +
switch-type-only + both, the electrodes on the Fig 2 brain plot), restricted
to each ROI. It gets its own line on the curve, its own bar, and pairwise
tests with the other three (six pairs, Holm). Matched, it counts towards the
smallest group's size, so use it unmatched (curve only):

```bash
ANOVA_LABELS_CSV="$PWD/../stats/results/$EPOCHS_ROOT_FILE/segregation_results/window_0.0to1.5s_sig_lpfc_no_insula_condition_cohens_d_fdr_bh_subjects-good/labels.csv" \
  ROIS=lpfc_no_insula WINDOW_MEAN_MATCH_ELECTRODES=false WINDOW_MEAN_N_PERM=0 \
  bash submit_window_mean_groups_dcc.sh
```

(`$EPOCHS_ROOT_FILE` must be set in your shell to the launcher's value.)
Output: `figs/<EPOCHS>_subjects-good/anova_label_selections/<table>__effect-union__.../<condition>/window_mean_groups/<tag>/`;
`params.json` records the table, effect and correction. The table was fitted
on the same trials, on the congruency and switch-type effects these jobs
decode, so the `univariate` line is inflated by selection: descriptive only.
The `sig` line has the same problem to a smaller degree (task-vs-baseline
selection, not the contrast).

**Held-out version (no circularity).** Select the univariate electrodes with
a per-electrode main-effect test on 30 % of each subject's trials, then decode
every group on the other 70 %:

```bash
SUBJECT_SET=good sbatch --job-name=score_sel_univariate_heldout sbatch_score_electrode_selection_dcc.sh \
  --rois lpfc_no_insula --electrodes sig --method labels --frac-select 0.3
ELECTRODE_SETS_JSON=figs/$EPOCHS_ROOT_FILE/score_selections/lpfc_no_insula_sig_sel0.3_labels-balanced_fdr_bh_alpha0.05_10000perm_0to1.5s_seed0_subjects-good/score_selection.json \
  ROIS=lpfc_no_insula WINDOW_MEAN_MATCH_ELECTRODES=false WINDOW_MEAN_N_PERM=0 \
  bash submit_window_mean_groups_dcc.sh
```

`--method labels` runs `per_electrode_labels(contrast_mode='proportion',
main_effects=True)` on the selection trials: congruency and switch type, each
the equal-weight mean of its two within-proportion differences divided by the
pooled within-cell SD (`W_MAIN`, the same score as the anatomy's congruency
and switch-type maps), tested against 10,000 permutations of the condition
within each proportion level, FDR across the ROI's candidates. It writes
`selection_labels.csv` beside the JSON; `ELECTRODE_SETS` picks the set
(default `union`).

*Changed 2026-11-27.* This selection used to run in condition mode, which
compares all incongruent with all congruent trials (and all switch with all
repeat). About 77 % of incongruent trials come from 75 %-incongruent blocks, so
that score took up about half of any block-level HG difference
([analysis_plans.md](analysis_plans.md), "Block effects leak into the main
effect"), and it did not match the anatomy scores. Sets selected before then
sit under `..._labels_fdr_bh_...`; the new ones under
`..._labels-balanced_fdr_bh_...`. Rerun the selection and the decoding jobs
that read it. Output:
`figs/<EPOCHS>_subjects-good/score_selections/<selection>/<condition>/window_mean_groups/<tag>/`.
With less power at 30 %, fewer electrodes pass FDR, and every group is decoded
on 70 % of the trials, so compare the `univariate` line with the `sig` and
`all` lines of the same run, not with the circular run's lines.

**Reading it.**
- To use non-sig or all electrodes for the anatomy, the claim is "they decode
  *at least as well as* sig". A non-significant p is not evidence of
  equivalence. Report the difference beside the null's range, and look at the
  bars' overlap.
- Cost: about 0.16 s per decode, so 1000 permutations × 20 bootstraps × 3 pairs
  is about an hour per contrast and ROI on 5 cores.
- The job refuses to run with any other electrode route (§3.2–3.5, §3.7).

**Results (2026-10-15 run):** lPFC and DLPFC, congruency and switch type, in
[2026-10-13 long version](#the-2026-10-13-decoding-analyses-long-version) §2.6. In short:
sig decodes better than nonsig at matched count in all four cases (by
0.17–0.24, p = 0.001), so the equivalence reading does not hold.

#### 3.7 Top-fraction electrode sets on held-out trials

**Step 1: select (minutes).** Split each subject's correct trials 30 / 70
(stratified, keyed on `trial_count`). Score every lPFC electrode on the 30 %
with the A1 window-mean contrasts (`naive_sensitivities`,
`contrast_mode='proportion'`, `main_effects=True`): LWPC, LWPS, congruency and
switch type. Keep each score's top 20 % per ROI:

```bash
cd dcc_scripts/decoding
mkdir -p out    # the batch script logs to out/
sbatch sbatch_score_electrode_selection_dcc.sh --rois lpfc                    # top 20 %, positive
sbatch sbatch_score_electrode_selection_dcc.sh --rois lpfc --sign negative    # most negative 20 %
sbatch sbatch_score_electrode_selection_dcc.sh --rois lpfc --sign absolute    # largest |score|
```

**Select in every ROI the later jobs use.** The decoding and power jobs refuse a
ROI the file did not select in. `run_decoding_dcc.py` and
`run_power_traces_dcc.py` both ship with `ROIS_DICT = {'dlpfc': ...}`
(2026-10-08). Decoding takes `ROIS=lpfc` from the environment; power traces
has no override, so either select with `--rois lpfc,dlpfc` or edit its
`ROIS_DICT`. Each ROI is ranked on its own.

`--sign positive` keeps the largest scores. Those are the behavioural
direction for LWPC and LWPS (the low-proportion block shows the larger effect),
and incongruent > congruent or switch > repeat for the main effects. Other
options: `--frac-select`, `--top-frac`, `--electrodes sig`, `--tmin/--tmax`,
`--seed`.

Each score is ranked on its own (the top 20 % of LWPC, the top 20 % of LWPS,
and so on). The scores are raw per-electrode Cohen's d on the selection trials,
pooled over participants; unlike the A3 scores, responsiveness and participant
means are not removed.

The job writes `figs/<EPOCHS>/score_selections/<params>/`:
- `score_selection.json`: the sets, the trial split and the parameters;
- `selection_scores.csv`: every candidate's scores and set membership.

The sets are `lwpc`, `lwps`, `congruency`, `switch_type`, the `<score>_only`
sets of each pair, `adaptation_overlap` and `main_effects_overlap`.

**Step 2: decode the other 70 %.**

```bash
SEL=$PWD/figs/$EPOCHS_ROOT_FILE/score_selections/<params>/score_selection.json
ROIS=lpfc ELECTRODE_SETS_JSON=$SEL bash submit_decoding_with_score_electrode_sets_dcc.sh
```

This runs one job per condition set (default: congruency, switch type, and the
block-balanced LWPC and LWPS sets), with the battery run once per set into
`elecset_<name>/`. With all ten sets that is 4 jobs × 10 battery runs. Limit the
sets with `ELECTRODE_SETS=lwpc_only,lwps_only`.

**Step 3: power traces on the same 70 %.** One set per call; each call submits
the four block-balanced condition sets fixed in the submitter, so the loop below
is 16 jobs:

```bash
cd ../power
for SET in lwpc lwps congruency switch_type; do
  ELECTRODE_SETS_JSON=$SEL ELECTRODE_SET=$SET ELECTRODES=all \
      bash submit_specific_conditions_power_traces_dcc.sh
done
```

Give `ELECTRODE_SETS_JSON` as an absolute path (`$SEL` above): this submitter
passes it on as is, and the job reads a relative path from `dcc_scripts/power/`.
`ELECTRODES=all` only sets the `all_elecs` label in the file names (the
submitter's default is `sig`); the set decides the electrodes.

The output goes to `.../anova_within_roi/score_selections/<params>/<set>/<condition>/`.

**What it shows.** The question is whether, for example, the top LWPC
electrodes carry LWPC but not LWPS, in both decoding and power. Each set is 20 %
of the ROI, so the sets match in size. Because selection and measurement use
disjoint trials, a set's effect on its own contrast is not inflated by the
selection. Electrodes in both top sets go to `*_overlap`, not `*_only`.

"Carries LWPC but not LWPS" is a comparison between two effects. One being
significant and the other not is not a test of their difference, and the
pipeline has no test across sets or contrasts yet; report the effects and their
intervals side by side. The score formulas, the set algebra and the reading are
in [2026-10-13 long version](#the-2026-10-13-decoding-analyses-long-version) §3.

**Results (2026-10-15 run):** the three step-1 selections (positive,
negative, absolute; `--rois lpfc,dlpfc`) are described in
[2026-10-13 long version](#the-2026-10-13-decoding-analyses-long-version) §3.5. Steps 2
and 3 had not finished.

> **Fixed alongside (2026-10-13):** `assign_trial_partitions` seeded each
> subject with `hash(subject)`. Python salts string hashes per process, so the
> same `SEED` gave a different 30/70 split in every job, including the §3.3
> ANOVA route. It now uses `zlib.crc32`. ANOVA-route runs made before this fix
> cannot be reproduced exactly.

---

### 4. Parameters

#### 4.1 From the environment

| Variable | Default | Notes |
|---|---|---|
| `CONDITION_NAME` | – (required) | Set per job by the launchers from `CONDITIONS`. |
| `CONDITIONS` | `stimulus_congruency_conditions stimulus_switch_type_conditions` | Launcher only; space-separated, one job each. |
| `EPOCHS_ROOT_FILE` | the `_ttest_zmax_20` file | Also picks the `sig_chans` file. |
| `ROIS` | unset (`lpfc`) | e.g. `lpfc,occ`. |
| `ANOVA_LABELS_CSV`, `ANOVA_LABEL_EFFECT`, `ANOVA_LABEL_CORRECTION`, `ANOVA_LABEL_ALPHA`, `ANOVA_LABEL_ROI` | the script's table; `flags`; `0.05` | §3.2. |
| `LEAVE_OUT` | unset | Drop one subject (§5.5). |
| `N_JOBS` | `SLURM_CPUS_PER_TASK` (5) | Bootstraps run in parallel. |
| `ELECTRODE_DEFINITION_SPLIT*`, `ANOVA_ELECTRODE_SELECTION`, `ELECTRODE_SELECTION_*`, `COUPLING_*` | off | Set by the launchers of §3.3–3.5. |

#### 4.2 Constants in `run_decoding_dcc.py` (edit the file)

| Constant | Value | What it does |
|---|---|---|
| `SUBJECTS` | 24 subjects | |
| `ACC_TRIALS_ONLY` | `True` | Correct trials only. |
| `ROIS_DICT` | `lpfc` | Overridden by `ROIS`. |
| `ELECTRODES` | `'all'` | `'sig'` or `'all'` (§3.1). Ignored on the csv route. |
| `MODEL_CHOICE` | `'LDA'` | `'SVC'` for a linear SVM. |
| `EXPLAINED_VARIANCE` | `0.90` | PCA variance kept. |
| `N_SPLITS` / `N_REPEATS` | `5` / `5` | CV folds; repeats per bootstrap. |
| `BOOTSTRAPS` | `5` | Independent pseudo-trial draws. |
| `BALANCE_METHOD` | `'subsample'` | Equal classes by subsampling. |
| `WINDOW_SIZE` / `STEP_SIZE` | `64` / `16` | Samples at 256 Hz: 250 ms windows every 62.5 ms. |
| `N_SHUFFLE_PERMS` | `200` | Shuffle refits per bootstrap: × 5 bootstraps = 1000 null traces (50 before 2026-11-25). |
| `UNIT_OF_ANALYSIS` | `'repeat'` | What one sample is: `'repeat'`, `'fold'` (folds kept separate) or `'bootstrap'` (one mean per bootstrap). Changes the sample count and so every error band and test. |
| `PERCENTILE` / `CLUSTER_PERCENTILE` / `N_CLUSTER_PERMS` | `95` / `95` / `100` | `PERCENTILE` and `CLUSTER_PERCENTILE` set the true-vs-shuffle test (§2.3), which holds out every shuffle trace and has no permutation count. `N_CLUSTER_PERMS` is only the permutation count of the A-vs-B context t-test. |
| `STAT_FUNC_CHOICE`, `P_THRESH_FOR_TIME_PERM_CLUSTER_STATS`, `P_CLUSTER`, `PERMUTATION_TYPE` | `'ttest'`, `0.025`, `0.025`, `'independent'` | The context-comparison test. |
| `RANDOM_STATE` | `42` | Bootstrap *b* uses `42 + b`. |
| `RUN_VISUALIZATION_DEBUG` | `False` | Plot trials and the decision boundary on the first two PCs. |

The commented "testing params" block near the bottom (one subject, 2 splits,
1 repeat, 2 bootstraps) is the smoke test: uncomment it and run one condition
before a full submission.

`FIRST_TIME_POINT` in the file is not used by the decoder: `process_bootstrap.py`
passes −1.0 s, the start of the `Stimulus_-1.0to1.5sec` epochs. A response-locked
or differently cropped epochs file needs that line changed, or the figures' time
axis is shifted.

---

### 5. How to run it

#### 5.1 Set up the shell

```bash
REPO=/hpc/home/$USER/coganlab/$USER/GlobalLocal
cd $REPO/dcc_scripts/decoding
export EPOCHS_ROOT_FILE=Stimulus_-1.0to1.5sec_decFactor_8_outliers_10_drop_and_nan_thresh_perc_5.0_70.0-150.0_Hz_padLength_1.5s_filterbank_hilbert_stat_func_ttest_zmax_20
COND_CSV=$REPO/dcc_scripts/stats/results/$EPOCHS_ROOT_FILE/anova_conjunction_window_0.0to1.5s_sig_lpfc_condition_none
PROP_CSV=$REPO/dcc_scripts/stats/results/$EPOCHS_ROOT_FILE/anova_conjunction_window_0.0to1.5s_sig_lpfc_proportion_none
```

The table must come from the same epochs file as the decode, which the paths
above guarantee. A missing table is made by
`dcc_scripts/stats/submit_stability_flexibility_anova_conjunction_dcc.sh`
([`analysis_guide.md`](analysis_guide.md) §17.5 step 1).

#### 5.2 Common runs

| Question | Command |
|---|---|
| Main effects in each main-effect population | `ANOVA_LABELS_CSV=$COND_CSV bash submit_specific_conditions_decoding_dcc.sh` (the default: 3 populations × 2 sets) |
| LWPC/LWPS in the main-effect populations | `ANOVA_LABELS_CSV=$COND_CSV CONDITIONS="stimulus_lwpc_block_balanced_conditions stimulus_lwps_block_balanced_conditions" bash submit_...` |
| LWPC/LWPS in the LWPC-only / LWPS-only electrodes | run twice with `ANOVA_LABELS_CSV=$PROP_CSV` and `ANOVA_LABEL_EFFECT=lwpc_only`, then `lwps_only` |
| Everything in the region, no selection | `ANOVA_LABELS_CSVS=("")` in the script (§3.1), then `CONDITIONS="..." bash submit_...` |
| Two regions | add `ROIS=lpfc,occ` |
| Selection on held-out trials | `bash submit_decoding_with_anova_electrode_selection_dcc.sh` (§3.3) |

#### 5.3 Before you submit

- The script echoes `condition=… anova_labels=… effect=…` per job. That is what
  will run.
- Logs: `out/slurm_<jobid>_dec_a<table>e<pop>_<condition>.out`. The top prints
  subjects, conditions, ROIs, the selection settings and every decoding parameter;
  the `[anova-labels] decoding with N electrodes` line gives the set size.

#### 5.4 Cost

Per comparison × ROI × bootstrap: `N_REPEATS × N_SPLITS` true fits and
`N_SHUFFLE_PERMS × N_SPLITS` shuffle fits at every window, so the shuffle is 40
times the true decode. A `pooled_shuffle` adds another 200 × 5 per ROI. At 50
shuffles a block-balanced set took about 1.5 h; expect roughly 4× that at 200. The
wrapper asks for 48 h and 225 GB; the memory is for loading every subject's epochs. The
selection launchers add the ANOVA permutations (§3.3) on top.

#### 5.5 Leave one subject out

`submit_loo_decoding_dcc.sh` submits one job per subject in its
`LEAVE_OUT_SUBJECTS` list and condition set, each with that subject dropped
(`_loo-<subject>` in the filenames). A result that disappears when one subject is
left out rests on that subject. Edit the two arrays at the top first; the list
must name subjects that are in `SUBJECTS` (as shipped it includes `D0130`, which
is not, so that job decodes everyone).

---

### 6. Outputs

#### 6.1 Where

| Route | Save directory |
|---|---|
| no table | `dcc_scripts/decoding/figs/<EPOCHS_ROOT_FILE>/` (all condition sets share it; the comparison names keep them apart) |
| csv | `…/figs/<EPOCHS_ROOT_FILE>/anova_label_selections/<table>__effect-<pop>__correction-<c>__alpha-<a>__roi-all__<hash>/<CONDITION_NAME>/` |
| ANOVA or coupling sets | `…/figs/<EPOCHS_ROOT_FILE>/elecset_<set>/` per set |

`.png`, `.pdf`, `.pkl` and friends are git-ignored: the results live on the
cluster.

#### 6.2 What

Inside the save directory, with `<params>` =
`job<SLURM id>_<n>_subs_[<electrodes>_]<clf>_<B>bts_<S>splts_<R>rps_<unit>_unit_ev_<ev>`:

| File | Contents | Read it for |
|---|---|---|
| `<comparison>/<roi>/<timestamp>_true_v_shfle_<comparison>_<roi>_<params>.{png,pdf,eps}` | Mean true accuracy ± 1 SD over the 25 samples, the shuffle mean ± 1 SD, and a `> shuffle` bar over the surviving clusters | **Is the contrast decodable, and when** |
| `<context>/<roi>/<timestamp>_<context>_comparison_<roi>_<params>.*` | The two comparisons of the context (e.g. 25% vs 75% incongruent) and the pooled shuffle; a solid and a dashed bar where one beats the other; under them, each trace's own `> chance` bar | **Does decodability differ between the two blocks** |
| `<context>/<roi>/<timestamp>_<context>_ACC_DIFF_plot_<roi>_<params>.*` | Sample-wise difference (first − second) ± 1 SD, with the same two bars | The size and timing of that difference |
| `<comparison>/<roi>/<timestamp>_<condition>_<roi>_<comparison>_SUMMED_<B>boots_…_time_averaged_confusion_matrix.png` | Row-normalised confusion matrix, whole epoch, counts summed over bootstraps | Whether one class dominates the errors |
| `<comparison>/<roi>/…DEBUG_CM_Traces_<comparison>…` | Each confusion-matrix cell over time (correct in green, errors in red) | Debugging: a class the decoder always predicts |
| `<timestamp>_MASTER_RESULTS_<params>_<condition>.pkl` | Everything needed to re-plot or re-test (§6.3) | Numbers and replots |
| `confusion_matrices/` | Created by every bootstrap; normally empty | – |

Every title names the decoded analysis and the electrode set, and every filename
carries the job ID, so figures from different runs in the same folder stay
attributable.

#### 6.3 The results pickle

```python
import pickle
with open(path, 'rb') as f:
    r = pickle.load(f)

r['metadata']['time_window_centers']          # seconds, one per window
r['metadata']['n_electrodes'], r['metadata']['electrodes']   # {roi: {subject: [electrodes]}}
r['metadata']['args']                          # every setting of the run
s = r['stats']['i_vs_c_at_inc25']['lpfc']
s['repeat_true_accs']                          # (25, n_windows)
s['repeat_shuffle_accs']                       # (1000, n_windows); 250 in runs before 2026-11-25
s['significant_clusters']                      # bool per window: the > shuffle bar
r['stats']['pooled_shuffles']['lpfc']['lwpc_block_balanced']      # the context null
r['comparison_clusters']['lpfc']['lwpc_block_balanced']['1_over_2']['clusters']   # 25% > 75%
r['comparison_clusters']['lpfc']['lwpc_block_balanced']['2_over_1']['clusters']   # 75% > 25%
```

The keys under `stats` are the registry's comparison names; the context keys are
the registry's `condition_name`, lower-cased. `replot_master_results(path, save_dir)`
in `src/analysis/decoding/plots/replot.py` redraws every figure a pickle
supports, and `replot_all` does a whole tree; `replot_all_decoding_figures.ipynb`
in `dcc_scripts/decoding/` drives them.

---

### 7. How to read the result

Read in this order.

**Step 1 — the log.** Check the dropped-electrode summary, the electrode count
(`[anova-labels] decoding with N electrodes`, or `DECODING ON ELECTRODE SET … (N
electrodes, M subjects)`), and that every bootstrap finished (`No data generated
for bootstrap` means one did not).

**Step 2 — is it decodable? (`true_v_shfle`)**

| What you see | Reading |
|---|---|
| `> shuffle` bar after stimulus onset, true mean clearly above the shuffle band | Decodable, in those windows. Report onset and extent, not a single window's accuracy. |
| no bar | Not decodable at this threshold. Not evidence of absence: 25 samples and a percentile test are not a power analysis. |
| bar in windows centred before −0.125 s | Nothing about the current stimulus exists there. For congruency or switch type, it is an artifact meter: block-level baseline differences or fold leakage ([Cross-decoding controls](#cross-decoding-controls) §6). Task can legitimately appear early on repeat trials. |
| the shuffle band sits far from 0.5 | Class imbalance or a pipeline problem; check the time-averaged confusion matrix. |

A window centred at *t* covers *t* ± 125 ms (64 samples), so a window centred at
0.05 s already contains post-stimulus data.

**Step 3 — do the two blocks differ? (the context figure)** Only for condition
sets with a `context_comparison`.

- A solid bar in the first trace's colour marks windows where the first
  comparison (e.g. 25% incongruent) decodes better than the second; a dashed bar
  in the second's colour, the reverse. The lower bars are each trace against
  chance.
- **Direction for the adaptation effects.** LWPC predicts a smaller congruency
  effect in 75%-incongruent blocks, so congruency should decode better in
  25%-incongruent blocks: the `25% I > 75% I` bar. The same holds for switch type
  and the `25% S > 75% S` bar. This is the decoding counterpart of the univariate
  direction test ([`archive/n2_direction_tests.md`](archive/n2_direction_tests.md)).
- **Compare, do not count.** "Decodable in 25% blocks, not in 75% blocks" is not a
  difference; only the between-trace bar is. Read the difference figure for its
  size.
- **For anything you report, use the block-permutation test (§2.5),** not these
  bars. Its `difference_<roi>` figure shows the null band, which can sit away from
  zero.
- **Which condition set.** Use the `_block_balanced` sets (§2.1). A difference on
  the 4-cell sets can come from their block mix.

**Step 4 — compare electrode sets correctly.** Accuracy grows with the number of
electrodes, and the sets differ in size. Compare sets on their own two traces (the
within-set context comparison, which set size does not bias), not one set's
accuracy against another's. For selected sets, remember which decodes are on the
selecting effect (§3.2).

**Step 5 — report `n_electrodes` and `n_subjects` together.** Both are in the
pickle's metadata and the figure titles. The p-values are over resamples of the
same trials (§2.3); the leave-one-subject-out runs (§5.5) are the protection.

---

### 8. Known issues

1. **`ANOVA_LABELS_CSVS` cannot be cleared from the environment** (§3.1), and the
   shipped default is a saved table, so the no-table run needs a file edit.
2. **`ANOVA_LABEL_EFFECTS` from the environment is ignored** (§3.2).
3. **No mode check on population names** (§3.2), unlike A4.
4. **The def-split launcher's default `STRATA` names columns that do not exist**
   (§3.4).
5. **`FIRST_TIME_POINT` in `run_decoding_dcc.py` is unused**; the decoder assumes
   epochs start at −1.0 s (§4.2).
6. **The pseudo-trials carry no between-electrode covariance** (§2.2), which
   bounds what these accuracies can say about population codes
   ([`analysis_plans.md` › Simplification plan](analysis_plans.md#simplification-plan) §1.1–1.2).
7. **The no-table runs of every condition set share one folder**, kept apart only
   by comparison names and job IDs.

---

### 9. Checklist

```
[ ] export EPOCHS_ROOT_FILE; the table (if any) comes from the same file
[ ] choose the route: no table (edit ANOVA_LABELS_CSVS), csv, or a held-out launcher
[ ] population names match the table's mode (_condition_ vs _proportion_)
[ ] CONDITIONS are registry keys with comparisons (block-balanced sets for block contrasts)
[ ] smoke test: the testing-params block, one condition
[ ] check the echoed submission lines
[ ] log: electrode count, subjects, every bootstrap finished
[ ] true_v_shfle: > shuffle bar after onset, none before -0.125 s
[ ] context figure: read the between-trace bars and the difference plot
[ ] compare sets on within-set contrasts, not raw accuracy
[ ] n_electrodes and n_subjects reported together; LOO for anything headline
```

---

### 10. Tests

`pip install -e . pytest`, then `python -m pytest -o addopts="" tests/analysis/decoding -q`.

| Test file | Pins |
|---|---|
| `test_decoding.py` | balancing, windowing, the bootstrap and pooling, `main` end to end on mocked data, `sig` vs `all` electrodes |
| `test_decoding_figures.py` | significance strip layout, legends and titles from the registry, replotting from the pickle |
| `test_block_permutation.py` | the block shuffle keeps each condition's count and mix and stays within subject; the real labels return the original trials; the test finds planted clusters against an offset null; a planted block effect decoded end to end |
| `test_trial_splitting.py` | the responsiveness split: disjointness, stratification, the selector |
| `test_anova_electrode_selection.py`, `..._integration.py` | the ANOVA-set split across condition sets, set algebra, a planted interaction on synthetic data |
| `test_coupling_electrode_selection.py` | coupled sets and matched draws |
| `tests/analysis/utils/test_anova_label_selection.py` | population names, corrections, the output-folder slug |

---

### Related documents

- [`analysis_guide.md`](analysis_guide.md) §7 — the decoding modules and the `Decoder` class; §21 — the held-out selection splits in depth; §17.5 — the runbook for the main-effect populations
- [A4 cross-decoding](#a4-cross-decoding) — train on one contrast, test on another, in the same populations
- [N3b block transfer](#n3b-block-transfer) — train in one block, test in the other
- [Cross-decoding controls](#cross-decoding-controls) §6 — what a pre-stimulus cluster means
- [`archive/n2_direction_tests.md`](archive/n2_direction_tests.md) — the univariate direction of the adaptation effects
- [`analysis_plans.md` › Simplification plan](analysis_plans.md#simplification-plan) §1 — what pseudo-trial decoding can and cannot show

---

## A4 cross-decoding

*A4 — cross-decoding congruency ↔ switch type: how to run it and how to read it*

**What this document is.** A standalone walkthrough of the A4 cross-decoding job
(`submit_stability_flexibility_cross_decoding_dcc.sh`): the question it asks, the
four ways it can define electrode groups (`anova`, `csv`, `power_traces`, `none`),
every parameter that changes the answer, the exact commands, every file it writes,
and how to read them. It also covers the task-transfer positive controls, which
run through the same job (§9), and the confound controls built into it: RT
matching (§6.4), the overall-activity control (§6.5) and the response-locked
condition set (§5). **§13 is the runbook for all of them together**: what to run
in what order, how to compare the runs, and what each outcome lets you say.

It is the run-and-read companion to three other documents, and does not repeat
them:

- [`analysis_guide.md`](analysis_guide.md) §17 — why A4 is built the way it is
  (derived class definitions, why condition sets must cross, the payoff 2×2).
- [Cross-decoding controls](#cross-decoding-controls) — what to do when a
  transfer comes back uninformative.
- [N3b block transfer](#n3b-block-transfer) — the block-transfer analysis,
  which is a third mode of this same job.

For the ordinary (non-transfer) decoding job, see [Decoding job](#decoding-job).

If you read only one section, read [§3 The defaults you actually get](#3-the-defaults-you-actually-get):
the submit script and the Python runner disagree on half the knobs, and the
submit script's defaults changed on 2026-09-28. If you have a transfer and want
to know whether it is reportable, read
[§13 The control battery](#13-the-control-battery-run-it-read-it-report-it).
The results of the battery so far are in
[§13.8](#138-results-2026-10-01).

---

### 0. The short version

```bash
cd dcc_scripts/decoding
export EPOCHS_ROOT_FILE=Stimulus_-1.0to1.5sec_decFactor_8_outliers_10_drop_and_nan_thresh_perc_5.0_70.0-150.0_Hz_padLength_1.5s_filterbank_hilbert_stat_func_ttest_zmax_20

# no electrode groups: decode every task-significant lPFC electrode as one set
ELECTRODE_DEFINITION=none bash submit_stability_flexibility_cross_decoding_dcc.sh

# groups from a saved A1 table. ELECTRODE_DEFINITION=csv is REQUIRED (§4.2)
ELECTRODE_DEFINITION=csv ANOVA_LABELS_CSV=<A1 result folder> \
    bash submit_stability_flexibility_cross_decoding_dcc.sh

# groups from an ANOVA fit inside the job (the default route)
bash submit_stability_flexibility_cross_decoding_dcc.sh
# the same, with the ANOVA fit on 30% of trials and everything decoded on the other 70%
# (writes to its own ..._split0.3s0 folder)
ELECTRODE_SELECTION_SPLIT=true bash submit_stability_flexibility_cross_decoding_dcc.sh

# the confound controls (§13 has the full battery and how to read it)
ELECTRODE_DEFINITION=none RT_MATCH=rt     bash submit_stability_flexibility_cross_decoding_dcc.sh  # RT-matched trials
ELECTRODE_DEFINITION=none RT_MATCH=random bash submit_stability_flexibility_cross_decoding_dcc.sh  # its trial-count control
ELECTRODE_DEFINITION=none ACTIVITY_CONTROL=remove_mean bash submit_stability_flexibility_cross_decoding_dcc.sh  # pattern only
ELECTRODE_DEFINITION=none ACTIVITY_CONTROL=mean_only   bash submit_stability_flexibility_cross_decoding_dcc.sh  # overall activity only
```

Then open `summary.txt` in the save directory printed near the top of
`out/slurm_<jobid>_<jobname>.out`. For each electrode group, the result is three
numbers per transfer direction: how many windows beat the shuffle null, how many
fall below the within-contrast ceiling, and what share of the ceiling it keeps
(§8). Whether a transfer survives the controls is read by comparing runs (§13.3).

---

### 1. Where the code lives

| Role | File |
|---|---|
| **Job submitter** (one job per table × population × condition set) | `dcc_scripts/decoding/submit_stability_flexibility_cross_decoding_dcc.sh` |
| **Cluster wrapper** (8 cores, 128 GB, 16 h) | `dcc_scripts/decoding/sbatch_stability_flexibility_cross_decoding_dcc.sh` |
| **The knobs**: environment variables → `args`, and the save directory | `dcc_scripts/decoding/run_stability_flexibility_cross_decoding_dcc.py` |
| **The job**: electrode groups → ROI array → designs → outputs | `dcc_scripts/decoding/stability_flexibility_cross_decoding_dcc.py` (`main`) |
| Contrasts, condition checks, the two label vectors, the decoder | `src/analysis/decoding/cross_decoding.py` |
| The cross-validated decoder (`labels_test`, `stratify_labels`, `frac_train`, `temporal_generalization`) | `src/analysis/decoding/decoder.py` (`Decoder.cv_cm_jim_window_shuffle`) |
| Accuracy and the cluster test against shuffle | `src/analysis/decoding/accuracy_stats.py` |
| `anova` route: one window-mean ANOVA per electrode | `src/analysis/stats/stability_flexibility_segregation.py` (`per_electrode_anova_labels`) |
| `power_traces` route: finished windowed-ANOVA runs | `src/analysis/stats/power_traces_conjunction.py` (`electrode_labels`) |
| `csv` route: a saved A1 `anova_labels.csv` | `src/analysis/utils/anova_label_selection.py` |
| `RT_MATCH`: RT-matched (or count-matched random) decode trials | `src/analysis/utils/rt_matching.py`, called by `_apply_rt_match` in the job |
| `ACTIVITY_CONTROL`: remove each subject's mean across electrodes, or keep only it | `src/analysis/decoding/activity_control.py`, called by `_activity_controlled` / `_decoded_group` in the job |
| The held-out selection split (`ELECTRODE_SELECTION_SPLIT`) | `src/analysis/decoding/anova_electrode_selection.py` (`assign_trial_partitions`, `apply_trial_partition`) |
| Same job, other analyses | `submit_block_transfer_dcc.sh` (`ANALYSIS=block_transfer`, N3b), `submit_task_transfer_dcc.sh` (`ANALYSIS=task_transfer`, §9) |

#### The call path

```
submit_stability_flexibility_cross_decoding_dcc.sh      loops tables x populations x condition sets
 └ sbatch_stability_flexibility_cross_decoding_dcc.sh
    └ run_stability_flexibility_cross_decoding_dcc.py    env vars -> args; validates; builds SAVE_DIR
       └ stability_flexibility_cross_decoding_dcc.main(args)
          ├ (i)  electrode definition -> a labels table (S, F, CPC, SPS, CPS, SPC)
          │        anova         load epochs -> assemble_long_df -> per_electrode_anova_labels
          │        csv           load_anova_labels + load_anova_label_electrodes(effect)
          │        power_traces  power_traces_conjunction.electrode_labels(runs)
          │        none          no table
          ├ groups: both / S_only / F_only (disjoint), plus the reference group 'all'
          ├ (ii) _build_roi_arrays: the ROI pseudopopulation, channels named '<subject>-<electrode>'
          │        load epochs -> selection split (decode side)  [ELECTRODE_SELECTION_SPLIT]
          │                    -> RT matching of the decode trials [RT_MATCH; writes rt_match_*.csv]
          │                    -> pseudopopulation
          ├ factors_are_crossed check; class definitions read from the conditions' declared levels
          ├ per decode: restrict to the group's electrodes -> activity control [ACTIVITY_CONTROL]
          ├ A4(0)   within-block decodes                               [16-cell condition set only]
          ├ A4(0b)  within-block 2x2 per definition group, circular cells skipped   [16-cell + groups]
          ├ A4(a)   per group: stab_to_stab, flex_to_flex, stab_to_flex, flex_to_stab
          ├ A4(c)   temporal generalization on TEMPGEN_GROUPS
          └ cross_decoding.json, accuracy_traces.npz, tempgen_*.npy, anova_labels.csv,
            rt_match_*.csv, figures, summary.txt
```

Every decode in the job goes through the same four steps:

```
cd.run_cross_decoding(arrays, roi, train_strings, test_strings)
 ├ build_cross_decoding_arrays   concatenate conditions; labels_train, labels_test, strata
 │                               (strata = the source condition, so folds stay balanced on
 │                               the labelling that is SCORED, not only the trained one)
 ├ make_decoder                  PCA (EXPLAINED_VARIANCE) -> LDA with equal class priors
 ├ cv_cm_jim_window_shuffle x2   true labels, then train labels permuted and refit (the null)
 └ _summarise                    confusion matrices -> accuracy per window x repeat
                                 -> time_perm_cluster, true vs shuffle, one-tailed, N_PERM
```

---

### 2. What A4 asks

The A1/A2 counts show whether the same electrodes carry both effects. They cannot
say whether those electrodes carry **one code** or **two codes that happen to
share electrodes**. A4 trains a classifier on one contrast and scores it on the
other, on the same trials:

- **stability** = congruency: incongruent (class 0) vs congruent (class 1);
- **flexibility** = switch type: switch (class 0) vs repeat (class 1).

`stab_to_flex` trains on congruency and scores the predictions against switch
type. If the axis that separates incongruent from congruent also separates switch
from repeat, the predictions track switch type and accuracy beats the shuffle null.

> **The transfer is signed.** Class 0 is paired with class 0: the classifier's
> "incongruent" is scored as "switch". A shared axis on which incongruent and
> switch trials both sit on the same side comes out **above** chance. A shared
> axis with the opposite pairing (incongruent with repeat) comes out reliably
> **below** chance. That is still a shared axis, not a null; see
> [Cross-decoding controls](#cross-decoding-controls) §5 before reporting it.

A transfer means nothing without its **ceiling**: the within-contrast decode of
the labelling it is scored on, on the same trials with the same folds.
`stab_to_flex` is read against `flex_to_flex`, and `flex_to_stab` against
`stab_to_stab`. The job runs all four in every group and compares them for you.

#### The designs

| Design | What is decoded | Runs when |
|---|---|---|
| **A4(0)** within-block | congruency inside 25%- and 75%-incongruent blocks; switch type inside 25%- and 75%-switch blocks, on all loaded electrodes | the condition set declares both proportions (`stimulus_experiment_conditions`) |
| **A4(0b)** within-block per group | the same 2×2 plus the two cross cells, on each definition group (CPC/SPS/CPS/SPC, or congruency/switch_type for main-effect labels), skipping the cells that group was selected on | as A4(0), and the route defines groups |
| **A4(a)** label transfer | the two transfers and the two ceilings, on each group | always |
| **A4(c)** temporal generalization | train at one window, test at every window: congruency within, switch type within, congruency → switch type | `TEMPGEN_GROUPS` is non-empty |

A4(a) is pooled over the block proportions: its classes are every incongruent
cell against every congruent cell, whichever condition set you use. Only
A4(0)/A4(0b) split by block.

---

### 3. The defaults you actually get

`run_stability_flexibility_cross_decoding_dcc.py` has its own defaults, used when
you run it directly (the synthetic dry runs). The submit script sets different
ones and passes them all through `sbatch --export`, so **a submitted job uses the
right-hand column**:

| Knob | Runner default (`python run_...`) | Submit-script default (`bash submit_...`) |
|---|---|---|
| `CONDITIONS` | `stimulus_experiment_conditions` (16 cells) | `stimulus_main_effect_conditions` (4 cells) |
| `ELECTRODE_DEFINITION` | `anova` | `anova` |
| `CONTRAST_MODE` | `proportion`, or read off the CSV folder | `condition`, or read off the CSV folder |
| `FDR_CORRECTION` | `fdr_bh` | `none` (raw p), or `flags` on the csv route |
| `WINDOW_TMIN` / `WINDOW_TMAX` | `0.0` / `0.5` s | `0.0` / `1.5` s |
| `WINDOW_SIZE` / `STEP_SIZE` | `20` / `10` samples | `64` / `16` samples (250 / 62.5 ms) |
| `ANOVA_LABEL_EFFECT` | `both` | `union` |
| `EPOCHS_ROOT_FILE` | required for real data | the `..._filterbank_hilbert_stat_func_ttest_zmax_20` file |
| `ROI`, `ELECTRODES`, `ALPHA` | `lpfc`, `sig`, `0.05` | same |
| `N_SPLITS`, `N_REPEATS`, `N_PERM`, `EXPLAINED_VARIANCE` | `5`, `10`, `500`, `0.8` | same |
| `ELECTRODE_SELECTION_SPLIT` | `false` | same |
| `RT_MATCH` (+ `RT_MATCH_BINS`, `_BALANCE`) | `none` (`10`, `equal`) | same |
| `ACTIVITY_CONTROL` | `none` | same |

So `bash submit_stability_flexibility_cross_decoding_dcc.sh` with nothing set is:
**main-effect groups** (congruency and switch-type main effects, raw p < 0.05,
window-mean HG over 0–1.5 s), fit in the job on the task-significant lPFC
electrodes, with the transfer pooled over both proportions. The within-block
designs A4(0)/A4(0b) do **not** run, because the 4-cell condition set has no block
factor. No selection split, no RT matching and no activity control run unless you
ask for them; each one, when set, adds a tag to the output folder (§13.1).

> **Stale defaults elsewhere.** [`analysis_guide.md`](analysis_guide.md) §17.4
> still describes the older submit defaults (csv route, 16-cell set, 0–0.5 s,
> 20/10 samples), and the §17.5 runbook's step 3 command
> (`ANOVA_LABELS_CSV=$COND_CSV bash submit_...`) no longer reads the table,
> because the default route is now `anova` (§4.2). This document describes the
> scripts as they are.

---

### 4. Electrode definitions

Three choices decide which electrodes are decoded, and they are easy to conflate:

1. **`ROI`** — which region (a key of `src/analysis/config/rois.py`: `lpfc`,
   `acc`, `dlpfc`, `parietal`, `occ`, `v1`, …).
2. **`ELECTRODES`** — which of that region's electrodes are loaded. `sig` keeps
   the electrodes whose high gamma beats their pre-stimulus baseline (read from
   `sig_chans_<subject>_<EPOCHS_ROOT_FILE>.json`, so the epochs file also picks the
   significance file); `all` keeps every electrode in the ROI. **The csv route
   ignores this** and always loads every ROI electrode.
3. **`ELECTRODE_DEFINITION`** — how the loaded electrodes are split into groups.

Every route except `none` produces a labels table with a binary `S` and `F` flag
per electrode. The groups are the three disjoint cells of that table, plus the
reference group:

| Group | Electrodes | Named, `CONTRAST_MODE=proportion` | Named, `CONTRAST_MODE=condition` |
|---|---|---|---|
| S and F | carry both effects | `both` | `both` |
| S only | carry the stability effect only | `S_only` | `congruency_only` |
| F only | carry the flexibility effect only | `F_only` | `switch_type_only` |
| reference | every loaded electrode, selected by nothing A4 decodes | `all` (`REFERENCE_GROUP`) | `all` |

`proportion` flags are the LWPC (congruency × incongruent proportion) and LWPS
(switch type × switch proportion) interactions; `condition` flags are the
congruency and switch-type main effects. Groups with fewer than `MIN_GROUP_SIZE`
(5) electrodes are skipped, with a line in the log. If a group happens to equal
the whole array (e.g. `both` in the synthetic data), the reference group is not
added a second time.

#### 4.1 `anova` — fit the ANOVA in the job (default)

```bash
bash submit_stability_flexibility_cross_decoding_dcc.sh                                 # main effects
CONTRAST_MODE=proportion bash submit_stability_flexibility_cross_decoding_dcc.sh        # LWPC / LWPS
WINDOW_TMIN=0.2 WINDOW_TMAX=0.7 FDR_CORRECTION=fdr_bh bash submit_stability_flexibility_cross_decoding_dcc.sh
```

- **What it fits:** one ANOVA per electrode on the window-mean high gamma over
  `[WINDOW_TMIN, WINDOW_TMAX]`, on the `ELECTRODES` set of `ROI`
  (`per_electrode_anova_labels`). An electrode is flagged when its p (or BH q,
  across electrodes) is below `ALPHA`. The flag ignores direction.
- **Knobs that matter:** `CONTRAST_MODE`, `WINDOW_TMIN`/`WINDOW_TMAX`,
  `FDR_CORRECTION` (`none` or `fdr_bh`; `flags` is refused because there is no
  saved table), `ALPHA`, `ELECTRODES`, `ANOVA_MODEL`.
- **`ANOVA_MODEL`** (condition mode only). `oneway` (default) tests congruency
  and switch type in two separate ANOVAs, each pooled over the other factor.
  `twoway` fits one Type III `congruency * switchType` ANOVA per electrode: each
  main effect is the equal-weight average of its two simple effects, so a switch
  effect cannot leak into the congruency test when the cells are unequal, and the
  other factor is taken out of the error term. The interaction is written to
  `anova_labels.csv` as `CXS` and counted against the three groups on the
  `interaction_electrodes` line of `summary.txt`; it does not change the groups.
  The folder gains `_twoway` after the correction.
- **`ELECTRODE_SELECTION_SPLIT=true`** fits the ANOVA on
  `ELECTRODE_SELECTION_FRAC` (0.3) of each subject's trials, stratified on
  congruency, task sequence and block, and decodes only the other 70%. The split
  is keyed on each trial's `metadata.trial_count`, so a physical trial cannot be
  in the selection half under one condition and the decode half under another.
  With the split, A4(0b) keeps the cells that would otherwise be circular. This is
  the "clean-ceiling" version of the csv run (see §8 step 2).
- **Writes** `anova_labels.csv` (the table it fit) into the save directory.
- **Save directory:**
  `results/<EPOCHS_ROOT_FILE>/cross_decoding_<roi>_window_<tmin>to<tmax>s_<electrodes>_anova_<mode>_<correction>/<CONDITIONS>/`,
  e.g. `cross_decoding_lpfc_window_0.0to1.5s_sig_anova_condition_none/stimulus_main_effect_conditions/`.

> **The split names its folder.** A split run writes to
> `..._anova_<mode>_<correction>_split<frac>s<seed>/` (e.g. `_split0.3s0`), so it
> no longer overwrites the unsplit run of the same settings, and `summary.txt`
> records it on its `electrode_selection_split` line. (Before 2026-09-30 neither
> was true; a split run from then shares the unsplit folder, and only the slurm
> log's `[trial-split]` lines tell them apart.) `SAVE_DIR=...` still overrides
> the whole path.

#### 4.2 `csv` — reuse a saved A1 table

```bash
ELECTRODE_DEFINITION=csv \
ANOVA_LABELS_CSV=$REPO/dcc_scripts/stats/results/$EPOCHS_ROOT_FILE/anova_conjunction_window_0.0to1.5s_sig_lpfc_condition_none \
    bash submit_stability_flexibility_cross_decoding_dcc.sh
```

- **`ELECTRODE_DEFINITION=csv` is required.** With any other route the submit
  script throws the table list away (it would only name folders after tables the
  job never reads), so `ANOVA_LABELS_CSV=... bash submit_...` on its own silently
  runs the in-job `anova` route instead. The first `echo` line of the submission
  says `anova_labels=none` when this happens.
- **`ANOVA_LABELS_CSV`** is the A1 `anova_labels.csv` or its result folder. Without
  it, the job uses the `ANOVA_LABELS_CSVS` array in the submit script (one
  condition-mode table as shipped), one job per entry.
- **`ANOVA_LABEL_EFFECTS`** (space-separated, default `union`) says which population
  of the table each job starts from; one job per name. The job restricts the
  table to that population, then decodes the disjoint groups left in it:
  - `union` — every electrode with either effect, so `both`, the two `*_only`
    groups and `all` in **one** job. This is the normal choice.
  - `both`, `congruency_only`, … — only that population; the other groups come
    out empty and are skipped. `all` is still decoded.
  - Names must belong to the table's mode: `lwpc`, `lwps`, `lwpc_only`,
    `lwps_only` for a proportion table; `congruency`, `switch_type`,
    `congruency_only`, `switch_type_only` for a condition table. The submit
    script skips the other mode's names with a message, and the runner refuses
    them.
- **`CONTRAST_MODE` is read off the table's folder name** (`..._<roi>_<mode>_<correction>`).
  The submit script passes the folder's mode whatever `CONTRAST_MODE` says; the
  runner, run directly, refuses a contradiction.
- **`ANOVA_LABEL_CORRECTION`** (`flags` default, `none`, `fdr_bh`) and
  **`ANOVA_LABEL_ALPHA`** become the job's `FDR_CORRECTION`/`ALPHA`. `flags`
  keeps the table's own 0/1 flags (whatever correction built it); `none` and
  `fdr_bh` re-threshold its saved p or q columns at `ANOVA_LABEL_ALPHA`.
- **`ELECTRODES` is ignored.** The ROI array holds every ROI electrode, so the
  `all` group is every lPFC electrode, not only the task-significant ones, even
  though the table itself was fit on the `sig` electrodes and the folder name
  still says `sig`. Controls for a csv run (the task transfer, §9) should
  therefore use `ELECTRODES=all`.
- **Unused but still in the folder name:** `WINDOW_TMIN`/`WINDOW_TMAX` and
  `ELECTRODES`. `ELECTRODE_SELECTION_SPLIT` is refused: a saved table has no
  record of which trials fit it.
- **Save directory:**
  ```
  results/<EPOCHS_ROOT_FILE>/cross_decoding_<roi>_window_<tmin>to<tmax>s_<electrodes>_csv_<mode>_<correction>/
      <CONDITIONS>/anova_label_selections/
      <table folder>__effect-<population>__correction-<c>__alpha-<a>__roi-all__<hash>/
  ```
  The folder repeats the table's own name, so the A1 window and correction are
  recoverable from the path.

> **Gotcha: the table was fit on the trials A4 decodes.** Each group's within
> decode of the effect that selected it (`stab_to_stab` on `congruency_only`,
> `flex_to_flex` on `switch_type_only`, both on `both`) is inflated by selection.
> The `all` group's ceilings are not. For numbers with no trial overlap anywhere,
> run the `anova` route with `ELECTRODE_SELECTION_SPLIT=true` (§4.1).

#### 4.3 `none` — no groups, just the loaded electrodes

```bash
ELECTRODE_DEFINITION=none bash submit_stability_flexibility_cross_decoding_dcc.sh                 # task-significant lPFC
ELECTRODE_DEFINITION=none ELECTRODES=all bash submit_stability_flexibility_cross_decoding_dcc.sh  # every lPFC electrode
ELECTRODE_DEFINITION=none ROI=occ bash submit_stability_flexibility_cross_decoding_dcc.sh         # another region
```

- **What it does:** no ANOVA, no table. The only group is the reference group,
  i.e. every electrode `ELECTRODES` loads. With `ELECTRODES=sig` that is every
  task-significant electrode of the ROI. This is the plain question "does this
  region's code transfer?", with no selection on either effect.
- **Temporal generalization** runs on that group by default (`TEMPGEN_GROUPS`
  defaults to `REFERENCE_GROUP` here, instead of `both`).
- **What does not run:** A4(0b) (no definition groups). A4(0) still runs if you
  pass the 16-cell set (`CONDITIONS=stimulus_experiment_conditions`).
- **Unused and left out of the folder name:** `WINDOW_TMIN`/`WINDOW_TMAX`,
  `CONTRAST_MODE`, `FDR_CORRECTION`, `ALPHA`, and every table setting.
- **`REFERENCE_GROUP` must be non-empty**; the runner refuses `''`.
- **No `anova_labels.csv`** is written.
- **Save directory:** `results/<EPOCHS_ROOT_FILE>/cross_decoding_<roi>_<electrodes>_none/<CONDITIONS>/`,
  e.g. `cross_decoding_lpfc_sig_none/stimulus_main_effect_conditions/`.

#### 4.4 `power_traces` — reuse finished windowed-ANOVA runs

```bash
ELECTRODE_DEFINITION=power_traces CONTRAST_MODE=proportion \
POWER_TRACES_RUN_DIR=/path/to/power_traces/run \
    bash submit_stability_flexibility_cross_decoding_dcc.sh
```

- **What it reads:** the within-electrode windowed ANOVA runs from the power-traces
  pipeline and their permutation cluster correction. An electrode is flagged when a
  cluster for the LWPC (LWPS) interaction survives anywhere in time. More sensitive
  to brief interactions than the window mean, and the groups become exactly the
  electrodes the power-trace figures call significant.
- **Run directories:** `POWER_TRACES_RUN_DIR` (one run whose ANOVA carried all
  four interactions, e.g. a `stimulus_experiment_conditions` run), or one per
  interaction with `POWER_TRACES_CPC`, `_SPS`, `_CPS`, `_SPC`.
- **`POWER_TRACES_CORRECTION`**: `fdr_bh` (default; BH across electrodes),
  `cluster` (raw cluster p, the older lab convention) or `none` (any surviving
  cluster). `POWER_TRACES_ROI` restricts the table to one ROI.
- **Needs no epochs** for the definition step (the decode still loads them).

> **Gotcha: pass `CONTRAST_MODE=proportion`.** This route always reads the
> interactions, but the submit script defaults `CONTRAST_MODE` to `condition`.
> Left at that, the groups are misnamed `congruency_only`/`switch_type_only`, and
> the A4(0b) circularity guard treats them as main-effect groups: it skips every
> decode of each group's contrast and drops the CPS/SPC groups.

---

### 5. Condition sets

`CONDITIONS` names a dict in `src/analysis/config/experiment_conditions.py`. A4
needs every condition to declare `congruency` **and** `switchType`, and needs the
two to cross (all four combinations present). Two sets qualify:

| `CONDITIONS` | Cells | Designs that run | Why pick it |
|---|---|---|---|
| `stimulus_main_effect_conditions` (**submit default**) | 4: `Stimulus_{i,c}{r,s}`, both proportions pooled | A4(a), A4(c) | about 4× the trials per cell, so fewer incomplete rows; folds stratified on congruency × switch type |
| `stimulus_experiment_conditions` (runner default) | 16: the full 2×2×2×2 | all four | the only set with block factors; folds stratified on all four factors |
| `response_main_effect_conditions` | 4: `Response_{i,c}{r,s}`, both proportions pooled | A4(a), A4(c) | the response-locked twin of the submit default; needs a `Response_...` epochs file |

`response_main_effect_conditions` and `response_experiment_conditions` are the
response-locked 4- and 16-cell sets. Pair them with a response-locked
`EPOCHS_ROOT_FILE` (`make_epoched_data.py` writes a `Response_...` file next to
each `Stimulus_...` one, with the same settings) and set `FIRST_TIME_POINT` to
that file's first sample (−1.0 for a −1.0 to 1.5 s epoch). With
`ELECTRODES=sig` the electrodes come from the response file's own significance
list, so they are not exactly the stimulus run's; the log prints the count.

Single-factor sets (`stimulus_congruency_conditions`, …) are
refused: they are separate epoch sets over the same trials, so the transfer would
be scored on trials it trained on. Confounded sets (`stimulus_iS_cR_err_conditions`
and siblings) are refused: congruency and switch type split their trials
identically, so a "transfer" would be the within decode. `CONDITIONS="a b"`
submits one job per set.

---

### 6. Parameters

All are environment variables; nothing needs a file edited. Defaults below are
the submit script's (§3).

#### 6.1 Data and electrodes

| Variable | Default | Notes |
|---|---|---|
| `EPOCHS_ROOT_FILE` | the `_ttest_zmax_20` file | Also picks the `sig_chans` file. Export it once so every script agrees. |
| `DATA_SOURCE` | `real` | `synthetic` builds a pseudopopulation with a planted answer (§7.1). |
| `SYNTHETIC_CODE` | `shared` | `shared` must transfer; `orthogonal` must not. |
| `CONDITIONS` | `stimulus_main_effect_conditions` | §5. Space-separated for several jobs. |
| `ROI` | `lpfc` | A key of `config/rois.py`. |
| `ELECTRODES` | `sig` | `sig` or `all`. Ignored on the csv route. |
| `REFERENCE_GROUP` | `all` | Name of the unselected group; `''` drops it (not allowed with `none`). |
| `MIN_GROUP_SIZE` | `5` | Groups with fewer electrodes are skipped. |

#### 6.2 Electrode definition

| Variable | Default | Used by | Notes |
|---|---|---|---|
| `ELECTRODE_DEFINITION` | `anova` | – | `anova`, `csv`, `power_traces`, `none` (§4). |
| `CONTRAST_MODE` | `condition` | anova, power_traces | Read off the folder on csv. Set `proportion` for power_traces. |
| `WINDOW_TMIN` / `WINDOW_TMAX` | `0.0` / `1.5` | anova | The ANOVA window, seconds from stimulus onset. Not the decoding window. |
| `FDR_CORRECTION` | `none` (`flags` on csv) | anova, csv | `none` = raw p; `fdr_bh` = BH across electrodes. |
| `ANOVA_MODEL` | `oneway` | anova + condition | `twoway` = one congruency x switch type ANOVA, plus the interaction count (§4.1). |
| `ALPHA` | `0.05` | anova, csv, power_traces | |
| `ELECTRODE_SELECTION_SPLIT` | `false` | anova | Fit on 30%, decode 70% (§4.1). |
| `ELECTRODE_SELECTION_FRAC` / `_SEED` | `0.3` / `0` | anova + split | |
| `ANOVA_LABELS_CSV` | the script's list | csv | One table or its folder. |
| `ANOVA_LABEL_EFFECTS` | `union` | csv | Space-separated populations; one job each. `ANOVA_LABEL_EFFECT` (one name) also works. |
| `ANOVA_LABEL_CORRECTION` / `_ALPHA` | `flags` / `0.05` | csv | Become `FDR_CORRECTION` / `ALPHA`. |
| `ANOVA_LABEL_ROI` | unset | csv | Only if the table has a `roi` column. |
| `POWER_TRACES_RUN_DIR` or `POWER_TRACES_CPC`/`_SPS`/`_CPS`/`_SPC` | unset | power_traces | |
| `POWER_TRACES_CORRECTION` / `POWER_TRACES_ROI` | `fdr_bh` / unset | power_traces | |

#### 6.3 Decoding

| Variable | Default | Notes |
|---|---|---|
| `WINDOW_SIZE` / `STEP_SIZE` | `64` / `16` | Samples at 256 Hz: 250 ms windows every 62.5 ms, 37 windows over −1.0 to 1.5 s. |
| `N_SPLITS` | `5` | Folds; or random resamples per repeat when `FRAC_TRAIN` is set. |
| `N_REPEATS` | `10` | Repeats of the fold split. **The samples of the cluster test** and the main runtime lever. Temporal generalization uses half (at least 2). |
| `FRAC_TRAIN` | unset | Unset = `StratifiedKFold`, (N_SPLITS−1)/N_SPLITS train. Set (e.g. `0.5`) for `StratifiedShuffleSplit` at that fraction. Also a probe for fold leakage ([Cross-decoding controls](#cross-decoding-controls) §6). |
| `EXPLAINED_VARIANCE` | `0.8` | PCA variance kept, refit per fold. |
| `N_PERM` | `500` | Permutations for each cluster test. |
| `TEMPGEN_GROUPS` | `both` (`all` under `none`) | Comma-separated. `''` skips A4(c). `both,all` adds the unselected matrix. Each matrix costs `n_windows²` predictions. |
| `TRAIN_LABEL` / `TEST_LABEL` | unset | One decode instead of the battery: `stability`/`congruency`, `flexibility`/`switchType`. Goes to a `train_<x>_test_<y>/` subfolder and has no ceiling comparison. |
| `SAMPLING_RATE` / `FIRST_TIME_POINT` | `256` / `-1.0` | Only label the figure time axes. Change `FIRST_TIME_POINT` for an epoch that does not start at −1.0 s. |
| `SEED` | `0` | Seeds the folds, the ROI-array padding and the cluster tests. |
| `SAVE_DIR` | derived | Overrides the whole output path. |

#### 6.4 RT matching

Incongruent and switch trials are slower (in `combinedData.csv`, correct trials:
+153 ms and +197 ms per subject on average). In stimulus-locked data, activity
that tracks time-to-response then differs between the levels of both factors, and
a transfer can come from that shared latency rather than a shared code.
`RT_MATCH` subsamples the decode trials, per subject, so every combination of the
decoded factors has the same RT distribution
([RT matching](#rt-matching) has the method).

| Variable | Default | Notes |
|---|---|---|
| `RT_MATCH` | `none` | `rt`: the RT-matched subset. `random`: its control, the same number of trials per subject and cell drawn without regard to RT. Compare `rt` with `random`, not with `none`: matching keeps about half the trials, and `random` pays the same cost. |
| `RT_MATCH_BINS` | `10` | Quantile RT bins per subject. 10 leaves ~+2 / +1 ms (i − c / s − r, n.s.) on the behavioural data; 5 leaves i − c at +8 ms (p = 0.03). |
| `RT_MATCH_BALANCE` | `equal` | `equal`: the same count per cell and bin. `proportional`: keep the cells' size ratios. |
| `RT_MATCH_WITHIN` | unset | Extra strata, comma-separated, e.g. `incongruent_proportion,switch_proportion` to match within each block type as well. |
| `RT_MATCH_GROUPS` | the decoded factors | Override which factors are matched (A4: `congruency`, `switchType`; N3b / task transfer: the design's contrast and transfer factor). |
| `RT_MATCH_SEED` | `SEED` | Seeds the draw. Use the same seed for the `rt` and `random` runs. |

- Matching runs on the decode trials only, after `ELECTRODE_SELECTION_SPLIT`; the
  `anova` route's electrode definition still uses its own (unmatched) trials.
- The default matches the four congruency × switch-type cells pooled over blocks,
  which is what A4(a) decodes. The within-block designs A4(0)/A4(0b) (16-cell set)
  compare classes inside one block, so for them add
  `RT_MATCH_WITHIN=incongruent_proportion,switch_proportion`.
- Each mode gets its own folder: `..._rtmatch10/`, `..._rtrandom10/` (plus
  `_proportional`, `_within-...`, `_groups-...`, `_seed<n>` when those are
  non-default).
- It writes `rt_match_<factors>_balance.csv` (per subject × cell: counts and RTs
  before/after), `_contrasts.csv` (per-subject RT difference per factor) and
  `_summary.csv` (across subjects: mean and one-sample t, before/after), and adds
  an `RT matching of the decode trials` block to `summary.txt`. The `after` row
  of `_summary.csv` is the "residual RT difference" to report.
- A subject left with no trials stops the job: its channels are in every
  pseudo-trial, so it cannot drop out. Lower `RT_MATCH_BINS` if that happens.
- After matching, each electrode's NaN trials are dropped and every electrode is
  subsampled to the fewest clean trials per condition (the ordinary decoder's
  builder). How many each condition keeps is the `Decoded pseudo-trials` block of
  `summary.txt` (`pseudo_trials` in `cross_decoding.json`; older runs have it
  only as the log line `condition '<name>': subsampling to N trials`, see
  [Changes to A4](#changes-to-a4)). It is set by the subject with the fewest matched trials, not by the
  "kept … of … trials" total. The subset is random, so the matched RT
  distributions carry over.
- Synthetic data have no RTs, so `RT_MATCH` is refused there.
- It works for `ANALYSIS=block_transfer` and `task_transfer` too (same knobs).

```bash
ELECTRODE_DEFINITION=none RT_MATCH=rt     bash submit_stability_flexibility_cross_decoding_dcc.sh
ELECTRODE_DEFINITION=none RT_MATCH=random bash submit_stability_flexibility_cross_decoding_dcc.sh
```

#### 6.5 Overall-activity control

| Variable | Default | Notes |
|---|---|---|
| `ACTIVITY_CONTROL` | `none` | `remove_mean`: subtract each subject's mean across the decoded electrodes, per pseudo-trial and time point, so only the pattern across electrodes is decoded. `mean_only`: decode each subject's mean alone, the uniform part only. |

- Applied to every decode in the job (A4(0), A4(0b), A4(a), A4(c); N3b and task
  transfer too), per electrode group after restriction, so a subject's mean is over
  the electrodes that group decodes.
- Each mode gets its own folder (`..._remove_mean/`, `..._mean_only/`); the tags
  stack with the split and RT-matching ones.
- `summary.txt` gets an `activity_control` line and, per group, what it did
  (subjects, features, and the single-electrode subjects `remove_mean` empties).
- How to read it, and what it cannot rule out:
  [Overall-activity control](#overall-activity-control).

```bash
ELECTRODE_DEFINITION=none ACTIVITY_CONTROL=remove_mean bash submit_stability_flexibility_cross_decoding_dcc.sh
ELECTRODE_DEFINITION=none ACTIVITY_CONTROL=mean_only   bash submit_stability_flexibility_cross_decoding_dcc.sh
```

---

### 7. How to run it

#### 7.1 Dry run on synthetic data (minutes, no data)

The synthetic pseudopopulation has 40 channels, 16 conditions × 40 trials and 32
time samples, with congruency and switch type planted on either the same axis
(`shared`) or orthogonal axes (`orthogonal`). Channels 0–19 are labelled `S_only`,
20–39 `F_only`, and all 40 `both`.

```bash
cd dcc_scripts/decoding
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
DATA_SOURCE=synthetic SYNTHETIC_CODE=shared     WINDOW_SIZE=16 STEP_SIZE=8 \
    python run_stability_flexibility_cross_decoding_dcc.py
DATA_SOURCE=synthetic SYNTHETIC_CODE=orthogonal WINDOW_SIZE=16 STEP_SIZE=8 \
    python run_stability_flexibility_cross_decoding_dcc.py
DATA_SOURCE=synthetic ELECTRODE_DEFINITION=none WINDOW_SIZE=16 STEP_SIZE=8 \
    python run_stability_flexibility_cross_decoding_dcc.py
```

- The window must fit in 32 samples, hence `WINDOW_SIZE=16` (3 windows at
  `STEP_SIZE=8`).
- Single-threaded BLAS matters off the cluster: the LDA fits are small, and with
  the default threading three runs on a 4-core machine were still in the first
  design after 13 minutes; with the `export` line they finished in minutes.
- Output goes to `results/synthetic_<code>/...`, never to a real run's folder.
- **Planted answer:** under `shared` the transfers beat shuffle and keep most of
  their ceiling; under `orthogonal` both ceilings beat shuffle and the transfers
  sit at shuffle. If that does not happen, a real-data null means nothing.
- The synthetic data have no pre-stimulus period, but the time axis still starts
  at `FIRST_TIME_POINT` (−1.0), so ignore the axis labels on these figures.
- `bash submit_... ` with `DATA_SOURCE=synthetic WINDOW_SIZE=16 STEP_SIZE=16`
  runs the same thing as a cluster job.

§8.1 shows what `summary.txt` looks like for these runs.

#### 7.2 The real runs

Set the shell up once (the same as the [`analysis_guide.md`](analysis_guide.md)
§17.5 runbook):

```bash
REPO=/hpc/home/$USER/coganlab/$USER/GlobalLocal
cd $REPO/dcc_scripts/decoding
export EPOCHS_ROOT_FILE=Stimulus_-1.0to1.5sec_decFactor_8_outliers_10_drop_and_nan_thresh_perc_5.0_70.0-150.0_Hz_padLength_1.5s_filterbank_hilbert_stat_func_ttest_zmax_20
COND_CSV=$REPO/dcc_scripts/stats/results/$EPOCHS_ROOT_FILE/anova_conjunction_window_0.0to1.5s_sig_lpfc_condition_none
```

Then, depending on the question:

| Question | Command |
|---|---|
| Does lPFC's code transfer at all? | `ELECTRODE_DEFINITION=none bash submit_stability_flexibility_cross_decoding_dcc.sh` |
| … on every lPFC electrode? | `ELECTRODE_DEFINITION=none ELECTRODES=all bash submit_...` |
| Does it transfer in each main-effect population (saved table)? | `ELECTRODE_DEFINITION=csv ANOVA_LABELS_CSV=$COND_CSV bash submit_...` |
| The same, with no selection/decode trial overlap | `ELECTRODE_SELECTION_SPLIT=true bash submit_...` (own `..._split0.3s0` folder) |
| In the LWPC/LWPS populations | `CONTRAST_MODE=proportion bash submit_...` (in-job) or `ELECTRODE_DEFINITION=csv ANOVA_LABELS_CSV=<a ..._proportion_... table> bash submit_...` |
| With the within-block designs too | add `CONDITIONS=stimulus_experiment_conditions` |
| With the unselected temporal-generalization matrix | add `TEMPGEN_GROUPS=both,all` |
| The task-transfer positive controls | `bash submit_task_transfer_dcc.sh` (§9) |
| Is the transfer a response-time difference? | `ELECTRODE_DEFINITION=none RT_MATCH=rt bash submit_...` **and** `... RT_MATCH=random ...` (§6.4) |
| … seen from the response? | `ELECTRODE_DEFINITION=none CONDITIONS=response_main_effect_conditions EPOCHS_ROOT_FILE=Response_... bash submit_...` (§5) |
| Is it a uniform rise in activity? | `ELECTRODE_DEFINITION=none ACTIVITY_CONTROL=remove_mean bash submit_...` **and** `... ACTIVITY_CONTROL=mean_only ...` (§6.5) |

Run the `none` job first. It is the cheapest (one group) and is the reference
every grouped run is compared with. §13.2 has the confound controls as one
ordered script, with the flags that keep them cheap.

#### 7.3 Before you submit

- Check the submission lines the script echoes: `condition=`, `anova_labels=`,
  `effect=`, `definition=`, `contrast=`, `correction=`. They are what the job will
  run. `definition=anova` when you meant to pass a table means you left out
  `ELECTRODE_DEFINITION=csv`.
- `TEMPGEN_GROUPS` and `SAVE_DIR` are carried by `--export=ALL` from your
  environment, not from the explicit export list (commas would cut
  `TEMPGEN_GROUPS=both,all` at the first comma). Setting them on the command line
  as above works.
- Logs go to `out/slurm_<jobid>_<jobname>.out` in the directory you submitted
  from. The top of the file prints every setting and the save directory.

#### 7.4 Cost

Each group runs 4 decodes (true + shuffle each) of `N_REPEATS × N_SPLITS` fits
per window, plus 6 cluster tests; temporal generalization adds 3 matrices per
group in `TEMPGEN_GROUPS` at `n_windows²` predictions each. A csv `union` job
decodes up to 4 groups and is the heaviest. The wrapper asks for 16 h; if a job
runs out, resubmit with `SBATCH_TIMELIMIT=36:00:00 bash submit_...`, or halve the
work with `N_REPEATS=5`.

---

### 8. Outputs and how to read them

#### 8.0 The files

Everything goes to the save directory of §4.

| File | Contents | Read it for |
|---|---|---|
| `summary.txt` | Settings, then every design's numbers and the reading guide | **Start here** |
| `cross_decoding.json` | The same numbers per design and group: per-window `significant_windows` (cluster-corrected), `cluster_p` (despite the name, the **uncorrected per-window** permutation p; its floor is 1/(N_PERM+1), and an isolated window with a small p is not significant), `n_below_ceiling`, `retained`, and `activity_control` (what the control did to that group); also `rt_match` (the matching summary) and `pseudo_trials` (the decoded pseudo-trials per condition and per class, `cd.pseudo_trial_counts`). Arrays longer than 64 values are dropped | Tables and scripts; §13.3 compares runs from it |
| `accuracy_traces.npz` | Label-transfer accuracy per window × repeat. Keys `labeltransfer_<group>_<direction>_true` / `_shuffle` | Re-plotting, your own statistics |
| `tempgen_<name>.npy` | Temporal-generalization matrix, train window × test window, e.g. `tempgen_stability_flexibility_cross_both.npy` | A4(c) |
| `anova_labels.csv` | The per-electrode definition table the groups came from (`anova`, `csv`, `power_traces`) | Which electrodes are in which group |
| `rt_match_<factors>_{balance,contrasts,summary}.csv` | With `RT_MATCH` set: per subject × cell counts and RTs, per-subject RT differences, and their across-subject test, before/after (§6.4). In a `random` run they show the RT costs left in place | The residual RT difference to report (§13.4) |
| `cross_decoding_summary.png` | Overview: A4(0) bar charts (top left, empty without block factors), the `stab_to_flex` trace per group (top right), up to three temporal-generalization matrices (bottom) | A first look |
| `<direction>_<group>__cross_decoding.{png,pdf,eps}` | One figure per group × direction: true accuracy against shuffle, ±1 SD over repeats, bars where the cluster test is significant | The figures to show |

Window times are window **centres**. With 64-sample windows, a window centred at
*t* covers *t* ± 125 ms, so the first window with no pre-stimulus sample is
centred at +0.125 s, and the last window entirely before the stimulus is centred
at −0.125 s.

#### 8.1 What `summary.txt` looks like

The layout, with `…` for numbers (written by `write_summary`):

```
========================================================================
STABILITY vs FLEXIBILITY — A4 CROSS-DECODING
========================================================================
           data_source: real
  electrode_definition: csv
       reference_group: all
 electrode_group_sizes: {'both': …, 'congruency_only': …, 'switch_type_only': …, 'all': …}
electrode_selection_split: off (electrodes selected on the same trials that are decoded)
              rt_match: off | RT-matched; groups=…, within=['subject'], bins=10, … | count-matched random control …
      activity_control: none | remove_mean (…) | mean_only (…)
                window: [0.0, 1.5]s
               …        (every other setting of the run)
------------------------------------------------------------------------
RT matching of the decode trials:                        <- RT_MATCH runs only
   [rt-match] RT-matched, groups=['congruency', 'task_sequence'] n_bins=10 …: kept … of … trials (…%)
   [rt-match]   congruency (i - c): mean per-subject RT difference +… ms before -> +… ms after (t=…, p=…)
   [rt-match]   task_sequence (s - r): …
------------------------------------------------------------------------
Decoded pseudo-trials. Every electrode is subsampled to the fewest clean
trials of any electrode in a condition, so the subject with the fewest
trials sets the count; every electrode group decodes these same rows:
   Stimulus_ir=…  Stimulus_is=…  Stimulus_cr=…  Stimulus_cs=…
   congruency: c=…  i=…
   switchType: r=…  s=…
   total=…; the label transfer trains on ~… of them per fold
------------------------------------------------------------------------
A4(0) within-block decoding baseline (Fig 9):            <- 16-cell runs only
   congruency (LWPC) | block 25% incongruent: mean acc=… peak=… sig windows=k/n
   congruency (LWPC) | block 75% incongruent: mean acc=… peak=… sig windows=k/n
      Δ(block) on mean accuracy = …
   switchType (LWPS) | block 25% switch: …
------------------------------------------------------------------------
A4(0b) per-group within-block 2x2 (…diagonal cell is omitted by design):
   [congruency] n_electrodes=… ignored cell=('congruency', 'any block')
       switchType by switch_proportion [25%]: mean acc=… sig=k/nw
------------------------------------------------------------------------
A4(a) label transfer by group. …
   [both] activity control: remove_mean over … subjects (…)   <- ACTIVITY_CONTROL runs only
   [both] stab_to_stab: mean acc=… peak=… (shuffle …) sig windows=k/n
   [both] flex_to_flex: …
   [both] stab_to_flex: mean acc=… peak=… (shuffle …) sig windows=k/n
         vs flex_to_flex, its ceiling: below it in m windows; keeps X% of it above chance
   [both] flex_to_stab: …
         vs stab_to_stab, its ceiling: …
   [congruency_only] …    [switch_type_only] …    [all] …
------------------------------------------------------------------------
A4(c) temporal generalization (Fig 10):
   stability (within) [both]: mean diagonal=… mean off-diagonal=… (… code)
   flexibility (within) [both]: …
   stability->flexibility (cross) [both]: …
========================================================================
Reading: …
```

#### 8.2 Reading it, in order

**Step 1 — the log.** Before any number, check in the slurm `.out`:

- `ROI 'lpfc' pseudopopulation: N channels (sig electrodes)` and the dropped-electrode
  summary above it;
- `decoded electrode groups: both=… congruency_only=… switch_type_only=… all=…`,
  and any `has N electrodes in ROI (< 5); skipping` line;
- `conditions: K decodable cells` (4 or 16) and the `block levels:` line, which
  says whether A4(0)/A4(0b) ran.

**Step 2 — the ceilings.** For each group, `stab_to_stab` and `flex_to_flex` must
have significant windows. A transfer is scored against the ceiling of the
labelling it predicts, and if that ceiling never beats shuffle the transfer is
uninterpretable: `summary.txt` then prints `keeps n/a (its ceiling never beats
shuffle)`. On the csv and unsplit anova routes, a group's ceiling on its **own**
selecting effect is inflated by selection (§4.2); read the `all` group's
ceilings, or the split run's, for honest ones.

**Step 3 — each transfer against its ceiling.** Three numbers per direction:

- `sig windows=k/n` — windows where the transfer beats its refit shuffle null,
  cluster-corrected over time;
- `below it in m windows` — windows where the ceiling beats the transfer
  (the same cluster test, ceiling vs transfer);
- `keeps X% of it above chance` — over the windows where the ceiling beats
  shuffle, (transfer − 0.5) / (ceiling − 0.5). 100% is full transfer, 0% none.

| Ceiling | Transfer | Reading |
|---|---|---|
| never beats shuffle | anything | **Uninterpretable.** There is no code to transfer. |
| beats shuffle | beats shuffle, 0 windows below ceiling, keeps ≈ 100% | **One shared axis.** |
| beats shuffle | beats shuffle, some windows below ceiling, keeps 20–80% | **Partial overlap.** Report the share; do not round it to yes or no. |
| beats shuffle | 0 sig windows, keeps ≈ 0% | **Separable codes** — both contrasts are decodable but along different axes. |
| beats shuffle | reliably below shuffle, keeps < 0% | **Anti-aligned axis** (incongruent with repeat). Check the class ordering first ([Cross-decoding controls](#cross-decoding-controls) §5). |
| – | transfer above its own ceiling, or significant well before stimulus onset | **Artifact** (F3, [Cross-decoding controls](#cross-decoding-controls) §6). |

**Step 4 — both directions.** `stab_to_flex` and `flex_to_stab` should agree. If
only one transfers, the axis learned from the weaker contrast is noisier, so it
generalizes worse; that is a difference in code strength, not in code geometry.

**Step 5 — groups against `all`.** The prediction for a shared code is that
`both` transfers and the `*_only` groups do not. Compare every group with `all`,
which no effect selected. Groups differ in size and accuracy grows with
electrodes, so compare the `keeps X%` shares (each relative to its own
ceiling), not raw accuracies.

**Step 6 — the pre-stimulus windows.** Congruency and switch type cannot be
decoded before the stimulus. Significant windows centred before −0.125 s are an
artifact meter, not a result ([`analysis_guide.md`](analysis_guide.md) §17 records
them in the earlier real runs). `FRAC_TRAIN=0.5` is the quick probe: a cluster
that shrinks with the training set is fold leakage.

**Step 7 — temporal generalization.** Open the matrices, not just the summary
line. Train time is on the y-axis, test time on the x-axis. A bright diagonal
only is a code that changes over time; a bright square is a stable one. The
`cross` matrix shows whether congruency trained at one time predicts switch type
at another. The summary's `sustained/stable` vs `diagonal/phasic` label is a
threshold (mean off-diagonal > 0.55) over the whole matrix, baseline included, and
the matrices have no shuffle null or statistic, so treat them as descriptive.

**Step 8 — the controls.** A single run cannot rule out that the transfer is a
response-time difference or a uniform rise in activity; that takes comparing runs
(§13.3) and the reading rules of §13.4–13.5. In each control run, first check the
`rt_match` / `activity_control` lines say what you intended, and for `RT_MATCH=rt`
that the residual RT difference in the `RT matching` block is near 0.

**Step 9 — within-block (16-cell runs only).** A4(0) lists each block's mean
accuracy and `Δ(block) = high − low`. A negative Δ for congruency means congruency
is less decodable in 75%-incongruent blocks, the direction LWPC predicts. Δ is a
difference of means over **all** windows, baseline included, with no test of its
own, so read it with the traces. A4(0b) lists the per-group cells, with the
circular one named on each group's `ignored cell=` line.

#### 8.3 Things the numbers do not tell you

- **The p-values are optimistic.** The samples of every cluster test are CV
  repeats of the same trials, not subjects, and the pseudopopulation concatenates
  electrodes from different patients whose trials were never recorded together.
  Treat `n_sig_windows` as a within-dataset reliability check.
- **`mean acc` and `peak` in A4(a) are averaged over every window, including the
  second before the stimulus.** They are diluted and are not the post-stimulus
  accuracy. Read the traces, or average `accuracy_traces.npz` over the windows you
  care about.
- **A transfer at chance is only a result next to a ceiling that is not.**
  [Cross-decoding controls](#cross-decoding-controls) §2 is the rule, and
  the task-transfer T1/T3 controls (§9) show the pipeline can carry a code from
  one trial population to another.

---

### 9. The task-transfer positive controls

The same job, run with `ANALYSIS=task_transfer` by its own launcher. It asks
whether the pipeline can transfer a code at all, using factors that should
transfer. It uses the N3b machinery: each contrast is trained in one level of
another factor and tested in the other level, uncentered and centered, on every
electrode of the ROI, with no groups and no ANOVA.

| Design | Decoded | Train → test | Condition set |
|---|---|---|---|
| T1 | task (global vs local) | congruent → incongruent trials (and back) | `stimulus_task_by_congruency_conditions` |
| T2 | task | repeat → switch trials | `stimulus_task_by_switch_type_conditions` |
| T3 | congruency | global-task → local-task trials | `stimulus_task_by_congruency_conditions` |
| T4 | switch type | global-task → local-task trials | `stimulus_task_by_switch_type_conditions` |

```bash
cd dcc_scripts/decoding
bash submit_task_transfer_dcc.sh                    # lpfc, task-significant electrodes
ELECTRODES=all bash submit_task_transfer_dcc.sh     # every lpfc electrode: pairs with a csv A4 run
DATA_SOURCE=synthetic SYNTHETIC_CODE=congruency_specific N_REPEATS=5 WINDOW_SIZE=16 STEP_SIZE=8 \
    bash submit_task_transfer_dcc.sh                # planted: T1 fails, T2 transfers
```

- **Knobs:** `EPOCHS_ROOT_FILE`, `ROI`, `ELECTRODES`, `DATA_SOURCE`,
  `SYNTHETIC_CODE` (`shared`, `congruency_specific`, `carryover`), `WINDOW_SIZE`,
  `STEP_SIZE`, `N_SPLITS`, `N_REPEATS` (balanced resamples), `N_PERM`, `SEED`.
  Run it on the same `ROI`, `ELECTRODES` and epochs file as the A4 run it controls.
- **Output:** `results/<EPOCHS_ROOT_FILE>/task_transfer_<roi>_<electrodes>_w<W>s<S>/pooled_design_conditions/`
  with `summary.txt`, `task_transfer.json`, `task_transfer_traces.npz` and one
  figure per design × centering × direction. The layout and the 2×2 table in
  `summary.txt` are the N3b ones ([N3b block transfer](#n3b-block-transfer)
  Part 3), with the levels printed as congruent/incongruent, repeat/switch,
  global/local.
- **Reading, in order:**
  1. **T1** is the clean control: task learned on congruent trials should keep
     most of its within accuracy on incongruent trials. If it does, a null A4
     transfer is not a pipeline failure.
  2. **The `EFFECT SIZE` line** prints within-level task accuracy (T1) next to
     within-level congruency accuracy (T3). The task cue is drawn with the
     stimulus, so task is large and partly visual; the further apart the two are,
     the less T1 says about a congruency-sized code.
  3. **T3** is the control at congruency's own effect size. Put its `keeps X%`
     beside A4's `stab_to_flex`: congruency transferring across task while failing
     to transfer to switch type is the "separable codes" result.
  4. **T2/T4** carry a confound: on a switch trial the previous task was the
     other one, so leftover previous-task activity flips between the two levels. A
     drop there is expected even with one task code. A `PRE-STIMULUS` line on a
     task design is expected for the same reason; on T3/T4 it is an
     `ARTIFACT FLAG`.

The rationale for these controls is
[Cross-decoding controls](#cross-decoding-controls) §3.5; the block-transfer
counterpart (X1–X3, X2b) is [N3b block transfer](#n3b-block-transfer).

---

### 10. Known issues and gaps

1. **`ANOVA_LABELS_CSV` is silently ignored unless `ELECTRODE_DEFINITION=csv`**
   (§4.2). The §17.5 runbook command in `analysis_guide.md` predates the default
   change and now runs the `anova` route.
2. ~~`ELECTRODE_SELECTION_SPLIT` is not in the folder name or `summary.txt`~~
   Fixed 2026-09-30 (§4.1); earlier split runs still share the unsplit folder.
3. **On the csv route, `ELECTRODES` and the window are ignored but still name the
   folder** (§4.2).
4. **`power_traces` needs `CONTRAST_MODE=proportion`** by hand (§4.4).
5. **A4(a) `mean acc` includes the baseline** (§8.3). There is no post-stimulus
   summary for label transfer, unlike N3b's table.
6. **Temporal generalization has no null** (§8.2 step 7).
7. **Pre-stimulus significance in selected groups.** The earlier real A4 runs
   showed cross-decode clusters before stimulus onset
   ([`analysis_guide.md`](analysis_guide.md) §17, caveat). In the 2026-09-29 runs
   they appear in the main-effect-selected `both` group (anova and csv routes) and
   in the csv run's 398-electrode `all`, but not in the 171 task-significant
   electrodes of the `none` run. The likeliest route is block structure (pooled
   cells are confounded with block type, and the one-way main-effect ANOVA has no
   block term); [Cross-decoding controls](#cross-decoding-controls) §6 has the
   diagnosis. Any transfer needs its pre-stimulus windows reported next to it.
8. **Resamples are not subjects** (§8.3); there is no leave-one-subject-out for A4.
9. **The transfer sits where RT differs.** In the 2026-09-29 `none` run (171
   task-significant lPFC electrodes) both transfers are significant only from the
   window centred at +0.62 s (median correct RT ~1.17 s), and incongruent and
   switch trials are both slower. Report the RT-matched run (§6.4) against its
   `random` control, and the response-locked run (§5), next to it (§13).
10. **No formal test between runs.** Whether a control "keeps a similar share" is
    judged against the spread across seeds (§13.4), not tested; there is no
    permutation test of one run's transfer against another's.
11. **`ACTIVITY_CONTROL` and `RT_MATCH` are wired into this job only.** The
    functions work on any epochs structure or ROI arrays, but the ordinary decoding
    and power-trace jobs do not call them yet ([RT matching](#rt-matching),
    [Overall-activity control](#overall-activity-control)).

---

### 11. Checklist

```
Running (§13.2 has the commands)
[ ] export EPOCHS_ROOT_FILE once; set every other knob per command, not with export
[ ] synthetic dry runs: shared transfers, orthogonal does not
[ ] ELECTRODE_DEFINITION=none                               (the ungrouped reference run)
[ ] RT_MATCH=rt and RT_MATCH=random, same SEED               (RT control and its trial-count control)
[ ] CONDITIONS=response_main_effect_conditions + a Response_ epochs file   (response-locked)
[ ] ACTIVITY_CONTROL=remove_mean and =mean_only              (pattern vs overall activity)
[ ] RT_MATCH=rt/random + ACTIVITY_CONTROL=remove_mean        (both controls at once)
[ ] bash submit_task_transfer_dcc.sh                         (positive controls, same electrodes)
[ ] SEED=1, SEED=2 with their own SAVE_DIR                   (noise floor)
[ ] groups only if claimed: ELECTRODE_SELECTION_SPLIT=true   (clean ceilings; own folder)
    (or ELECTRODE_DEFINITION=csv ANOVA_LABELS_CSV=... for the saved table; check the echo lines)

Reading (§8.2, §13.3-13.5)
[ ] log: group sizes, skipped groups, cells, block levels, rt-match / activity-control lines
[ ] every ceiling (stab_to_stab, flex_to_flex) beats shuffle   <- else stop
[ ] no significant windows centred before -0.125 s             <- else stop
[ ] per group and direction: sig windows, windows below ceiling, share kept
[ ] both directions agree (or the asymmetry is reported)
[ ] RT-matched: residual RT ~0; rt vs random share kept, against the seed spread
[ ] remove_mean / mean_only share kept vs baseline
[ ] T1 transfers; T3 share set beside A4's share
[ ] groups compared by share kept, against 'all', split run only
[ ] fill in the report block (§13.7)
```

---

### 12. Tests

Run outside the cluster with `pip install -e . pytest` then
`python -m pytest -o addopts="" tests/analysis/decoding -q`.

| Test file | Pins |
|---|---|
| `test_cross_decoding.py` | the two label vectors, stratification on the condition cell, padding handling, equal priors, shared-transfers/orthogonal-does-not, `frac_train`, temporal generalization |
| `test_cross_decoding_condition_scheme.py` | class definitions read from declared levels, crossed vs confounded sets, 4- vs 16-cell sets, the `none` route decoding only the loaded electrodes |
| `test_cross_decoding_electrode_groups.py` | channel keys, disjoint groups, the reference group, the csv `union` and raw-correction behaviour |
| `test_cross_decoding_circularity.py` | which within-block cell each group double-dips on |
| `test_cross_decoding_runner.py` | contrast mode read from the folder, mode/effect mismatches refused, csv ignored off its route, folder names (incl. the split and RT-matching tags) |
| `test_cross_decoding_rt_match.py` | RT matching in the job: runs after the split, writes its report, keeps the same counts for `rt` and `random`, refuses a subject left empty and synthetic data, lands in `summary.txt` |
| `../utils/test_rt_matching.py` | the RT-matching util itself: planted RT costs removed, equal/proportional balance, unusable rows, reproducibility, the random control, the epochs adapter |
| `test_activity_control.py` | the two transforms (per-subject, NaN-safe, single-electrode subjects), and the planted answers: a shared gain dies under `remove_mean` and survives `mean_only`; a shared pattern does the reverse |
| `test_cross_decoding_activity_control.py` | the job feeds every design the transformed arrays, per group, in A4 and the transfer analyses, and reports it in `summary.txt` |
| `test_task_transfer.py` | T1–T4 on real condition sets, planted synthetic answers, end to end |

---

### 13. The control battery: run it, read it, report it

A transfer above chance says that congruency and switch type share *something*.
Before it can be reported as a shared code, the obvious cheaper explanations have
to be ruled out. Each has a control built into this job. This section is the one
place that says what to run, in what order, what to compare with what, and what
each outcome lets you say. The single controls are documented in §6.4
(RT matching), §6.5 (overall activity), §5 (response-locked) and §9 (task
transfer); the methods are in [RT matching](#rt-matching) and
[Overall-activity control](#overall-activity-control).

Run everything on the ungrouped `none` route first: it is cheap, and no
selection on either effect can inflate it. Do the groups (`both` vs `*_only`)
only if they go in the paper (§13.6).

#### 13.1 What each control asks

| Run | The alternative it tests | Knob | Read it against | Folder (under `results/<EPOCHS_ROOT_FILE>/`) |
|---|---|---|---|---|
| **Baseline** | – (this is the result) | `ELECTRODE_DEFINITION=none` | its own ceilings | `cross_decoding_lpfc_sig_none/` |
| **RT-matched** | *Shared latency.* Incongruent and switch trials are both ~200 ms slower, so late stimulus-locked windows can separate them by time-to-response alone. | `RT_MATCH=rt` | the `random` run, **not** the baseline | `…_none_rtmatch10/` |
| **RT control** | Matching keeps about half the trials; a weaker transfer could just be less data. | `RT_MATCH=random` | the `rt` run | `…_none_rtrandom10/` |
| **Response-locked** | The same question from the other side: align every trial to its response. | `CONDITIONS=response_main_effect_conditions` + a `Response_…` epochs file | where in the epoch the transfer sits | `cross_decoding_lpfc_sig_none/`, under the Response file's folder instead |
| **Pattern only** | *Shared gain.* Hard trials raise HG on most electrodes at once; a decoder can learn "activity is up". | `ACTIVITY_CONTROL=remove_mean` | the baseline, by share kept | `…_none_remove_mean/` |
| **Mean only** | The uniform part alone. | `ACTIVITY_CONTROL=mean_only` | the baseline, by share kept | `…_none_mean_only/` |
| **Both controls** | Latency and gain together (after the two above are read). | `RT_MATCH=rt ACTIVITY_CONTROL=remove_mean` (and `random`) | each other | `…_none_rtmatch10_remove_mean/` |
| **Positive controls** | *A broken pipeline.* If a control kills the transfer, that only means something if the pipeline can carry a code across trial populations at all. | `bash submit_task_transfer_dcc.sh` | T1/T3 share kept beside A4's | `task_transfer_lpfc_sig_w64s16/` |
| **Seeds** | Differences between runs are only the random trial pairing of the pseudopopulation. | `SEED=1`, `SEED=2` (+ `SAVE_DIR`) | the spread of share kept | `…_none_seed<n>/` (set by you) |

Each A4 folder has a `<CONDITIONS>/` subfolder (`stimulus_main_effect_conditions/`,
or `response_main_effect_conditions/` for the response-locked run); the task
transfer's is `pooled_design_conditions/`. `SEED` is not in the folder name, so
seed runs need their own `SAVE_DIR` (§13.2). Every other row gets its own folder
automatically.

#### 13.2 Running it

```bash
REPO=/hpc/home/$USER/coganlab/$USER/GlobalLocal
cd $REPO && git pull                    # RT matching / ACTIVITY_CONTROL are from 2026-09-30
cd dcc_scripts/decoding
export EPOCHS_ROOT_FILE=Stimulus_-1.0to1.5sec_decFactor_8_outliers_10_drop_and_nan_thresh_perc_5.0_70.0-150.0_Hz_padLength_1.5s_filterbank_hilbert_stat_func_ttest_zmax_20
RESP_FILE=Response_-1.0to1.5sec_decFactor_8_outliers_10_drop_and_nan_thresh_perc_5.0_70.0-150.0_Hz_padLength_1.5s_filterbank_hilbert_stat_func_ttest_zmax_20
A4=submit_stability_flexibility_cross_decoding_dcc.sh

# 1. baseline (the 2026-09-29 run; rerun it if the decoding code changed since)
ELECTRODE_DEFINITION=none bash $A4

# 2. RT: the matched run and its trial-count control, same SEED
ELECTRODE_DEFINITION=none RT_MATCH=rt     TEMPGEN_GROUPS= bash $A4
ELECTRODE_DEFINITION=none RT_MATCH=random TEMPGEN_GROUPS= bash $A4

# 3. response-locked (check that $RESP_FILE exists first)
ELECTRODE_DEFINITION=none CONDITIONS=response_main_effect_conditions \
    EPOCHS_ROOT_FILE=$RESP_FILE bash $A4

# 4. overall activity
ELECTRODE_DEFINITION=none ACTIVITY_CONTROL=remove_mean TEMPGEN_GROUPS= bash $A4
ELECTRODE_DEFINITION=none ACTIVITY_CONTROL=mean_only   TEMPGEN_GROUPS= bash $A4

# 5. both controls together (worth it once 2 and 4 are read)
ELECTRODE_DEFINITION=none RT_MATCH=rt     ACTIVITY_CONTROL=remove_mean TEMPGEN_GROUPS= bash $A4
ELECTRODE_DEFINITION=none RT_MATCH=random ACTIVITY_CONTROL=remove_mean TEMPGEN_GROUPS= bash $A4

# 6. positive controls, same electrodes and epochs file as the A4 runs
bash submit_task_transfer_dcc.sh

# 7. seeds: SEED is not in the folder name, so give each its own SAVE_DIR
for s in 1 2; do
  ELECTRODE_DEFINITION=none SEED=$s TEMPGEN_GROUPS= \
  SAVE_DIR=$PWD/results/$EPOCHS_ROOT_FILE/cross_decoding_lpfc_sig_none_seed$s/stimulus_main_effect_conditions \
      bash $A4
done
```

- **Set control knobs per command, never with `export`.** Both launchers submit
  with `--export=ALL`, so an exported `RT_MATCH` or `ACTIVITY_CONTROL` would ride
  along into every later job in that shell, including the task-transfer
  controls. `EPOCHS_ROOT_FILE` is the one variable meant to be exported.
- **`TEMPGEN_GROUPS=` (empty)** skips temporal generalization, which on the `none`
  route otherwise runs on `all` and costs 3 × 37² decodes. The controls do not
  need it; the baseline and response-locked runs keep it.
- **Check the echo lines** before walking away: `definition=none`, and
  `rt_match=` / `activity_control=` as intended.
- **Cost:** one group, so each job is the cheapest A4 run (§7.4). RT-matched runs
  decode about half the trials and are faster still.
- **RT matching is refused** on synthetic data and stops the job if a subject would
  lose every trial (lower `RT_MATCH_BINS`, §6.4).

#### 13.3 Comparing the runs

`summary.txt` in each folder has the numbers for that run. To see the runs side by
side, point this at the save directories (it reads `cross_decoding.json` and, if
present, `accuracy_traces.npz`):

```python
import json, os
import numpy as np

RUNS = {  # label -> save directory (the folder holding cross_decoding.json)
    'baseline':    'results/<EPOCHS_ROOT_FILE>/cross_decoding_lpfc_sig_none/stimulus_main_effect_conditions',
    'rt':          'results/<EPOCHS_ROOT_FILE>/cross_decoding_lpfc_sig_none_rtmatch10/stimulus_main_effect_conditions',
    'random':      'results/<EPOCHS_ROOT_FILE>/cross_decoding_lpfc_sig_none_rtrandom10/stimulus_main_effect_conditions',
    'remove_mean': 'results/<EPOCHS_ROOT_FILE>/cross_decoding_lpfc_sig_none_remove_mean/stimulus_main_effect_conditions',
    'mean_only':   'results/<EPOCHS_ROOT_FILE>/cross_decoding_lpfc_sig_none_mean_only/stimulus_main_effect_conditions',
}
WINDOW, STEP, SRATE, FIRST = 64, 16, 256, -1.0      # WINDOW_SIZE, STEP_SIZE, SAMPLING_RATE, FIRST_TIME_POINT

print(f"{'run':10} {'group':17} {'direction':13} {'n':>4} {'trials':>6} {'sig':>3} {'from':>6} "
      f"{'pre':>3} {'peak':>5} {'post':>5} {'kept':>5} {'below':>5}")
for label, folder in RUNS.items():
    saved = json.load(open(os.path.join(folder, 'cross_decoding.json')))
    runs = saved['label_transfer']
    counts = saved.get('pseudo_trials')                 # absent in older runs
    trials = sum(counts['per_condition'].values()) if counts else ''
    npz = os.path.join(folder, 'accuracy_traces.npz')
    traces = np.load(npz) if os.path.exists(npz) else None
    for group, directions in runs.items():
        for direction, r in directions.items():
            sig = np.asarray(r['significant_windows'], bool)
            t = FIRST + (np.arange(sig.size) * STEP + WINDOW / 2) / SRATE   # window centres
            post = ''
            if traces is not None:                      # mean over windows fully after 0 s
                acc = traces[f'labeltransfer_{group}_{direction}_true'].mean(axis=1)
                post = f"{acc[t >= WINDOW / 2 / SRATE].mean():.3f}"
            kept = r.get('retained')
            print(f"{label:10} {group:17} {direction:13} {r['n_channels']:4d} {trials:>6} {sig.sum():3d} "
                  f"{(f'{t[sig][0]:+.2f}' if sig.any() else '-'):>6} "
                  f"{int(sig[t <= -WINDOW / 2 / SRATE].sum()):3d} {r['peak_accuracy']:5.3f} "
                  f"{post:>5} {('' if kept is None else f'{kept:.0%}'):>5} "
                  f"{r.get('n_below_ceiling', ''):>5}")
```

| Column | Meaning |
|---|---|
| `n` | electrodes decoded (for `mean_only`, the features are one per subject; the summary says how many) |
| `trials` | pseudo-trials decoded, summed over the conditions (blank for runs from before the count was recorded, [Changes to A4](#changes-to-a4); read their slurm log) |
| `sig`, `from` | significant windows (cluster-corrected against the refit shuffle) and the centre of the first one |
| `pre` | significant windows centred at or before −0.125 s, i.e. entirely before the stimulus: the artifact meter. On the response-locked run these are pre-*response* windows and are not artifacts. |
| `peak` | best window's accuracy |
| `post` | mean accuracy over the windows entirely after 0 s. Use this, not `mean_accuracy` (which averages in the baseline second). |
| `kept` | share of the ceiling's above-chance accuracy the transfer keeps (transfers only) |
| `below` | windows where the ceiling beats the transfer |

The response-locked run has its own time axis (0 = response); keep it in a
separate `RUNS` dict or read its column `from` as time-to-response.

#### 13.4 Reading each control

**First, the prerequisites, in every run:** both ceilings (`stab_to_stab`,
`flex_to_flex`) have significant windows, and `pre` is 0. A run that fails either
cannot say anything about transfer (§8.2 steps 2 and 6).

**RT matching.** Check the matching worked, then compare `rt` with `random`.

1. `rt_match_congruency_task_sequence_summary.csv` in the `rt` folder: the
   `mean_after` column should be near 0 with `p_after` > .05 for both factors (the
   behavioural data give +2 ms and +1 ms at 10 bins). If not, rerun with more bins
   (`RT_MATCH_BINS=15`). The `random` folder's CSV should still show the full RT
   costs; that is what makes it the control.
2. Compare the two runs' transfers:

| `rt` vs `random` | Reading |
|---|---|
| similar share kept and similar `sig` | **Not a shared latency.** The transfer survives when the compared trials are equally fast. |
| `rt` clearly lower, still above chance | **Partly latency.** Report the share that survives. |
| `rt` at chance, `random` transfers | **The late transfer was the RT difference.** The codes are separable once RT is equated. |
| `random` loses the transfer too | **Inconclusive:** halving the trials cost the power. Try `RT_MATCH_BINS=5` (keeps more, matches less tightly) or more electrodes. |

"Similar" has no formal test: judge it against the seed spread (§13.1, the
**Seeds** row). A difference between `rt` and `random` smaller than the difference
between two seeds of the same run is not a difference.

**Response-locked.** Descriptive; read it together with the RT result.

| Where the response-locked transfer sits | Reading |
|---|---|
| only early in the epoch (far before the response), fading towards it | the latency signature: at a fixed time before the response, slow trials are further past their stimulus |
| around the response itself, with both ceilings there | something shared in the response period that is not a timing shift, e.g. effort or response caution |
| nowhere | the shared component is locked to the stimulus, not to the response |

The electrodes come from the response file's own significance list, so they are
not exactly the baseline's 171 (the log prints the count). Windows after the
response include feedback and the next trial's preparation.

**Overall activity.** Compare each run's `kept` with the baseline's, per
direction (the ceilings change too, so do not compare raw accuracy):

| `remove_mean` | `mean_only` | Reading |
|---|---|---|
| keeps a similar share | little or no transfer | **A shared pattern**, not a uniform rise in activity |
| transfer gone, ceilings still above chance | transfers | **A shared gain**: both effects raise overall HG; their specific patterns differ |
| reduced but present | transfers | **Both.** Report the share under each. |
| ceilings gone too | – | the contrasts themselves are mostly overall activity; this control cannot speak to the transfer |

`remove_mean` removes only a shift shared by *all* of a subject's decoded
electrodes; a rise on a subset of them still reads as "pattern"
([Overall-activity control](#overall-activity-control)).

**Positive controls.** T1 (task learned on congruent trials, tested on
incongruent ones) should keep most of its ceiling; if it does, a transfer that a
control kills was killed by the control, not by the pipeline. Put T3's share
(congruency across task, at congruency's own effect size) next to A4's (§9).

**Seeds.** The spread of `kept` across `SEED=0,1,2` is the noise floor for every
comparison above. The grouped runs of 2026-09-29 suggest it is not small: `both`
switch → congruency kept 55% in the `anova` run and 34% in the `csv` run, with the
same group sizes and probably the same electrodes (the csv route loads all 398
electrodes, which changes how trials are paired into pseudo-trials).

#### 13.5 Putting it together: what you can say

| RT (`rt` vs `random`) | Activity (`remove_mean`) | What the transfer supports |
|---|---|---|
| survives | survives | **Congruency and switch type share part of their lPFC code**, not explained by response time or by a uniform rise in activity. The strongest claim. Confirm with run 5 (both controls at once). |
| survives | gone, `mean_only` transfers | They share a **uniform activity increase** (a common difficulty/effort signal) that is not a timing artifact; their specific patterns are separable. |
| gone | – | The late transfer is the **RT difference**; once trials are equally fast the codes are separable. |
| partial | partial | Report the share kept under each control; do not round it to yes or no. |

Whatever the row, also report: the early separability (in the 2026-10-01
baseline, congruency is decodable from the window centred at +0.12 s and switch
type from +0.31 s, but nothing transfers until the window covering 0.5–0.75 s;
the 2026-09-29 run had the onset order the other way round, so do not read
anything into which code appears first), the direction asymmetry (congruency →
switch keeps more than switch → congruency), and the pre-stimulus windows.

#### 13.6 The groups (`both` vs `*_only`)

Only if the paper makes a claim about the groups. Two extra requirements on top of
§13.4:

- **Held-out selection.** On the csv and unsplit `anova` routes the groups were
  selected on the trials they are decoded on, which inflates each group's own
  ceilings and can inflate the transfer too (electrodes picked because both
  effects push HG the same way favour a shared axis). Run
  `ELECTRODE_SELECTION_SPLIT=true bash $A4` (folder `…_anova_condition_none_split0.3s0/`;
  add `RT_MATCH` / `ACTIVITY_CONTROL` as above). Split and RT matching together
  leave about a third of the trials.
- **The pre-stimulus meter.** In the 2026-09-29 runs, `both` and the csv run's
  398-electrode `all` had significant pre-stimulus windows; the 171-electrode `all`
  had none. [Cross-decoding controls](#cross-decoding-controls) §6 has the
  diagnosis. A group with `pre` > 0 cannot be reported.

Compare groups by `kept`, never by raw accuracy, and against the seed spread.

#### 13.7 What to report, and where things stand

The block to fill in per transfer direction (numbers so far: the 2026-10-01
runs, 171 task-significant lPFC electrodes, pooled 2×2, 250 ms windows; window
times are centres; §13.8 has every run):

```
electrodes          lpfc, task-significant (ELECTRODES=sig), 171 electrodes / 21 subjects
condition set       stimulus_main_effect_conditions (congruency x switch type, blocks pooled), 9181 trials
decoding            PCA(80%) -> LDA (equal priors), 5-fold x 10 repeats; 250 ms windows, 62.5 ms steps;
                    cluster-corrected against a refit label-shuffle null (500 permutations)
ceilings            stab_to_stab: sig from +0.12 s, peak 0.757 @ 0.88 s
                    flex_to_flex: sig from +0.31 s, peak 0.764 @ 1.19 s
transfer            stab_to_flex: sig from +0.62 s, peak 0.670 @ 1.00 s, keeps 47%, below ceiling 19 windows
                    flex_to_stab: sig from +0.62 s, peak 0.608 @ 1.06 s, keeps 26%, below ceiling 28 windows
pre-stimulus        none
pseudo-trials       per cell: __ (baseline), __ (rt and random), from each run's slurm log
                    (`subsampling to N trials`); estimated from combinedData.csv at ~45 and ~20
RT matching         residual RT i-c +2 ms (p .45), s-r +2 ms (p .39); 4408 of 9181 trials kept (48%)
                    stab_to_flex keeps 43% (rt) vs 70% (random); flex_to_stab 12% (rt) vs 39% (random)
                    rt transfer only at +0.62..+1.00 s; both half-trial runs have pre-stimulus windows
response-locked     not run
activity control    keeps 81% / 77% (remove_mean); mean_only not run
both controls       uninterpretable: congruency ceiling 0 windows (rt + remove_mean), 5 (random + remove_mean)
positive controls   not run
seeds               not run (baseline vs random, which differ only in trial count, differ by 23 / 13 points)
region control      occipital, 54 electrodes: keeps 54% / 23%; its ceilings have pre-stimulus windows
```

**Done (2026-10-01):** the baseline, RT matching with its random control,
`remove_mean`, both controls together, the occipital baseline with its RT pair,
and the held-out-selection group runs with their RT and activity variants.
§13.8 has the results.
**To run:** `mean_only`, the response-locked run, the positive controls, seeds
(baseline, `rt` and `random` at least), and lPFC subsampled to occipital's
electrode count (§13.8.4).

The 2026-09-29 numbers that used to fill this block (ceilings peaking at 0.62 and
0.66, transfers keeping 64% and 39%) came from before the NaN-trial change
([Changes to A4](#changes-to-a4)) and are not comparable with these.

Two things the controls do not fix, to state in the methods: the cluster tests'
samples are CV repeats of one pseudopopulation, not subjects (§8.3), and there is
no leave-one-subject-out for A4 (§10).

#### 13.8 Results, 2026-10-01

Every run here postdates the NaN-trial change ([Changes to A4](#changes-to-a4))
except the unsplit `anova` group run
(`cross_decoding_lpfc_window_0.0to1.5s_sig_anova_condition_none/`). That one has
no `rt_match` or `activity_control` line in its `summary.txt`, and its `all`
group reproduces the 2026-09-29 baseline. Leave it out, or rerun it.

**DLPFC (2026-10-07).** `cross_decoding_dlpfc_sig_none/` (121 task-significant
electrodes, no controls): ceilings 0.755 / 0.735, transfer from +0.69 s keeping
39 % and 17 % of the ceilings, close to lPFC. Unlike lPFC, congruency is
decodable **before the stimulus** (−1.0 to −0.5 s, cluster p = 0.002), probably
from block proportion leaking into the pooled main-effect set. Details and the
control runs still needed: [`archive/dlpfc_results.md`](archive/dlpfc_results.md) §4, §8.4.

**Short version.** Congruency and switch type are each strongly decodable from
the 171 task-significant lPFC electrodes, and they share a minority of their
code. The congruency decoder recovers about half of switch type's decodable
information and the switch-type decoder about a quarter of congruency's. The
shared part appears only from ~0.5 s and is not a uniform rise in activity.
Under RT matching the shared part shrinks and is left only at 0.5–1.1 s. That is
before most responses (median correct RT 1.17 s), but these half-trial runs sit
at the noise floor. Occipital cortex shows similar shares at full trials, so
nothing yet makes the shared part specific to lPFC. The main-effect groups do
not behave as a shared code predicts, and should not be reported.

##### 13.8.1 Unselected lPFC (171 electrodes, 21 subjects)

`sig` = significant windows of 37. `clusters` = their window centres in s.
`pre` = windows centred at or before −0.125 s. `kept` and `below` as in §13.3.
Mean accuracy is left out because it averages in the baseline second (§8.3).

| Run (trials) | Decode | sig | clusters | pre | peak | kept | below |
|---|---|---|---|---|---|---|---|
| **baseline** (9181) | stab_to_stab | 21 | +0.12..+1.38 | 0 | 0.757 | | |
| | flex_to_flex | 18 | +0.31..+1.38 | 0 | 0.764 | | |
| | stab_to_flex | 13 | +0.62..+1.38 | 0 | 0.670 | 47% | 19 |
| | flex_to_stab | 13 | +0.62..+1.38 | 0 | 0.608 | 26% | 28 |
| **remove_mean** (9181) | stab_to_stab | 15 | +0.50..+1.38 | 0 | 0.629 | | |
| | flex_to_flex | 17 | +0.38..+1.38 | 0 | 0.646 | | |
| | stab_to_flex | 15 | +0.50..+1.38 | 0 | 0.636 | 81% | 4 |
| | flex_to_stab | 14 | +0.56..+1.38 | 0 | 0.598 | 77% | 6 |
| **rt** (4408) | stab_to_stab | 20 | −0.75..−0.44, +0.12..+0.94 | **6** | 0.691 | | |
| | flex_to_flex | 11 | +0.38..+1.00 | 0 | 0.725 | | |
| | stab_to_flex | 7 | +0.62..+1.00 | 0 | 0.623 | 43% | 6 |
| | flex_to_stab | 5 | +0.69..+0.94 | 0 | 0.641 | 12% | 14 |
| **random** (4408) | stab_to_stab | 18 | +0.31..+1.38 | 0 | 0.761 | | |
| | flex_to_flex | 12 | +0.69..+1.38 | 0 | 0.718 | | |
| | stab_to_flex | 17 | −0.56..−0.25, +0.75..+1.38 | **6** | 0.721 | 70% | 14 |
| | flex_to_stab | 13 | −0.56..−0.38, +0.81..+1.31 | **4** | 0.692 | 39% | 11 |
| **rt + remove_mean** (4408) | stab_to_stab | **0** | – | 0 | 0.653 | | |
| | flex_to_flex | 6 | +0.38..+0.69 | 0 | 0.712 | | |
| | stab_to_flex | 7 | +0.62..+1.00 | 0 | 0.599 | 18% | 6 |
| | flex_to_stab | 4 | +0.69..+0.88 | 0 | 0.611 | n/a | 8 |
| **random + remove_mean** (4408) | stab_to_stab | 5 | +0.81..+1.06 | 0 | 0.611 | | |
| | flex_to_flex | 4 | +0.69..+0.88 | 0 | 0.597 | | |
| | stab_to_flex | 7 | +0.94..+1.31 | 0 | 0.592 | 23% | 0 |
| | flex_to_stab | 12 | −0.56..−0.38, +0.94..+1.38 | **4** | 0.641 | 105% | 5 |

RT matching worked: the per-subject RT costs went from +160 ms (i − c) and
+195 ms (s − r) to +2 ms and +2 ms (p = .45 and .39, n = 24). The random control
kept them (+156 ms and +208 ms).

##### 13.8.2 Occipital (54 electrodes)

| Run (trials) | Decode | sig | clusters | pre | peak | kept | below |
|---|---|---|---|---|---|---|---|
| **baseline** (9181) | stab_to_stab | 26 | −0.19..+1.38 | **2** | 0.592 | | |
| | flex_to_flex | 23 | −0.88..−0.56, −0.12..+0.12, +0.69..+1.38 | **7** | 0.630 | | |
| | stab_to_flex | 11 | +0.31..+0.50, +1.00..+1.38 | 0 | 0.593 | 54% | 15 |
| | flex_to_stab | 12 | −0.12..+0.19, +1.06..+1.38 | 1 | 0.550 | 23% | 32 |
| **rt** (4408) | stab_to_stab | 14 | −0.38..+0.19, +0.31..+0.50 | **5** | 0.593 | | |
| | flex_to_flex | **0** | – | 0 | 0.581 | | |
| | stab_to_flex | 9 | −0.38..−0.19, +0.94..+1.19 | **4** | 0.574 | n/a | 0 |
| | flex_to_stab | 14 | −0.06..+0.25, +0.38..+0.56, +0.94..+1.12 | 0 | 0.571 | 74% | 0 |
| **random** (4408) | stab_to_stab | 16 | +0.12..+1.06 | 0 | 0.652 | | |
| | flex_to_flex | 15 | −0.75..−0.50, +0.38..+0.62, +1.12..+1.38 | **5** | 0.633 | | |
| | stab_to_flex | 8 | +0.44..+0.88 | 0 | 0.575 | 12% | 7 |
| | flex_to_stab | 6 | +0.88..+1.19 | 0 | 0.591 | 40% | 24 |

##### 13.8.3 Reading each control

**Baseline: partial, asymmetric, late.** Both ceilings are significant with no
pre-stimulus windows. Both transfers are above chance from the window centred at
+0.62 s (covering 0.5–0.75 s) to the end of the epoch, and both sit below their
ceilings over most of it (19 and 28 windows). Per §8.2 step 3 this is **partial
overlap**, not one shared axis. For ~0.3–0.5 s the two codes are both present but
do not transfer. Do not read the asymmetry (47% against 26%) as geometry (§8.2
step 4). The two ceilings peak at the same accuracy. Part of the gap is the
metric: `kept` averages over the ceiling's significant windows, and the
congruency ceiling starts earlier (+0.12 against +0.31 s). So flex_to_stab's
share includes more early windows, where nothing transfers in either direction.

**Overall activity: not a uniform gain.** With each subject's mean removed, the
ceilings fall (peaks 0.76 → 0.63–0.65) but the transfers barely move (13 → 15
and 13 → 14 windows; peaks 0.67 → 0.64 and 0.61 → 0.60). The share kept rises to
~80%. So the transfer is not "both effects raise HG on every electrode". The
part that `remove_mean` took out was mostly specific to each contrast. Two limits
apply. `mean_only` has not been run, so the second column of the §13.4 table is
empty. And since the NaN-trial change, a subject's electrodes in one pseudo-trial
come from different trials, so the removed mean is a condition-level shift, not
shared trial-to-trial fluctuation.

**RT: smaller and earlier, but at the noise floor.** Against its own random
control, RT matching cuts the transfer from 17 to 7 windows (70% → 43% kept) and
from 13 to 5 windows (39% → 12%). What survives is confined to the windows
centred at +0.62..+1.00 s, in both directions. The part after ~1.0 s goes. With
correct-trial RTs at a median of 1.17 s (35% of trials answered by 1.0 s,
`combinedData.csv`), the late part that RT matching removes overlaps the
response on most trials. The part that survives sits mostly before it. On the
§13.4 table this is "`rt` clearly lower, still above chance": **partly
latency**. Three things keep it from being more than that:

- **The half-trial runs produce artifacts the size of the effect.** The `rt`
  run's congruency ceiling has a 6-window pre-stimulus cluster. Both `random`
  transfers have one too (6 and 4 windows). The surviving `rt` transfers are 7
  and 5 windows. The full-trial baseline has none. Neither run passes the §13.4
  prerequisite (`pre` = 0) cleanly.
- **`kept` moves ~20 points between runs that should agree.** The baseline and
  `random` differ only in trial count, yet keep 47% against 70% and 26% against
  39%. The `rt` − `random` gaps (27 points each) are about that size. Without
  seeds there is no way to say which gap is real (§13.4, "Seeds").
- **`rt` flex_to_stab's 12% includes artifact windows.** `kept` averages over
  the ceiling's significant windows, and 6 of this ceiling's 20 are
  pre-stimulus. Recompute it over post-stimulus windows from
  `accuracy_traces.npz` before quoting it.

**Both controls together: uninterpretable.** Under `rt + remove_mean` the
congruency ceiling has no significant window, so `flex_to_stab` cannot be read.
`stab_to_flex` (7 windows, again at +0.62..+1.00 s, 18%) is measured against a
6-window ceiling. The `random + remove_mean` control loses its ceilings too (5
and 4 windows). That is the §13.4 row "`random` loses the transfer too": halving
the trials and removing the mean together cost the power. The power that is left
is set by one subject. The decoder gets as many pseudo-trials per cell as the
subject with the fewest trials. Re-running the matching on `combinedData.csv`
puts that at ~20 per cell in the half-trial runs (D0116, whose large RT costs
leave it 20 of ~83 trials per cell; the next lowest is 31), against ~45 at full
trials. That is about 32 training pseudo-trials per class per fold. The job's
own numbers are in each run's slurm log, and in `summary.txt` once rerun
([Changes to A4](#changes-to-a4)). Several within-contrast
decodes in these runs also average well below 0.5 over the epoch (`mean acc`
0.47–0.48 in `summary.txt`), the sign of a single small pseudopopulation's
accuracy wandering for long stretches. Read nothing from them except "no
power".

**Region: the shares are not specific to lPFC.** At full trials, occipital
cortex keeps 54% and 23% of its ceilings, against lPFC's 47% and 26%. Two
differences favour lPFC, though neither is a test:

- **Timing.** At full trials, occipital's transfers sit at +1.00 s and later,
  plus early windows (+0.31..+0.50 s for congruency → switch, −0.12..+0.19 s for
  the reverse), with none centred between +0.56 and +0.94 s. The late window is
  exactly the part of the lPFC transfer that RT matching removes. (Occipital's
  half-trial `random` run does transfer congruency → switch at +0.44..+0.88 s,
  keeping 12%.)
- **Data quality.** Occipital's own ceilings have pre-stimulus windows (2 and
  7). Under RT matching it loses the switch-type ceiling entirely, and its RT
  pair is mostly artifact windows.

With 54 electrodes against 171, occipital also has less power to show a
0.5–1.0 s transfer. Comparing them needs lPFC subsampled to 54 electrodes.

**Groups: drop them** (§13.6). With held-out selection (`_split0.3s0`, no
controls) every group transfers, and `congruency_only` keeps more of its
ceiling than `both` (108% against 65% for congruency → switch). That is the
opposite of the shared-code prediction. Groups with `pre` > 0 cannot be
reported (§13.6), and that rules out the 70% decode half's unselected `all`
(ceilings 7 and 5 pre-stimulus windows), `both` (switch ceiling 6) and
`switch_type_only` (transfers 4 and 5). The groups are also unstable. The ANOVA
refit on each run's selection trials gives `both` 9, 8, 5 and 7 electrodes in the
four split runs. With RT matching the groups' ceilings are weak or carry
pre-stimulus windows (`both` congruency ceiling: 0 windows in both RT-matched
runs).

##### 13.8.4 What it supports, and what would settle the rest

Supported now, at full trials:

> Congruency and switch type are each decodable from the same task-significant
> lPFC electrodes. A decoder trained on one predicts the other above chance only
> from ~0.5 s after the stimulus, and recovers about half (congruency → switch)
> or a quarter (switch → congruency) of the other's decodable information. The
> shared part is not a uniform increase in activity across a participant's
> electrodes.

That is *overlapping population, largely distinct codes*, about the base
effects (not LWPC/LWPS). Not supported yet:

- that the shared part survives RT matching;
- that it is specific to lPFC;
- anything about the main-effect groups.

The runs that would settle these, cheapest first:

1. **Seeds.** `SEED=1,2` (more if affordable) for the baseline, `rt` and
   `random`, with their own `SAVE_DIR` (§13.2 step 7). The `rt` − `random` gap
   has to exceed the seed spread. Also recompute `kept` over post-stimulus
   windows only, and the mean accuracy over 0.5–1.0 s, from
   `accuracy_traces.npz`.
2. **lPFC at occipital's size.** Decode 54 randomly drawn lPFC electrodes
   (several draws), and compare `kept` and the 0.5–1.0 s windows with
   occipital's. This needs a channel-subsampling option the job does not have
   yet.
3. **Positive controls.** `bash submit_task_transfer_dcc.sh`: T1 has to keep
   most of its ceiling for a transfer that a control removes to mean anything.
4. **`mean_only`** and the **response-locked** run (§13.2 steps 3–4).
5. For a main-text claim only: an estimate across subjects, which A4 does not
   have (§10).

Where this sits in the paper:
[`analysis_plans.md` › Closing figure plan](analysis_plans.md#closing-figure-plan),
"Congruency ↔ switch cross-decoding with task positive controls". Manuscript
methods and a results paragraph:
[`archive/methods.md` › A4](archive/methods.md#a4-congruency--switch-type-cross-decoding).

---

### 14. The supplement rerun with the paper's decoding settings (2026-12-03)

*Added by Claude; results from jobs 63227550 (sig, 4.4 h) and 63227551 (all, 13.7 h), 20 cores each, both COMPLETED. Not yet reviewed.*

The A4 runs in §13.8 used the old epochs, the 24-participant set, `lpfc`,
PCA 0.80, one pseudo-trial draw, 10 CV repeats and 10 shuffle refits, and the
`time_perm_cluster` t-test against the shuffle. The supplement for "not one
code" reruns the label transfer with the settings of the Fig 3 decoding
(§2.2–2.3). Three runner options were added for this. Their defaults keep the
old job, and any non-default setting names the folder (`_boot…_shuf…_pca…_<test>`):

| Variable | Default | Paper rerun | What it does |
|---|---|---|---|
| `BOOTSTRAPS` | 1 | 5 | independent pseudo-trial draws (`_build_roi_arrays(n_bootstraps=)`); each is decoded with `random_state` SEED + b, and the draws' traces are pooled (`_decode_draws`) |
| `N_SHUFFLE_REPEATS` | `N_REPEATS` | 200 | shuffled-training-label refits per draw: 5 × 200 = 1,000 null traces |
| `CLUSTER_TEST` | `time_perm` | `percentile` | the true-vs-shuffle rule of every paper decoding figure: mean true accuracy above the shuffles' 95th percentile, in runs longer than the 95th percentile of the shuffles' longest runs |

Also new: `SUBJECT_SET` (the runner used to hard-code all 24), parallel
decoding of draws × directions over the job's cores (`N_JOBS`, default
`SLURM_CPUS_PER_TASK`), and `below_ceiling_windows` in `cross_decoding.json`.

Command (the submit script's `ACTIVITY_CONTROL` default is `remove_mean`, and
`TEMPGEN_GROUPS` defaults to `all`, so both are set explicitly; the jobs were
submitted with `sbatch` directly to get 20 cores):

```bash
cd dcc_scripts/decoding && source ../epochs_root.sh
export EPOCHS_ROOT_FILE SUBJECT_SET=good DATA_SOURCE=real CONDITIONS=stimulus_main_effect_conditions \
  ROI=lpfc_no_insula ELECTRODE_DEFINITION=none REFERENCE_GROUP=all WINDOW_SIZE=64 STEP_SIZE=16 \
  N_SPLITS=5 N_REPEATS=5 EXPLAINED_VARIANCE=0.9 N_PERM=1000 SEED=0 BOOTSTRAPS=5 \
  N_SHUFFLE_REPEATS=200 CLUSTER_TEST=percentile TEMPGEN_GROUPS= ACTIVITY_CONTROL=none RT_MATCH=none \
  CONTRAST_MODE=condition FDR_CORRECTION=none OMP_NUM_THREADS=1
for E in sig all; do ELECTRODES=$E sbatch --job-name=xdec_paper_$E -c 20 --mem=192G \
  --time=24:00:00 --export=ALL sbatch_stability_flexibility_cross_decoding_dcc.sh; done
```

Panels: `python plot_cross_decoding_panels.py <run folder>` writes
`<run folder>/panels/cross_decoding_{stab_to_flex,flex_to_stab}*`, one panel
per direction in the Fig 3 style:
- the transfer in reddish purple and its ceiling in bluish green (the coding
  axes' cross and ceiling colours);
- the shuffle as a grey dashed line;
- bars for within > shuffle, transfer > shuffle and within > transfer.

**Caveat.** The within > transfer bar is still the `time_perm_cluster` t-test
over the 25 true traces (CV repeats × draws). Its samples are not independent,
so it is liberal (§2.3, "What the samples are"). Use it for display only; the
inference for "not one code" is the coding axes' swap test
([`coding_axes.md`](coding_axes.md) §18).

**Results** (good set, `lpfc_no_insula`; 25 true and 1,000 shuffle traces per
decode; pseudo-trials per cell ir 58, is 47, cr 88, cs 80 (cs 76 for all);
windows centred −0.875 to 1.375 s). Folders:
`results/<sigtest_power epochs>_subjects-good/cross_decoding_lpfc_no_insula_{sig,all}_none_boot5x5_shuf200_pca0.9_percentile/stimulus_main_effect_conditions/`,
panels in `panels/`.

| Electrodes | Decode | > shuffle (windows) | Peak | Ceiling > cross | Retained | Pre-stimulus windows > shuffle |
|---|---|---|---|---|---|---|
| Task-sig. (137) | congruency within | 20, 0.19–1.38 s | 0.755 at 0.94 s | | | 0 |
| | task seq. within | 18, 0.31–1.38 s | 0.698 at 1.00 s | | | 0 |
| | congruency → task seq. | 12, 0.69–1.38 s | 0.660 at 1.00 s | 18 windows | 62 % | 0 |
| | task seq. → congruency | 11, 0.75–1.38 s | 0.629 at 1.00 s | 20 windows | 29 % | 0 |
| All lPFC (332) | congruency within | 36 | 0.789 at 0.88 s | | | **12** |
| | task seq. within | 18, 0.31–1.38 s | 0.715 at 1.12 s | | | 0 |
| | congruency → task seq. | 18 | 0.682 at 1.06 s | 26 windows | 67 % | **6** |
| | task seq. → congruency | 11, 0.75–1.38 s | 0.635 at 1.06 s | 37 windows | 26 % | 0 |

**Reading.**
- With the paper's settings the old A4 picture holds. Each transfer appears
  only from about 0.7 s, well below its ceiling, keeping 62 % and 29 % of the
  ceiling's above-chance accuracy (the old run: 47 % and 26 %). That is
  shared in part, not one code.
- Use the task-significant run for the supplement. It is clean before the
  stimulus, and it is the Fig 3 electrode set.
- **Do not use the all-lPFC run as it stands.** Its congruency decode, and the
  congruency → task-seq. transfer, beat the shuffle before the stimulus (12
  and 6 windows). The most likely cause is the 4-cell condition set: it pools
  the blocks without balancing them, so incongruent trials come mostly from
  75 %-incongruent blocks, and a tonic block difference across 332 electrodes
  can be decoded as congruency (§2.1, the reason for the `_block_balanced`
  sets). A block-balanced rerun would be needed before the all-lPFC version
  is used.
- In the task-seq. → congruency panel the cross trace dips just below
  chance around 0.4–0.5 s, before the shared component appears. It is not
  tested (no below-chance test).

### Related documents

- [`analysis_guide.md`](analysis_guide.md) §17 — A4's design and the reasons behind it; §17.5 — the runbook for the main-effect populations and task controls
- [Cross-decoding controls](#cross-decoding-controls) — diagnosing a transfer that did not work, and the report block to print with every transfer
- [RT matching](#rt-matching) and [Overall-activity control](#overall-activity-control) — the methods behind §6.4, §6.5 and §13
- [N3b block transfer](#n3b-block-transfer) — block transfer, the third mode of this job
- [Decoding job](#decoding-job) — the ordinary decoding job, run in the same populations
- [`analysis_plans.md` › Closing figure plan](analysis_plans.md#closing-figure-plan) — where the cross-decoding results sit in the paper
- [`analysis_plans.md` › Concurrent-regulation plan](analysis_plans.md#concurrent-regulation-plan) §4 — the plan this implements

---

## N3b block transfer

*N3b: block-transfer cross-decoding*

**Status:** implemented and validated on synthetic data; not yet run on real data.
**Spec:** `analysis_plans.md` › Concurrent-regulation plan §4. Controls and decision rules: [Cross-decoding controls](#cross-decoding-controls).
**Run it:** `cd dcc_scripts/decoding && bash submit_block_transfer_dcc.sh` (Part 3).

N3b trains a classifier in one kind of block and tests it in another:

| Design | Decoded contrast | Train → test | Role |
|---|---|---|---|
| **X1** | congruency | 25%-incongruent blocks → 75%-incongruent blocks | primary (LWPC) |
| **X2** | switch type | 25%-switch blocks → 75%-switch blocks | primary (LWPS) |
| **X3** | congruency | 25%-switch blocks → 75%-switch blocks | positive control for X1 |
| **X2b** | switch type | 25%-incongruent blocks → 75%-incongruent blocks | reciprocal control for X2 |

Every design runs in both directions.

The existing decoder (`Decoder.cv_cm_jim_window_shuffle`) always cuts its train and test sets out of one pool of trials with random folds. It has no way to say "train on these trials, test on those". N3b needs exactly that.

**Goals:**
- the smallest change that reuses the existing pipeline;
- run on all significant electrodes of an ROI (LPFC by default), with no electrode groups;
- explain the design choices well enough that the code can be maintained by someone who didn't write it.

This doc has three parts:
- **Part 1:** the concepts, as answers to the design questions;
- **Part 2:** what was built;
- **Part 3:** how to run it and read the output.

The same change also fixed the A4 padding bug (see 1.1 and "Changes to A4" at the end), and it removed dead code.

### The data this has to work with

From `combinedData.csv`: each subject has 4 physical blocks of 112 trials, one block per type.

| Block | Incongruent | Switch | Accurate incongruent / congruent trials per subject (mean) |
|---|---|---|---|
| A | 75% | 25% | 71 / 26 |
| B | 75% | 75% | 66 / 24 |
| C | 25% | 25% | 22 / 79 |
| D | 25% | 75% | 20 / 73 |

Inside a block, the classes run about **3:1, and the majority class flips between the 25% and 75% levels**. Most of the design choices below follow from that.

---

### Part 1: concepts

#### 1.1 Stratifying vs balancing

- **Stratifying a split:** dealing the trials into folds so that every fold is a small copy of the whole set. If 25% of the trials are incongruent, every fold is about 25% incongruent. It never adds or removes a trial. It only stops a random split from, say, putting most of the rare trials in one fold.
- **`stratify_labels`** (in `cv_cm_jim_window_shuffle`) is the label the folds are kept proportional on. The default is the training labels. A4 passes `strata`, which is the index of the condition each trial came from (0–15 for the 16 cells). So every fold has the same mix of all 16 cells, and therefore of congruency, switch type and both proportions at once. That matters in label transfer, which scores on switch type: folds balanced only on congruency could come out lopsided on switch type.
- **Balancing is a different thing.** It changes the data: you subsample so that groups have equal counts.
  - **A4 subsamples training data instead of using mixup.** Pure-padding rows are removed up front; within each fold, incomplete training pseudo-trials are removed and the remaining classes are subsampled to equal sizes.
  - Partial test rows are still filled with independent noise, as in the normal decoder. This preserves test observations without synthesizing training signal.
- **N3b needs both:** balancing, then stratified folds.

#### 1.2 What to balance

- **Balancing is needed because of the 3:1 ratio inside a block.** LDA's default priors are the training class frequencies. For a weak effect, a 3:1 prior pushes nearly every prediction to the majority class. In the simple 1-D case with d′ = 0.5, balanced accuracy is 0.51 instead of 0.60, even though the signal is there. In X1 the majority also flips between training and testing.
- **Use a design-specific pooled 2×2 condition set and balance its four contrast × transfer-level cells.** X1 uses `stimulus_lwpc_conditions`, X2 uses `stimulus_lwps_conditions`, X3 uses `stimulus_congruency_by_switch_proportion_conditions`, and X2b uses `stimulus_switch_type_by_incongruent_proportion_conditions`. The irrelevant block factor is pooled rather than split into 16 cells, retaining more trials.
- **This is the higher-trial-count version of N3b.** The four-group version keeps about 42 trials per class per level per subject rather than about 40 when balancing all eight full-factor cells.
- **X1 and X3 use their respective pooled condition definitions.** They cover the same physical trial population while grouping it by different transfer factors.
- **Tradeoff for X3:** pooling incongruent proportion means congruency can correlate with the physical A/C or B/D block mix. Treat X3 as a positive control with that caveat; the requested gain in retained trials comes from not balancing the nuisance factor's eight full-factor cells.
- **Do not additionally balance on switch type** in X1 (or on congruency in X2). It is 25/75 inside a block by design, so doing so would cut the data in half. Folds are stratified on the four pooled condition cells.

#### 1.3 Trial loss

- **What gets dropped is only the extra majority trials.** Each repeat draws a new random balanced subsample, so over 10 repeats almost every trial gets used.
- **The real limit is the minority class** (about 20 incongruent trials per subject per 25%-incongruent block), and no method removes it.
- The per-channel minimum in `subsample_to_min_trials_per_condition` (the "~22/class" in `analysis_plans.md` › Simplification plan §1.2) belongs to the ordinary decoding job. A4 and N3b never call it.

#### 1.4 Why there are still folds

- **"Train on all the 25% trials, test on all the 75% trials" is valid for the transfer number on its own.** The two sets share no trials, so there is no double-dipping.
- **Folds are needed for three other reasons:**
  - **The ceiling:** a transfer accuracy only means something next to the within-block accuracy ([Cross-decoding controls](#cross-decoding-controls) §2), and the within-block accuracy has to be cross-validated.
  - **Matching:** if the transfer classifier trains on 100% of the 25% trials but the ceiling classifier trains on 80%, the two numbers aren't comparable.
  - **Repeats:** you need a spread of values for the shuffle null and error bars.
- **The design:** cut folds only inside the training level. Each fold's classifier is scored twice: on its held-out 25% trials (the ceiling), and on all the 75% trials (the transfer). Same folds and same seed, so the ceiling and the transfer come from literally the same classifier.
- **Which ceiling to compare against:** compare transfer 25→75 with **within-75**, because both are scored on the same test trials.
  - The congruency code can simply be weaker in 75%-incongruent blocks (that is the LWPC effect).
  - In that case 25→75 drops while the axis is unchanged.
  - A real change of axis makes **both directions** fall short of their test block's ceiling.
  - A drop in only one direction means the training block's code is weaker, not that the axis changed.
  - The job reports the full 2×2 table (train level × test level).

#### 1.5 Centering

- **Centering subtracts one vector per block level.** It is the same vector for every trial in that level, congruent and incongruent alike. It moves the whole cloud, and cannot rotate the direction that separates C from I inside the block.

```
   same axis, whole block shifted        different axis
   25%:  C●   ●I                         25%:  C●   ●I
   75%:            C●   ●I               75%:       ●I
                                                    ●C
   centering lines them up -> transfers  centering can't fix it -> still fails
```

- **If C25/I25 and C75/I75 separate along different directions** (the reconfiguration hypothesis), that survives centering and X1 still fails.
- **What centering removes is the tonic shift of the whole block.** Examples: all high-gamma higher in 75% blocks, or the pooled-baseline artifact (`analysis_plans.md` › Simplification plan §1.4). A shift like that can make transfer fail even when the axis is identical, which is why an uncentered null can't be read on its own.
- The tonic effect itself is not lost. It is simply a different claim, and X5 or the univariate block effect measures it.
- **Within-level accuracies are unchanged by centering.** The same vector is subtracted from both the training and the test trials. That makes them a built-in check.
- **Pitfall: balance first, then center.**
  - The raw mean of a 3:1 block sits a quarter of the C–I distance away from the class midpoint, on the majority side.
  - The majority flips between levels, so centering on raw means shifts the two levels half the C–I difference apart, exactly along the decoding axis.
  - That fakes "X1 and X2 fail, X3 transfers", which is the pattern the analysis is looking for.

#### 1.6 Reading the results

Read these centered and uncentered, in both directions:

| within (test level) | transfer, uncentered | transfer, centered | meaning |
|---|---|---|---|
| at chance | – | – | Can't interpret: there was nothing to transfer |
| above | ≈ within | ≈ within | Same code |
| above | < within | ≈ within | Same axis; the blocks differ by a tonic shift |
| above | < within in both directions | < within in both directions | Block context reorganizes the code. Only counts if X3, on the same trials, transfers |

Any pre-stimulus windows that come out significant are an artifact flag ([Cross-decoding controls](#cross-decoding-controls) §6).

#### 1.7 Electrodes: all significant electrodes of an ROI

- **The N3b job** (`dcc_scripts/decoding/submit_block_transfer_dcc.sh`) defaults to `ROI=lpfc ELECTRODES=sig`. It runs no CSV, power-trace or ANOVA step and forms no electrode groups. `ELECTRODES=all` keeps every electrode in the ROI.
- **What "sig" means:** the electrode's high-gamma during the stimulus beats its pre-stimulus baseline (a per-electrode cluster test done at epoching). It's read from `sig_chans_<subject>_<EPOCHS_ROOT_FILE>.json`. It says nothing about congruency or switching, so there is no double-dipping with N3b.
- **`EPOCHS_ROOT_FILE` decides which significance file is used.** The A4 submit default has no `_filterbank_hilbert`; the ANOVA-label CSV folders were computed with it. Set it on purpose.
- **Gotcha in the existing A4 job:** with its default `ELECTRODE_DEFINITION=csv`, it loads every electrode in the ROI, significant or not (`_build_roi_arrays` in `stability_flexibility_cross_decoding_dcc.py`), even though output folders say `sig`.

#### 1.8 How to approach changing this codebase

1. **Follow one call path, not files.**
   - `submit_*.sh` → `sbatch_*.sh` → `run_*_dcc.py` (turns environment variables into `args`) → `*_dcc.py main(args)` (loads data → ROI arrays → loops over designs)
   - → `cross_decoding.py` (arrays → label vectors) → `decoder.py` (folds → fit → confusion matrices)
   - → `accuracy_stats.py` (confusion matrices → accuracy → cluster test vs shuffle) → saving and plots
2. **Find the one step that differs.** For N3b, that is which trials train and which test. Everything else is reused.
3. **Add the new behavior as an optional argument that is off by default.** Every existing call stays identical, and the existing tests prove it.
4. **Test on synthetic data with a planted answer before touching real data.** Plant the confounds you're worried about too (3:1 classes, block offsets).

---

### Part 2: how it is built

#### The call path

Everything below the job function is the ordinary cross-decoding pipeline; the new pieces are marked **new**.

```
submit_block_transfer_dcc.sh                       new: ANALYSIS=block_transfer, ROI, ELECTRODES
 └ sbatch_stability_flexibility_cross_decoding_dcc.sh
    └ run_stability_flexibility_cross_decoding_dcc.py     environment variables -> args
       └ stability_flexibility_cross_decoding_dcc.main(args)
          └ run_block_transfer_job(args)                  new: loads the ROI, loops all four designs x centering
             ├ _build_roi_arrays                          the ROI pseudopopulation (sig or all electrodes)
             ├ block_transfer.run_block_transfer          new: balance -> center -> the 2x2
             │  ├ cross_decoding.build_cross_decoding_arrays   remove pure-padding rows
             │  ├ cross_decoding.make_decoder                  PCA -> LDA with equal priors
             │  └ Decoder.cv_cm_jim_window_shuffle(test_only=...)   folds -> confusion matrices
             ├ _summarise                                 accuracy + cluster test vs the shuffle null
             └ summary.txt, block_transfer.json, block_transfer_traces.npz, figures
```

#### What changed, file by file

- **`src/analysis/decoding/decoder.py`: `test_only`.** A new optional argument of `cv_cm_jim_window_shuffle`: a True/False flag per trial. Flagged trials are never trained on. The folds are cut from the unflagged trials only, and every fold's classifier is scored on all the flagged trials. With `test_only=None` (the default) the function behaves exactly as before. The whole change is the few lines that pick `train_idx` and `test_idx` in the fold loop.
- **`src/analysis/decoding/cross_decoding.py`:**
  - `build_cross_decoding_arrays` drops pure-padding rows through `_drop_padding_rows`. Fold preparation subsamples incomplete training rows and balances the surviving classes; test gaps retain the independent-noise fill.
  - `make_decoder` builds the Decoder with equal LDA priors (see 1.2). It passes them as `clf_params`, which also stops `ieeg` printing "No initial parameters" on every fit.
  - `synthetic_roi_labeled_arrays` gains `block_code`, `block_offset` and `design_proportions`, so tests can plant a block-specific code, a tonic block shift and 3:1 cells. Its default output is byte-identical to before.
- **`src/analysis/decoding/block_transfer.py` (new, about 150 lines, reads top to bottom):**
  - `prepare`: trials, labels, each trial's block level and balance group.
  - `balanced_subsample`: equal trials from every group.
  - `center_levels`: subtract each level's mean trial.
  - `run_block_transfer`: the resample loop that produces the 2x2.
- **`dcc_scripts/decoding/stability_flexibility_cross_decoding_dcc.py`:** `run_block_transfer_job` and its three small helpers (`_summarise_block_transfer`, `_plot_block_transfer`, `_write_block_transfer_summary`). `main()` hands off to it when `args.analysis == 'block_transfer'`, so none of the A4 electrode-group code runs.
- **`dcc_scripts/decoding/run_stability_flexibility_cross_decoding_dcc.py`:**
  - reads `ANALYSIS` (default `a4`, so existing submissions are unchanged);
  - gives block-transfer runs their own results folder;
  - always puts synthetic runs under `results/synthetic_<code>/`, so a dry run can no longer overwrite a real run's folder.
- **`dcc_scripts/decoding/submit_block_transfer_dcc.sh` (new):** one job, readable on one screen.
- **Removed dead code:**
  - `decoder.py`: a commented-out older copy of `cv_cm_jim_window_shuffle`, `fit_predict`, `cv_cm_return_scores`, `calculate_scores`, and unused imports. Its comments no longer claim a StandardScaler; the `ieeg` pipeline is PCA → LDA.
  - `cross_decoding.py`: `CONTRASTS`, `resolve_contrast` and their helpers. They were used only by one test, and they coded incongruent as 1 while the rest of the module codes it as 0.

#### Tests

`tests/analysis/decoding/test_block_transfer.py`:

- **The decoder:** `test_only` trials are never trained on and are always the whole test set, and a transfer trains on exactly the folds of the matching within-level decode.
- **Balancing and centering (no `ieeg` needed):** the four design-specific balance groups, equal counts after balancing, and the balance-then-center order. The class midpoint lands at 0; centering the raw 3:1 trials would put it a quarter of the class difference off.
- **Planted answers on synthetic data:**
  - a block-invariant code transfers as well as it decodes;
  - a block-specific code fails X1 in both directions but still passes X3;
  - a tonic block offset breaks only uncentered transfer;
  - within-level accuracies don't move with centering.
- **End to end:** `main()` with `analysis='block_transfer'` on synthetic data writes all its outputs.

`tests/analysis/decoding/test_cross_decoding.py` adds tests for the padding fix and for equal priors on a 3:1 class split.

To run them outside the cluster: `pip install -e . pytest`, then `python -m pytest -o addopts="" tests/analysis/decoding -q`.

---

### Part 3: running it and reading the output

#### Running

- **Synthetic dry run** (runs anywhere): `ANALYSIS=block_transfer DATA_SOURCE=synthetic SYNTHETIC_CODE=block_specific N_REPEATS=10 WINDOW_SIZE=16 STEP_SIZE=8 python dcc_scripts/decoding/run_stability_flexibility_cross_decoding_dcc.py`.
  - It takes about 20 minutes on a 4-core machine. `N_REPEATS=2` finishes in a couple of minutes, but then nothing can reach significance, and the summary says so.
  - The planted answer is "X1 fails, X3 transfers". The default `SYNTHETIC_CODE` plants a block-invariant code, so everything should transfer.
  - The results go under `results/synthetic_<code>/`.
- **Real data on the DCC:**
  ```
  cd dcc_scripts/decoding
  bash submit_block_transfer_dcc.sh                                   # lpfc, sig electrodes
  ROI=acc ELECTRODES=all bash submit_block_transfer_dcc.sh            # another region, every electrode
  EPOCHS_ROOT_FILE=<root with the sig_chans you mean> bash submit_block_transfer_dcc.sh
  ```
- **Cost:** 4 designs × 2 centerings × 4 cells × (true + shuffle) × `N_REPEATS` resamples × `N_SPLITS` folds × windows. Check the first real run's runtime before scaling up.
- **Check the log first.** For each design it prints the real trials available per contrast × transfer-level cell, and how many of each are kept per resample. That is the go/no-go of the concurrent-regulation plan §4.4. If the kept number is in the low teens, expect a null and say so up front.

#### Outputs

Written to `results/<EPOCHS_ROOT_FILE>/block_transfer_<ROI>_<ELECTRODES>_w<W>s<S>/pooled_design_conditions/`:

| File | Contents |
|---|---|
| `summary.txt` | Read this first. For every design and centering: the 2×2 table, the ceiling test, the go/no-go line, any artifact flag, and the reading guide |
| `block_transfer.json` | The same numbers per cell, plus the run's settings and the group sizes |
| `block_transfer_traces.npz` | Accuracy traces, windows × resamples. Keys look like `X1_centered_25to75_true` / `..._shuffle` |
| `<design>_<centering>_<train>to<test>_<roi>_block_transfer.{pdf,png,eps}` | The transfer into a level, drawn against that level's own within-level accuracy (its ceiling) and the shuffle null. Bars mark windows where the transfer beats shuffle |

#### Reading `summary.txt`

Each design gets a block like this one. It comes from the synthetic dry run above with `SYNTHETIC_CODE=block_specific`, where the planted answer is that congruency uses a different axis in each incongruent-proportion level:

```
X1_uncentered: congruency, trained in one incongruent_proportion level and tested in the other
   balanced to 80 trials per contrast × transfer-level cell (available: {'c|inc25|sw25': 120, ...})
   post-stimulus mean accuracy (significant windows vs shuffle, post/pre):
     train | test               25%               75%
              25%       0.870 (3/0)       0.513 (2/0)
              75%       0.510 (0/0)       0.879 (3/0)
   25% -> 75% vs within 75%: below that ceiling in 3 windows
   75% -> 25% vs within 25%: below that ceiling in 3 windows
   CEILING: both within-level decodes beat shuffle -> interpretable
```

In that run:
- **X1** transfer sits at chance in both directions, uncentered and centered (0.51–0.53 against ceilings of 0.87–0.88). That is the "reorganizes the code" row of the table in 1.6.
- **X2 and X3** transfer at their within-level accuracy (about 0.88 and 0.75).
- **The 25% → 75% cell is "significant" in 2 windows at 0.513.** Resamples share trials, so tiny departures from the shuffle null can pass the cluster test. Judge a transfer against its ceiling, not against shuffle alone.

- **The table:** rows are the level trained on, columns the level tested on. The diagonal is the within-level ceiling; off the diagonal is transfer. Each cell shows the mean accuracy after stimulus onset, then (significant post / pre windows against the shuffle null).
- **The "vs within" lines** compare each transfer with the ceiling of the level it is tested on (see 1.4).
- **The CEILING line** is the go/no-go (the first row of the table in 1.6).
- **An ARTIFACT FLAG line** appears if any cell is significant before stimulus onset.
- **Read the pairs together:** a design's uncentered and centered blocks, then X1 against X3.

---

### Known issues (flagged, not fixed here)

- **A4(0b) cross cells** (congruency by switch proportion, switch type by incongruent proportion) have the same class-mix confound as unbalanced X3 (see 1.2). This predates the padding fix. For within-block numbers, use N3b's balanced within-level cells.
- **Resamples aren't independent subjects,** so cluster p-values are optimistic. X1-vs-X3 on the same trials is the load-bearing contrast.
- **Follow-ups if transfer sits at chance:** the PCA basis is fit on the training level ([Cross-decoding controls](#cross-decoding-controls) §4.3). X4 and X5 aren't built: X4 needs a letter-identity condition set.
- **Stale material:** `src/analysis/decoding/cross_decoding_tutorial.ipynb` and `docs/skeletons/a4_cross_decoding.py` describe functions that no longer exist.
- **The same job runs the task-transfer controls:** `ANALYSIS=task_transfer` (`submit_task_transfer_dcc.sh`) swaps the block for a trial-level factor — task across congruency and switch type, congruency and switch type across task ([Cross-decoding controls](#cross-decoding-controls) §3.5).

### Changes to A4

The padding fix (1.1) changes every A4 design, so A4 numbers from before this change aren't comparable with new runs.

- `build_cross_decoding_arrays` drops all-NaN padding rows. In each fold, cross-decoding subsamples incomplete training rows and equalizes the surviving class counts instead of applying mixup. Incomplete test rows remain and are filled with independent noise.
- `run_cross_decoding` now uses equal LDA priors (`make_decoder`). Without the padding, the within-block decodes (A4(0)) have their real 3:1 class ratio, and training-frequency priors would lean toward the majority class.
- **NaN trials are dropped when the pseudopopulation is built** (`_build_roi_arrays`). The job now uses the ordinary decoder's builder: each electrode's NaN (outlier) trials are dropped, then every electrode is subsampled to the fewest clean trials of any electrode in that condition, so every pseudo-trial is complete. The only NaN left are whole padding rows where conditions differ in trial count, and `build_cross_decoding_arrays` drops those. Before, subjects were NaN-padded and outlier trials stayed NaN. A training pseudo-trial was only usable if every subject's electrodes were clean in it, which with ~24 subjects left a handful of rows per condition. After RT matching that fell to one per class, and LDA failed ("The number of samples must be more than the number of classes"). A4 numbers from before this change aren't comparable with new runs.
- **The decoded pseudo-trials are recorded** (`cd.pseudo_trial_counts`). `summary.txt` gets a `Decoded pseudo-trials` block (per condition, per class, the total and the training rows per fold) and `cross_decoding.json` a `pseudo_trials` entry. Before this, the count was only in the slurm log (`condition '<name>': subsampling to N trials`). The decoding itself is unchanged.

---

## Cross-decoding controls

*Cross-decoding controls — diagnosing a transfer that didn't work*

Companion to
[`analysis_plans.md` › Concurrent-regulation plan](analysis_plans.md#concurrent-regulation-plan)
§4 and to [`analysis_guide.md`](analysis_guide.md) §17. This document is the
troubleshooting protocol: what to run, in what order, when a cross-decode comes
back uninformative — and what each outcome licenses you to say.

It covers both shapes of cross-decode in this project:

- **label transfer** — two labellings of the *same* trials (A4: train congruency,
  score switchType). `build_cross_decoding_arrays` + `labels_test=`.
- **block transfer** — one labelling, two *disjoint trial populations* (N3b X1,
  X2, X2b, and X3). The implemented `test_only` path cuts folds only from the
  training level and scores every fold on the other level; the diagnostics below
  apply to it identically, plus §6.

---

### 1. First, name the failure

"It didn't work" is three different problems with three different fixes. Look at
the accuracy trace against the refit shuffle null before doing anything else.

| Signature | What it looks like | Section |
|---|---|---|
| **F1 — at chance** | transfer ≈ shuffle null, everywhere | §4 |
| **F2 — below chance** | transfer reliably *under* the null | §5 |
| **F3 — significant where it cannot be** | above-chance cluster in the pre-stimulus window, or transfer > within-condition accuracy | §6 |

F3 is the one the existing A4 runs actually show (analysis_guide §17's standing
caveat: the two cross panels carry clusters extending into and before the
baseline, for *current-trial congruency*, which is diagnostically impossible).
F1 is the one X1/X2 are most likely to produce. Do not debug them the same way.

---

### 2. The interpretability floor — run this before any diagnosis

**A transfer accuracy is meaningless without the within-condition accuracy on the
same trials, matched for n.** This is the decoding version of the noise ceiling.

Always report the pair:

```
within-condition   (train and test in the same block / same labelling)
transfer           (train in one, test in the other)
both against their own refit shuffle nulls, both with n per class printed
```

Decision rule:

| within-condition | transfer | Reading |
|---|---|---|
| at chance | at chance | **Uninformative.** There was no signal to transfer. Not a result. Fix the signal or report that the analysis is not runnable. |
| well above chance | at chance | **Interpretable null** — the code does not generalize. This is the X1 result that means "block context reconfigures the congruency code." |
| well above chance | above chance but lower | Partial generalization; quantify the drop, do not binarize it. |
| at chance | above chance | Impossible. Go to §6 — something is leaking. |

Concretely for the primary designs: if within-block congruency decoding in the
25%-incongruent blocks sits at 0.57 against a 0.50 null, a null 25 → 75 transfer
tells you nothing, and **no positive control elsewhere in the brain repairs it**.
The control you need is one that runs in the same ROI, at the same trial count,
in the same effect-size regime — that is X3 (§3.4).

---

### 3. The positive-control ladder

Cheapest first. Each rules out a different failure and each is worth running
before concluding anything about a real null.

#### 3.1 Synthetic ground truth (seconds, already implemented)

`cross_decoding.synthetic_roi_labeled_arrays(code="shared" | "orthogonal")` plants
a known answer, and two tests already assert it:

- `test_shared_code_transfers_and_orthogonal_code_does_not` — a planted shared
  axis transfers; a planted orthogonal axis does not, even though both are
  individually decodable (the orthogonal world is in fact the *easier*
  within-contrast decode, which is the point).
- `test_shuffle_null_is_at_chance_for_a_real_cross_decode` — the null is centred.

**This validates the code path, not your data.** Passing it means the transfer
machinery works; it says nothing about whether the lPFC signal is strong enough.
Extend it for block transfer: plant a block-invariant code (must transfer) and a
block-specific code (must not).

#### 3.2 Split-half through the cross-decode code path (minutes)

Run the *same* condition, trained on a random half and tested on the other half,
routed through `run_cross_decoding` / the block-transfer splitter rather than
through ordinary CV. Transfer accuracy must match ordinary cross-validated
accuracy on those trials.

This is the sharpest cheap control, because it isolates the *plumbing* from the
*science*: same trials, same signal, same classifier, only the code path differs.
If a split-half transfer through the new splitter underperforms ordinary CV on
the same data, the splitter (or the subsampling, or the stratification) is
broken — stop and fix it before interpreting X1.

#### 3.3 Occipital big letter across task (cheap, real data)

Train big-letter decoding on `task = global`, test on `task = local`. The
physical stimulus is identical and only attention differs, so visual cortex
should carry the big letter either way.

Caveat to write down and respect: **on congruent trials the big and small letters
are confounded**, so this is a control for the code path on real data, not a
claim about global-specific coding. Restrict to incongruent trials if you want it
clean, and report the trial counts.

#### 3.4 Congruency across switch proportion (the control that matters)

Decode congruency within one switch-proportion level and test in the other,
holding incongruent proportion fixed (design X3).

This is the control that makes a null X1 publishable, because it holds
*everything* constant except which block factor is being crossed: same ROI, same
electrodes, same trial-count regime, same effect-size regime, same number of
block transitions. The result you want:

> congruency **transfers** across switch proportion but **not** across incongruent
> proportion.

That contrast *is* the finding. Its absence — congruency failing to transfer
across both — means the failure is generic (SNR, block nonstationarity, or the
pipeline), not specific to LWPC.

#### 3.5 Task across congruency and switch type (the controls for the A4 transfer)

The positive controls for the congruency ↔ switch **label** transfer
(`analysis_plans.md` › Closing figure plan, "Congruency ↔ switch cross-decoding with task
positive controls"). They reuse the block-transfer 2×2 with a trial-level factor
in place of the block (`ANALYSIS=task_transfer`, `submit_task_transfer_dcc.sh`;
run recipe in [`analysis_guide.md`](analysis_guide.md) §17.5):

| Design | Decoded | Train → test | What a transfer shows |
|---|---|---|---|
| T1 | task | congruent → incongruent | the pipeline carries a code across trial populations — the clean control |
| T2 | task | repeat → switch | same, but confounded (below) |
| T3 | congruency | global task → local task | the A4 contrast transfers at its own effect size |
| T4 | switch type | global task → local task | same for switch type, with T2's confound |

Each design balances its four class × level cells and runs uncentered and
centered, exactly like N3b, so the reading rules of §2 and
[N3b block transfer](#n3b-block-transfer) §1.6 apply. `summary.txt` adds, per
transfer, the share of the ceiling's above-chance accuracy it keeps (over the
windows where the ceiling beats shuffle), and one line setting within-level task
accuracy (T1) against within-level congruency accuracy (T3).

What each can and cannot license:

- **T1 is a code-path control, not an effect-size control.** The frame colour
  that cues the task is drawn with the stimulus (`src/task/mainTask.m:163`), so a
  stimulus-locked task decoder partly decodes colour: large and partly visual. A
  T1 transfer rules out a broken pipeline; it does not show a congruency-sized
  code would survive. The plan's fix — subsample electrodes or trials until
  within-level task accuracy matches congruency's — is not built; the effect-size
  line says how far apart they are.
- **T3 is the matched control.** It *is* a congruency decoder, so it lives in the
  effect-size regime of the A4 transfer. Its task shift (the frame colour again)
  is a tonic offset between the two levels, which centering removes.
- **T2 and T4 carry a real confound.** On a switch trial the previous task was the
  other one. Leftover previous-task activity then agrees with the current task
  on repeat trials and opposes it on switch trials (T2), and flips its relation to
  switch type between the tasks (T4). Centering cannot remove it: it is a class ×
  level interaction, not a level offset. A T2/T4 drop is expected even with one
  code; `SYNTHETIC_CODE=carryover` plants it.
- **Pre-stimulus task windows are not automatically artifacts.** The previous
  task predicts the current one on repeat trials, so some task information can
  exist before the cue. `summary.txt` flags them separately from congruency /
  switch-type pre-stimulus windows, which remain artifacts (§6).

#### 3.6 RT matching (the control for a POSITIVE label transfer)

The rungs above guard a null. A transfer that comes back *above* chance needs the
opposite kind of control: a cheaper reason both labellings could be decoded along
one axis. The first is response time. Incongruent and switch trials are both
slower, so in stimulus-locked windows near the response anything that tracks
time-to-response separates both contrasts the same way.

`RT_MATCH=rt` keeps, per subject, a subset in which the congruency × switch-type
cells have the same RT distribution; `RT_MATCH=random` keeps the same counts
without regard to RT. The transfer survives RT if the `rt` run keeps about the
share the `random` run keeps. Method: [RT matching](#rt-matching); run and read:
[A4 §13](#13-the-control-battery-run-it-read-it-report-it). The response-locked
run (`response_main_effect_conditions`) looks at the same question from the
response side.

#### 3.7 Overall activity (the second control for a positive transfer)

If hard trials raise HG on most electrodes at once, a decoder trained on one
contrast learns "activity is up" and scores the other contrast above chance: a
shared gain rather than a shared pattern. `ACTIVITY_CONTROL=remove_mean` removes
each subject's mean across its decoded electrodes (only the pattern is left);
`ACTIVITY_CONTROL=mean_only` keeps only that mean. A shared pattern survives the
first and fails the second; a shared gain does the reverse. Method:
[Overall-activity control](#overall-activity-control).

---

### 4. F1 — transfer sits at chance

Work through these in order; each is cheap and each rules out a distinct cause.

#### 4.1 Joint-cell trial counts

Congruency × switchType × inc-proportion × switch-proportion cells lose trials
fast, and `subsample_to_min_trials_per_condition` takes the minimum **across
channels in the ROI**, so a single bad electrode caps the whole cell. The
`[NaN filter]` log lines reporting large "% dropped" are padding removal, not
artifact rejection — do not read them as data loss.

Print, per design: n per class in the train population, n per class in the test
population, and the four joint-cell counts.
`tests/analysis/decoding/test_cross_decoding.py::test_all_four_joint_cells_are_populated_and_balanced`
is the shape of the assertion.

**If the counts are in the low teens per class, expect a null and say so up
front.** This is not something a better classifier fixes.

#### 4.2 Block offset / nonstationarity (block transfer only, and it dominates)

Training in one block and testing in another means any tonic block-level HG
difference shifts the test cloud along a direction the classifier did not intend
to use. The baseline carries exactly that confound by construction: a random
0.5 s pre-stimulus baseline z-scored with statistics pooled across all trials, in
a design where `incongruentProportion` *is* the block
(`analysis_plans.md` › Simplification plan §1.4).

**Check:** center features within block — per channel, per block, subtract that
block's mean over trials — and re-run. Report both versions.

- Transfer recovers after centering → the null was a DC shift, not code
  reconfiguration. The centered version is the one that answers the question.
- Transfer still null after centering → the geometric claim survives its most
  likely artifact.

Corollary worth stating in Methods: centering deliberately discards the tonic
block effect, which may itself be the proactive-control signal. That is
undecidable in a blocked design, which is why both versions are reported.

#### 4.3 The PCA basis

`explained_variance=0.8` is **unsupervised** and refit on the training data every
fold. Nothing guarantees the retained components span the discriminant direction
for the *test* labelling — so a shared code can exist and still fail to transfer
because the axis it lives on was discarded as low-variance.

Three re-runs, any of which diagnoses it:

1. PCA off entirely (feasible only with few electrodes / a short window),
2. a fixed, generous `n_components`,
3. PCA fit on the **pooled** data (unsupervised, so no label leakage) rather than
   per fold.

If transfer appears under any of these, the null was a basis artifact. Report the
version with the pre-specified basis and note the sensitivity.

#### 4.4 NaN / train-test asymmetry

Cross-decoding deliberately handles missing train and test values differently.
With its default `oversample=False`, `sample_fold` removes incomplete training
pseudo-trials and deterministically subsamples the surviving classes to the same
count; it does **not** use `mixup2`. Partial test rows are retained and their NaNs
are filled with i.i.d. Gaussian noise, deliberately non-informative so test
imputation cannot leak class information. A transfer whose test population draws
more heavily on sparsely-covered subjects can nevertheless be depressed because
more of its test features are noise.

The A4 / transfer job itself no longer feeds incomplete pseudo-trials to the
decoder: it drops each electrode's NaN trials when it builds the
pseudopopulation, as the ordinary decoder does (see
[Changes to A4](#changes-to-a4)). The fold-level handling above applies to
callers that pass padded arrays.

**Check:** per-subject channel coverage in the train population vs the test
population, and the fraction of test features that were NaN-filled. If the test
side is markedly sparser, restrict both sides to the subjects/channels present in
both and re-run.

#### 4.5 Feature and decoder matching

Two decoders whose accuracies are compared must match on trial count, class
balance, CV folds, feature set, window, and step size. An LWPC decoder with more
trials than the LWPS decoder will look better for that reason alone. Subsample to
the common minimum and average over subsamples, or do not compare them.

---

### 5. F2 — transfer reliably below chance

Below-chance transfer is almost always a **class-ordering flip** between the
training labelling and the scoring labelling — the classifier is right, the
labels are backwards.

**Check first:** `cats_train` vs `cats_test` from `build_cross_decoding_arrays`
(or the block-transfer equivalent). Both are `{tuple(group): class_idx}`; confirm
the same substantive class maps to the same index on both sides. In the block
transfer, confirm the contrast's `pos`/`neg` levels are resolved the same way in
both block populations.

Related traps in this codebase, both already guarded but worth re-checking when
the numbers look strange:

- **Confounded labellings.** If the two contrasts split the surviving trials
  identically, the "transfer" is the within-contrast decode reported as perfect
  generalization — a high number, not an error.
  `build_cross_decoding_arrays` raises on this (`_same_partition`), and
  `cd.factors_are_crossed` is the check to run when filtering conditions by hand.
- **Sign instability across folds.** LDA's class order is not guaranteed stable
  when a fold is missing a class. Pin it explicitly; this matters most for the
  Haufe patterns (plan §8.2 step 4), but it also produces noisy-looking accuracy
  when folds disagree.

A genuinely below-chance transfer, after ordering is verified, is an *anti*-code
(the two conditions use opposed axes). That is a real and reportable result — but
verify the ordering twice before claiming it.

---

### 6. F3 — significant where it cannot be

The diagnostic case: a congruency decode with an above-chance cluster **before
the stimulus**. Current-trial congruency cannot be known pre-stimulus, so any
such cluster is a confound readout. Use the pre-stimulus window as an **artifact
meter**: whatever drives it back to chance is the right fix.

Suspects, in the order worth testing:

1. **Fold structure ignores time.** `StratifiedKFold(shuffle=True)` draws random
   folds with no regard for trial order or run boundaries, so slow drift
   correlated with a temporally clustered label leaks across folds. **Fix:**
   time-/run-aware folds — leave-one-run-out or `GroupKFold` on run/block id.
   This is the same recommendation as simplification plan §2.8's
   leave-one-block-out.
2. **Block-level baseline leakage.** The pooled-statistics z-score puts tonic
   block differences into the pre-stimulus window by construction, and
   `incongruentProportion` is the block. The switchType panel (which varies
   *within* block) shows no pre-stimulus cluster while the proportion panel shows
   one spanning the whole baseline — that asymmetry is the signature. **Fix:**
   per-trial baseline (simplification plan §2.4) and/or within-block centering
   (§4.2 above).
3. **Tiny min-balanced samples** on the rare cell, which make accuracy estimates
   unstable enough to produce spurious clusters.
4. **Sequence carryover.** Legitimate for switch type (the previous trial defines
   it); a confound for congruency.

**Quick probe:** sweep `frac_train`. If the pre-stimulus cluster shrinks as the
training set shrinks, it is fold leakage rather than signal.

**Where it shows up now (A4, 2026-09-29).** Pre-stimulus windows appear in the
electrodes *selected* for the congruency and switch-type main effects (`both`, on
both the in-job `anova` and the `csv` route) and in the csv run's `all` (every
lPFC electrode, 398, including non-responsive ones), but not in the 171
task-significant electrodes decoded without selection (`none`). That pattern
points at suspect 2 through the selection:

- In the pooled 2×2 (`stimulus_main_effect_conditions`), 75% of incongruent
  trials come from 75%-incongruent blocks and 75% of switch trials from
  75%-switch blocks, so any tonic block difference separates the classes before
  the stimulus.
- The main-effect selection is a one-way ANOVA on congruency (or switch type)
  alone (`per_electrode_anova_labels`), with no block term, over the window mean.
  An electrode with a tonic block offset shows a "congruency effect", so the
  selection can enrich for exactly these electrodes.
- Non-responsive electrodes (in the 398) carry slow drift and tonic offsets with
  no stimulus response to dilute them.

Checks, cheapest first: decode block type with the ordinary decoding job on the
same electrodes (`CONDITIONS=stimulus_block_multiclass_conditions`, blocks A–D as
four classes, or `stimulus_block_pairwise_conditions`; with no table, as in
[Decoding job](#decoding-job) §3.1) and look at its pre-stimulus windows. If block
type is decodable before the stimulus, the leak is confirmed. Then the
selection split (`ELECTRODE_SELECTION_SPLIT=true`), and, if the groups are to be
reported, tonic block centering (§4.2) — which is not built for A4 and which
removes any genuine proactive (block-level) signal along with the artifact.

**2026-10-01: smaller pseudopopulations show them too.** After the NaN-trial
change, the unselected 171 electrodes have no pre-stimulus window at full
trials. They do have them once the decoded trials shrink:

- the 70% decode half of the split runs (`all` ceilings: 7 and 5 windows);
- the RT-matched run (congruency ceiling: 6);
- its random control (both transfers: 6 and 4).

No selection touches these electrodes. A real block leak would also be at least
as visible with all the trials as with half. That points at suspect 3: a single
small pseudopopulation's noise, which a cluster test over CV repeats of that one
pseudopopulation does not see (A4 §8.3). The practical rule: in a run on half the
trials, a 4–7-window cluster is within what noise produces. Compare such runs
across seeds, not by their window counts ([A4 §13.8](#138-results-2026-10-01)).

Also treat **transfer > within-condition accuracy** as an F3: a transferred axis
cannot beat an axis trained on the labelling it is scored against. That
combination means the two labellings are not actually crossed, or the test
population is contaminated with training trials.

---

### 7. Report this block with every cross-decode

Make it a fixed table in the output directory, not something reconstructed later.

```
design                     X1: congruency, 25%inc -> 75%inc
electrode set              lpfc, anatomical, n = ___ channels / ___ subjects
n per class (train)        ___ / ___
n per class (test)         ___ / ___
joint cell counts          ___ ___ ___ ___
feature centering          within-block: yes / no
PCA                        explained_variance = 0.8, refit per fold
fold structure             PredefinedSplit on block; ___ subsamples
within-condition acc       ___  (null ___, p ___)      <- the ceiling
transfer acc               ___  (null ___, p ___)
pre-stimulus cluster       none / [t0, t1]             <- artifact meter
reverse direction          75%inc -> 25%inc: ___
positive control X3        congruency across switch proportion: ___
positive control T1 / T3   task across congruency: ___ ; congruency across task: ___
RT matching (positives)    residual RT ___ ms; transfer ___ (rt) vs ___ (random)
activity (positives)       transfer ___ (remove_mean) vs ___ (mean_only) vs ___ (none)
response-locked            transfer windows ___ relative to the response
seeds                      share kept ___ +/- ___
```

The last four lines apply to a transfer that came back above chance; A4 §13.7 has
the same block filled in for the label transfer.

The two lines that carry all the interpretive weight are **within-condition acc**
and **pre-stimulus cluster**. A reader who sees the first can tell whether a null
means anything; a reader who sees the second can tell whether a positive means
anything.

---

### 8. Decision tree

```
transfer at chance?
├── within-condition also at chance ........... not runnable — report counts, stop (§2)
└── within-condition above chance
    ├── block transfer? → center within block and re-run ......... (§4.2)
    │   └── still null → check PCA basis (§4.3), NaN asymmetry (§4.4)
    ├── counts in the low teens? → underpowered, say so .......... (§4.1)
    └── all checks pass + X3 transfers → INTERPRETABLE NULL:
        the code is reconfigured by block context

transfer below chance? .......................... check class ordering first (§5)

transfer above chance?
├── pre-stimulus cluster present → artifact; fix folds/baseline .. (§6)
├── transfer > within-condition → labellings not crossed ......... (§6)
└── clean → rule out the cheaper shared axes (A4 §13)
    ├── RT_MATCH=rt keeps ≈ the share RT_MATCH=random keeps? ..... (§3.6)
    │   └── no → the transfer is (partly) a response-time difference
    ├── ACTIVITY_CONTROL=remove_mean keeps the share? ............ (§3.7)
    │   └── no, and mean_only transfers → a shared gain, not a pattern
    └── both yes → report with its ceiling, reverse direction, and the controls
```

---

### 9. What a clean result looks like

For the primary question, the reportable pattern is:

| Design | Expected if stability and flexibility are concurrently but separably regulated |
|---|---|
| within-block congruency decode | above chance in both incongruent-proportion blocks |
| X1 congruency 25% ↔ 75% inc | **fails to transfer** (block context reconfigures the congruency code) |
| X3 congruency 25% ↔ 75% switch | **transfers** (a block factor that does not reconfigure it) |
| within-block switchType decode | above chance in both switch-proportion blocks |
| X2 switchType 25% ↔ 75% switch | **fails to transfer** |
| X5 inc-proportion axis ↔ switch-proportion axis | at chance, with both within-axis decodes significant → concurrent but separable regulation |

X1-fails-while-X3-transfers is the load-bearing contrast. Either one alone is not
a result.

---

## RT matching

*A standalone util: subsample trials so the groups being compared have the same
RT distribution, in any analysis.*

**Code:** `src/analysis/utils/rt_matching.py`. **Tests:**
`tests/analysis/utils/test_rt_matching.py`. Wired into A4 / N3b / task transfer
through `RT_MATCH` ([A4 §6.4](#64-rt-matching)); any other analysis can call it
in one line.

### Why

Incongruent and switch trials are slower than congruent and repeat trials. On the
behavioural data (`combinedData.csv`, correct trials, 26 subjects) the mean
per-subject costs are +153 ms (i − c) and +197 ms (s − r). In stimulus-locked
data, anything that tracks time-to-response then differs between the levels of
both factors: response preparation arrives later on the slow trials, and activity
that lasts until the response lasts longer. A decoder or a power contrast can
read that latency as a condition effect, and a cross-decode can read it as a
shared code. Matching asks whether the effect survives when the compared trials
were, on average, equally fast. Reviewers commonly ask for it on any
conflict/switch-cost effect.

### How

Separately for each subject (and any extra `within` strata):

1. Pool the subject's RTs over every group being matched and cut them into
   `n_bins` quantile bins (equal trial counts per bin; invariant to RT vs log RT).
2. Count each group's trials per bin, choose how many to keep per group and bin,
   and draw that many at random without replacement.
   - `balance='equal'` (default): the minimum across groups, so every group ends
     up the same size with the same bin profile. Decoders balance classes anyway.
   - `balance='proportional'`: every group gets the same bin profile but keeps its
     size relative to the others (rounding spread across bins, so it stays
     unbiased). Use it when unequal group sizes should survive, e.g. a power
     contrast inside a 75/25 block.

Rows with no RT, or a missing value in a matched factor, are dropped. A stratum
with fewer than two groups is dropped. Each stratum's draw depends only on the
seed and that stratum, so adding a subject never changes another's trials.

**The control.** Matching keeps about half the trials, so a weaker effect after
matching could just be the smaller sample. `count_matched_random` (or
`mode='random'`) keeps exactly as many trials per subject and group as the
RT-matched set, drawn with no regard to RT. Compare the RT-matched result with the
random one: the difference between them is the RT-driven part.

**On the behavioural data** (the four congruency × switch-type cells matched to
each other, `balance='equal'`):

| `n_bins` | kept | i − c after | s − r after |
|---|---|---|---|
| 3 | 56% | +14 ms (p = .06) | +22 ms (p = .001) |
| 5 | 54% | +8 ms (p = .03) | +4 ms (p = .16) |
| 10 (default) | 48% | +2 ms (p = .26) | +1 ms (p = .59) |
| 10, `mode='random'` | 48% | +142 ms (p < .001) | +208 ms (p < .001) |

Kept per subject × cell at the default: median 47 trials, minimum 20. The epoched
data can hold fewer trials than the behaviour file, so read the job's own
`rt_match_*_balance.csv`.

### Which factors to match

Match every factor whose levels the analysis compares, together, so none of them
keeps an RT difference:

| Analysis | `groups` | Notes |
|---|---|---|
| A4 congruency ↔ switch-type transfer | `('congruency', 'switchType')` | the job's default |
| Congruency decoded within each incongruent-proportion block (LWPC) | `('congruency', 'incongruentProportion')` | matches i vs c *and* the two blocks to one another |
| Same, but leave block RT differences alone | `('congruency',)`, `within=('incongruentProportion',)` | only i vs c inside each block |
| Switch type within switch-proportion blocks (LWPS) | `('switchType', 'switchProportion')` | |
| A power trace of i vs c | `('congruency',)`, `balance='proportional'` | keeps more trials when the cells differ in size |

Factor names can use any project spelling (`switchType`, `switch_type`,
`task_sequence`; `incongruentProportion`, `incongruent_proportion`); metadata
columns can be named directly too (e.g. `prev_congruency`).

### Plugging it into another analysis

Every loader returns the `{subject: {condition: {key: Epochs}}}` structure, and
the epochs' metadata already carries `reaction_time` and `trial_count` (parsed
from the event names by `make_metadata_from_event_names`). So right after
loading:

```python
from src.analysis.utils.rt_matching import (
    rt_match_subjects_mne_objects, save_rt_match_report)

subjects_mne_objects = create_subjects_mne_objects_dict(...)          # as now
subjects_mne_objects, rt_report = rt_match_subjects_mne_objects(
    subjects_mne_objects, groups=('congruency', 'incongruentProportion'),
    mode='rt')                                   # 'random' for the control run
save_rt_match_report(rt_report, save_dir)        # rt_match_{balance,contrasts,summary}.csv
```

In the ordinary decoding job that is after `create_subjects_mne_objects_dict` in
`dcc_scripts/decoding/decoding_dcc.py` (~line 388); in the power traces, after
the same call in `dcc_scripts/power/power_traces_dcc.py` (~line 124). Neither is
wired yet. Give the matched run its own save directory.

The loader also stores a trial-averaged `<key>_avg` and `<key>_std_err` Evoked
next to every Epochs, and the power-trace plots read the `_avg` ones
(`src/analysis/power/evoked_builders.py`). The adapter rebuilds both from the
kept trials (`refresh_evoked`, the loader's own formulas), so a matched power
trace plots the matched average, not the full one.

For anything that is not an epochs structure (a behavioural table, a long
per-trial DataFrame), call the core directly:

```python
from src.analysis.utils.rt_matching import rt_match, count_matched_random
keep = rt_match(trials, ['congruency', 'task_sequence'], within=['subject'])
control = count_matched_random(trials, keep, ['congruency', 'task_sequence'])
```

### Reporting it

- The method: "Within each participant, trials were subsampled so that
  [the four congruency × switch-type cells] had matched RT distributions (10
  quantile bins of the participant's pooled RTs; equal trials per cell per bin).
  A control analysis used an equal number of randomly chosen trials per cell."
- The residual: the `after` row of `rt_match_*_summary.csv`, e.g. "residual RT
  difference i − c = +2 ms, t(25) = 1.2, p = .26".
- The result against the random control, not against the full data.

### What it does not do

- It equates mean timing, not trial-by-trial processing: within a bin a slow
  group can still sit slightly later (the residual line says how much).
- It does not remove effects that scale with difficulty rather than with time
  (e.g. more activity on hard trials at every RT). If an effect survives matching,
  "shared difficulty signal" is still open; RT matching only rules out
  "shared latency".
- Error trials and trials with no response have no usable RT and are never kept.

---

## Overall-activity control

*Is a decode, or a transfer, carried by a uniform rise in activity on hard trials,
or by the pattern across electrodes?*

**Code:** `src/analysis/decoding/activity_control.py`. **Tests:**
`tests/analysis/decoding/test_activity_control.py`,
`test_cross_decoding_activity_control.py`. Wired into A4 / N3b / task transfer
through `ACTIVITY_CONTROL` ([A4 §6.5](#65-overall-activity-control)).

### Why

Incongruent and switch trials are both harder. If being on a hard trial simply
raises high gamma on most electrodes, a decoder trained on congruency learns
"activity is up", and that axis separates switch from repeat too. The transfer is
then real but says "both effects raise overall activity", not "the two effects
share a representational code". A4's transfer cannot tell these apart on its
own.

### What the two modes do

Both are per subject: a pseudo-trial row holds a *different* physical trial from
each subject, so a mean across all of a row's channels would mix trials. The
subject comes from the channel name (`<subject>-<electrode>`).

- **`remove_mean`** — for each subject, subtract the mean across that subject's
  decoded electrodes, per pseudo-trial and time point. Anything that moves all of
  a subject's electrodes together is gone; the pattern across electrodes is left.
- **`mean_only`** — replace each subject's electrodes by their mean: one feature
  per subject, the uniform part alone.

NaNs stay where they are (a subject absent from a row stays absent). A subject
with a single decoded electrode has nothing left after `remove_mean`; the summary
lists them.

### How to read them

Compare the three runs (`none`, `remove_mean`, `mean_only`) by each transfer's
**share of its own ceiling** (`keeps X%`), since the ceilings change with the
transform too:

| `remove_mean` | `mean_only` | Reading |
|---|---|---|
| transfer survives, similar share | transfers little or not at all | **A shared pattern.** Not explained by a uniform rise in activity. |
| transfer gone, ceilings still above chance | transfers | **A shared gain.** The two effects share "more activity on hard trials", while their specific patterns differ. |
| transfer reduced but present | transfers | **Both.** Report the share under each. |
| ceilings gone too | — | The contrasts are themselves mostly overall activity; `remove_mean` cannot speak to the transfer. |

**Planted answers** (the test): two subjects × 8 electrodes; congruency and switch
type each have their own zero-mean pattern plus a shared component. Congruency's
ceiling / congruency→switch transfer:

| Shared component | full | `remove_mean` | `mean_only` |
|---|---|---|---|
| uniform gain | 0.81 / 0.66 | 0.60 / **0.52** | 0.74 / **0.76** |
| zero-mean pattern | 0.77 / 0.68 | 0.78 / **0.65** | 0.48 / **0.51** |

Keep the planted effects weak when extending these tests: with large effects LDA
treats the other factor's effect as within-class variance and projects the shared
direction out, and nothing transfers in either world.

### What it cannot rule out

- `remove_mean` removes only a shift shared by **all** of a subject's decoded
  electrodes. A rise on a subset of them (say, the most task-responsive third)
  survives and reads as "pattern". Restricting to more homogeneous groups, or
  adding `mean_only` on subgroups, narrows this but does not close it.
- It is additive. The HG is z-scored per channel against baseline, so a
  proportional gain mostly looks additive, but not exactly.
- It says nothing about RT: combine with `RT_MATCH=rt` (and its `random`
  control) for the strongest version. The folder tags stack
  (`..._rtmatch10_remove_mean/`).

### Using it elsewhere

```python
from src.analysis.decoding.activity_control import apply_activity_control
arrays, channel_names, info = apply_activity_control(
    roi_labeled_arrays, roi, channel_names, 'remove_mean')   # or 'mean_only'
```

`roi_labeled_arrays` is the `{roi: {condition: (trials, channels, time)}}` dict
the decoders use; `channel_names` its channel labels in order (for a LabeledArray,
`roi_labeled_arrays[roi].labels[2]`). It returns plain arrays. The ordinary
decoding job reads only the condition keys and arrays
(`gather_class_data_by_stratum`), so they should drop in, but it is neither wired
nor tested there. Apply it after restricting to the electrodes you decode, so each
subject's mean is over those electrodes.

---

## The 2026-10-13 decoding analyses, long version

*Moved here on 2026-11-10 from `new_analyses_walkthrough.md`. Its Figure 5 section is now [`n4_continuous_anatomy.md`](n4_continuous_anatomy.md) §19.9, and its subspace section [`coding_axes.md`](coding_axes.md) §14. A bare § in this part refers to this part's own sections.*

Three decoding analyses were added or changed on 2026-10-13 (commit `80ad353`). For each one this part gives the commands to run it on the DCC, walks through the code that does the work, and explains the statistics. The short runbook entries are the Decoding job part's §2.4, §3.6 and §3.7; this is the long version.

| § | Analysis | Run with | Short entry |
|---|---|---|---|
| [1](#1-decoding-with-channels-as-the-features) | Decoding with the channels as the features (one sample = one trial at one time point), and PCA trajectories in channel space | `FEATURE_MODE=channels` on any decoding submitter | Decoding job §2.4 |
| [2](#2-window-mean-decoding-in-sig-nonsig-and-all-electrodes) | Window-mean decoding in sig, non-sig and all electrodes at a matched electrode count (the bar plot and the electrode-count curves) | `submit_window_mean_groups_dcc.sh` | Decoding job §3.6 |
| [3](#3-the-top-20--electrodes-by-each-score-on-held-out-trials) | The top 20 % of electrodes by LWPC, LWPS, congruency or switch type, chosen on 30 % of the trials; decoding and power traces on the other 70 % | `sbatch_score_electrode_selection_dcc.sh`, then `submit_decoding_with_score_electrode_sets_dcc.sh` and `submit_specific_conditions_power_traces_dcc.sh` | Decoding job §3.7 |

### 0. Before you run anything

**Where to run.** Follow [`CLAUDE.md`](../CLAUDE.md) and
[`dcc_ai_agents.md`](dcc_ai_agents.md): submit from the DCC, never run Python on
a login node. Every command below assumes this preamble:

```bash
cd /hpc/home/$USER/coganlab/$USER/GlobalLocal
git pull --ff-only
source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate ieeg
```

**`cd` into the submitter's folder first.** Each `sbatch_*.sh` writes its log
to `out/` relative to where you submit, and the submitters call their
`sbatch_*.sh` by relative path.

**Check the ROIs.** As of 2026-10-08 both `run_decoding_dcc.py` and
`run_power_traces_dcc.py` ship with `ROIS_DICT = {'dlpfc': ...}`.

- Decoding reads `ROIS` from the environment (`ROIS=lpfc`, or `ROIS=lpfc,dlpfc`).
- Power traces has no override. To run lPFC there, edit `ROIS_DICT` in
  `dcc_scripts/power/run_power_traces_dcc.py` in your local clone, push, and pull
  on the DCC.
- The score selection (§3) must cover every ROI the later decoding and power
  jobs use. They refuse to run otherwise.

**What a call submits.**

| Job | Batch script | Jobs per call | Each job asks for |
|---|---|---|---|
| Decoding (§1, §2, §3 step 2) | `dcc_scripts/decoding/sbatch_decoding_dcc.sh` | one per condition set in `CONDITIONS` | 5 CPUs, 225 GB, up to 48 h |
| Score selection (§3 step 1) | `dcc_scripts/decoding/sbatch_score_electrode_selection_dcc.sh` | 1 | 2 CPUs, 64 GB, up to 4 h |
| Power traces (§3 step 3) | `dcc_scripts/power/sbatch_power_traces_dcc.sh` | 4: the four block-balanced condition sets, hard-coded in the submitter | 8 CPUs, 100 GB, up to 10 h |
| Anatomy (§4) | `dcc_scripts/stats/sbatch_stability_flexibility_anatomy_dcc.sh` | 1 | 8 CPUs, 64 GB, up to 12 h |

---

### 1. Decoding with channels as the features

#### 1.1 The question

The ordinary decoder treats one trial as one sample, and every channel × time
point in the window as a feature. It can separate the classes by **where** the
response is (which channels) or by **when** it happens within the window (the
time course). With `FEATURE_MODE=channels`, each trial at each time point is a
sample and only the channels are features. The decoder then asks a narrower
question: is there **one spatial pattern** across electrodes that separates the
classes throughout the window? A difference in the time course within the window
no longer counts.

#### 1.2 How to run it

```bash
cd dcc_scripts/decoding
FEATURE_MODE=channels ROIS=lpfc \
CONDITIONS="stimulus_congruency_conditions stimulus_switch_type_conditions" \
    bash submit_specific_conditions_decoding_dcc.sh
```

- Without `CONDITIONS` the submitter runs its four block-balanced sets (LWPC,
  LWPS, and congruency and switch type by the other proportion), one job each.
- `FEATURE_MODE` is a property of the decoder, so it combines with the other
  electrode routes: `ELECTRODE_SETS_JSON` (§3), `ANOVA_LABELS_CSV`, the
  responsiveness split.
- The classifier needs a `decision_function` (LDA, the default, or linear SVC).

**The channel-space trajectories** are drawn by the visualisation step, which is
off by default. It is a constant, not an environment variable: set
`RUN_VISUALIZATION_DEBUG = True` near the top of
`dcc_scripts/decoding/run_decoding_dcc.py` (line 138) in your local clone, push,
pull on the DCC, then submit as above.

**Outputs.** The usual decoding folders (`figs/<EPOCHS>/<condition>/<roi>/`),
with `_feat-channels` in every file name. With the visualisation step on, each
comparison and ROI also gets:

- `channel_pca_3d_trajectory_<roi>.png`/`.pdf`
- `channel_pca_3d_trajectory_<roi>_condition_mean_removed.png`/`.pdf`

#### 1.3 What it changes, and what it leaves alone

`feature_mode` reaches the sliding-window decode and its pooled shuffle:

```
run_decoding_dcc.py      FEATURE_MODE (env) -> args.feature_mode
decoding_dcc.main        adds '_feat-channels' to the file names
process_bootstrap        -> get_confusion_matrices_for_rois_time_window_decoding_jim(feature_mode=...)
                         -> run_pooled_shuffle_for_roi -> make_pooled_shuffle_distribution(feature_mode=...)
roi_confusion            Decoder(..., feature_mode=...) for the true and the shuffled decode
decoder.Decoder          the switch itself (§1.4)
```

So the accuracy traces, the cluster test against the pooled shuffle, and the
LWPC/LWPS context comparisons all use channel features, because they are built
from those confusion matrices. Three things do **not** change:

- the time-averaged confusion matrices (`get_time_averaged_confusion_matrix`),
  which still flatten channels × time over the whole epoch. Their file names
  get `_feat-channels` too, so don't read them as a channel-feature result;
- every job that builds its own `Decoder` (A4 cross-decoding, TFR-cluster
  decoding, window-mean decoding in §2);
- the older `pca_3d_trajectory` plot, which the visualisation step still draws
  next to the new one.

#### 1.4 The code, step by step

All of it is in `Decoder._window_and_predict_minimal`
(`src/analysis/decoding/decoder.py:439–486`), which runs once per CV fold.
Steps 1–5 are unchanged: the fold's train and test trials are stacked,
`sample_fold` fills NaNs (mixup for training trials, noise for test trials), and
`windower` cuts the windows. Each window arrives as `(trials, channels, w)`.

1. **Reshape** (`decoder.py:452–457`). `np.moveaxis` puts time next to trials,
   `(trials, w, channels)`, and the reshape makes it `(trials × w, channels)`.
   Trial k's time points are rows `k·w` to `k·w + w − 1`.
2. **Split by trial** (`decoder.py:461`). `sample_fold` put the training trials
   first, so cutting at row `n_train × w` cuts between trials. The fold was
   chosen over trials before the reshape, so all of a trial's time points are on
   one side.
3. **Repeat the labels** (`decoder.py:462`). `y_fit = np.repeat(y_train, w)`:
   each training trial's label goes to each of its `w` rows.
4. **Fit.** The `PcaEstimateDecoder` pipeline: PCA keeping `EXPLAINED_VARIANCE`
   (0.90) of the variance, then LDA. PCA now runs in channel space, so it has
   at most `n_channels` components.
5. **Predict a trial, not a row** (`_predict_trials`, `decoder.py:54–68`). The
   decision score of every test row is averaged over the trial's `w` rows (a
   soft vote), and the trial gets the class with the best mean score: the sign
   for two classes, the argmax for more.
6. **Count trials.** `confusion_matrix(y_test, preds)` therefore counts test
   trials, exactly as in the default mode, so the statistics and figures
   downstream need no change.

The label shuffle for the null (`decoder.py:293–296`) permutes `y_train` per
trial, before step 3, so a shuffled trial's time points share one wrong label.

#### 1.5 The statistics, and why it is set up this way

**Why the folds are cut by trial.** Neighbouring time points of one trial are
strongly autocorrelated: the HG envelope is smooth, and at 256 Hz one 250 ms
window (`WINDOW_SIZE = 64`) holds 64 samples of it. If the folds were cut over
the `trials × w` rows, the classifier would
be tested on time points whose neighbours it was trained on, and accuracy would
measure that memory, not the class. Cutting by trial keeps train and test
independent, as in the default mode.

**What the soft vote does.** PCA and LDA are linear, so a row's decision score
is an affine function of its channel vector. The mean of the `w` scores of a
trial is then exactly the score of the trial's **window-mean** channel vector.
At test time, channel mode classifies each trial's mean pattern over the window.
What differs from simply decoding window means is training: the classifier is
fitted to single time points, so its covariance estimate includes the
fluctuation of the pattern within the window, and it has `w` times as many rows.
Those rows are not independent, so the effective sample size is still the
number of training trials. This is also why a time-course difference inside the
window cannot be decoded: averaging erases it.

**The null.** Unchanged in form: the same decoder fitted to shuffled training
labels, pooled over the comparison's conditions (`make_pooled_shuffle_distribution`),
with the time-cluster test of [`decoding.md`](decoding.md) §2.3. The shuffled
decode uses the same `feature_mode` as the true one; a null built from a
different decoder would answer a different question.

**Pseudo-trials.** Electrodes from different participants were recorded on
different trials. The decoding arrays pair them by condition into pseudo-trials
([`decoding.md`](decoding.md) §2.2). Because every trial is time-locked to the
stimulus, a (pseudo-trial, time point) vector is a pseudo-population state at
that time.

#### 1.6 The channel-space trajectories

`channel_pca_trajectories` (`src/analysis/decoding/plots/trajectories.py:396`),
drawn by `plot_channel_pca_3d_trajectory` (`:433`):

1. One balanced bootstrap of the ROI's data (`concatenate_and_balance_data_for_decoding`,
   `balance_method='subsample'`).
2. Each condition's mean over trials: `(conditions, channels, time)`.
3. Each mean averaged within the decoder's windows: one channel vector per
   condition and window (the population state).
4. With `remove_condition_mean`, the across-condition mean state of each window is
   subtracted.
5. PCA is fitted with the (condition, window) states as samples and the channels
   as features, so each PC is a pattern across channels. Each condition's path is
   its states projected onto the top 3 PCs.
6. The window centres are read from the data's own time labels, so the time
   axis is right for any epoch start.

**Why two versions.** In high gamma most of the variance across states is the
response that every condition shares, so PC1 of the plain version is mostly
"activity rises after the stimulus" (the test
`test_pc1_is_the_shared_response_unless_the_condition_mean_is_removed` plants
exactly this). The condition-mean-removed version takes that out, so its PCs
describe how the conditions differ.

**How to read them, and their limits.**

- **They are descriptive.** The PCs and the projections come from the same
  trials, with no cross-validation. Two condition means always differ by some
  noise, and with many channels that noise alone separates the paths. Nothing in
  the plot is tested; the held-out version is the subspace plan's §4 (fit the
  axes on half the trials, project the other half).
- **With two conditions the mean-removed paths are mirror images.** After the
  mean of two states is subtracted they are +d/2 and −d/2, so the two paths are
  reflections through the origin. The plot then shows the path of the difference
  vector d over time, drawn twice.
- **The older `pca_3d_trajectory`** fits PCA on channels × time features: each
  PC is a whole spatiotemporal pattern, which is why its first PCs explain
  little of the variance. It also takes its time axis from `FIRST_TIME_POINT`
  (−1.5), which is 0.5 s off for the −1.0 s epochs.

#### 1.7 Run log (2026-10-15): first real runs failed; rerun outstanding

*Drafted by Claude from the job logs; not yet reviewed. No results yet.*

`submit_specific_conditions_decoding_dcc.sh` with `FEATURE_MODE=channels`, no
ANOVA table (job names `dec_a0e0_<condition>_feat-channels`), all electrodes,
six condition sets (congruency, switch type, LWPC and LWPS block-balanced,
congruency by switch proportion, switch type by incongruent proportion). Three
attempts, none finished:

| Jobs | ROIs | Request | Outcome | Cause |
|---|---|---|---|---|
| 58724121–58724126 | dlpfc | 5 CPUs, 225 GB | 5 FAILED, 1 CANCELLED (58724121) after 17–35 min | `numpy.linalg.LinAlgError: SVD did not converge`, raised in a loky worker while fitting a window's decoder for the pooled label-shuffle null (`make_pooled_shuffle_distribution` → `Decoder._window_and_predict_minimal` → `fit`) |
| 58725544–58725549 | dlpfc | 5 CPUs, 225 GB | all 6 OUT_OF_MEMORY after 15–35 min | OOM kill at 225 GB, right after loading (19–20 GB RSS) in the first PCA fit, or (58725549) while building the 2D-visualization debug arrays |
| 58725697–58725702 | dlpfc, lpfc | 5 CPUs, 225 GB | all 6 OUT_OF_MEMORY after 15–32 min | OOM kill at 225 GB while building the first bootstrap's arrays or the visualization debug arrays |

The same six conditions were resubmitted as 58738829–58738834 (dlpfc, lpfc;
50 CPUs, 500 GB) and were running or pending on 2026-10-15. Whether the SVD
failure of the first attempt recurs there is not known yet: the second and
third attempts died of memory before reaching that step.

---

### 2. Window-mean decoding in sig, nonsig and all electrodes

#### 2.1 The question

Do the task-significant electrodes (`sig`), the rest (`nonsig`) and all of them
(`all`) decode a contrast equally well? It decides whether the anatomy can use
all lPFC electrodes rather than only the task-significant ones: if the nonsig
electrodes decode as well as the sig ones, restricting to sig throws data away.

#### 2.2 How to run it

```bash
cd dcc_scripts/decoding
ROIS=lpfc bash submit_window_mean_groups_dcc.sh                    # congruency and switch type
ROIS=lpfc,dlpfc WINDOW_MEAN_N_PERM=2000 bash submit_window_mean_groups_dcc.sh
CONDITIONS="stimulus_lwpc_block_balanced_conditions" ROIS=lpfc \
    bash submit_window_mean_groups_dcc.sh
WINDOW_MEAN_MATCH_ELECTRODES=false ROIS=lpfc bash submit_window_mean_groups_dcc.sh   # each group whole
```

One job per condition set; the default sets are congruency and switch type. The
job runs only this analysis, in place of the decoding battery, and refuses to
combine with any other electrode route (`ANOVA_LABELS_CSV`, the splits,
coupling sets, `ELECTRODE_SETS_JSON`).

| Variable | Default | What it does |
|---|---|---|
| `WINDOW_MEAN_TMIN` / `WINDOW_MEAN_TMAX` | 0 / 1.5 s | The window each electrode's HG is averaged over |
| `WINDOW_MEAN_BOOTSTRAPS` | 20 | Pseudo-trial draws |
| `WINDOW_MEAN_N_PERM` | 1000 | Membership permutations per pair of groups. The smallest possible p is 1/(n_perm + 1) |
| `WINDOW_MEAN_N_MATCH` | smallest group | Electrodes decoded per group |
| `WINDOW_MEAN_MATCH_ELECTRODES` | true | `false` decodes each group on all its electrodes, with no size matching (§2.4). `WINDOW_MEAN_N_MATCH` must then be empty |
| `WINDOW_MEAN_CURVE_SUBSETS` | 10 | Random subsets per electrode count and bootstrap for the electrode-count curve (§2.5); 0 skips it. With `WINDOW_MEAN_N_PERM=0` the job draws the bars and the curve and runs no tests |

The classifier, `EXPLAINED_VARIANCE`, `N_SPLITS` and `N_REPEATS` are the
decoding job's (LDA, 0.90, 5, 5).

**Cost.** About 0.16 s per decode. Each permutation decodes both groups in every
bootstrap, so 1000 permutations × 20 bootstraps × 2 groups × 3 pairs is 120,000
decodes, about an hour per contrast and ROI on 5 cores. Unmatched, the decodes
are the same in number but larger (`all` uses every electrode), so slower.

**Outputs**, in
`figs/<EPOCHS>/window_mean_groups/<condition>_<tmin>to<tmax>s_<n>bts_<n>perm_seed<seed>/<comparison>/<roi>/`
(the tag ends in `_unmatched` with `WINDOW_MEAN_MATCH_ELECTRODES=false`):

| File | What |
|---|---|
| `accuracies.csv` | One row per group, bootstrap and CV repeat: true accuracy and shuffled-label accuracy |
| `summary.csv` | Per group: mean accuracy, its SD (`sd`, drawn as the whiskers) and 2.5–97.5 percentiles over bootstraps × repeats, mean chance, the group's size, `n_match` (empty unmatched) and `n_decoded` (electrodes it was decoded on) |
| `tests.csv` | Per pair: the accuracy difference, permutation p, Holm-adjusted p, the null's 2.5–97.5 percentiles |
| `params.json` | Every setting, including group sizes and subjects |
| `group_bars.png`/`.pdf` | The bar plot (§2.5) |
| `curve_accuracies.csv` | One row per group, electrode count, bootstrap and random subset: accuracy (mean over CV repeats), and whether the count is on the log or linear grid |
| `curve_summary.csv` | Per group and count: mean accuracy, its SD (`sd`, drawn as the band) and 2.5–97.5 percentiles over bootstraps × subsets |
| `electrode_curve.png`/`.pdf` | The electrode-count curve (§2.5) |

#### 2.3 The code, step by step

Entry: `decoding_dcc.main` (`dcc_scripts/decoding/decoding_dcc.py:421`) hands
over to `run_window_mean_group_comparison`
(`dcc_scripts/decoding/window_mean_groups_dcc.py:29`), which loads, saves and
plots. The computation is `src/analysis/decoding/window_mean_decoding.py`.

1. **Groups** (`electrode_groups`, `window_mean_groups_dcc.py:21`). `all` is
   every ROI electrode in the loaded epochs; `sig` is the task-significant ones
   among them (from `sig_chans_<subject>_<EPOCHS>.json`, HG above its
   pre-stimulus baseline); `nonsig` is `all` minus `sig`. The `ELECTRODES`
   constant plays no part.
2. **Data, once per bootstrap.** One pseudo-trial draw over **all** electrodes
   (`make_bootstrapped_roi_labeled_arrays_with_nan_trials_removed_for_each_channel`),
   so every group is a subset of the same columns and sees the same trials.
   `window_mean_dataset` (`window_mean_decoding.py:41`) balances the classes as
   the time-resolved decode does and averages each electrode over the window:
   `X` is `(trials, electrodes)`.
3. **Decode every group at the matched size** (`compare_electrode_groups`,
   `:98`). In each bootstrap each group gets `n_match` electrodes drawn at random
   without replacement, a fresh draw each time (`_group_columns`, `:74`).
   Unmatched, each group is decoded on all its electrodes instead.
   `decode_accuracy` (`:63`) runs 5-fold CV × 5 repeats and returns one accuracy
   per repeat. The same columns decoded with shuffled training labels give
   chance.
4. **The observed difference** for a pair is mean accuracy of group 1 minus
   group 2, over bootstraps and repeats, from the draws in step 3.
5. **The null** (`compare_electrode_groups`, the `for g1, g2 in pairs` loop). The
   two groups' electrodes are pooled and shuffled, and the shuffled pool is dealt
   back: its first `n1` electrodes become pseudo-group 1, its last `n2` become
   pseudo-group 2. `_group_diff` (`:82`) then repeats steps 3–4 on the
   pseudo-groups, with new electrode draws and new CV seeds. This is repeated
   `n_perm` times.
6. **p and Holm.** p = (1 + #{|null| ≥ |observed|}) / (1 + n_perm), two-sided.
   Unmatched, p = 2 × (1 + the smaller of #{null ≥ observed} and
   #{null ≤ observed}) / (1 + n_perm), capped at 1 (§2.4). Holm's correction is
   applied across the pairs (three by default).

#### 2.4 The statistics, and why it is set up this way

**Why the groups are matched in size.** Decoding accuracy grows with the number
of electrodes. `all` contains `sig` and `nonsig`, so it would win on size alone.
Decoding every group with the same `n_match` electrodes compares what an
electrode of each group carries, not how many there are. Drawing the `n_match`
afresh in every bootstrap averages over which electrodes happen to be picked.

**Without the matching** (`WINDOW_MEAN_MATCH_ELECTRODES=false`). Each group is
decoded on all its electrodes, so the bars mix what an electrode carries with
how many there are, and `all` is expected to come out on top. The test still
accounts for size: each permutation deals pseudo-groups of the real groups'
sizes and decodes them whole, so the null asks whether the real group does
better or worse than a random group **of its own size** from the pool. That null
is centred on the size difference, not on zero, so the p doubles the smaller
tail instead of comparing absolute differences
(`test_unmatched_null_carries_the_size_difference`). Its floor is
2/(n_perm + 1). For `sig` vs `all` the pseudo-group 2 is `all` in every
permutation, so the null is a random `n_sig` of all against all of it.

**Why a membership permutation and not an ANOVA over bootstraps.** The 20
bootstraps and the 5 CV repeats re-use the same trials. They measure the
variability of the procedure, not independent replications. An ANOVA or t-test
across them gets more significant the more of them you run, with no change in
the data. The permutation asks the question at the right level: **does it matter
which group an electrode belongs to?** Under that null, a random set of
electrodes from the pool decodes as well as the real group.

**How the deal handles overlap and nesting.** Dealing the shuffled pool from the
front (group 1) and the back (group 2) keeps the overlap the two real groups
have:

| Pair | Pool | Pseudo-group 1 | Pseudo-group 2 |
|---|---|---|---|
| sig vs nonsig (disjoint) | all | a random `n_sig` of all | the remaining `n_nonsig` |
| sig vs all (nested) | all | a random `n_sig` of all (a pseudo-sig) | all of it |
| nonsig vs all (nested) | all | a random `n_nonsig` of all | all of it |

So for a nested pair the superset stays whole and the null draws a
pseudo-subset from it (`test_nested_null_keeps_the_superset_whole`).

**What the null carries.** Each permutation redraws the matched electrodes and
the CV splits, so the null includes the noise of those draws as well as the
membership. The trial draws are fixed across permutations: the test is
conditional on these pseudo-trials and treats electrodes as the unit. It says
whether group membership matters for these electrodes, not whether the result
would replicate in new participants.

**Selection is label-blind.** `sig` is defined by HG against baseline, which
ignores the condition labels. Selecting on it cannot by itself make a group
decode the contrast better under the null of no condition effect, so the sig
group needs no held-out trials here.

**Reading it.**

- For the anatomy, the claim needed is "nonsig and all decode **at least as
  well as** sig". A non-significant p is not evidence of equivalence. Report the
  difference next to the null's 95 % range (`tests.csv`, `null_lo`/`null_hi`)
  and look at how much the bars overlap. A difference inside the null's range
  and close to zero is the useful result; a wide null with a large negative
  difference is not reassuring even when p > 0.05.
- If sig decodes better than nonsig, the anatomy can still use all electrodes,
  but say that the extra electrodes carry less of the contrast.

#### 2.5 The bar plot

`plot_group_accuracy_bars` (`src/analysis/decoding/plots/group_bars.py`):

- one bar per group: mean accuracy at `n_match` electrodes;
- whiskers: ± 1 SD over bootstraps × repeats (since 2026-12-08, to match the
  time-resolved decoding bands; tables saved earlier have no `sd` column and
  the redraw script computes it from `accuracies.csv`). They show the
  procedure's spread, not a confidence interval for the group;
- dots: one per bootstrap (the mean over its CV repeats);
- a white dashed line across each bar: chance, from the shuffled-label decode
  of the same electrodes;
- brackets (matched runs only): each tested pair with its Holm-adjusted
  permutation p. Unmatched plots draw none: there a pair's p compares each
  group with random groups of its own size, not the two bars shown, so it
  stays in `tests.csv`;
- x labels give each group's full size; the y label gives `n_match`, or "all
  electrodes per group" unmatched.

**The electrode-count curve** (`accuracy_by_electrode_count` in
`window_mean_decoding.py`, `plot_accuracy_by_electrode_count` in
`src/analysis/decoding/plots/electrode_curve.py`). Accuracy as electrodes are
added, one line per group:

- at each count N, `WINDOW_MEAN_CURVE_SUBSETS` random N-electrode subsets of
  the group are decoded in every bootstrap, each drawn independently of the
  other counts' subsets. At the group's full size there is only one subset,
  decoded once per bootstrap with the bars' CV seeds, so the line ends exactly
  at the group's unmatched bar;
- left panel: N = 1, 2, 4, 8, … on a log axis; right panel: N = 20, 40, 60, …
  on a linear axis. Both end at the group's size;
- bands: ± 1 SD over bootstraps × subsets (since 2026-12-08; earlier
  2.5–97.5 %). They show how much accuracy
  depends on which electrodes are picked and on the pseudo-trials, not a
  confidence interval; they narrow at the last point, where only the
  pseudo-trials vary;
- reading it: the `all` line at N electrodes is what a random N electrodes of
  the ROI decode. Where the `sig` line sits above it at N = `n_sig` is the
  matched sig-vs-all comparison, and the gap between the `sig` and `nonsig`
  lines at a shared N is the matched sig-vs-nonsig comparison. No test runs on
  the curve.

#### 2.6 Results (2026-10-15 run)

*Drafted by Claude from the job logs and output tables; not yet reviewed.*

**What was run.** `submit_window_mean_groups_dcc.sh` with `ROIS=lpfc,dlpfc`
and the defaults (0–1.5 s window means, 20 bootstraps, 1000 membership
permutations, `n_match` = smallest group, seed 42; LDA, PCA to 90 % variance,
5 folds × 5 repeats). Two jobs, both COMPLETED:

| Job | Condition set | Contrast | Output folder (under `dcc_scripts/decoding/figs/<EPOCHS>/window_mean_groups/`) |
|---|---|---|---|
| 58726163 | `stimulus_congruency_conditions` | incongruent vs congruent | `stimulus_congruency_conditions_0to1.5s_20bts_1000perm_seed42/congruency/{lpfc,dlpfc}/` |
| 58726164 | `stimulus_switch_type_conditions` | switch vs repeat | `stimulus_switch_type_conditions_0to1.5s_20bts_1000perm_seed42/switchType/{lpfc,dlpfc}/` |

`<EPOCHS>` is `Stimulus_-1.0to1.5sec_decFactor_8_outliers_10_drop_and_nan_thresh_perc_5.0_70.0-150.0_Hz_padLength_1.5s_filterbank_hilbert_stat_func_ttest_zmax_20`.
24 participants were listed; 22 contribute lPFC electrodes. Group sizes: lPFC
sig 171, nonsig 227, all 398 (`n_match` = 171); DLPFC sig 121, nonsig 156, all
277 (`n_match` = 121). Pseudo-trials per class after balancing: 105
(congruency; the incongruent class loses 31 % of its pseudo-trials to the
per-channel NaN filter) and 120 (switch type).

**Key numbers** (`summary.csv`, `tests.csv`; mean accuracy over 20 bootstraps
× 5 repeats, [2.5, 97.5] percentiles of the same; chance is the
shuffled-label decode of the same electrodes, 0.50–0.51 everywhere):

| Contrast | ROI | sig | nonsig | all | sig − nonsig | sig − all | nonsig − all |
|---|---|---|---|---|---|---|---|
| Congruency | lPFC | 0.859 [0.82, 0.90] | 0.667 [0.57, 0.75] | 0.786 [0.70, 0.86] | +0.192 (null ±0.08) | +0.074 (null −0.05/+0.04) | −0.119 (null ±0.04) |
| Congruency | DLPFC | 0.819 [0.76, 0.87] | 0.637 [0.56, 0.72] | 0.735 [0.68, 0.78] | +0.182 (null ±0.09) | +0.084 (null ±0.05) | −0.098 (null ±0.04) |
| Switch type | lPFC | 0.833 [0.78, 0.88] | 0.662 [0.55, 0.73] | 0.761 [0.69, 0.83] | +0.172 (null ±0.08) | +0.072 (null ±0.05) | −0.099 (null ±0.04) |
| Switch type | DLPFC | 0.812 [0.75, 0.87] | 0.576 [0.51, 0.64] | 0.704 [0.64, 0.78] | +0.236 (null ±0.09) | +0.108 (null ±0.05) | −0.128 (null ±0.05) |

Every one of the 12 pairwise differences has permutation p = 0.001 (the floor,
1/1001) or 0.004, Holm p ≤ 0.004. The "null" columns give the 2.5–97.5 % range
of the membership-permutation null for that difference.

**How to read the figure** (`group_bars.png` in each `<roi>/` folder). y axis:
decoding accuracy with `n_match` electrodes per group; x axis: the three groups,
with their full sizes. Bars are means, whiskers ± 1 SD over
bootstraps × repeats (the procedure's spread, not a CI for the population),
dots one per bootstrap, white dashes chance. Brackets give the Holm-adjusted
membership-permutation p: the null is "which group an electrode belongs to does
not matter", so a significant bracket means electrodes of the two groups carry
different amounts of the contrast at equal electrode count.

**Reading.**
- The answer to §2.1 is **no, not equally well**: in both ROIs and both
  contrasts, sig electrodes decode clearly better than nonsig at matched count
  (by 0.17–0.24 accuracy, two to three times the null's half-width), and
  `all` sits in between. The equivalence reading ("nonsig decodes at least as
  well as sig") is ruled out, not just unsupported.
- Nonsig electrodes still decode well above chance (0.58–0.67), so they are
  not empty: the "Reading it" case of §2.4 applies. All lPFC can stay the
  primary anatomy set, but the text should say that the electrodes added by not
  restricting to task-significant ones carry less of each base effect per
  electrode.
- The permutation conditions on these pseudo-trials and treats electrodes as
  the unit (§2.4). It does not say the gap would replicate in new participants;
  sig and nonsig electrodes are also not spread evenly over participants, which
  the test does not model.

**Caveats.**
- Window-mean features, base effects only (congruency, switch type). Nothing
  here speaks to LWPC or LWPS, which are the anatomy's main scores; a run with
  `CONDITIONS="stimulus_lwpc_block_balanced_conditions ..."` would.
- The 0.86 / 0.83 accuracies are pooled pseudo-population accuracies with 171
  electrodes; they are not comparable to single-participant decoding.
- The congruency decode lost 31 % of the incongruent pseudo-trials to NaN
  filtering before balancing; both classes were then subsampled to 105, so
  balance is intact, but the effective trial count is lower than for switch
  type.

---

### 3. The top 20 % electrodes by each score, on held-out trials

#### 3.1 The question

Pick the electrodes with the largest LWPC, the largest LWPS, the largest
congruency effect and the largest switch effect, and follow each set through
decoding and power. For example: do the top LWPC electrodes carry LWPC but not
LWPS? Do the most switch-selective electrodes decode congruency? Selection and
measurement use disjoint trials, so a set's effect on its own score is not
inflated by having been picked for it.

#### 3.2 How to run it

**Step 1: select (minutes).**

```bash
cd dcc_scripts/decoding
mkdir -p out
sbatch sbatch_score_electrode_selection_dcc.sh --rois lpfc,dlpfc                    # top 20 %, positive
sbatch sbatch_score_electrode_selection_dcc.sh --rois lpfc,dlpfc --sign negative    # most negative 20 %
sbatch sbatch_score_electrode_selection_dcc.sh --rois lpfc,dlpfc --sign absolute    # largest |score|
```

Use `--rois` to cover every ROI the later jobs use (§0): `lpfc` for decoding
with `ROIS=lpfc`, and `dlpfc` for power traces as shipped. Each ROI is ranked on
its own.

| Option | Default | What it does |
|---|---|---|
| `--rois` | `lpfc` | ROIs from `src/analysis/config/rois.py`, comma separated |
| `--electrodes` | `all` | Candidates: every ROI electrode, or only the task-significant ones |
| `--frac-select` | 0.3 | Share of each participant's correct trials used to select |
| `--top-frac` | 0.2 | Share of each ROI's electrodes kept per score |
| `--sign` | `positive` | `positive`: the largest scores; `negative`: the most negative; `absolute`: the largest magnitude |
| `--tmin` / `--tmax` | 0 / 1.5 s | The window the scores are computed on |
| `--seed` | 0 | Seeds the trial split |

It writes to
`figs/<EPOCHS>/score_selections/<rois>_<electrodes>_sel<frac>_top<frac>_<sign>_<tmin>to<tmax>s_seed<seed>/`
(for example `lpfc-dlpfc_all_sel0.3_top0.2_positive_0to1.5s_seed0/`):

- `score_selection.json`: the sets, the trial split (the `trial_count` ids on
  each side for every participant) and the parameters;
- `selection_scores.csv`: every candidate's four scores and its set memberships.

The log prints each set's electrode and participant counts. Read them before
step 2.

**Step 2: decode the other 70 %.**

```bash
cd dcc_scripts/decoding
SEL=$PWD/figs/<EPOCHS>/score_selections/<the folder from step 1>/score_selection.json
ROIS=lpfc ELECTRODE_SETS_JSON=$SEL bash submit_decoding_with_score_electrode_sets_dcc.sh
ROIS=lpfc ELECTRODE_SETS_JSON=$SEL ELECTRODE_SETS=lwpc_only,lwps_only \
    CONDITIONS="stimulus_lwpc_block_balanced_conditions stimulus_lwps_block_balanced_conditions" \
    bash submit_decoding_with_score_electrode_sets_dcc.sh
```

One job per condition set (default: congruency, switch type, and the
block-balanced LWPC and LWPS sets: four jobs). Each job runs the whole decoding
battery once per electrode set, into
`figs/<EPOCHS>/score_selections/<selection>/<CONDITION>/elecset_<set>/`. File
names get `_scoresel-top0.2positive`. `ELECTRODE_SETS` limits the sets; the
default is all of them (10 when all four scores are present, §3.4), so a full
call is 4 jobs × 10 battery runs.

**Step 3: power traces on the same 70 %.** One set per call; each call submits
the four block-balanced condition sets hard-coded in the submitter:

```bash
cd ../power
for SET in lwpc lwps congruency switch_type; do
  ELECTRODE_SETS_JSON=$SEL ELECTRODE_SET=$SET ELECTRODES=all \
      bash submit_specific_conditions_power_traces_dcc.sh
done
```

That loop is 16 jobs. Give `ELECTRODE_SETS_JSON` as an **absolute** path: this
submitter passes it on unchanged, and the job resolves a relative path against
`dcc_scripts/power/`. `ELECTRODES=all` only sets the `all_elecs`/`sig_elecs`
label in the file names (the submitter's default is `sig`); the electrodes come
from the set. Output:
`figs/<EPOCHS>/anova_within_roi/score_selections/<selection>/<set>/<condition>/`.

#### 3.3 The code, step by step

**Selection** (`dcc_scripts/decoding/score_electrode_selection_dcc.py:77`):

1. **Candidates.** Every electrode of each ROI (`--electrodes all`) or the
   task-significant ones, from the electrode-to-ROI map and the sig-channel
   files.
2. **The split** (`collect_subject_trial_strata` and `assign_trial_partitions`,
   `src/analysis/decoding/anova_electrode_selection.py:156`). For each
   participant, its correct trials are split 30/70, stratified on
   `congruency`, `task_sequence` and `block_type` (`DEFAULT_STRATA_COLS`), and
   keyed on `trial_count`. Each participant's seed is
   `seed + crc32(subject) % 100000`.
3. **Scores on the 30 % only.** `assemble_long_df` builds the window-mean HG
   table for the selection trials; `naive_sensitivities(contrast_mode='proportion',
   main_effects=True)` (`src/analysis/stats/stability_flexibility_segregation.py:1197`)
   scores every electrode (§3.4).
4. **Sets** (`score_electrode_sets`,
   `src/analysis/decoding/score_electrode_selection.py:49`). Within each ROI, with
   the electrodes of all participants pooled, `top_fraction` (`:34`) marks each
   score's top fraction. Pairs of sets get their unique and shared parts.
5. **Save** (`save_score_selection`, `:84`): the sets, the split and the
   parameters in one JSON, so every later job uses the same split.

**Measurement** (`held_out_electrode_sets`, `score_electrode_selection.py:106`),
called by `decoding_dcc.main` (`decoding_dcc.py:493`) and by
`power_traces_dcc.main` (`dcc_scripts/power/power_traces_dcc.py:188`):

1. Load the file. Refuse a set name the file lacks, a job ROI the file did not
   select in, or a participant with no split.
2. `apply_trial_partition(..., which='decode')`: keep only the 70 % of trials
   in every participant's epochs.
3. Keep each set's electrodes that are in the loaded epochs.

The decoding job then runs the battery once per set
(`run_decoding_for_one_electrode_set`); the power job measures its one set.

#### 3.4 The statistics, and why it is set up this way

**The four scores.** Each is a Cohen's d on window-mean HG (0–1.5 s), computed
per electrode on the selection trials from the four cells of a 2 × 2 design
(`_interaction_effect`, with equal weight on each cell). For congruency the
cells are congruency × the block's incongruent proportion; for switch type they
are switch type × the block's switch proportion. With m the cell means and
s the pooled within-cell SD:

| Score | Contrast over the four cell means, ÷ s | Positive means |
|---|---|---|
| `lwpc` | (m(I, low) − m(C, low)) − (m(I, high) − m(C, high)) | The congruency effect is larger in the low-incongruent block: the behavioural adaptation direction |
| `lwps` | (m(S, low) − m(R, low)) − (m(S, high) − m(R, high)) | The switch effect is larger in the low-switch block |
| `congruency` | ½ [(m(I, low) − m(C, low)) + (m(I, high) − m(C, high))] | Incongruent > congruent, averaged over the two blocks |
| `switch_type` | ½ [(m(S, low) − m(R, low)) + (m(S, high) − m(R, high))] | Switch > repeat, averaged over the two blocks |

The main effects are averages of within-block differences, not pooled
incongruent-vs-congruent comparisons. Pooling would weight each block by its
trial count, and since incongruent trials are mostly in the high-incongruent
block, a block-level offset would leak into the congruency score
(`BALANCE_MAIN_EFFECTS` in the segregation module explains this).

**Why held-out trials.** If the same trials chose the electrodes and measured
them, the top LWPC electrodes would show a large LWPC partly because their trial
noise happened to point that way, and they would show it on any contrast that
shares those trials. With disjoint trials the noise that picked an electrode is
independent of the noise it is measured with, so the 70 % estimate is unbiased.
Expect it to be smaller than the 30 % score: that is regression to the mean, and
it is what the split is for.

**Why the top fraction, and the ranking.**

- `top_fraction` keeps ceil(0.2 × n) of an ROI's n electrodes with a finite
  score, so the four main sets have the same size and their decoding accuracies
  can be compared without a size confound. Ties at the cut go to the
  electrode listed first.
- Electrodes are ranked pooled over participants, on raw d. Unlike the A3
  scores, responsiveness and participant offsets are not removed first, so
  participants with a larger signal can contribute more electrodes. Check the
  per-set participant counts in the log.
- Each score is ranked on its own: the top 20 % of LWPC and the top 20 % of LWPS
  are separate selections that may overlap.

**The ten sets.**

| Set | Electrodes |
|---|---|
| `lwpc`, `lwps`, `congruency`, `switch_type` | Each score's top 20 % |
| `lwpc_only`, `lwps_only` | In one of the two adaptation sets but not the other |
| `adaptation_overlap` | In both `lwpc` and `lwps` |
| `congruency_only`, `switch_type_only` | In one of the two main-effect sets but not the other |
| `main_effects_overlap` | In both `congruency` and `switch_type` |

If the two scores were independent, about 0.2 × 0.2 = 4 % of an ROI's
electrodes would be in an `*_overlap` set by chance. The observed overlap is
larger when the scores correlate across electrodes (LWPC–LWPS r ≈ 0.10,
congruency–switch r ≈ 0.23 in lPFC). The `*_only` and `*_overlap` sets are not
matched in size, so don't compare their accuracies directly; compare them with
the matched main sets in mind.

**Reading it.**

- The claim "the top LWPC electrodes carry LWPC but not LWPS" is a comparison:
  LWPC in the `lwpc` set against LWPS in the `lwpc` set, and against LWPC in the
  `lwps` set. One effect significant and the other not is not a test of their
  difference (Nieuwenhuis et al. 2011). The pipeline tests each set and contrast
  on its own and has no test across sets yet. Until it does, report each
  effect's size and interval side by side.
- Only 30 % of the trials pick the electrodes, and single-electrode scores are
  noisy (split-half reliability ~0.3 in lPFC, N4 §19), so part of each top set
  is chosen by noise. That weakens the contrast between sets; it does not bias
  it.
- The power traces' windowed ANOVA permutes observations as independent though
  every electrode contributes to both conditions
  ([concurrent-regulation plan §9.4](analysis_plans.md#94-the-power-traces-run-an-independent-permutation-on-a-paired-design)).
  That is conservative: it can miss an effect but not invent one.

**Fixed alongside (2026-10-13).** `assign_trial_partitions` used to seed each
participant with `hash(subject)`. Python salts string hashes per process, so the
same `SEED` gave a different 30/70 split in every job, including the ANOVA
electrode-selection route ([`decoding.md`](decoding.md) §3.3). It now uses
`zlib.crc32`, and `test_trial_split_does_not_depend_on_the_python_hash_seed`
checks it. ANOVA-route runs made before the fix cannot be reproduced exactly.

#### 3.5 Results (2026-10-15 run): step 1, the selections

*Drafted by Claude from the job logs and `selection_scores.csv`; not yet
reviewed. Steps 2 and 3 have not finished: the decoding jobs on these sets
(`dec_scoresel_*`, 58739251–54) were still pending at the time of writing, and
no power-trace job on them had been submitted.*

**What was run.** `sbatch_score_electrode_selection_dcc.sh --rois lpfc,dlpfc`
with `--electrodes all --frac-select 0.3 --top-frac 0.2 --tmin 0 --tmax 1.5
--seed 0`, once per sign. All three COMPLETED in about 10 min:

| Job | `--sign` | Folder (under `dcc_scripts/decoding/figs/<EPOCHS>/score_selections/`) |
|---|---|---|
| 58726651 | positive | `lpfc-dlpfc_all_sel0.3_top0.2_positive_0to1.5s_seed0/` |
| 58726655 | negative | `lpfc-dlpfc_all_sel0.3_top0.2_negative_0to1.5s_seed0/` |
| 58726659 | absolute | `lpfc-dlpfc_all_sel0.3_top0.2_absolute_0to1.5s_seed0/` |

Candidates: 398 lPFC electrodes (22 participants) and 277 DLPFC electrodes (21
participants; every DLPFC electrode is also an lPFC electrode). Selection used
86–132 correct trials per participant, measurement keeps 197–307. The scores
are identical across the three files (same split, seed 0); only the set
membership differs.

**Set sizes** (electrodes / participants). Each main set is ceil(0.2 × n): 80
in lPFC, 56 in DLPFC.

| Set | lPFC positive | lPFC negative | lPFC absolute | DLPFC positive | DLPFC negative | DLPFC absolute |
|---|---|---|---|---|---|---|
| `lwpc` | 80 / 19 | 80 / 14 | 80 / 18 | 56 / 11 | 56 / 12 | 56 / 13 |
| `lwps` | 80 / 17 | 80 / 15 | 80 / 18 | 56 / 14 | 56 / 13 | 56 / 15 |
| `congruency` | 80 / 14 | 80 / 19 | 80 / 14 | 56 / 11 | 56 / 14 | 56 / 11 |
| `switch_type` | 80 / 18 | 80 / 18 | 80 / 20 | 56 / 16 | 56 / 13 | 56 / 15 |
| `adaptation_overlap` | 13 / 3 | 18 / 7 | 13 / 6 | 11 / 4 | 8 / 4 | 11 / 6 |
| `main_effects_overlap` | 23 / 9 | 19 / 11 | 15 / 8 | 18 / 8 | 14 / 8 | 10 / 5 |
| `lwpc_only` = `lwps_only` | 67 | 62 | 67 | 45 | 48 | 45 |
| `congruency_only` = `switch_type_only` | 57 | 61 | 65 | 38 | 42 | 46 |

**Checks on the selection.**
- **Participant concentration.** One participant supplies 14–41 % of a set
  (largest: DLPFC negative `lwps`, 23 of 56 electrodes from D0133; lPFC
  positive `congruency`, 20 of 80 from D0134). This is what ranking raw d
  pooled over participants does (§3.4), and it means a set's decoding result
  can rest on two or three participants. Report the per-set participant counts
  with the step-2 results.
- **Overlap.** Positive `adaptation_overlap` is 13 / 80 in lPFC (16 %) and
  11 / 56 in DLPFC (20 %), against ~20 % expected by chance for two independent
  top-20 % sets of the same electrodes (0.2 × 80 = 16). On these 30 % trials
  the LWPC–LWPS correlation across electrodes is r = 0.05 (lPFC) and 0.00
  (DLPFC), lower than the full-data r ≈ 0.10 quoted in §3.4.
- **The adaptation scores are mostly noise at this trial count.** Across lPFC
  electrodes the LWPC and LWPS scores have SD 0.48 and 0.47, and mean 0.07 and
  0.04. With ~115 selection trials over the four cells of each 2 × 2, an
  interaction d has a sampling SD of at least √(4/29) ≈ 0.37 from noise alone,
  and about 0.43 with 25 % / 75 % cells (about 14 and 43 trials). So the
  observed spread is close to what noise alone would give: very roughly a fifth
  of the LWPC variance is signal. The main-effect scores (SD 0.27 and 0.25,
  against a noise floor of about 0.22) have a larger signal share, roughly a
  third. These are back-of-envelope figures, not computed from the actual cell
  counts; they agree in order with the full-data shared-split reliabilities
  of N4 §19.8 (LWPC 0.21, LWPS 0.04, congruency 0.46, switch 0.35).
  Expect strong regression to the mean on the 70 % for `lwpc`/`lwps`, and
  little separation between `lwpc_only` and `lwps_only`. To settle how much
  signal the sets carry before step 2 is read: correlate each score on the 30 %
  with the same score on the 70 % (the held-out reliability).
- No electrode is in both the positive and the negative set of any score, and
  the absolute sets are the union of the most extreme of each (e.g. lPFC
  `lwpc`: 49 from the positive tail, 31 from the negative).

#### 3.6 Variant: every trial selects and measures (2026-10-22)

Asked for at the advisor meeting: the power traces of the score sets with every
trial used both to pick the electrodes and to draw the traces. This is
circular. The trial noise that put an electrode in the `lwpc` set is in its
LWPC trace too, so each set's own effect is inflated, and so is any contrast
that shares those trials. Use the traces to describe what the selected
electrodes look like, not to test anything; the held-out route above is the
test.

`--frac-select 1` makes it: `assign_trial_partitions` then puts every trial on
both sides of the split, so the decoding and power jobs read the file
unchanged and measure on every trial. The folder name says `sel1`.
`run_power_traces_dcc.py` now takes `ROIS` from the environment (it was
hard-coded to DLPFC), so the lPFC sets can be measured in lPFC.

```bash
cd dcc_scripts/decoding
JID=$(sbatch --parsable sbatch_score_electrode_selection_dcc.sh --rois lpfc --frac-select 1)
SEL=$PWD/figs/<EPOCHS>/score_selections/lpfc_all_sel1_top0.2_positive_0to1.5s_seed0/score_selection.json
cd ../power
for SET in lwpc lwps lwpc_only lwps_only adaptation_overlap congruency switch_type; do
  SBATCH_DEPENDENCY=afterok:$JID ROIS=lpfc ELECTRODE_SETS_JSON=$SEL ELECTRODE_SET=$SET \
      ELECTRODES=all bash submit_specific_conditions_power_traces_dcc.sh
done
```

That is 1 selection job and 7 × 4 = 28 power jobs (8 CPUs, 100 GB, up to
10 h each). `SBATCH_DEPENDENCY` holds the power jobs until the selection file
exists.

---

### 6. Tests

Every analysis above has tests on synthetic data (no real data needed):

| File | What it checks |
|---|---|
| `tests/analysis/decoding/test_decoder_feature_mode.py` | Channel mode decodes a spatial pattern, is at chance on noise, works without windows, and leaves the default mode unchanged |
| `tests/analysis/decoding/test_channel_trajectories.py` | PC1 is the shared response unless the condition mean is removed; shapes and padding; the figure is written |
| `tests/analysis/decoding/test_window_mean_decoding.py` | Window means; matched group sizes and a planted difference found; no difference when membership does not matter; the nested null keeps the superset whole; unmatched groups decoded whole, the unmatched null centred on the size difference, the DCC run's `_unmatched` output |
| `tests/analysis/decoding/test_score_electrode_selection.py` | `top_fraction` signs and rounding; the sets and pairs; held-out sets keep only decode trials; the split does not depend on Python's hash seed; `naive_sensitivities(main_effects=True)` |
| `tests/analysis/utils/test_image_utils.py` | `trim_whitespace` keeps the ink and its padding |
| `tests/analysis/stats/test_section19_anatomy.py` | Includes `test_height_partial_residuals_carry_the_coordinate_tests_slope` |

```bash
pytest tests/analysis/decoding/test_decoder_feature_mode.py \
       tests/analysis/decoding/test_channel_trajectories.py \
       tests/analysis/decoding/test_window_mean_decoding.py \
       tests/analysis/decoding/test_score_electrode_selection.py \
       tests/analysis/utils/test_image_utils.py \
       tests/analysis/stats/test_section19_anatomy.py
```

All 58 passed on 2026-10-15 (about 3 minutes).

### References

- Nieuwenhuis, S., Forstmann, B. U. & Wagenmakers, E.-J. (2011). Erroneous
  analyses of interactions in neuroscience: a problem of significance. *Nature
  Neuroscience* 14, 1105–1107.
