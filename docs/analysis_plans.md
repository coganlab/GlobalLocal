# Analysis plans

Every analysis plan for the paper in one place, **newest first**. Each plan is
kept as written, with links updated, so the reasoning behind each decision stays
on record. Where two plans disagree, the newer one wins. The table says what
still holds in each.

**The current figure plan is §1 of [`paper_draft.md`](paper_draft.md)
(2026-11-10: F1 behavior; F2 lPFC coverage, signal and why lPFC; F3 both
adaptations in power and decoding; F4 one population with partly shared,
adapting codes).** The plans below are the reasoning and the history.

Before 2026-11-10 the current plan was the [closing figure plan](#closing-figure-plan)
(2026-09-25). It does not replace the
[concurrent-regulation plan](#concurrent-regulation-plan). It keeps that plan's
N1–N4 narrative and its specs, and adds the main effects (congruency, switch
type) as the reference for the N4 anatomy and the closing figure. Read the two
together: the closing figure plan for what to do next and where each result
goes, and the concurrent-regulation plan for why each analysis is specified the
way it is.

**The figure-by-figure plan after the 2026-10-01 results, with the Methods and
Results text assembled in paper order, is [`paper_draft.md`](paper_draft.md).**
Where it differs from this document's "Proposed closing figure", "Supplement
placement" or weekly figure table, it wins.

| Plan | Written | Last edited | What still holds | Was |
|---|---|---|---|---|
| [Per-electrode LWPC/LWPS labels](#per-electrode-lwpclwps-labels-none-reported-2026-11-19) | 2026-11-19 | 2026-11-19 | **Current.** Electrode-level results cover task-responsive electrodes only. The paper reports no LWPC- or LWPS-selective electrodes (0 after FDR), describes that test and its null, and keeps the adaptation claims at the population level. The brain figure shows the FDR-thresholded main-effect groups (congruency only, switch only, both); no LWPC/LWPS electrode figure | – |
| [Power-trace ANOVA design](#power-trace-anova-design-two-way-three-way-or-four-way-2026-11-10) | 2026-11-10 | 2026-11-10 | **Current.** F3a power traces and cross-effect panels use one pooled two-way ANOVA per term; the block-balanced three-way and the four-way were also run and are not in the paper. Explains what the pooled two-way, block-balanced three-way and four-way terms each estimate, why their cross terms differ, and the four-way vs three-way results (§6) | – |
| [Paper figure plan of 2026-10-29](#paper-figure-plan-of-2026-10-29-superseded-2026-11-10) | 2026-10-01 | 2026-10-30 | Superseded by the four-figure story in [`paper_draft.md`](paper_draft.md) §1 (2026-11-10). Holds the F1–F6 arc, what each result changed (§1.2), and the panel-by-panel reasoning that the Methods and Results text in `paper_draft.md` §2–§5 still follow | `paper_draft.md` §1 |
| [Subspace trajectory plan](#subspace-trajectory-plan) | 2026-10-13 | 2026-10-15 | **Current; §3.1-3.4 and §4 built (2026-10-15); §3.1-3.3 run on real data, §3.4 and §4 not yet.** The state-space figure the advisors asked for: congruency and switch coding subspaces compared by principal angles and the alignment index (the main result), the per-window coding angle over time, all against a null and a split-half ceiling, and held-out trajectories of the four condition means. States that the geometry is the population-readout view of the same per-electrode effects as the anatomy, not independent evidence. Includes the reasoning behind each choice (cosine, SVD, principal angles, alignment index), its mapping onto Weber's steps, and a reading list. Adapts Weber et al. (2023) with its weaknesses fixed. Adds panels to F5; does not change the rest of [`paper_draft.md`](paper_draft.md) | – |
| [Closing figure plan](#closing-figure-plan) | 2026-09-25 | 2026-10-01 | **Current.** Main effects as the reference for LWPC/LWPS, the all-lPFC vs task-significant electrode-set choice, the reasoning behind F5 and the supplement placement, open questions for the advisor. The panel-level F1–F5 plan, supplement table and to-do list moved to [`paper_draft.md`](paper_draft.md) on 2026-10-01. Its four-panel F5 is superseded there by a two-panel F5, with the tilt moved to the supplement | `closing_figure_plan.md` |
| [Concurrent-regulation plan](#concurrent-regulation-plan) | 2026-09-16 | 2026-09-27 | **Current framework.** The N1–N4 narrative, the framing rules, and the specs the runbooks implement. The status columns (§0, §1) and the one-week schedule (§10) are out of date; the closing figure plan has the current status | `analysis_plan_concurrent_regulation.md` |
| [Simplification plan](#simplification-plan) | 2026-09-10 | 2026-09-16 | The shared-vs-independent framing is retired. The estimator diagnoses (§1.1–§1.4) and bias fixes (§2.2–§2.2c) still hold, and the later plans rely on them | `analysis_simplification_plan.md` |
| [Nested electrode selection plan](#nested-electrode-selection-plan) | 2026-08-19 | 2026-08-19 | Never built as designed; it served the subpopulation drill-down that the figure plan retired. A single held-out split was built instead ([`decoding.md`](decoding.md) §3.3–§3.4, [`analysis_guide.md`](analysis_guide.md) §21). Still the reference if a select-then-test figure returns (closing figure plan, S2c) | `nested_electrode_selection.md` |
| [Figure plan](#figure-plan) | 2026-08-18 | 2026-09-23 | Narrative revised on 2026-09-16 to the concurrent-regulation framing. F5 and the supplement list are superseded by the closing figure plan, whose weekly table is the current F1–F5 status. The reviewer objections (coverage, low-frequency baseline) still apply | `figure_plan.md` |

Each plan keeps its own section numbers. A bare § inside a plan refers to that
plan's own sections, unless the plan's first paragraph names another document.

How to run each analysis lives elsewhere: [`analysis_guide.md`](analysis_guide.md)
for every pipeline, and the runbooks [`archive/n2_direction_tests.md`](archive/n2_direction_tests.md),
[`decoding.md`](decoding.md), [`n4_continuous_anatomy.md`](n4_continuous_anatomy.md)
and [`archive/a6_brain_behavior.md`](archive/a6_brain_behavior.md).

---

## Per-electrode LWPC/LWPS labels: none reported (2026-11-19)

Drafted by Claude; not yet reviewed. Decision made 2026-11-19.

**Decision.** Electrode-level results are reported for task-responsive
electrodes only. The paper says that no task-responsive lPFC electrode was
selective for LWPC or LWPS after FDR correction (0 of 152; 0 of 130 without
insula), against 42 congruency, 32 switch-type and 16 both for the main
effects. The Methods describe the per-electrode test, so the null result can be
checked. The adaptation claims stay at the population level
(power traces, decoding, continuous per-electrode scores), as
[`paper_draft.md`](paper_draft.md) §3.4 already does ("we tested only
population-level summaries"). There is no brain figure of LWPC, LWPS or
LWPC ∩ LWPS electrodes, uncorrected or otherwise. The congruency and switch-type
electrode groups keep their FDR threshold. They are robust, so there is no
reason to loosen it for them.

### 1. The test

`per_electrode_labels` in `src/analysis/stats/stability_flexibility_segregation.py`,
called by the segregation job (`dcc_scripts/stats/submit_stability_flexibility_segregation_dcc.sh`,
`CONTRAST_MODE=proportion`, `EFFECT_MEASURE=cohens_d`, `FDR_CORRECTION=fdr_bh`):

1. **Data.** One value per correct trial and electrode: high gamma averaged over
   0–1.5 s after stimulus onset.
2. **Statistic.** Equal-cell-weight difference of differences divided by the
   pooled within-cell SD. LWPC = [(I − C)₂₅ − (I − C)₇₅] / s_pooled over the
   congruency × incongruent-proportion cells; LWPS likewise over switch type ×
   switch proportion. NaN, and never flagged, if any cell has fewer than two
   trials.
3. **Null.** Within each congruency (or switch-type) level, the
   block-proportion labels are shuffled among that level's trials and the
   statistic recomputed; 10,000 shuffles (`N_PERM_LABEL`), seed 2. Cell counts
   and the base effect stay fixed; only the interaction is destroyed. A free
   shuffle of all labels would let a main effect pose as an interaction under
   unequal cell sizes.
4. **Comparison.** Two-sided, p = (1 + #{|d_perm| ≥ |d_obs|}) / 10,001, then
   Benjamini–Hochberg across the run's electrodes, separately for LWPC and LWPS.
   S (LWPC) or F (LWPS) = 1 when q < 0.05.

Two known caveats of this null, from the code's comments: shuffling the
proportion label also destroys the proportion main effect (conservative), and
proportion is a block-level variable, so a trial-wise shuffle ignores
within-block drift (anticonservative on that axis).

### 2. What the runs show

Good set, `..._ttest_zmax_20` epochs root, 0–1.5 s:

| Electrode set | n (participants) | FDR LWPC / LWPS / both | p < .05 LWPC / LWPS / both | Binomial p vs 5 %, LWPC / LWPS |
|---|---|---|---|---|
| All lPFC | 371 (20) | 1 / 0 / 0 | 34 / 22 / 5 | 0.0006 / 0.24 |
| All lPFC without insula | 332 (20) | 0 / 0 / 0 | 32 / 20 / 6 | 0.0004 / 0.23 |
| Task-significant lPFC | 152 (19) | 0 / 0 / 0 | 22 / 14 / 5 | 8 × 10⁻⁶ / 0.02 |
| Task-significant lPFC without insula | 130 (19) | 0 / 0 / 0 | 18 / 12 / 5 | 9 × 10⁻⁵ / 0.03 |
| *Main effects (condition mode), task-significant without insula* | 130 (19) | *42 / 32 / 16* | *48 / 43 / 23* | – |

The one FDR survivor in all lPFC is D0063-RASF16 (LWPC, q = 0.04). It is not
reported or plotted: it is not task-responsive (it is in none of the sig runs),
and its survival rests on the permutation resolution. Its p is the floor,
1/10,001, in every all-lPFC and DLPFC run (all24, good, accuracy-filtered,
RT-adjusted), giving q ≈ 0.037 over 371 electrodes. In the no-insula run one
more shuffle beat it (p = 2/10,001, q = 0.066), so it dropped out. Its LWPS p is
0.038 uncorrected (q ≈ 0.6–0.8). Run folders:
`segregation_results/window_0.0to1.5s_{all,sig}_{lpfc,lpfc_no_insula}_proportion_cohens_d_fdr_bh_main_effects_subjects-good`
and `..._sig_lpfc_no_insula_condition_cohens_d_fdr_bh_subjects-good`.

The other two definitions do not change the picture:

- **A1 parametric ANOVA** (`anova_conjunction_window_0.0to1.5s_sig_lpfc_proportion_fdr_bh`),
  only run on the old `..._0.5sec_within-1.0-0.0sec_base_..._ttest_ind_...`
  epochs with all24: 4 LWPC, 11 LWPS, 0 both after FDR. 9 of the 11 LWPS
  electrodes are D0144's. All 4 LWPC are from D0116 and D0134.
- **Power-trace windowed ANOVA with cluster correction**
  (`dcc_scripts/power/figs/<..._0.5sec_within..._zmax_20>/anova_within_electrode/stimulus_lwp{c,s}_conditions_24_subjects`,
  all24, 174 lPFC electrodes): 1 LWPC and 4 LWPS after FDR, all 4 LWPS from
  D0144. Uncorrected (cluster p < .05): 17 LWPC and 15 LWPS, 10 of the 15 from
  D0144 and several starting before stimulus onset. One electrode has both
  (D0144-LFAI13).

D0144 is out of the good set because it is missing block D, which breaks the
proportion contrasts directly.

### 3. Why not report the uncorrected electrodes

- At p < .05 about 6.5 of 130 electrodes pass by chance per effect, so roughly a
  third of the 18 LWPC and half of the 12 LWPS electrodes would be false
  positives, and the test cannot say which.
- The trial-wise shuffle of a block-level label is anticonservative, so the
  real false-positive rate may exceed 5 %. Part of the excess over chance could
  be within-block drift rather than an effect of the stimulus.
- The LWPC excess is concentrated: 11 of 18 (no-insula set) from D0116 and
  D0134. The binomial tests above treat electrodes as independent, which they
  are not within a participant.
- The overlap group is 5 electrodes (no-insula sig set; 1.7 expected if the two
  uncorrected tests were independent given their 18 and 12 hits). Five
  uncorrected electrodes are too few to support a claim about overlap.
- It fits the reliabilities. In the no-insula sig run, the split-half
  reliabilities of the LWPC and LWPS maps are about 0 (0.03 and −0.11), against
  about 0.26 for the main effects. Per-electrode adaptation estimates are mostly
  noise at this trial count.

### 4. Not done, if a reviewer asks

- A pre-stimulus negative control: the same segregation run on −0.5 to 0 s
  (`WINDOW_TMIN=-0.5 WINDOW_TMAX=0`). As many "LWPC electrodes" there would mean
  the uncorrected excess is block-level drift.
- A population-level count test that respects participants (block labels
  shuffled within participant, then electrodes recounted), in place of the
  binomial tests in §2.
- A null that shuffles the condition within each block instead of the block
  label (the stricter scheme the code comments recommend).

### 5. Plotting

The brain figure shows task-responsive electrodes with a main effect:
`dcc_scripts/vis/submit_plot_sig_electrodes_dcc.sh` with
`PLOT_SETS="congruency_only_labels,switch_type_only_labels,both_labels"`,
`ANOVA_LABELS_CSV` = the good-set condition-mode segregation run's `labels.csv`
(`window_0.0to1.5s_sig_lpfc_no_insula_condition_cohens_d_fdr_bh_subjects-good`),
and `ANOVA_LABELS_CORRECTION="flags"` (its FDR flags): 26 congruency only,
16 switch type only, 16 both. The `*_labels` sets are not filtered to
`SUBJECT_SET`, so the table must come from a run on the same subject set. A1
(`run_stability_flexibility_anova_conjunction_dcc.py`) takes `SUBJECT_SET` since
2026-11-19 and appends `_subjects-<set>` to its folder; the good-set A1 run of
that day, `anova_conjunction_window_0.0to1.5s_sig_lpfc_no_insula_proportion_none_subjects-good`,
gives 17 LWPC / 12 LWPS / 4 both at uncorrected p < .05, close to the permutation
test's 18 / 12 / 5. A good-set condition-mode A1 run does not exist yet.

The same script draws the LWPC/LWPS sets (`lwpc_only_labels,lwps_only_labels,both_labels`
with the proportion-mode `labels.csv`), and `ANOVA_LABELS_CORRECTION`
(`flags`, `none` = raw p < .05, `fdr_bh` = q < .05) re-thresholds any table.
Both were added 2026-11-19 for this check. Not for the paper.

---

## Power-trace ANOVA design: two-way, three-way or four-way (2026-11-10)

**Current decision (2026-11-10):** the F3a power traces and the cross-effect
panels come from one pooled two-way ANOVA per term. The author finds this the
most intuitive design. The paper's claims are LWPC and LWPS, which hold in all
three designs (§6), and the cross-effects are shown without a claim of
independence.

*History, all on 2026-11-10:*
1. Before any results, the plan was the four-way, with the three-way as a
   supplement check. The reasons in §1–§3 argued for that.
2. After the four-way results (§6), the paper design moved to the
   block-balanced three-way.
3. After the pooled two-way results (§6), it moved to the pooled two-ways.

All three designs' results are kept as run. In the four-way, a
congruency × switch-proportion cross-effect is significant that neither the
three-way nor the pooled two-way shows. So the cross panels in the paper must
not be described as showing no cross-effect.

### 1. The three designs

Each design gives the same four 2 × 2 terms: LWPC (congruency × incongruent
proportion), LWPS (switch type × switch proportion) and the two cross-effects
(congruency × switch proportion, switch type × incongruent proportion). What
differs is how each term weights the two factors it leaves out: the other
proportion, and the other trial type (switch / repeat for a congruency term,
congruent / incongruent for a switch term).

| Design | Condition set(s) | Cells | Other proportion | Other trial type |
|---|---|---|---|---|
| Pooled two-way, one model per term | `stimulus_congruency_by_switch_proportion_conditions` and the other 4-condition sets | 4, each a union of BIDS events | trial-weighted | trial-weighted |
| Block-balanced three-way, two models | `stimulus_lwpc_block_balanced_conditions`, `stimulus_lwps_block_balanced_conditions` | 8, each one block type | equal | trial-weighted, at the block's ratio |
| **Four-way, one model** | `stimulus_experiment_conditions` | 16 | equal | equal |

The behavioral analysis (F1) is the four-way. It uses a repeated-measures ANOVA
on the 16 cell means per participant, and its main bar plots take the plain
mean of the 16 cells (the equal-weighted 2 × 2 bars). The trial-weighted bars
are a supplement.

All three neural designs share the same machinery
(`windowed_anova.run_windowed_anova_cluster_correction`). In each window, every
electrode contributes one mean per cell. A full-factorial OLS ANOVA is fitted
across electrodes, with type-2 sums of squares. These equal type 3 when every
electrode has every cell, and the two-way terms are then exactly the
equal-weight contrasts of the cells. The null permutes cell labels within each
electrode.

### 2. What each design's terms estimate

Let *w* be the share of switch trials in a cell: 0.25 in 25 % S blocks and 0.75
in 75 % S blocks. The congruent and incongruent share works the same way in the
incongruent-proportion blocks. Within a block, congruency and switch type are
assumed to be crossed independently.

- **Pooled two-way, cross terms: block offset.** In congruency × switch
  proportion, the congruent trials at each switch-proportion level come about
  3:1 from the 25 % I block, and the incongruent trials about 1:3. A sustained
  HG difference between the incongruent-proportion blocks therefore enters the
  congruency contrast at every timepoint, baseline included. LWPC and LWPS
  themselves are balanced when pooled, as long as the blocks are the same
  length. This is why the block-balanced sets were built
  (`condition_registry.py`, comment on `stimulus_lwpc_block_balanced_conditions`).
- **Three-way vs four-way, LWPC and LWPS: practically the same.** Write
  *L*<sub>s</sub> and *L*<sub>r</sub> for the LWPC contrast on switch and on
  repeat trials. The three-way LWPC is
  ½[(0.25 *L*<sub>s</sub> + 0.75 *L*<sub>r</sub>)<sub>25 % S</sub> + (0.75 *L*<sub>s</sub> + 0.25 *L*<sub>r</sub>)<sub>75 % S</sub>].
  The four-way LWPC is the plain mean of the four *L*'s. The two differ by
  ⅛ × [(*L*<sub>s</sub> − *L*<sub>r</sub>)<sub>75 % S</sub> − (*L*<sub>s</sub> − *L*<sub>r</sub>)<sub>25 % S</sub>],
  one eighth of the four-way interaction contrast. LWPS works the same way.
- **Three-way vs four-way, cross terms: trial mix.** Write *D* for the
  congruency × switch-type interaction contrast: (i − c on switch trials) −
  (i − c on repeat trials), averaged over blocks. This is the same as
  (s − r on incongruent) − (s − r on congruent). Then

  three-way cross term = four-way cross term + ½ *D*,

  for both cross terms. In the three-way, the congruency effect in 75 % S
  blocks is measured mostly on switch trials and in 25 % S blocks mostly on
  repeat trials. So half of any trial-level congruency × switch-type
  interaction appears as a cross-adaptation, even when nothing depends on the
  block.

The behavioral cross terms are four-way cross terms. Comparing the null
behavioral cross-effects with three-way neural cross-effects would compare two
different quantities. That comparison is the "behavior-independent, neurally
interacting" dissociation ([`analysis_guide.md`](analysis_guide.md) §12).

### 3. Why the four-way for the main figure

- **It matches F1.** The cells and weights are the same, so each F3a panel
  shows the same contrast as the behavioral panel it is compared with.
- **Its cross terms are free of *D*.** If HG shows a congruency × switch-type
  interaction, only the four-way separates it from a real cross-adaptation.
  The four-way run reports *D* itself as its congruency × switchType term.
- **LWPC and LWPS barely change** (§2), so the main effects lose nothing in
  meaning.
- A two-way fitted on the same 8 or 16 cell means, averaged equally over the
  factors it leaves out, estimates the same contrast as the larger model. The
  larger model only adds the other terms, which takes their variance out of
  the residual, and the higher-order interactions themselves. So "two-way vs
  multi-way" matters only when the two-way is fitted on pooled trials.
- The earlier note "Why not one four-way ANOVA?" ([`analysis_guide.md`](analysis_guide.md) §12)
  argued that the high-order terms are uninterpretable and underpowered. They
  do not have to be interpreted: fitting them only removes their variance from
  the residual. The real cost of the four-way is the cell size (§4).

### 4. Costs and caveats

- **Cell size.** The rarest four-way cell (incongruent switch trials in the
  25 % I / 25 % S block) holds about 1/16 of that block's trials. The
  three-way's smallest cell holds 1/4. Equal weighting gives the rare cells
  full weight, so the marginal estimates are noisier and the test has less
  power. An electrode with an empty cell would also unbalance the design: the
  type-2 *F* would then no longer test the equal-weight contrast. Check the
  run log's cell counts.
- **No electrode term.** The OLS treats an electrode's 16 rows as
  independent. Differences between electrodes go into the residual. They are
  orthogonal to the cell effects, so they do not bias the terms, and the
  within-electrode permutation keeps the test valid. The test does have less
  power than a repeated-measures model would. Say so in Methods.
- **Permuting raw labels for interaction terms is not exact** when main
  effects are present (Anderson & ter Braak 2003, *J Stat Comput Simul* 73:85–113).
  This applies to all three designs. The usual fix is permuting residuals from
  a model with the main effects but without the interaction. Not done; read
  the paper before writing the cluster-test Methods.
- **Decoding has the same trial-mix issue.** The within-block decoding
  cross-effects (F3b, `sfig4_*`) train and test each block's classifier on
  that block's switch / repeat ratio. That is the decoding version of the ½ *D*
  term. Not addressed yet; it would need a 16-cell decoding design.

### 5. Runs and outputs

- **Four-way:** job 61509912 (2026-11-10). From `dcc_scripts/power`, run
  `SUBJECT_SET=good CONDITIONS=stimulus_experiment_conditions ELECTRODES=sig ROIS=lpfc bash submit_specific_conditions_power_traces_dcc.sh`.
  Outputs are in `power/figs/<E>/anova_within_roi_subjects-good/lpfc/` with the
  stem `stimulus_experiment_conditions_23_subjects`. The F traces of all 15
  terms are in `anova_F_traces/`, including `congruency_x_switchType` (*D*).
- **Three-way:** the 2026-10-29 block-balanced runs in the same folder.
- **Pooled two-ways:** jobs 61512114–20 (2026-11-10). The condition sets are
  `stimulus_lwpc_conditions`, `stimulus_lwps_conditions`,
  `stimulus_congruency_by_switch_proportion_conditions` and
  `stimulus_switch_type_by_incongruent_proportion_conditions`.
- **Panels:** `python dcc_scripts/vis/paper_panels.py --subject-set good`
  writes the pooled two-way panels (the paper's) to
  `dcc_scripts/vis/paper_panels/`. Add `--power-design three_way` or
  `four_way` for the others, which go to `paper_panels_<design>/`.
- **Results:** §6.

### 6. Results: four-way vs three-way (job 61509912, 2026-11-10)

*Drafted by Claude; not yet reviewed.* Task-significant lPFC, good set: 152
electrodes from 19 participants, the same electrodes in both designs, 500
permutations. "25 − 75" is the condition effect (i − c or s − r) in the 25 %
block minus the 75 % block, from the equal-weight traces the panels draw.
Positive means a smaller effect in the high-proportion block, the direction of
behavioral adaptation. "0.5–1.5 s" gives mean ± SEM across electrodes.

| Term | Three-way cluster | Four-way cluster | 25 − 75 in the cluster (3-way → 4-way) | 25 − 75, 0.5–1.5 s (3-way → 4-way) | Peak *F* (3 → 4) |
|---|---|---|---|---|---|
| **LWPC** (congruency × inc. prop.) | 0.56–1.50 s | 0.50–1.50 s | +0.061 → +0.053 | +0.059 ± 0.010 → +0.053 ± 0.010 | 9.7 → 17.9 |
| **LWPS** (switch type × switch prop.) | 0.62–1.50 s | 0.75–1.50 s | +0.060 → +0.052 | +0.056 ± 0.009 → +0.046 ± 0.010 | 7.5 → 7.0 |
| Congruency × switch prop. (cross) | none | **0.69–1.31 s** | – → +0.048 | +0.025 ± 0.009 → +0.037 ± 0.010 | 5.1 → 10.2 |
| Switch type × inc. prop. (cross) | none | **−0.50–0.25 s** (pre-stimulus) | – → +0.031 | −0.008 ± 0.008 → +0.002 ± 0.009 | 7.5 → 10.1 |
| *D* = congruency × switch type (four-way only) | – | none | – | +0.017 ± 0.010 | – → 5.3 |

- **LWPC and LWPS hold.**
  - Both are significant in the four-way, in the adaptation direction, over
    nearly the same windows and with similar effect sizes. That matches §2's
    prediction that the two designs differ only by ⅛ of the four-way contrast.
  - LWPS starts later in the four-way (0.75 vs 0.62 s), and its peak *F* is
    slightly lower.
- **The congruency × switch-proportion cross-effect appears only in the
  four-way.**
  - Post-stimulus, 0.69–1.31 s: the congruency effect is smaller in 75 %
    switch blocks, the same direction as LWPC.
  - This is the opposite of the worry in §2. The three-way's trial mix hid a
    cross-effect rather than creating one. *D* is positive (the congruency
    effect is a little larger on switch trials, not significant). In the
    three-way, the 75 % S cells hold more switch trials, which inflates their
    congruency effect and offsets the reduction.
  - The size matches §2: four-way +0.037 − ½*D* (0.008) predicts +0.029 for
    the three-way; observed +0.025. The leftover comes from *D* differing
    between blocks, which §2's derivation averages over.
- **The switch type × incongruent-proportion cluster is pre-stimulus**
  (−0.50 to 0.25 s), with nothing after 0.5 s.
  - A participant cannot know the coming trial's switch type before the
    stimulus. So this is a block-level or previous-trial difference in the
    baseline, not an adaptation of the switch cost.
  - It is the pre-trial cross-effect issue in [`analysis_guide.md`](analysis_guide.md)
    §12 (item 4); read it as that, not as a result.
- **There is no significant congruency × switch-type interaction (*D*) in HG.**
  The trial-level confound §2 describes is small here: ½*D* ≈ 0.008 z after
  0.5 s.

**Pooled two-ways (jobs 61512114–20, 2026-11-10).** The four 4-cell pooled
sets were also run: `stimulus_lwpc_conditions`, `stimulus_lwps_conditions`,
`stimulus_congruency_by_switch_proportion_conditions` and
`stimulus_switch_type_by_incongruent_proportion_conditions`. Same electrodes,
same settings. "Pre" is −0.5–0 s and "post" is 0.5–1.5 s, both 25 − 75 as
above.

| Term | Pooled two-way cluster | Pre | Post | Peak *F* |
|---|---|---|---|---|
| LWPC | 0.50–1.50 s | −0.021 ± 0.009 | +0.061 ± 0.011 | 9.2 |
| LWPS | 0.62–1.50 s | +0.006 ± 0.009 | +0.052 ± 0.009 | 4.5 |
| Congruency × switch prop. | none | −0.020 ± 0.013 | −0.005 ± 0.011 | 3.9 |
| Switch type × inc. prop. | none | +0.013 ± 0.009 | −0.030 ± 0.010 | 3.3 |

- **LWPC and LWPS agree across all three designs:** the same windows within
  about 0.1 s, and post-stimulus effects of +0.05 to +0.06.
- **The cross terms are where the designs disagree.** Post-stimulus
  congruency × switch proportion goes −0.005 (pooled) → +0.025 (three-way) →
  +0.037 (four-way, significant). The more evenly a design weights the factors
  outside the term, the larger this effect.
- **The pre-stimulus block offset predicted in §2 for the pooled cross terms
  is small in these data.** Pre-stimulus values are about the same in all
  three designs. The pooled design's difference shows up after the stimulus.
- **Peak *F* is lowest in the pooled models.** They do not fit the other
  proportion's effects, so that variance stays in the residual.

**For the paper (revised 2026-11-10, see the decision at the top of this
section):**
- F3a and the cross panels report the pooled two-ways.
- No independence claim is made from the cross-effects. The four-way, which
  matches the behavior, shows a congruency × switch-proportion effect in lPFC
  HG that behavior does not show. If a reviewer asks about the cross-effects
  or the design, this is the answer.

---

## Paper figure plan of 2026-10-29 (superseded 2026-11-10)

*Moved here unedited from §1 of [`paper_draft.md`](paper_draft.md) on 2026-11-10, when the four-figure story replaced it. A bare §1.x below refers to this plan; §2–§5 refer to `paper_draft.md`.*

### 1.1 The arc

**Current narrative (2026-10-29, after the 10-23 advisor meeting; drafted by
Claude, not yet reviewed).** It supersedes the candidate endings below, which
stay as history.

*Takeaway.* In human lPFC, stability and flexibility are adjusted at the same
time by one population, and each adjustment is expressed where, and along,
the signal it regulates. The congruency and switch codes are partly shared,
and adapting to switch demands changes only the part of the switch code not
shared with congruency.

*The organizing idea, which also reconciles the anatomy and the subspaces:*
adaptation follows the signal it regulates, at two scales. Across electrodes
(F5), the LWPC–LWPS overlap is inherited from the base effects (r 0.097 →
0.028 with them partialled out). Across the population pattern (F6), the
switch adaptation expands the switch separation along the switch axis,
specific to switch proportion (own − other +0.80 [0.31, 1.47]) and in the
part it does not share with congruency (unique axis +0.65 [0.22, 1.18]). The
anatomy says where, the geometry along what. For the main effects the two
measure the same thing: the anatomy's noise-corrected congruency–switch r is
0.79, the coding axes' alignment 0.69–0.74, and every scoring variant (raw or
d; cosine, Pearson or within-participant) gives 0.65–0.86
(`segregation_results/…_main_effects/overlap_measures/`, 2026-10-30). The
partialling result is the transition from F5 to F6: it says the base-effect
codes are what the adaptations act on.

*Title candidates:* "Concurrent adaptation of stability and flexibility in
human lateral prefrontal cortex acts on partly shared population codes";
"Lateral prefrontal cortex adapts stability and flexibility through partly
shared codes for conflict and task switching".

*Figure arc:* F1 behaviour; F2 coverage and signal; F3 both adaptations in the
power traces, with F4 the same in the population pattern (merging F3 and F4 is
under consideration); F5 one population, the overlap inherited from the base
effects (scatter with centroids; the base-effect partialling is one Results
sentence, not a panel: decided 2026-10-30, see the placement table in §1.4
F5); F6 the codes
partly shared (cosine against null and ceiling; principal angles), the
trajectories as illustration, and the **block projections as the last panel**,
the only result about adaptation in the population geometry. Gradient,
top-20 % sets and circular score-set traces: supplement or reviewers only.

*The congruency half is unresolved.* Its incongruent-proportion change sits
on switch's unique dimension (oblique +0.32 [0.16, 0.47], ≈ +0.30 on s_perp)
more than on its own (+0.20 [−0.02, 0.38]). Early-window axes (0.1–0.5 s)
cannot test it: they carry no reliable code, and even the switch effect is 0
on them. The shuffled-blocks null (`coding_trajectories.block_null`, runs
60598899–904 and 60598938–40) decides between two Results versions: (a) the
switch-unique dimension also carries conflict adaptation, a block-level control
dimension rather than "switch" alone; (b) congruency adaptation is present in
power and decoding but its direction in the population is not resolved. The
takeaway holds under both.

*Still to fix in the text:* "double dissociation" (F1) and "independent"
(F3 header, intro) go; "no cross-domain adaptation" is scoped to the power
traces, with the cross-effect decoders in the supplement; RT matching is
reported as a limitation, not left out.

**Framing (advisor meeting, 2026-10-02):** a characterization by systems
neuroscientists, not a test of one cognitive hypothesis. The paper describes how
lPFC carries two concurrent adaptations: whether (F3), in what population signal
(F4), and where and in what format (F5). It makes no dissociation or
independence claim.

Behavior shows that stability and flexibility are regulated at the same time, in
the same participants (F1). lPFC high gamma carries both adaptation effects in
the behavioral direction (F3), and both are decodable from distributed lPFC
activity (F4). F5 then characterizes their organization. The two adaptations
share electrodes, intermixed locally, with a shallow dorsal–ventral bias in
their balance. Over the same electrodes, congruency and switch type are each
coded by essentially one population pattern, and the two patterns are partly
aligned: about 0.7 of the most that noise allows, measurable from ~0.5 s, and
tied to RT (2026-10-16; §1.4, F5 d–e).

**The ending sentence** (provisional; the participant-level tests and the local
similarity of §19 of [`n4_continuous_anatomy.md`](n4_continuous_anatomy.md)
decide its last clause):

> LWPC and LWPS are carried by one intermixed lPFC population, with a shallow
> dorsal–ventral bias in their balance, in which congruency and switch type are
> coded along largely separable axes.

The previous ending, "each tracks the local strength of the demand it
regulates" (the matched-vs-crossed result, §16.6 of the N4 doc), stays as one
Results sentence; its bars left the figure.

**2026-10-05: the overlap controls point to a revised ending** (N4 §19.8).
Partialling each half's congruency and switch-type effects removes most of the
LWPC–LWPS overlap (r 0.097 → 0.028), while responsiveness, coordinates, RT
coupling and any one participant do not. Local similarity had no power at
these reliabilities, so "intermixed" has no direct support. Candidate:

> LWPC and LWPS adaptation share lPFC electrodes because each is expressed where
> the signal it regulates is, and congruency and switch type share electrodes;
> the balance between them shows a shallow dorsal–ventral bias.

*2026-10-05, raw all-lPFC rescoring:* the data also support "one population
rather than two intermixed ones". Beyond the gradient, electrodes do not
reliably differ in their LWPC–LWPS balance, though they reliably differ in
LWPC (N4 §19.8, fourth run).

This brings the matched-vs-crossed result back as the explanation of the
overlap (one sentence or a small panel), not as a separate claim.

The earlier ending had a second clause: whether the spatial gradient is
inherited from the base effects could not be determined. It went to the
supplement with the gradient (§1.4, F5).

**2026-10-16: the geometry changes the last clause**
([`coding_axes.md`](coding_axes.md) §10.4–10.7). "Largely separable axes" does
not survive the noise ceiling. The raw angles (63–75°) look close to
orthogonal, but the noise-corrected alignment is about 0.7 (θ₁ 0.74
[0.66, 0.93] of its ceiling; per window 0.69 [0.57, 0.89]), and about half of
each code's reproducible variance lies in the other's subspace. Each code is
essentially one pattern, so the accurate description is two partly aligned
patterns. Under RT matching the codes themselves largely disappear. Candidate,
building on the 2026-10-05 one:

> LWPC and LWPS adaptation share lPFC electrodes because each is expressed
> where the signal it regulates is, with a shallow dorsal–ventral bias in
> their balance; over the same electrodes, congruency and switch type are
> coded by partly aligned population patterns **[, tied to RT: the
> response-locked run decides this clause (§1.7)]**.

Framing rules that still apply (concurrent-regulation plan §0):

- The absent cross-effects (congruency × switch proportion, switch type ×
  incongruent proportion) are scope, not a dissociation claim. The neural ones
  are shown as F3b's off-diagonal subplots, labelled neutrally; the behavioral
  ones are a sentence in the text and S4.
- Decoding is not a multivariate-superiority claim. The claim is that adding
  electrodes yields information no single electrode supplies.
- Organize figures by claim, not by measure. Power and decoding for the same
  claim go in the same figure.

### 1.2 What changed with the 2026-10-01 results

| Result | Effect on the figures |
|---|---|
| **N4 all-lPFC main-effect run written up and checked** ([`n4_continuous_anatomy.md`](n4_continuous_anatomy.md) §17) | The numbers are checked against the run's outputs. Still needed: the plots. |
| **N4 task-significant main-effect rerun** (2026-10-01; [`n4_continuous_anatomy.md`](n4_continuous_anatomy.md) §18) | F5 is unchanged, and all lPFC stays primary. The subset agrees in sign and size with both F5 panels: overlap at both levels (LWPC–LWPS *r* = 0.08, *p* = 0.055; congruency–switch 0.17, *p* = 0.001), and matched above crossed by the same margins (test *r* = 0.08, *p* = 0.049). Neither balance is spatially organized there, and the all-lPFC midline description does not repeat. One sentence in the main text (§3.4); the full subset paragraph is in S-N4 (§3.5). |
| **F5 cut to two panels** (2026-10-01, later) | a: the overlap at both levels. b: each adaptation against its own and the other base effect (matched vs crossed). The parcel scatter (old b) and the gradient by score (old c) move to S-N4. The pre-specified parcel and coordinate tests keep one short paragraph in the main text. The balance-vs-balance correlation stays as the test behind b, but the main text no longer talks in balances. |
| **A4 congruency ↔ switch cross-decoding run** ([`decoding.md` › A4 §13.8](decoding.md#138-results-2026-10-01)) | Supplement S5, not the closing figure. The transfer is partial and late, and not yet shown to be specific to lPFC or free of RT. It earns one Discussion sentence. The main-effect group decoding is dropped. |
| **A6 brain–behavior run** ([`archive/a6_brain_behavior.md`](archive/a6_brain_behavior.md) §13–§14) | Supplement S-BB only, framed as "could not be tested at this n", plus one Discussion sentence. |
| **Weighted medoids** (§17.4 of the N4 doc) | Dropped from the supplement (old S9). They are null on every axis, and the two centre definitions disagree in sign. |
| **F3 made** (2026-10-01) | Panel a plus one 2 × 2 grid of traces (b) that includes the two cross-effects as scope. Its bars are the windowed ANOVA's sign-split interaction clusters, so they give the direction themselves; the old direction-test panel moves to S2d. |
| **Power traces and LWPC/LWPS decoding** | Unchanged. F3 and F4 stay in the main text; their results are not yet written up in the docs. |
| **Advisor meeting, 2026-10-02: framing** | A characterization (§1.1). The absent cross-effects stay scope. The decoding cross-effects (congruency by switch proportion, switch type by incongruent proportion) do show results, so F4 is not a clean 2 × 2 and cannot carry a "but not" claim either; report what they show, in the supplement. |
| **Advisor meeting: F5** | One figure for both anatomy results: the LWPC–LWPS scatter coloured by height tertile, with tertile centroids and the balance by height (§1.4, F5). The matched-vs-crossed bars leave it ("too confusing, not necessary"); their result is one Results sentence and S-N4. The congruency ↔ switch cross-decoding joins F5 as the population-code counterpart of the overlap. |
| **Advisor meeting: is participant a random effect?** | No. Both anatomy tests treat participant as a fixed effect and electrodes as the units of inference (§19 of the N4 doc). Participant-level versions are coded: the z slope decomposed into per-participant slopes, mixed models with a random slope, leave-one-participant-out, and the overlap r per participant. |
| **Advisor meeting: a stronger test of "intermixed"** | Local similarity (§19.3 of the N4 doc): cross-half similarity of electrode pairs by distance, with single scores as the positive control. Coded and validated on planted intermixed and patchy worlds; not run. |
| **Advisor meeting: brain–behavior** | Not working. Stays a supplementary note (S-BB) with one Discussion sentence. |
| **RT-adjusted check on F3** (2026-10-02) | Coded: `sbb.group_adaptation_rt_check`; new A6 runs write `group_adaptation_rt_check.csv`, and `dcc_scripts/stats/f3_rt_adjusted_check.py` reads an existing run's `participant_electrode_scores.csv` (§1.4, F3). |
| **First §19 run and the F3 check** (2026-10-05; N4 §19.8) | F3: both adaptations survive the RT adjustment with participants as the unit (72 % and 77 % retained, p ≈ 0.007). The z gradient holds with participants as the unit at p ≈ 0.04 (weighted sign-flip, random slope) but varies across participants. The overlap r holds when participants are weighted by electrode count (p = 0.03), not unweighted (p = 0.35). The local-similarity numbers are **not usable**: the per-split table splits each electrode on its own, and shared trial noise between neighbours made every score look locally similar (N4 §19.3). Fixed: shared splits plus participant-level inference; needs a rerun with `--long-df`. The within-participant reliabilities quoted in §3.4 share the bias. |
| **Overlap confound controls** (2026-10-05; N4 §19.7–19.8) | Run. The LWPC–LWPS overlap survives nonlinear responsiveness, coordinates, RT coupling (task-significant subset) and leave-one-participant-out, but **mostly vanishes with each half's base effects partialled** (0.097 → 0.028). Reading: the two adaptations overlap because each follows the signal it regulates. Revised ending proposed in §1.1. |
| **All lPFC, raw rescoring** (2026-10-05; N4 §19.8, fourth run) | Shared-split reliabilities for the paper: LWPC 0.21, LWPS 0.04, congruency 0.46, switch 0.35 (were 0.07, −0.09, 0.34, 0.24). The LWPS reliability argument survives with these. Overlap r 0.111 (p = 0.0002). Local similarity as on RT-adjusted HG: positive control works, and the balance has no reliable variation beyond the gradient. Supports "one population rather than two intermixed ones" (wording in N4 §19.8). |
| **All lPFC, RT-adjusted rescoring** (2026-10-05; N4 §19.8, third run) | **The overlap survives the regression-based RT control** *(2026-10-16: was "the full RT control". In the coding axes, regression kept what RT matching removed, so regression is not the full control; [`coding_axes.md`](coding_axes.md) §10.7)*: r = 0.103 (p = 0.0004) on RT-adjusted high gamma with shared splits, against 0.097 raw; the RT-coupling covariate on all electrodes gives 0.082 (p = 0.001). Local similarity: the positive control works (LWPC, p = 0.007), but the balance has no reliable within-participant variation beyond the gradient. Supportable wording: "no reliable electrode-by-electrode LWPC-vs-LWPS difference beyond a shallow dorsal–ventral bias". Not a positive test of "intermixed". Repeat on raw high gamma (Run 2). |
| **§19 at the electrode level** (2026-10-06; [`n4_continuous_anatomy.md`](n4_continuous_anatomy.md#1910-19-with-electrodes-as-the-unit)) | Decision: electrodes as the unit in the main text, as in the pre-specified tests; participants as the unit in S-N4. Every §19 part now reports both, electrode level first. New: electrode-bootstrap intervals for the z slope, the overlap r, the shared-split reliabilities and the noise-corrected r; a valid electrode-level test for local similarity (shared trial noise included; 4 % false positives at α = 0.05 on realistic null data, where a position shuffle gives 13 %). `fig5_height.png` is now electrode level; the participant version is `fig5_height_participants.png`. Needs one rerun of `n4_section19_followups.py` for the electrode-level numbers. |
| **DLPFC runs** (2026-10-07/08; [`archive/dlpfc_results.md`](archive/dlpfc_results.md)) | Under consideration as the reported region; nothing switched yet. Replicates at the electrode level: F3 (4-cell sets; both adaptation clusters in the behavioral direction, no cross-effects), F4 (both adaptations decode only in low-proportion blocks), the overlap (r = 0.094, p = 0.0015, 275 electrodes / 19 participants; shared splits 0.121), its base-effect explanation, local similarity, and the A4 pattern. The parcel test is stronger (F = 2.65, p = 0.002). **Weaker or different:** the height gradient fails the participant-level rule (weighted p = 0.117), and distance from the midline replaces it (F = 19.1, p = 0.0001; z p = 0.86 with \|x\| in); the overlap fails with participants as the unit (p = 0.12); LWPS no longer tracks switch type more than congruency; congruency decodes pre-stimulus in A4. Anatomy rerun into its own folder on 10-08 with DLPFC-only §19 tables: same numbers. Anatomy is all-electrode only; the task-significant run has not been done yet. ⚠️ The all-lPFC anatomy folder still holds the DLPFC run (§1.7). |
| **Local similarity, shared splits** (2026-10-05; task-significant subset) | No power for the adaptation scores (reliabilities 0.04–0.14); positive control only for switch type. Does not support "intermixed". Within-participant reliabilities were strongly biased by the per-electrode split (LWPC 0.01 → 0.17, LWPS 0.00 → 0.14, congruency 0.25 → 0.39, switch 0.25 → 0.39); the overlap r was not (0.073 vs 0.076). |
| **Coding axes, subspace test and trajectories** (2026-10-15; [`coding_axes.md`](coding_axes.md) §10) | **They replace the A4 cross-decoding in F5**, as panels d (trajectories) and e (alignment over time); A4 moves to S5 (§1.4, F5). All lPFC (398 electrodes, 22 participants), the same set as a–c. Partly aligned: shared from 0.56 s, and 0.69 [0.57, 0.89] of the noise ceiling averaged over the reliable windows; θ₁ 63° raw, 0.74 [0.66, 0.93] of its ceiling, shared (p = 0.001) and not one code; each code essentially one pattern; the c–s plane holds 0.52 of the reproducible signal. `remove_mean` leaves it (0.67). No reliable code before 0.5 s, so nothing about early separation. "Largely distinct / separable" is withdrawn (§1.1). |
| **Quality-checked subject set** (2026-10-29; [`results_log.md`](results_log.md), 2026-10-29) | Not switched yet; the set may lose D0102 too. Rerun on `SUBJECT_SET=good`, which drops D0117 and D0144; D0130 joins but has no frontal electrodes. Every claim checked so far holds: F3 both adaptation clusters (n 152 / 19), and the congruency × switch-proportion cluster is gone; F5 overlap r 0.106, z slope −0.0087/mm p = 0.003 (participant-level p 0.033 / 0.043); coding axes alignment 0.72, θ₁ 0.75 of ceiling, RT matching still removes the codes. Weaker: parcel test p = 0.047 (was 0.010). n becomes 370 / 19 (overlap) and 371 / 20 (coding axes). F4 and four RT seeds pending. |
| **RT matching over five seeds** (2026-10-15; [`coding_axes.md`](coding_axes.md) §10.3) | Matching RT across the four cells removes the codes themselves (all lPFC: 1–6 reliable windows, ceilings 0.10–0.16), while random subsets of the same size keep them (9–12 windows, ceilings 0.22–0.28, alignment median 0.79). One main-text sentence with F5 d–e; the seeds table in S5. `rt_adjust` keeps the sharing (0.58), so regression and matching disagree: the regression-based checks on F3 and the overlap are now called "regression-based", not "full" (row above). Matching selects on the outcome, so it cannot tell response timing from a process that costs time; the response-locked run is the test (§1.7). |

### 1.3 Status at a glance

| Fig | Claim | Status | Next step |
|---|---|---|---|
| F1 | Both adaptations are present concurrently in behavior | ⬜ Figure done; numbers not in the docs. Confirm it was not made with the swapped block map (§1.4, F1). | Confirm the source script; write the Results paragraph |
| F2 | Coverage and signal validation | Needs the coverage table (S1) | Build the per-ROI, per-participant table |
| F3 | lPFC high gamma carries LWPC and LWPS in the behavioral direction | ⬜ Figure made (a, b); both adaptation clusters have the behavioral sign; numbers not in the docs. RT-adjusted check run 2026-10-05: both survive (§3.2 item 4). | Optional 0–0.5 s A6 rerun; unify the trace encoding; save the cluster p-values; collect the simple effects; write up |
| F4 | Both adaptations are decodable from distributed lPFC activity | ⬜ Done; results not in the docs. The cross-effect decoders show results too. | Report trial counts per decoder; write up, cross-effects included (supplement) |
| F5 | One intermixed population with a shallow height bias in the balance; partly aligned base-effect codes over it, tied to RT | Anatomy results final for all lPFC (N4 §17) and the subset (§18). Combined figure, participant-level tests and local similarity coded (N4 §19), not run. Coding axes (d–e) run 2026-10-15, RT matching with five seeds; the A4 cross-decoding moved to S5. | Check the all-lPFC folder survived (§1.7); run `n4_section19_followups.py` on both anatomy runs; the response-locked coding-axes run, matched-subset cell counts, occipital and the controls figure (§1.7) |

### 1.4 Main-text figures

#### F1 — Task, manipulation, behavior (N1)

| Panel | Content |
|---|---|
| a | Paradigm |
| b | The 2 × 2 block-proportion design. Blocks: A 75 % incongruent / 25 % switch, B 75 / 75, C 25 / 25, D 25 / 75, fully crossed. |
| c | RT: the congruency effect by incongruent proportion (LWPC), the switch cost by switch proportion (LWPS) |
| d | Error rate, the same layout |

**The point:** both adaptations are present in the same participants and the
same sessions. The absent behavioral cross-effects go in the text as scope, and
in S4.

**Numbers so far** (a quick check from `combinedData.csv`, correct trials, 23
participants, with the corrected block map;
[`archive/a6_brain_behavior.md`](archive/a6_brain_behavior.md) §1.1): LWPC 123 ms (SD 147),
positive in 20 of 23, t(22) = 4.0, p = 0.0006; LWPS 97 ms, positive in 20 of 23,
t(22) = 4.5, p = 0.0002. These are not the paper's behavioral model.

⚠️ **Check the source of F1 first.** Until 2026-09-27 the `blockType` map
swapped blocks A and D. That turned "LWPC" into a congruency × switch-proportion
contrast (mean 46 ms instead of 123 ms). `erin_linear_mixed_effects_model.py`,
which the concurrent-regulation plan names as the N1 source, carried the swap
and has no congruency × proportion term. Confirm which script produced the
reported F1 numbers, and remake F1 if it used the old map.

#### F2 — Coverage and signal validation

| Panel | Content |
|---|---|
| a | All electrodes on the MNI surface, coloured by ROI |
| b | Per-electrode high-gamma traces for one example participant, task-responsive electrodes outlined |
| c | Example spectrogram (multitaper): D0057 RAI7, all correct trials. Labelled white matter, not lPFC; the in-ROI alternative is D0094 LFPM12. Made by `dcc_scripts/spec/plot_example_spectrogram_dcc.py` and saved to `dcc_scripts/spec/figs/` (see analysis_guide §5) |

Cite the per-ROI, per-participant coverage table (S1) here, with the inclusion
threshold. It answers "why only lPFC?". The counts in the old figure plan are
stale.

#### F3 — Adaptation effects in lPFC high gamma (N2) ⬜

*Layout as made on 2026-10-01: a brain and one 2 × 2 grid of traces.*

| Panel | Content | Data |
|---|---|---|
| a | Task-responsive lPFC electrodes on the surface, with electrode and participant counts | `sig` electrodes, lPFC |
| b | High-gamma traces in a 2 × 2 grid. Rows: the condition effect (switch cost; congruency effect). Columns: the proportion manipulation (switch proportion; incongruent proportion). Each subplot shows its four cell means. The diagonal holds the two adaptation effects (LWPS top left, LWPC bottom right), each with its interaction cluster. The off-diagonal holds the two cross-effects, as scope. | The windowed-ANOVA run on the block-balanced sets: `stimulus_lwps_block_balanced_conditions` (top row) and `stimulus_lwpc_block_balanced_conditions` (bottom row); the `_2way_` figures and `anova_F_traces/*.npz`. **[Confirm the figure came from these two sets.]** |

**One letter for the grid, not four.** The four subplots are one 2 × 2 design,
and the grid is read as a whole: a cluster on each diagonal subplot, none off
it. Lettering them b–e reads as four separate results. In the text,
name a subplot by its row and column ("Fig. 3b, switch cost by switch
proportion"). If the journal wants a letter on every axis, use b–e in reading
order.

**What the old panels became.** Old b and c are the diagonal of b. Old d (the
N2 difference waves) moves to the supplement as S2d: the bars in b are split by
sign, so they already give each interaction's direction. The simple effects go
in the Results text.

**What the bars are.** They are not the N2 direction tests. They are the
significant clusters of the windowed ANOVA's two-way interaction term
(`run_windowed_anova_cluster_correction`, drawn by
`plot_2way_interaction_for_roi`), split wherever the interaction's signed
contrast changes sign. Blue marks a negative contrast.
`_signed_contrast_per_window` orders factor levels alphabetically, so its
contrast is high − low proportion. A negative value means the condition effect
is smaller in high-proportion blocks, which is the behavioral direction. Both
bars are blue, so both adaptation effects point the predicted way. Confirm with
`neg_window_mask` in the `anova_F_traces` npz. The traces agree by eye: in both
diagonal subplots, the gap between the two conditions is wider in the
low-proportion blocks.

**Before the figure is final:**

1. **One encoding in all four subplots.** At present the diagonal colours by
   proportion and dashes the harder condition. The off-diagonal colours by
   condition and dashes the 75 % blocks, and its blue means switch in one
   subplot and congruent in the other. Use colour for the proportion block
   (light 25 %, dark 75 %) and line style for the condition (solid repeat or
   congruent, dashed switch or incongruent) everywhere. Then in every subplot
   the effect is the gap between a colour's two lines, and adaptation is that
   gap narrowing from light to dark. The off-diagonal style comes from the
   fallback branch at `src/analysis/power/plots.py:902-904`.
2. **Row titles that do not claim a null.** "Modulated by demands on
   flexibility but not stability" asserts that the cross-effects are absent.
   A missing cluster does not show that, and the framing rule (§1.1) keeps the
   cross-effects as scope. Label the rows "Switch cost" and "Congruency effect"
   and the columns "Switch proportion" and "Incongruent proportion"; the claim
   goes in the caption title. A "but not" claim would need a direct test of
   each matched effect against its crossed one. In the block-balanced design
   both reduce to block A against block D: LWPS − cross-effect = switch cost
   in A − switch cost in D, and LWPC − cross-effect = congruency effect in D −
   congruency effect in A.
3. **Shared axes and aligned subplots.** The top-right axis now sits lower than
   the top-left one. Use one legend per column instead of four.
4. **The bar colour** encodes sign, and the same blue is a trace colour. Draw
   the bars black and give the sign in the caption, or keep blue and say what
   it means.
5. **Panel a:** say whether right-hemisphere electrodes are mirrored onto the
   left hemisphere.

**To report with it** ([`archive/n2_direction_tests.md`](archive/n2_direction_tests.md) §7–§8):

- `n_electrodes` and `n_subjects` together, from the run's `ch_names`. If this
  is the same task-responsive set as S5 and S-BB, expect 171 electrodes from
  21 participants.
- Each cluster's window and p. The ANOVA computes a p per cluster
  (`sig_clusters_with_sign`) but does not save it: `power_traces_dcc.py`
  writes only the masks to `anova_F_traces/*.npz`, and the interaction npz gets
  an empty `cluster_p_values`. Save it, and raise `N_PERM` above the default
  500 (which floors p at ~0.002) for a reported p.
- Each simple effect's sign and significance (the N2 tests). By eye, in both
  diagonal subplots the easier condition in the low-proportion blocks (repeat
  in 25 %-switch blocks, congruent in 25 %-incongruent blocks) sits lowest late
  in the trial, and the two high-proportion traces nearly meet. If the
  simple-effect tests agree, say so: the effect is present in low-proportion
  blocks and smaller in high-proportion blocks.
- The N2 tests run on the 4-cell sets, the figure's ANOVA on the 8-cell
  block-balanced sets. Say so, or recompute the simple effects from the
  block-balanced `_evoked.npz` files so that both come from the same cells.
- The per-participant direction tally and a leave-one-participant-out sweep.
  Neither is implemented on either path; both can be rebuilt from the saved
  `_evoked.npz` files.
- Bar starts are not onset estimates: a cluster test does not localize in time
  (Sassenhagen & Draschkow, 2019). Do not write that LWPC began at 0.25 s and
  LWPS at 0.45 s; an ordering claim belongs to A5 (Timing, below).
- Both clusters run to the end of the epoch, past the median RT (1.19 s). A
  matching sign is not independent evidence on its own: if high gamma tracks
  RT within cells, the neural difference of differences inherits behavior's
  sign. **The check is coded (2026-10-02):** `sbb.group_adaptation_rt_check`
  takes the A6 electrode scores with and without the RT-linked part of high
  gamma (`rt_adjust_hg`, §2.8) and tests the mean LWPC and LWPS with
  participants as the unit (t-test, sign-flip, a mixed model with a participant
  random intercept), plus the share retained after adjustment. On the existing
  A6 run:

  ```bash
  python dcc_scripts/stats/f3_rt_adjusted_check.py \
      --electrodes <A6 run>/participant_electrode_scores.csv
  ```

  New A6 runs write `group_adaptation_rt_check.csv` and block (0) of
  `summary.txt` themselves. Rerun A6 with `WINDOW_TMAX=0.5` for a window before
  most responses. Reading: adjusted means still positive → F3's direction is
  not RT coupling alone; adjusted means near zero → the window-mean adaptation
  goes with the HG–RT coupling, which the adjustment removes together with any
  adaptation expressed through it (§2.8). On planted data an RT-only
  "adaptation" keeps −5 % to 25 % of its raw size and a real one about 100 %.
  It is a window-mean check on the task-significant set, not a test of the
  time-resolved clusters. **Result (2026-10-05, N4 §19.8):** LWPC keeps 72 %
  (adjusted mean d = 0.080, p = 0.007, 16/21 participants positive), LWPS 77 %
  (0.122, p = 0.007, 15/21). RT coupling carries about a quarter of each; the
  rest is not RT coupling.

Main-effect traces (incongruent vs congruent, switch vs repeat) go to S2.

**What would change it:** a direction opposite to behavior. That stops
everything downstream until the epoch metadata are re-read.

#### F4 — Decoding the two adaptations (N3) ⬜

| Panel | Content |
|---|---|
| a | LWPC: congruency decoded within 25 %- and within 75 %-incongruent blocks, each against its refit shuffle null, and their difference |
| b | LWPS: switch type decoded within 25 %- and within 75 %-switch blocks, the same layout |

Use the `_block_balanced` condition sets
([`decoding.md` › Decoding job](decoding.md#decoding-job) §2.1), so a tonic block
difference cannot enter the contrast.

**To report with it** (concurrent-regulation plan §3):

- Trial counts per class for each decoder. If the LWPC and LWPS decoders differ
  in n, either subsample to the common minimum or say that their accuracies are
  not compared.
- Pre-stimulus windows as the artifact meter: congruency cannot be decodable
  before the stimulus.
- The samples are CV repeats and bootstraps of one pseudopopulation, not
  participants. The leave-one-subject-out run (`submit_loo_decoding_dcc.sh`)
  checks that no participant carries a result.

**Layout:** a trellis with shared axes and one legend reads as one panel.

**Dropped:** the block-transfer panel (old F4c). The cross-proportion transfer
is shelved: the within-block ceiling sits near chance with ~20 rare-class trials
per participant per block, and a drop in transfer is confounded with LWPC itself.

#### F5 — How the two adaptations are organized across lPFC (N4, with A4)

All lPFC (398 electrodes, 22 participants) is the primary set, as specified
before analysis. The task-significant set is reported in full in S-N4 (N4 §18).
Data and status per panel: §16.7.3 and §17.4 of
[`n4_continuous_anatomy.md`](n4_continuous_anatomy.md).

*Revised 2026-10-02 after the advisor meeting.* The overlap scatter and the
height gradient go in one figure, the matched-vs-crossed bars leave it, and the
congruency ↔ switch cross-decoding joins it. (The 2026-10-01 version had two
panels: the overlap at both levels, and the bars. Its code still runs:
`fig5.png`.)

*Revised 2026-10-16 after the coding-axes runs
([`coding_axes.md`](coding_axes.md) §10).* The coding axes replace the A4
cross-decoding as the base-effect panels: d is the trajectory plane, e the
alignment over time, and A4 moves to S5. The subspace plan (§9) left "join or
replace" to the advisors. Replace, because:

- **Same electrodes as a–c.** The coding axes use all lPFC (398 electrodes,
  22 participants); A4 uses the 171 task-responsive electrodes.
- **Inference across participants.** They have a participant bootstrap and a
  split-half noise ceiling. A4 is one pseudopopulation with no estimate across
  participants, which [`decoding.md` › A4 §13.8.4](decoding.md#138-results-2026-10-01)
  lists as needed for a main-text claim.
- **The same maps.** The axes are the per-electrode congruency and switch-type
  effects that F5 already scores, so d–e are the population view of the
  congruency–switch r = 0.23. That is how the subspace plan (§1) says to
  present them.
- **Nothing claimable is lost.** A4's one extra is early decoding with no
  transfer, and "no transfer early" is a null the plan already says not to
  claim.

| Panel | Shows | Key numbers | Data / code | Status |
|---|---|---|---|---|
| a | **Where the height bands are:** the rendered brain (`fig5_height_brain.png`, white margins trimmed): electrodes by tertile, each tertile's centroid per hemisphere larger and darker, and the two cuts drawn (N4 §19.4). Revised 2026-10-10: the brain replaces the MNI y-vs-z projection, which is now only the fallback when no render exists | tertile cuts (mm); centroid positions | `sfa.plot_height_bands_on_brain` → `fig5_height_brain.png`, `fig5_height_brain_centroids.csv`; `figure5_height` reuses an existing render in its `out_dir` | Coded; render exists for all lPFC |
| b | **The overlap, and the gradient across it:** LWPC against LWPS, coloured by tertile, with the identity line, the pre-specified separate-half r and the three tertile centroids; beside it, the centroids enlarged with their 95 % electrode-bootstrap ellipses, framed by the same dashed outline as their box in the scatter and tied to it by an arrow (the old panels b and c merged, 2026-10-10; arrow in place of connector lines, 2026-10-15). Dorsal sits above the identity line (leaning LWPS), ventral near it. | r = 0.10, p = 0.0001 (397 electrodes, 21 participants); centroids and balance CIs in `fig5_height_centroids.csv` | `fig5_height_points.csv`, `fig5_height_centroids.csv`; r from the segregation run's `correlation.json` | Coded; preview made 2026-10-10 |
| c | **The gradient in the test's units:** every electrode's LWPC − LWPS against its MNI z, with participant, responsiveness and MNI x and y removed (component plus residual), and the coordinate test's z slope as the line; a straight line through these points has exactly the test's slope. The tertile means ± SEM are no longer drawn (2026-10-10); they stay in `fig5_height_balance.csv` | z slope −0.0077 SD/mm, 95 % CI [−0.0124, −0.0032], p = 0.0074; participant-level p and random-slope p in S-N4 (`fig5_height_participants.png`) | `sfa.height_partial_residuals` → `fig5_height_partials.csv`; `section19.json` → `slope_by_electrode` | Coded; preview made 2026-10-10 |
| d | **Two partly aligned codes, as a picture:** held-out trajectories of the four centred congruency × switch-type cells (each the equal-weight mean of its four proportion blocks) in the plane of the congruency axis (x) and the switch axis beyond it (y); axes fit on the other half over 0–1.5 s, congruency first; x(t) and y(t) beneath, with participant-bootstrap CIs. Revised 2026-10-16: replaces the A4 cross-decoding (now S5) | plane signal fraction 0.52 [0.40, 0.63]; cos(c, s) 0.38; at 1.0 s switch moves along x by 0.96 against congruency's 1.60 (~60 %); 389 electrodes / 21 participants with every cell in each half | `trajectories_0.0-1.5s.png`, `trajectories.csv`, `trajectory_summary.json` in the all-lPFC main run's folder (`all_dlpfc-lpfc`, [`coding_axes.md`](coding_axes.md) §10.1) | Run 2026-10-15; the job's figure is a preview, to redraw in F5's style |
| e | **When, and how much, the two codes align:** per window, the cross cosine (congruency axis from one half against switch axis from the other) against the ceiling, with the shuffle-null band, the shared and not-one-code bars, and unreliable windows greyed; the alignment (cross / ceiling) with its CI beneath. New 2026-10-16 | shared 0.56–1.38 s; cross 0.27 against ceiling 0.37, alignment 0.69 [0.57, 0.89]. In the text, not a panel: θ₁ 0.45 (63°) against its ceiling 0.61, 0.74 [0.66, 0.93] of it, shared (p = 0.001) and not one code | `coding_axis_cosines.png`/`.csv`, `summary.json`, `subspace_summary.json` in the same folder | Run 2026-10-15; same |

Optional, beside b: the congruency-against-switch scatter (r = 0.23) with the
same colouring, as the anatomical partner of d–e (both are about the base
effects).

**Why the two anatomy results fit one scatter.** On LWPC (x) against LWPS (y)
they lie along perpendicular directions. The overlap is spread along the
identity line; the gradient is a shift across it, because LWPC − LWPS is each
point's signed distance from the line. Colour by height shows both, and the
centroids (b, zoomed) make a 2 %-of-variance shift visible where 397 coloured dots
cannot. The separating line in score space is the identity line; the
dorsal/ventral cuts are drawn on the anatomy (a), where they mean something.
The figure's choices are argued in §19.4 of the N4 doc.

**What the bars became.** "Each adaptation tracks its own base effect more than
the other" (matched − crossed r = 0.09, p < 0.001) is one Results sentence; the
bars move to S-N4 (`fig5.png` b). The advisors found them confusing and not
necessary for the story.

**Panels d–e (coding axes): what they can carry** (2026-10-16;
[`coding_axes.md`](coding_axes.md) §10.7–10.8).

- **Their level differs.** d–e are about the base effects, a–c about
  adaptation. One caption sentence says so; under the characterization framing
  that is the same population described at two levels.
- **Not independent of the anatomy.** The axes are the same per-electrode
  effects as the congruency–switch r. Present d–e as the population view of
  them, agreeing with it (subspace plan §1).
- **The claim is "partly aligned".** Quote the raw value with its ceiling,
  then the ratio: cross 0.27 against 0.37; θ₁ 63° (cosine 0.45) against 0.61.
  The raw angles alone read as nearly orthogonal; the ratio (0.69–0.74) is the
  noise-corrected answer. Each code is essentially one pattern (dimension 1
  carries 16–21 % of the held-out variance, dimensions 2–3 about 1 % each), and
  θ₂ fails its reliability check. So say "two partly aligned patterns", not
  "one shared direction on top of separate ones". Neither orthogonal nor one
  code.
- **Not a common shift.** `remove_mean` leaves the alignment (0.67; θ₁ 0.69
  against 0.72 at k = 1) and the plane fraction (0.54). It subtracts each
  trial's mean across a participant's electrodes, so it does not rule out a
  gain on the evoked pattern (the uncentred trajectories load on it).
- **Nothing before 0.5 s.** No window before 0.50 s has a reliable
  mean-difference code, and axes from 0.1–0.5 s carry ≈1 % of the signal. Do
  not claim "separate early" from d–e. A4's early decoding stays in S5, and its
  "no transfer early" is a null.
- **The plane holds about half.** Its signal fraction is 0.52 [0.40, 0.63].
  Say so in the caption, so d is not read as all of the condition-dependent
  activity.
- **RT goes in the main text, in one sentence.** Matching RT across the four
  cells removes the codes in all five seeds, while random subsets of the same
  size keep them (§1.2, last row). d–e show exactly these codes, so leaving the
  result to the supplement would mislead. Say "tied to RT", not
  "response-related": matching keeps fast incongruent and switch trials and
  slow congruent and repeat ones, so it selects on the outcome and would also
  remove a process that produces the slowing. Say too that `rt_adjust` keeps
  the sharing (0.58). The response-locked run decides the wording (§1.7).
- **Not lPFC-specific, yet.** The occipital run has not been done, and A4's
  occipital electrodes transferred too. Make no regional claim.

**A4 cross-decoding (now S5), before it is reported.**

- The positive test is the time course: the share of each ceiling that
  transfers rises from about 0 early to 26–47 % late (a window × within-vs-cross
  interaction). Do not claim "no transfer early", which is a null.
- RT: matching RTs cuts the transfer relative to its random control (43 % vs
  70 %, 12 % vs 39 %). Needs A4's own seeds before it is a claim. The coding
  axes went further, and theirs is the main-text RT result: matching removes
  the codes, not only their shared part (§1.2, last row).
- Occipital transfers too, later (+1.0 s on). Read as: the late shared
  component is not lPFC-specific, consistent with a general slowing or response
  signal. What lPFC should own is early separable codes for both variables and
  the adaptations themselves. Check whether occipital decodes switch type early
  at all (congruency may be partly visual), and, if coverage allows, run the F3
  and F4 adaptation tests in occipital.
- Still to run (S5 list): seeds for the baseline, `rt` and `random`; lPFC
  subsampled to occipital's 54 electrodes; post-stimulus-only kept shares; the
  task positive controls.

**Design notes.**

- Panel b plots the scores the test correlates (responsiveness out,
  participant-centred, each score's mean added back, on delta's pooled scale),
  not `joint_scatter.png`. The job prints the z slope of the plotted balance
  next to the coordinate test's as a check that b–d and the test agree.
- Height tertiles use the Wong (2011) colour-blind-safe blue, bluish green and
  reddish purple, distinct hues so neighbouring bands are easy to tell apart;
  the blue sits near the blue of d–e (incongruent cells, cross cosine).
- No "electrodes driving the z effect": at single-electrode reliability ~0.3
  the most influential electrodes are partly selected on noise. The centroids
  carry the gradient.
- Brain maps of the scores appear only as coverage or illustration.
  Single-electrode reliability is ~0.3, so a map cannot carry a claim.

**Placement of each result** (supersedes the 2026-10-01 table and §17.4 of the
N4 doc):

| Result | Where |
|---|---|
| LWPC and LWPS share electrodes; no centroid separation | Main text, F5b, with the electrode-bootstrap CI; the participant-level r in S-N4 |
| Locally intermixed (local similarity, N4 §19.3) | Main text, one sentence at the electrode level (the balance's near-range excess against the single scores'); curves in S-N4, with the participant-level version. Only with the positive control beside it. |
| Height gradient in the balance | F5a, c, d, with the electrode-bootstrap CI; the participant-level and random-slope p in S-N4; the parcel test as one sentence. Omnibus only, never a named parcel. |
| Participant-level versions of the above (N4 §19.1–19.3) | S-N4, one paragraph (§3.5), for a reviewer who asks how far the results generalise across participants |
| Congruency and switch share electrodes | Main text sentence; optional scatter beside F5b |
| The LWPC–LWPS overlap follows the base effects: r 0.097 → 0.028 (p = 0.23) with each half's congruency and switch effects partialled out, while nonlinear responsiveness (0.094), MNI coordinates (0.100) and RT coupling (0.082) leave it | **Main text, one Results sentence, no panel** (decided 2026-10-30): it is the transition from F5 to F6, the reason to study the congruency and switch codes themselves. The draft dot-plot panel (`overlap_controls.png`, `dcc_scripts/stats/plot_overlap_controls.py`) was dropped as hard to read for one number's drop. The controls table (`overlap_controls.csv`) goes in S-N4. |
| Congruency and switch-type codes partly aligned (coding axes: alignment 0.69, θ₁ 0.74 of the ceiling, shared from 0.56 s, not one code); not a common shift | Main text, F5 d–e; θ₁ and the alignment index in the text (2026-10-16) |
| The codes go with RT matching (five seeds, against random subsets of the same size) | Main text, one sentence beside d–e; the seeds table in S5 |
| Coding-axes `rt_adjust`, sig lPFC, DLPFC, subspace dimensions, early-vs-late-axis and uncentred trajectories | S5 |
| A4 cross-decoding: early decoding, late partial transfer | S5 and one Discussion sentence (was F5e) |
| Each adaptation tracks its own base effect more than the other (Test 1) | One Results sentence; bars in S-N4 |
| Base-effect balance by parcel (label r = 0.73) | S-N4; descriptive |
| Dorsomedial vs ventrolateral; carried by LWPC | S-N4, exploratory |
| Inheritance (Test 2) | S-N4 only |
| Leave-one-participant-out range of the z slope | S-N4 |
| Task-responsive subset, with main effects (N4 §18) | One sentence at the end of §3.4; in full in S-N4 (§3.5) |

**What would change it.**

- The z slope's participant-level p (weighted sign-flip) or the random-slope p
  above 0.05: a few participants carry the gradient. Keep it as one Results
  sentence and S-N4, and drop panels a, c and d's claim to a gradient (b stays).
- Local similarity: the balance rises at short range → "patchy", not
  "intermixed"; say "overlapping". The single scores flat as well → no power;
  say "overlapping" and report the null with its control.
- The response-locked coding-axes run (§1.7). Codes that largely vanish when
  trials are aligned to the response point to response timing: d–e stay as the
  description, and the text says the aligned patterns are tied to the response.
  Codes that persist before the response let "tied to RT" become "present
  before the response".
- The matched-subset cell counts show thin block × condition cells → part of
  the matching loss is the block weighting ([`coding_axes.md`](coding_axes.md)
  §10.7, reason 3); say so next to the RT sentence.
- Occipital aligns like lPFC → say the alignment is not lPFC-specific (expected
  from A4).

**Open for the advisor:** all lPFC as the primary set; lPFC-only scope; d–e
replacing A4 in F5 (recommended above); whether the late codes are called
"tied to RT" now or after the response-locked run. The gradient's weight is
settled: it stays in F5.

#### Timing (A5): fold in or drop

A panel (F3c) only if the LWPC/LWPS onset ordering is significant, with the
latency–amplitude guard. No timing result is written up in the docs; a null
folds it away.

### 1.5 Supplement

Numbers kept from the earlier plans so the cross-references in other docs still
work. Renumber at submission.

| S | Content | Status | Text |
|---|---|---|---|
| S1 | Per-ROI, per-participant coverage table with the inclusion threshold | To build | – |
| S2 | Main effects (congruency, switch type) in lPFC high gamma: traces and decoding | ⬜ Not in the docs | – |
| S2b | Main-effect electrodes on the brain (one pre-specified method), other methods as robustness | Not run | – |
| S2c | LWPC and LWPS traces within congruency, switch and both groups, selected on half A and tested on half B, with the group × effect-type test | Not run | – |
| S2d | N2 direction tests (old F3d): for LWPC and LWPS, each simple effect and the difference waves, each with its own cluster bar | Implemented; results not collected | §2.3 |
| S3 | Low-frequency bands, rerun with a ≥ 1 s baseline that predates the block context | Not run. Do not use the current low-band results: the 0.5 s pre-stimulus baseline is 2–4 cycles at theta and may contain the block-level effect. | – |
| S4 | Absent behavioral cross-effects, as scope (the neural ones are F3b's off-diagonal) | – | One sentence in Results |
| S5 | Base-effect geometry (revised 2026-10-16). The coding-axes controls: `remove_mean`, `rt_adjust`, the RT-matched vs random seeds table ([`coding_axes.md`](coding_axes.md) §10.3), sig lPFC, DLPFC, the subspace dimensions (`subspace_test.png`), the early-vs-late-axis and uncentred trajectories. The A4 cross-decoding, no longer in F5: the unselected lPFC transfer with its ceilings, `remove_mean`, RT-matched vs random, occipital. | Coding axes run 2026-10-15, RT with five seeds; occipital, the controls figure, matched-subset cell counts and the response-locked run still to do. A4 run 2026-10-01; its seeds, the electrode-matched region comparison, the positive controls, `mean_only` and response-locked runs still to do. | §2.6–2.7, §3.4, §3.6 |
| S5b | LWPC/LWPS decoding cross-effects: congruency decoded within switch-proportion blocks, switch type within incongruent-proportion blocks. They show results, so F4 is not a clean 2 × 2; describe them. | Run; not in the docs | – |
| S6 | Haufe-transformed decoder patterns, as convergent evidence | Optional; not run | – |
| S7 | Per-participant high-gamma traces; demographics, electrode counts, exclusions | To build | – |
| S8 | Cross-decoding control table for every transfer reported | The A4 block is filled in ([`decoding.md` › A4 §13.7](decoding.md#137-what-to-report-and-where-things-stand)); pseudo-trial counts missing | – |
| S10 | Per-trial-baseline robustness rerun of the power traces; direct block comparisons | Not run | – |
| S-N4 | Anatomy in full: the task-significant set; the matched-vs-crossed bars (the 2026-10-01 F5b, `fig5.png` b); the overlap-controls table (`overlap_controls.csv`; in the text as one sentence, 2026-10-30); the two balances by parcel; the four scores by distance from the midline and by height; per-parcel bars, coverage, leave-one-out tables; both coordinate tables and the hemisphere fits; the height vs midline models; Test 2 with the reliability and bootstrap; map similarity; **§19 of the N4 doc:** per-participant z slopes and their leave-one-out range, the mixed models, the per-participant overlap r, the local-similarity curves | All-lPFC parts ready; the parcel and band panels have data, not plots. The task-significant set is complete with main effects (2026-10-01, N4 §18). §19 coded 2026-10-02, not run. | §3.5 |
| S-BB | Brain–behavior across participants: RT-adjusted (primary) and raw correlations, reliabilities, ceiling, power | Run 2026-09-30; text final | §2.8, §3.7, §5.3 |

### 1.6 Left out of the paper

| Result | Why |
|---|---|
| Weighted medoids (`score_centers.csv`) | Null on every axis; 6 of 25 groups have both medoids on the same contact; the two centre definitions disagree in sign on z |
| Noise-corrected LWPC–LWPS ratio (1.03 electrode, 3.38 parcel) | Not estimable at these reliabilities |
| `joint_scatter.png` correlations (pooled 0.32, within-participant 0.22) | Full-data correlations, not the pre-specified test |
| A4 main-effect groups (`both`, `*_only`) | Opposite to the shared-code prediction, pre-stimulus windows, groups change with each run's selection trials |
| A4 with RT matching and `remove_mean` together | Uninterpretable: the congruency ceiling is gone, in the random control too |
| Cross-proportion (block) transfer | Shelved: no within-block ceiling, and confounded with LWPC itself |
| A6 positive-electrode summary (r ≈ 0.53–0.56, p ≈ 0.07) | Post hoc, 11–12 participants, at or above its own ceiling, selects on the sign it averages |
| A6 mean \|d\| joint regression; level-2 counts; level-3 slopes | Suppression from shared noise; uncorrected and coverage-driven; the slopes measure the high gamma–RT link |
| "Correlated at the noise ceiling"; "LWPC dominance increases ventrally"; "the tilt survives the main effects" | Withdrawn or not supported; see §16.6.7 of the N4 doc for the wording to use instead |
| Coding axes: θ₂, θ₃ and the k > 1 normalized values as headline numbers | θ₂ fails its reliability check; the ceiling normalization is a heuristic above k = 1. Quote θ₁ raw, with its ceiling ([`coding_axes.md`](coding_axes.md) §9, §10.4) |
| "Separate early", or "orthogonal", from the coding axes | No reliable mean-difference code before 0.5 s; every angle is shared or unmeasured |
| Trajectories under the RT-matched and random subsets | A quarter to three quarters of the electrodes drop out; CIs as wide as ±6 |
| What is left after RT matching, read as "separate" | Ceilings about half the random subsets'; θ₁ shared in 1 of 4 seeds. No power, not evidence |
| The morning's random-subset alignment (0.36) | The seed-0 draw; seeds 1–4 give 0.63–0.88 |

### 1.7 Before submission

**F5 and S-N4** (N4 §17.4):

- [ ] **The all-lPFC anatomy folder was overwritten again, by the DLPFC run**
      (2026-10-08). `anatomy_a1_lpfc_window_0.0to1.5s_sig/continuous/` (and
      `…_all/`) now hold DLPFC results (277 electrodes), and commit 3461b20
      committed the DLPFC `summary.txt` and `summary_section19.txt` there; the
      lPFC versions are at `3461b20^`. DLPFC has since been rerun into
      `anatomy_a1_dlpfc_window_0.0to1.5s_all/` (same numbers). Still to do:
      rerun lPFC with `ROI=lpfc` and diff against `3461b20^`
      ([`archive/dlpfc_results.md`](archive/dlpfc_results.md) §8.1).
- [ ] **No task-significant DLPFC anatomy yet.** The DLPFC `_sig` anatomy
      folder is identical to `_all`: `ELECTRODES` only names the folder, and
      the scores default to the `all_dlpfc` segregation run. Pass the
      `sig_dlpfc` tables ([`archive/dlpfc_results.md`](archive/dlpfc_results.md) §8.1, step 2).
- [ ] **Check that the all-lPFC anatomy folder survived.** The task-significant
      rerun wrote to `anatomy_a1_lpfc_window_0.0to1.5s_sig/`, the all-lPFC
      folder (its `score_anatomy.json` → `maps`). If no copy was made first,
      the matched-vs-crossed `delta_tracking.csv` and the S-N4 tables are
      gone; rerun the anatomy job on the all-lPFC `_main_effects` segregation
      run to get them back (N4 §18.1). That rerun also draws the combined F5
      and everything in N4 §19. Then copy both folders to names that say which
      set they hold.
- [x] Rerun the task-significant set with main effects; report it in full
      (2026-10-01; N4 §18, text in §3.4 and §3.5).
- [ ] Confirm the subset's segregation run name, and that its
      `correlation_main_effects.json` gives congruency–switch *r* = 0.167 (N4
      §18.3 recomputed it from `per_split.csv`).
- [x] Run `dcc_scripts/stats/n4_section19_followups.py` on the all-lPFC run
      (2026-10-05; N4 §19.8): participant-level z slope and overlap r in §3.4.
- [ ] Rerun it with `--long-df <segregation run>/long_df.csv` (shared splits;
      the first local-similarity numbers are not usable, N4 §19.3) and
      `--rt-coupling` (§19.7); replace the within-participant reliabilities in
      §3.4 with the shared-split ones. Then the task-significant run.
- [ ] Rerun `n4_section19_followups.py`, all sections, on the all-lPFC run with
      the raw and the RT-adjusted `--long-df`, for the electrode-level numbers
      (2026-10-06; [`n4_continuous_anatomy.md`](n4_continuous_anatomy.md#1910-19-with-electrodes-as-the-unit)
      §5); fill the **[run]** brackets in §3.4 and the Fig. 5 caption.
- [ ] Run the segregation job with `RT_ADJUST_HG=1` (N4 §18.10) and the
      anatomy job on it: the regression-based RT control for the overlap and
      the gradient.
- [ ] Advisors: d–e (coding axes) replace A4 in F5, A4 to S5 (§1.4, F5).
- [ ] **Response-locked coding-axes run.** `EPOCHS_ROOT_FILE=Response_-1.0to1.5sec_…`
      (the file [`decoding.md`](decoding.md) §13.2 names; check it exists on
      the DCC), with `WINDOWS_TMIN`/`WINDOWS_TMAX` and `TRAJ_AXES` set in
      response time, then the same with `RT_CONTROL=match`. The figures' x
      labels say "from stimulus onset" (`coding_axes_dcc.py`); fix them first.
- [ ] Trial counts per participant × block × condition in the matched subsets
      ([`coding_axes.md`](coding_axes.md) §10.7, reason 3).
- [ ] Occipital coding axes (`ROIS=occ`) and `plot_coding_axes_controls.py`.
- [ ] Optional: rerun the sig lPFC seed-0 `rt_match10`/`rt_random10` with the
      current code, for their subspace outputs.
- [ ] Draw d–e in F5's style from `trajectories.csv` and
      `coding_axis_cosines.csv`.
- [ ] Plot the S-N4 panels (the bars, the balances by parcel, the bands).
      *The bars are `fig5.png` b; the anatomy job already draws them.*
- [ ] Leave-one-participant-out on the pre-specified LWPC–LWPS correlation, and
      its p from 10,000 permutations.
- [ ] Advisor decisions: primary set and scope; d–e in place of A4; "tied to
      RT" now or after the response-locked run. *The gradient's weight was
      decided on 2026-10-02: it stays in F5 with the scatter.*

**F1–F4:**

- [ ] F1: confirm the behavioral source script uses the corrected block map.
- [ ] F2: build the coverage table (S1).
- [ ] F3: run `dcc_scripts/stats/f3_rt_adjusted_check.py` on the A6 run's
      `participant_electrode_scores.csv`, and rerun A6 with `WINDOW_TMAX=0.5`
      (§1.4, F3).
- [ ] F3: one trace encoding in all four subplots and neutral row labels
      (§1.4, F3); save the ANOVA cluster p-values and raise `N_PERM`; collect
      the simple effects; add the per-participant tally and
      leave-one-participant-out.
- [ ] F4: trial counts per class for each decoder; check pre-stimulus windows.

**S5** ([`decoding.md` › A4 §13.8.4](decoding.md#138-results-2026-10-01)):

- [ ] Seeds for the baseline, `rt` and `random`; recompute `kept` over
      post-stimulus windows.
- [ ] lPFC subsampled to occipital's 54 electrodes.
- [ ] Task positive controls; `mean_only`; response-locked.
- [ ] Pseudo-trial counts per cell from each run.

**Everywhere:**

- [ ] Fill in the preprocessing paragraph (§2.1) and check it describes the
      epochs file every run used.
- [ ] Archive the git commit, submission command and Slurm log with each run.

---

## Subspace trajectory plan

*A state-space figure for the base effects, consistent with the anatomy and
the A4 cross-decoding*

**Status:** plan, 2026-10-13. §3.1-3.3 (coding axes, cosine, null, ceiling,
bootstrap, `remove_mean`, RT and region controls), the subspace test (§3.4)
and the trajectories (§4, with the early-vs-late variant) built 2026-10-15, in
one job (§8; runbook [`coding_axes.md`](coding_axes.md); the math worked
through in [`walkthroughs/subspace_math_walkthrough.md`](walkthroughs/subspace_math_walkthrough.md)).
§3.1-3.3 ran on real data on 2026-10-15 ([`coding_axes.md`](coding_axes.md)
§10); §3.4 and §4 were added after that run and have not run on real data.
§6 (block-split separations) built 2026-10-16 in the same job, not yet run on
real data. Not built: the lPFC-subsampled control and §5. The single-window map-level
cosine, `map_reliability(method='cosine')` (2026-10-14), is described in
[`coding_axes.md`](coding_axes.md#14-before-the-coding-axes-the-map-level-cosine-2026-10-14) §14. Companion to F5 in
[`paper_draft.md`](paper_draft.md) and the A4 results in
[`decoding.md` › A4 §13.8](decoding.md#138-results-2026-10-01).

Updates:

- *2026-10-22:* §6 ran stimulus- and response-locked
  ([`coding_axes.md`](coding_axes.md) §12). The switch half of the prediction
  holds; the congruency half does not.
- *2026-10-22 evening:* proportion trajectories, raw-axis trajectories and
  unique-axis separations ran ([`coding_axes.md`](coding_axes.md) §13). Switch's
  adaptation is along the switch axis only; congruency's incProp change lies
  along the switch axis.
- *2026-10-23:* the coding-axis cosines and the subspace test can also run on
  LWPC and LWPS scores (`EFFECT=interaction`, [`coding_axes.md`](coding_axes.md)
  §3); jobs 59406499–59406511 submitted.

### Summary

The advisors want a state-space trajectory figure to tie the behavioral double
dissociation to the mixed selectivity seen at single electrodes. Geometry
figures are common in the current literature, and they expect one to help the
paper.

Build it, but **do not expect or claim orthogonal codes.** The anatomy
(congruency–switch r = 0.23 across electrodes) and the A4 cross-decoding
(partial transfer from +0.62 s) already show that the congruency and switch
codes are partly shared. The analysis below is a third view of that result: the
population-readout view of the same per-electrode effects that F5 maps,
resolved in time, extended to multi-dimensional subspaces and drawn as
trajectories. It is not independent evidence (§1, "How this relates to the
anatomy").

What to build, in order:

1. **Coding axes** for congruency and switch type in each A4 decoding window:
   the per-electrode difference of condition means, pooled across participants
   (§3.1).
2. **Subspace test** (§3.4): the congruency and switch coding subspaces over
   0–1.5 s compared by principal angles and the alignment index, against a
   label-shuffle null and a split-half ceiling. **This is the main result.** It
   is the test the phrase "orthogonal subspaces" refers to.
3. **Coding angle over time** between the per-window axes, with the same null
   and ceiling (§3.2). This says when the sharing appears.
4. **Trajectories** of the four held-out condition means projected onto the two
   axes (§4). This is the picture.
5. Optional: dPCA for a variance-by-variable panel (§5), and adaptation as
   block-split projections (§6, supplement).

The likely story: **both codes are present in the same electrodes; they are
more separable early and partly converge after ~0.6 s; and the shared late part
is partly RT-linked and is not lPFC-specific.** That needs no orthogonality.
A behavioral double dissociation needs only that each adaptation can act on the
part of its code that is not shared.

### 1. What existing results predict

| Result | Source | What it says about the geometry |
|---|---|---|
| Congruency–switch r = 0.23 across all-lPFC electrodes (0.167 in the task-significant set) | F5, [`paper_draft.md`](paper_draft.md) §3.4 | Partly aligned. A cosine of 0.23 is an angle of ~77° |
| Both decodable from +0.12 / +0.31 s; transfer only from +0.62 s, keeping 47 % and 26 % of the ceilings | A4 §13.8.1, baseline | Partial overlap, emerging late |
| Under `remove_mean`, the ceilings start later (+0.50 / +0.38 s) and the kept shares rise to 81 % and 77 % | A4 §13.8.1 | The early separation may rest partly on overall activity within each participant (§3.3) |
| RT matching cuts the transfer against its random control (43 % vs 70 %, 12 % vs 39 %) | A4 §13.8.1, needs seeds | Part of the shared component is shared slowing |
| Occipital also transfers, later | A4 §13.8.2 | The shared component is not lPFC-specific |

**Noise-corrected alignment.** Noise pulls a cross-electrode correlation toward
zero, which makes the codes look more orthogonal than they are. With the
within-participant split-half reliabilities from N4 §19.8 (0.46 for congruency,
0.35 for switch), 0.23 / √(0.46 × 0.35) ≈ 0.57, an angle of ~55°: substantially
shared. **Check before quoting it** that the 0.23 and the two reliabilities are
on the same split basis (both separate halves, same half length). It is the
number a reviewer would compute, and §3.2 computes it properly.

**How this relates to the anatomy.** A linear population code for a variable is
a direction in electrode space whose entries are each electrode's effect.
Whether two codes are orthogonal is therefore a question about the per-electrode
weights, the same congruency and switch scores F5 maps. Neither this plan nor
Weber et al. can see anything about the population that those weights do not
contain. Weber's alignment, the Spearman correlation of PC1 loadings over a
300 ms window, is close to a time-averaged, rank-based anatomy correlation. The
anatomy asks where the effects are. The geometry ignores location and asks
whether a reader of all of lPFC could separate the two variables. What the
geometry adds:

| Difference from the anatomy r | Why it matters |
|---|---|
| Uncentered: the cosine keeps each map's mean, which a correlation subtracts | Orthogonality is about the cosine. If both effects raise HG on average, the codes share that direction even when the centered r is low. For 1-D codes this is the main way the geometry can differ from r = 0.23, and it can only push toward more shared. A4's `remove_mean` probes the same component |
| Time-resolved | Separate early and shared late, as A4 suggests, averages into one r |
| Noise ceiling | Noise pulls any comparison of weights toward 0, which reads as "orthogonal"; the split-half ceiling corrects it (§3.2) |
| Multi-dimensional subspaces | Whether *any* direction is shared, even when the dominant patterns differ (§3.4). The anatomy cannot ask this |

In the text, present the geometry as the population-readout view of Fig. 5's
effects, agreeing with it, not as a separate line of evidence. A reviewer who
sees them presented as independent will raise exactly this point.

### 2. Weber et al. (2023): what they did, and what to keep

Weber et al. (2023, PNAS, "Subspace partitioning in the human prefrontal cortex
resolves cognitive interference") used sEEG HFA (70–150 Hz) in a predictive
stop-signal task. Their two variables were predictive context (the present) and
task history (the previous trial's stop or go). Their pipeline, run **within
each participant** (14 with at least 10 electrodes in the region):

1. At each time point, regress each electrode's single-trial HFA on context and
   history (a variant of TDR; Mante et al. 2013). This gives an electrode × time
   beta matrix per variable, over −300 to 0 ms before the response.
2. Run PCA on each beta matrix separately, giving a context subspace and a
   history subspace. Five PCs explained ~97 % of each.
3. Distance: project the history betas onto the context PCs, and take the
   maximum Euclidean distance between the two trajectories over time.
4. Alignment: the Spearman correlation across electrodes of the two subspaces'
   PC1 loadings.
5. Correlate alignment and distance with switch cost across participants
   (alignment r = 0.78, N = 14).

| Weber's step | Problem for this dataset | Change |
|---|---|---|
| A separate population per participant (at least 10 electrodes each) | ~18 lPFC electrodes per participant (398 / 22); a behavior link across 14 participants is underpowered | Pool all lPFC electrodes across participants. Betas and condition means are per electrode, so no simultaneous recording is needed |
| Alignment = Spearman correlation of PC1 loadings | A PC's sign is arbitrary, so a signed correlation has no fixed meaning; only PC1 is compared; no cross-validation, null or ceiling, so noisy data look orthogonal | Principal angles and the alignment index between the full subspaces (§3.4), and the cosine of the per-window axes (§3.2), all on held-out data with a null and a ceiling |
| PCA on the beta matrix, ~97 % in 5 PCs | Close to guaranteed for a smooth 300 ms beta matrix, so it says nothing about dimensionality. PCA also centers each electrode across time, which removes the time-averaged coding pattern | Keep the decomposition for the subspace test, but uncentered (SVD), with the number of dimensions chosen by split-half reproducibility, not by variance explained (§3.4) |
| "Trajectories" are trajectories of betas | Not what readers expect from a state-space figure | Project the four condition means onto the axes (§4) |
| Behavior across participants | Underpowered here; F5 already tests adaptation within participants | Leave behavior to the existing figures and §6 |

The ingredients are kept: per-electrode effects at each time point, compared as
patterns across electrodes. The weakest steps are replaced.

### 3. Coding axes and the angle between them

#### 3.1 Definitions

In each A4 decoding window (64 samples, 16-sample step at 256 Hz), over the
lPFC electrodes:

- **Congruency axis** c: for each electrode, the mean HG on incongruent trials
  minus the mean HG on congruent trials, averaged with the four proportion
  blocks weighted equally (as the main-effect anatomy scores are). A vector of
  one number per electrode.
- **Switch axis** s: the same for switch minus repeat.
- **Angle:** cos θ = (c · s) / (|c| |s|). 90° means the two variables move
  activity in unrelated directions; 0° means the same direction.

Averaged over the 0–1.5 s window, cos θ is close to the anatomy's
congruency–switch r. The analysis adds the time course, the null and the
ceiling.

**Why the cosine, not a correlation.** The cosine measures direction only:
dividing by |c| |s| removes magnitude, so congruency having twice switch's
effect everywhere would still read as the same direction. A dot product or a
Euclidean distance (Weber's "distance") mixes magnitude in. Pearson r is the
cosine of the **mean-centered** vectors, and centering changes the answer.
Worked example, four electrodes:

```
c = (2, 1, 2, 1)    s = (1, 2, 1, 2)

cosine:  c · s = 2·1 + 1·2 + 2·1 + 1·2 = 8
         |c|² = 4 + 1 + 4 + 1 = 10,  |s|² = 10
         cos θ = 8 / (√10 · √10) = 0.8

Pearson: mean(c) = mean(s) = 1.5
         c' = c − 1.5 = (+.5, −.5, +.5, −.5)
         s' = s − 1.5 = (−.5, +.5, −.5, +.5)
         c' · s' = −0.25 · 4 = −1,  |c'|² = |s'|² = 1
         r = −1
```

Split each vector into a **uniform part** (the same on every electrode) and a
**pattern part** (the deviations, which sum to zero):

```
c = 1.5·(1, 1, 1, 1) + (+.5, −.5, +.5, −.5)
s = 1.5·(1, 1, 1, 1) + (−.5, +.5, −.5, +.5)
```

The uniform parts are identical (both effects raise every electrode by 1.5),
and the pattern parts are opposite. Because the pattern parts sum to zero, the
cross terms vanish: c · s = 9 (uniform) − 1 (pattern) = 8, and
|c|² = 9 + 1 = 10. So the cosine is (9 − 1) / 10, which counts both parts by
size: each vector is 90 % uniform, so it comes out at +0.8. The correlation is
−1 / 1, because centering deletes the uniform part and leaves only the
opposite patterns.

Correlation is not wrong. It answers a narrower question: are the patterns
similar once any across-the-board shift is set aside? The cosine answers
whether the two effects move activity in the same direction overall. A
downstream area reading these electrodes sees everything rise by ~1.5 on both
incongruent and switch trials, and only a small tilt telling them apart. The
codes are mostly overlapping, as the cosine says. "Orthogonal subspaces" is a
claim about the whole activity change, so use the cosine.

For this dataset:

- If congruency and switch barely change mean HG across lPFC, cos θ ≈ the
  anatomy r (0.23). If both raise HG on average (both make trials harder), the
  cosine is higher than 0.23.
- The uniform part is a natural candidate for the shared component: "everything
  rises on harder trials" is a generic difficulty or slowing signal, which fits
  A4's RT and occipital results.
- **Report both.** The cosine gives the overall overlap, the correlation the
  pattern-only overlap, and the gap between them is how much of the sharing is
  an across-the-board shift. This is the logic of A4's `remove_mean`, except that
  `remove_mean` subtracts the mean within each participant, not across the
  pooled population.

**The regression version, and when it matches.** For one electrode and window,
with effect coding x_C = +0.5 (incongruent) / −0.5 (congruent) and x_S = +0.5
(switch) / −0.5 (repeat), fit HG = b0 + b_C·x_C + b_S·x_S + ε. If each regressor
is split evenly between its levels and the regressors are uncorrelated, OLS
fits each beta separately as b = cov(x, HG) / var(x):

```
var(x_C)     = 0.25
cov(x_C, HG) = 0.5·(0.5·mean_I) − 0.5·(0.5·mean_C) = 0.25·(mean_I − mean_C)
b_C          = mean_I − mean_C
```

So the beta is the difference of condition means in HG z units, and stacking
it across electrodes gives c. **This design is not balanced:** the proportion manipulation
correlates congruency with incProp and switch type with switchProp. The three
estimates then differ:

| Estimate | What it is |
|---|---|
| Raw mean(incongruent) − mean(congruent), all trials pooled | Weighted toward the blocks with more incongruent trials, so block differences leak in |
| Regression with main effects and block terms only | A weighted average of the within-block effects, with weights proportional to n_block · p(1 − p), p being the block's proportion of incongruent (or switch) trials (Angrist & Pischke, *Mostly Harmless Econometrics*, ch. 3). Equal only when blocks have the same size and mirror-image proportions (e.g. 25 % / 75 %); check against the design |
| Saturated regression: congruency × switch × incProp × switchProp with all interactions, effect-coded | The equally weighted average of the within-cell differences, i.e. the definition above (the Type III, unweighted-means logic) |

Use the within-cell differences unless a covariate is added (e.g. RT, §3.3);
then use the saturated, effect-coded regression. With dummy coding, each
main-effect beta becomes the effect in the reference cell only.

**Why not the decoder hyperplanes.** A decoder's weights point where the signal
is least contaminated by noise, not where the variable moves activity (Haufe et
al. 2014; concurrent-regulation plan §8.1). The A4 decoders also run PCA to
80 % variance first. The angle between hyperplane normals therefore mixes
coding geometry with noise structure. The forward pattern of an LDA decoder
(Haufe transform, §8.2) is proportional to the class-mean difference, so it
recovers c, but only within the kept PCs. The condition-mean difference is
simpler and exact.

#### 3.2 Null, ceiling and the reported number

Split each participant's trials into halves A and B, stratified by the four
congruency × switch cells and the four proportion blocks. Repeat over many
seeded splits.

- **Ceiling:** cos(c_A, c_B) and cos(s_A, s_B). Even an identical axis cannot
  look more similar than this, given noise.
- **Reported alignment:** cos(c_A, s_B) / √(cos(c_A, c_B) · cos(s_A, s_B)),
  averaged over splits (and over the symmetric pairing c_B, s_A). Near 0 means
  separate; near 1 means as shared as noise allows. It is the disattenuated
  correlation of §1, computed per window.
- **Null (is anything shared?):** a label shuffle, tested on the **raw**
  cos(c_A, s_B). It is the "no congruency code" (or "no switch code") null,
  not an orthogonal code. One shuffle, set by three rules:

  | Question | Rule | Why |
  |---|---|---|
  | Which labels? | One factor at a time: congruency (switch untouched), then separately switch (congruency untouched) | Shuffling both makes both vectors noise, which is the null for "neither code exists", not the question |
  | Whose trials share a permutation? | One permutation per participant, applied to all of that participant's electrodes | They share trials, so trial-to-trial noise is correlated across them, often along an "everything up on this trial" direction. A permutation per electrode would make the noise independent, put the null cosines too close to 0, and let shared noise pass as alignment |
  | Which trials can swap? | Only trials in the same cell of the other labels: same switch type, incProp block and switchProp block | Keeps the design (congruency is correlated with incProp by construction, which affects the estimate) and destroys only the congruency effect |

  One congruency-null iteration: for each participant, group the trials by
  (switch type, incProp block, switchProp block); permute the congruency labels
  within each group; apply them to all of that participant's electrodes;
  recompute c_A and c_B (s_A and s_B stay real); record the raw
  cos(c_A, s_B). Repeat with recorded seeds, then do the same for switch.
- **Not one code (is it below the ceiling?):** the normalized ratio against 1,
  with a bootstrap CI: resample participants with replacement, keeping their
  real labels, and recompute the ratio. The codes stay real, so the ceiling
  stays well defined.

**Why the shuffle tests the raw cosine, not the ratio.** With congruency
shuffled, c_A and c_B are independent noise, so the ceiling cos(c_A, c_B) is
≈ 0 and can be negative. The ratio then comes out huge, unstable or undefined
(e.g. 0.03 / √(0.01 × 0.40) = 0.47; with cos(c_A, c_B) = −0.02, the square root
of a negative). Nothing is lost: in the real data the denominator is a fixed
positive number, so ratio > 0 exactly when the raw cosine > 0. The
normalization only matters for how much is shared, which is the bootstrap
test.

"Partly shared" means passing both tests: raw cosine above the shuffle null,
and normalized ratio below 1. This mirrors A4's "above chance, below the
ceiling".

**How to plot it, so the plot and the stats match.** Plot cosines, not the
ratio: the same layout as the A4 cross-decoding panel (chance, ceilings,
transfer). Three lines against time:

| Line | What it is | A4 equivalent |
|---|---|---|
| Cross | raw cos(c_A, s_B), averaged with cos(c_B, s_A) | the transfer |
| Ceiling | √(cos(c_A, c_B) · cos(s_A, s_B)) | the within-contrast ceilings |
| Null band | 95 % range of the raw cross cosine under the shuffle | chance |

Mark "anything shared" where the cross line is above the null band (shuffle
test, cluster-corrected over windows as in A4), and "not one code" where the
bootstrap CI of (ceiling − cross) excludes 0. Grey out windows where the
ceiling's own CI includes 0, since the codes are not reliable there. The ratio
is the cross line's height as a fraction of the ceiling's; report it in the
text as a summary (e.g. averaged over the windows where both ceilings hold,
with its bootstrap CI).

Alternative, if a single normalized line is wanted: plot the ratio, and put
the null in ratio units by dividing each shuffled raw cosine by the real-data
ceiling of that window (a fixed positive number), with 1 as a reference line.
The cosine version is preferred: it shows where the ceiling is reliable, which
a ratio hides and blows up where the ceiling is small, and it matches the A4
panel beside it.

The sign is fixed by construction (incongruent and switch, the harder
conditions, are the positive side of each axis), as in the A4 transfer pairing.
A negative cosine therefore means opposite directions, not an arbitrary flip.

#### 3.3 Controls, mirroring A4

- **Overall activity:** repeat with each participant's mean across its
  electrodes removed per trial and time point (A4's `remove_mean`). This decides
  whether early separation is a pattern or a difference in overall activity
  between participants. **Run it first;** the early-separation claim depends
  on it.
- **RT:** repeat on RT-matched trials with the random-subset control, as A4
  does, or add trial RT as a regression covariate.
- **Region:** occipital, and lPFC subsampled to occipital's 54 electrodes, as
  in the A4 to-do list.

The time course should reproduce A4's timing. Say so in the text: two methods
agreeing is the point.

#### 3.4 Subspace test (the main result)

The per-window cosine compares one axis per variable at a time. The subspace
test asks whether the congruency and switch codes share **any** direction over
the trial, even if their dominant patterns differ.

1. **Effect matrices.** On each half, stack the per-window effects into an
   electrode × window matrix over 0–1.5 s: C for congruency (columns are the
   c of §3.1), S for switch.
2. **Subspaces.** Take each matrix's top k left singular vectors with an
   uncentered SVD: U_C (electrodes × k) and U_S. Uncentered, because centering
   each electrode across time removes the time-averaged pattern, which is the
   main coding direction.
3. **Choosing k.** Report k = 1, 2 and 3. The primary k is the largest at which
   half B's effects keep more variance in half A's subspace than under the
   label-shuffle null, so each kept dimension is reproducible, not noise. Do not
   choose k by "95 % of variance" (§2).
4. **Principal angles** between U_C (half A) and U_S (half B): the cosines are
   the singular values of U_Cᵀ U_S. The smallest angle says whether any
   direction is shared; the largest whether the subspaces are the same.
5. **Alignment index** (Elsayed et al. 2016): the fraction of the congruency
   effects' variance that falls inside the switch subspace, divided by the
   most any k-dimensional subspace could capture:
   A(C → S) = trace(U_Sᵀ C Cᵀ U_S) / (sum of the top k eigenvalues of C Cᵀ).
   It runs from 0 (orthogonal) to 1 (the same). Compute it both ways
   (C → S and S → C), since it is not symmetric.
6. **Ceiling and null.** The ceiling is the same quantity between halves of one
   variable (U_C from half A against U_C from half B, and likewise for S).
   Report each congruency–switch value as a fraction of the ceiling. As in
   §3.2, there are two tests: the **raw** principal angles and alignment index
   against the label-shuffle null (is anything shared?), and the
   ceiling-normalized values against 1 with a bootstrap CI (is it not one
   code?). Average over the seeded splits and over the symmetric pairing.

Read it as:

| Result | Meaning |
|---|---|
| All principal angles near the null (orthogonal), with the ceilings high | Separate subspaces: no shared direction at this noise level |
| The smallest angle well below the null, the others near it | One shared direction on top of separate ones. This is the likely outcome, given A4's late transfer. Check whether that direction is the overall-activity one (`remove_mean`, §3.3) or the RT one |
| All angles small relative to the ceilings | One shared code. Not expected, since A4's ceilings sit above the transfers |

Run it with the §3.3 controls. If the shared direction disappears under
`remove_mean` or RT matching, that is the result: the codes are separate apart
from a shared overall-activity or slowing component.

#### 3.5 How the subspace test maps onto Weber's analysis

The test is not taken from a single paper. It is **Weber's pipeline with the
comparison step replaced by standard subspace measures**: principal angles
(classical linear algebra; Björck & Golub 1973) and the alignment index
(Elsayed et al. 2016).

| Step | Weber et al. (2023) | Subspace test |
|---|---|---|
| 1. Effects per electrode over time | Betas, electrode × time, per variable, within each participant | The same matrices, C and S (electrode × window), pooled across participants, on two trial halves |
| 2. A subspace per variable | PCA on each beta matrix, 5 PCs (≈97 %) | Uncentered SVD, keeping the k dimensions that replicate across halves |
| 3. Compare the subspaces | Spearman r of the two PC1 loading vectors | Principal angles between the full k-dimensional subspaces. With k = 1 this is Weber's comparison, the angle between the two PC1s, without the sign problem |
| 4. Project one into the other | History betas projected onto the context PCs; Euclidean distance between the trajectories | Alignment index: the share of congruency's effect variance that lands in switch's subspace, out of the most possible |
| 5. Noise | None | Split-half ceiling and label-shuffle null |
| 6. Behavior | Correlated with switch cost across 14 participants | Dropped |

**What a "subspace" means here.** Column t of C is the electrode pattern of the
congruency effect in window t. If that pattern is the same throughout the trial
and only grows and shrinks, every column is a multiple of one vector: C has
rank 1 and its subspace is one axis. If the pattern changes (one pattern early,
another late), C needs two or more dimensions. The SVD returns U_C, whose k
orthonormal columns span the patterns congruency takes.

**Principal angles.** For two k-dimensional subspaces, θ₁ is the smallest
angle between any vector in one and any vector in the other; θ₂ is the next
smallest using vectors orthogonal to the first pair; and so on to θ_k. Their
cosines are the singular values of the k × k matrix U_Cᵀ U_S. A small θ₁ means
at least one direction is shared; a small θ_k means the subspaces are the same.
For intuition: two planes through the origin in 3-D always share a line
(θ₁ = 0), but in ~400 electrode dimensions random low-dimensional subspaces are
nearly orthogonal, so a small θ₁ means something as long as it beats the
shuffle null.

**Alignment index.** The numerator, trace(U_Sᵀ C Cᵀ U_S), projects every
congruency pattern (each column of C) onto the switch subspace and adds up the
squared lengths: the congruency-effect variance the switch subspace captures.
It is the normalized form of Weber's "project history into the context
subspace". The denominator is the most any k-dimensional subspace could
capture (congruency's own top k). One deviation from Elsayed et al.: they
compared against random subspaces drawn to match the data's covariance. This
plan uses the label-shuffle null so the test lines up with A4. Say so in the
Methods.

**Why two halves.** Noise always makes estimated subspaces look different, so
even a perfectly shared code would not give an index of 1. The ceiling (the
same quantity between halves of one variable) measures how far noise alone
pulls it down.

#### 3.6 Why these choices

**Uncentered SVD, not PCA.** PCA is an SVD after centering each electrode across
the columns, here the time windows. That subtracts each electrode's
time-averaged effect, so PCA finds how the code changes over time, not what the
code is. Example: congruency has a sustained pattern u in every window and a
second pattern v only late.

```
columns of C:   early windows: u          late windows: u + v
PCA (centered):  u is constant across windows → subtracted → subspace ≈ {v}
SVD (uncentered): subspace ≈ {u, v}
```

PCA would miss the sustained code. Over 0–1.5 s much of the effect is probably
sustained, so this is a real risk. (Whether Weber's code centered has not been
checked; standard PCA does.)

**k by reproducibility, not by "95 % of variance".** Noise adds dimensions, and
a smooth beta matrix reaches 95 % with few components whatever the signal.
Keeping only the dimensions found in half A that also capture half B's effects
better than the shuffle null keeps signal and drops noise.

**Principal angles, not the Spearman r of PC1 loadings.**

- *Sign.* PC1 and −PC1 are equally valid outputs, so the sign of r is
  arbitrary. In Weber's Fig. 4A, a strongly negative loading correlation is
  shown as a low-switch-cost example; with one PC's sign flipped the same data
  read as strongly aligned. A subspace contains both u and −u, so principal
  angles have no sign to get wrong.
- *Only PC1, and PC order is fragile.* If both variables use patterns u and v,
  but congruency weights u slightly more and switch weights v slightly more:

  ```
  congruency: PC1 = u, PC2 = v        switch: PC1 = v, PC2 = u
  Spearman r of the PC1s ≈ 0     → reads as "orthogonal"
  principal angles = 0°, 0°      → identical subspaces
  ```

  When two components have similar variance, noise alone can swap their
  order.
- *Centering and ranks.* Spearman centers, so it has the cosine-vs-correlation
  problem of §3.1, and ranking discards magnitudes.

With k = 1 the principal angle is arccos |cos(PC1_C, PC1_S)|: Weber's
comparison with these problems removed.

**Alignment index, not a projection onto the switch axis.** With one axis and
one window they are the same thing. Projecting c onto the unit switch axis ŝ
gives c · ŝ = |c| cos θ, and the fraction of congruency's effect captured is
(c · ŝ)² / |c|² = cos² θ, which is the index for k = 1. The index generalizes
it in two ways:

- *Normalization.* Raw projection lengths depend on effect size (the same
  problem as Weber's distance). The index divides by the best any
  k-dimensional subspace could do, so it runs from 0 to 1.
- *Weighting by effect.* Principal angles treat every dimension alike: a shared
  direction carrying 2 % of the congruency effect gives as small a θ₁ as one
  carrying 80 %. The index weights each direction by how much effect it
  carries.

| Measure | Question it answers |
|---|---|
| Principal angles (θ₁ especially) | Is there **any** direction both codes use? |
| Alignment index | **How much** of one code's effect lies in the other's subspace? |

Report both. "One shared direction (small θ₁) that carries 15 % of the
congruency effect (low index)" is more specific than either number alone, and
it is the kind of partial overlap A4 suggests.

### 4. Trajectories

1. Fit c and s on half A, averaged over 0–1.5 s, the same window as the
   anatomy.
2. Make them an orthonormal pair for display (Gram–Schmidt):

   ```
   x      = c / |c|                congruency axis, unit length
   s_perp = s − (s · x) · x        remove the part of s along x
   y      = s_perp / |s_perp|      the rest of s, unit length
   ```

   c and s are not perpendicular (cosine ~0.2–0.5), but a plot's axes are.
   Projecting onto ĉ and ŝ directly would count the shared part on both axes
   and distort distances. Toy example: c = (1, 0), s = (0.6, 0.8) gives
   x = (1, 0), y = (0, 1), and the switch effect sits at (0.6, 0.8): mostly
   along y, partly along x. **The order matters:** with c first, x is pure
   congruency and y is "switch beyond what it shares with congruency". State
   the order in the caption.
3. On half B, average HG for the four cells of the 2 × 2 (incongruent-switch,
   incongruent-repeat, congruent-switch, congruent-repeat; proportion blocks
   weighted equally) at each time point. **Subtract the mean of the four cells
   at each time point**, so the evoked response shared by all four (which also
   projects onto x and y, especially if c has a uniform component) does not
   move all the trajectories together. Then project each cell's electrode
   vector p(t): x-coordinate = p(t) · x, y-coordinate = p(t) · y.
4. Plot the four trajectories in the x–y plane with time as the path, plus
   x(t) and y(t) traces underneath. The uncentered version can go in the
   supplement.
5. Report the fraction of the centered cells' variance that falls in the
   plane span{c, s}, so a reader knows the 2-D view is not a thin slice of the
   condition-dependent activity (as Kobak et al. 2016 report for dPCA).

Incongruent and congruent separate along x, and switch and repeat along y.
Wherever the codes are shared, switch conditions also move along x. That shows
the partial overlap directly.

**Is this a subspace?** Yes. Each axis is a 1-D subspace of the electrode
space, and span{c, s} is a 2-D one (Mante et al.'s task-relevant axes); the
trajectories are the activity projected into it. It is the k = 1 case of §3.4,
used for display, not the test. If §3.4 finds a variable needs k = 2 (an early
and a late pattern), one time-averaged axis blends them, and the early-vs-late
variant below covers that.

Variant (supplement): fixed axes from an early window (~0.1–0.5 s, both
decodable, no transfer) against a late one (~0.6–1.4 s), to show the
convergence as a change in the axes.

### 5. Optional: dPCA

dPCA (Kobak et al. 2016) belongs to the same supervised family as TDR. It splits
the condition-dependent variance into time, congruency, switch and interaction
parts. It adds:

- the variance-by-variable plot, which shows the mixing directly: both
  variables explain variance in the same electrodes;
- trajectories in labeled components;
- angles between its encoder axes.

Its costs are a cross-validated regularization strength and pseudo-trial
cross-validation to justify, and more code to verify. Add it only if the
advisors want the variance-by-variable plot.

Either way, report variance as Kobak et al. do: the fraction of total variance
that is condition-dependent (small, as expected for HG), and the fraction of
the condition-dependent variance the components capture. The earlier PCA of
the raw activity explained little because the evoked response, which is the
same in every condition, dominated it. Subtracting the mean across the four
conditions at each time point removes that.

### 6. Optional: adaptation in the trajectories (supplement)

Fit c and s on half A. On half B, compute the projected congruency separation,
proj(incongruent) − proj(congruent) on c, separately for each incProp ×
switchProp block, and likewise the switch separation on s. The double
dissociation predicts that the congruency separation changes with incProp but
not switchProp, and the switch separation with switchProp but not incProp.

Expect it to be noisy. Mean single-electrode LWPC and LWPS effects are near
zero (d = 0.01 and 0.05), and the split halves the trials per block. Projecting
onto an axis is the best-powered way to look. It is the trajectory form of
Test 1, which the advisors did not take to as bars. Keep it in the supplement
unless it is clean.

### 7. What to claim, and what not to

| Outcome | Wording |
|---|---|
| Subspaces: one shared direction, the rest separate; the shared direction goes with `remove_mean` or RT matching | Congruency and switch type are coded in largely separate subspaces of the same electrodes; what they share is a common overall-activity or slowing component |
| Subspaces: one shared direction that survives the controls | The two codes share one direction and are otherwise separate |
| Alignment low early, rising after ~0.6 s; early separation survives `remove_mean` | Congruency and switch type are coded by the same electrodes along separable directions early, and partly converge later; the late shared part tracks RT and is also seen in occipital cortex |
| Alignment partial throughout | The two codes are partly shared at every time point; each also carries information the other lacks (with A4's within-contrast ceilings above the transfers) |
| Early separation gone under `remove_mean` | The separation is carried by overall activity differences, not by patterns; report the codes as partly shared and keep the trajectories descriptive |

Do not claim:

- **"Orthogonal subspaces"**, unless §3.4 finds every principal angle at the
  null with high ceilings. The anatomy and A4 already point the other way.
- **Independent confirmation of the anatomy.** The geometry uses the same
  per-electrode effects (§1).
- **"No overlap early."** That is a null. The positive claim is the change over
  time (as for A4's panel d).
- **"Low-dimensional coding"** from variance explained in a PCA of betas
  (§2).

### 8. Reuse, to check before coding

Not yet read in detail. Candidates:

- `src/analysis/utils/labeled_array_utils.py` and
  `src/analysis/decoding/cross_decoding.py` (`build_cross_decoding_arrays`,
  `pseudo_trial_counts`): the A4 lPFC pseudopopulation with both labels on the
  same trials.
- `src/analysis/decoding/trial_splitting.py`: stratified split halves.
- `src/analysis/decoding/activity_control.py` (`remove_subject_mean`): the
  overall-activity control.
- `src/analysis/utils/rt_matching.py`: the RT-matched and random trial subsets.

The new computation (axes, cosines, subspaces and their angles, null, ceiling,
projections) is small and
takes in-memory arrays. It belongs in a utility next to `cross_decoding.py`,
with loading, saving and plotting in the entry-point script.

**Built (2026-10-15): §3.1-3.3.**

| Piece | Where |
|---|---|
| Mean-difference effect (§3.1 axis, HG units) | `effect_measure='mean_diff'` in `stats/stability_flexibility_segregation.py` |
| Per-window scoring on the same halves in every window | `window_means`, `compute_sensitivities_per_window` (general, any scalar measure), `main_effect_mean_diffs` (the main effects as matrix products, the same numbers, fast enough for the null) |
| Cosines, ceilings, alignment, Pearson versions | `coding_axis_cosines` in `stats/coding_axes.py`; `map_reliability(method='cosine')` gives the same numbers for one window |
| Label-shuffle null, one factor at a time, one permutation per participant within cells | `permute_within_cells`, `cross_cosine_null`; cluster-corrected over windows by run length, A4's test (`shared_windows`; cluster mass until 2026-11-17, same windows on the main run: `coding_axes.md` §16) |
| Participant bootstrap: ceiling CIs (reliable windows), ceiling - cross ("not one code"), alignment | `compare_coding_axes` |
| `remove_mean` (§3.3) | `main_effect_mean_diffs(remove_mean=True)`, reusing `decoding/activity_control.remove_subject_mean` |
| RT control (§3.3): regression, RT matching and its random-subset control | `rt_control`, reusing `rt_adjust_hg`, `rt_match`, `count_matched_random` |
| Jobs and figures | `dcc_scripts/subspace/submit_coding_axes_all.sh` (main run and every control), `plot_coding_axes_controls.py` (the comparison figure). How to run and read them: [`coding_axes.md`](coding_axes.md) |

**Built (2026-10-15): §3.4 and §4**, in the same job, so every §3.3 control
covers them and each shuffle is scored once for both nulls.

| Piece | Where |
|---|---|
| Subspace (uncentred SVD), principal angles, alignment index, held-out variance per dimension | `coding_subspace`, `principal_angle_cosines`, `alignment_index`, `heldout_variance` in `stats/coding_subspaces.py` |
| Cross, ceilings, normalized values per k; choosing k; null; participant bootstrap; marks | `subspace_stats`, `dimension_test`, `subspace_null_stats` (on `coding_axes.null_draws`), `compare_subspaces` |
| Held-out trajectories of the four block-balanced, centred cells; plane fractions; bootstrap; early-vs-late axes | `condition_trajectories` in `stats/coding_trajectories.py`, on the coding axes' own halves (`shared_halves`, `half_cell_means` in `stats/stability_flexibility_segregation.py`) |
| Figures | `dcc_scripts/subspace/subspace_figures.py` |
| The math, worked through | [`walkthroughs/subspace_math_walkthrough.md`](walkthroughs/subspace_math_walkthrough.md) |

Choices the plan left open, settled in the build (reasons in
[`coding_axes.md`](coding_axes.md) §9):

- The ceiling for a congruency–switch value is the geometric mean of the two
  variables' ceilings, as in §3.2. That is exact at k = 1 and a heuristic for
  k > 1.
- A subspace row is "reliable" when each ceiling beats its own shuffle null.
  The values are never negative, so §3.2's "CI excludes 0" does not apply.
- The primary k is the smaller of the two variables' k, each dimension tested
  in order on its held-out variance.
- The plane fraction (§4 step 5) is reported raw and noise-corrected, because
  noise in every electrode direction makes the raw one a lower bound.

**Built (2026-10-16): §6**, in the same job, on the trajectories' axes, halves
and electrodes.

| Piece | Where |
|---|---|
| Per-block held-out separations on each variable's own unit axis; the change with incProp and switchProp (low − high) and own − other; participant bootstrap | `block_separations` in `stats/coding_trajectories.py` (its sums come from `trajectory_sums`, through `cell_block_means`) |
| Figure | `plot_block_separations` in `dcc_scripts/subspace/subspace_figures.py` |
| *2026-10-22:* the four-cell trajectories on the raw (not orthogonalized) axes, and the block separations on unique axes (each axis's part orthogonal to the other) as a robustness check | `condition_trajectories(first=None)`, `block_separations(unique=True)` |
| *2026-10-22:* the same as trajectories, each variable's two levels in the 25 % and 75 % blocks of each proportion (own and cross sets) on the congruency and switch axes, oblique coordinates | `proportion_trajectories` in `stats/coding_trajectories.py`; `plot_proportion_trajectories` |

Choices the plan left open: each separation is projected on its own unit axis
(ĉ, ŝ), not on the Gram-Schmidt y, so the switch separation does not depend on
the axis order; positive = a larger separation in the low-proportion blocks;
own − other is reported as the within-electrode test of specificity (the
relative comparison the closing-figure plan asks for); there is no shuffle
null, only participant-bootstrap CIs.

Not built: the lPFC-subsampled-to-occipital control of §3.3, and §5.

### 9. Placement

- **F5:** the subspace test (§3.4; principal angles or alignment index as a
  fraction of the ceiling, with the null), the trajectory panel (§4) and the
  alignment-over-time panel (§3.2), with the A4 cross-decoding beside them. Whether they join
  or replace the current panel d is for the advisors.
  *2026-10-16, after the real runs:* the paper draft proposes that they
  replace it. The trajectories become F5 d and the alignment over time F5 e,
  with θ₁ in the text, and A4 moves to S5
  ([`paper_draft.md`](paper_draft.md) §1.4, F5). Still for the advisors.
- **Supplement:** the `remove_mean`, RT and occipital versions; the
  early-vs-late axes variant; dPCA if run; the block-split adaptation (§6)
  unless it is clean.

### 10. Open questions for the advisors

- Is "partly shared, converging late" acceptable as the geometry result, given
  that orthogonality is not on the table?
- Do the trajectory panels join panel d, or replace it with cross-decoding as
  the statistic behind them?
- Is the variance-by-variable plot (dPCA) wanted?

### 11. References

- Weber J, et al. (2023). Subspace partitioning in the human prefrontal cortex
  resolves cognitive interference. *PNAS* 120(28): e2220523120. Code:
  github.com/JanWeber-neuro/PNAS-Subspace-Partitioning.
- Mante V, Sussillo D, Shenoy KV, Newsome WT (2013). Context-dependent
  computation by recurrent dynamics in prefrontal cortex. *Nature* 503: 78–84.
- Kobak D, et al. (2016). Demixed principal component analysis of neural
  population data. *eLife* 5: e10989.
- Haufe S, et al. (2014). On the interpretation of weight vectors of linear
  models in multivariate neuroimaging. *NeuroImage* 87: 96–110.
- Elsayed GF, Lara AH, Kaufman MT, Churchland MM, Cunningham JP (2016).
  Reorganization between preparatory and movement population responses in
  motor cortex. *Nature Communications* 7: 13239. (Alignment index.)
- Björck Å, Golub GH (1973). Numerical methods for computing angles between
  linear subspaces. *Mathematics of Computation* 27: 579–594. (Principal
  angles.)

### 12. Reading list

For understanding the methods, roughly in reading order. If there is only an
afternoon: Shlens (the PCA/SVD part), the SciPy principal-angles docs, and the
alignment-index Methods in Elsayed et al. (2016).

**Foundations (dot products, projections, eigenvectors).**
- 3Blue1Brown, *Essence of Linear Algebra* (YouTube): the dot product, change
  of basis and eigenvector chapters. Geometric intuition, ~2 hours.

**SVD, and how PCA relates to it.**
- Shlens J (2014). *A Tutorial on Principal Component Analysis*.
  arXiv:1404.1100. Start here: derives PCA, then shows it is an SVD of
  mean-centered data.
- Steve Brunton's SVD lecture series (YouTube), with chapter 1 of Brunton &
  Kutz, *Data-Driven Science and Engineering*. What the SVD computes, why it
  is optimal, and the link to PCA.
- Stats StackExchange, "Relationship between SVD and PCA. How to use SVD to
  perform PCA?" (search the title). The top answer is a one-page summary.
- Strang G, *Introduction to Linear Algebra* (SVD chapter), or MIT
  OpenCourseWare 18.06. The full textbook treatment.

**Principal angles.**
- SciPy documentation for `scipy.linalg.subspace_angles`, and Wikipedia,
  "Angles between flats". The definition, the computation, and the function
  to use.
- Björck & Golub (1973), above. The original method; the first few pages give
  the definition.
- Gallego JA, et al. (2018). Cortical population activity within a preserved
  neural manifold underlies multiple motor behaviors. *Nature Communications*.
  Principal angles applied to neural data.

**Alignment index.**
- Elsayed et al. (2016), above: the alignment-index figure and its Methods,
  including how they built the null.
- Kaufman MT, et al. (2014). Cortical activity in the null space: permitting
  preparation without movement. *Nature Neuroscience*. Why the subspace
  activity occupies matters for readout. Optional background.

**Neuroscience context.**
- Cunningham JP, Yu BM (2014). Dimensionality reduction for large-scale neural
  recordings. *Nature Neuroscience*. PCA, dPCA and related methods for neural
  data, and when each fits.
- Ebitz RB, Hayden BY (2021). The population doctrine in cognitive
  neuroscience. *Neuron*. The framing Weber cites; useful for the Discussion.

---

## Closing figure plan

*iEEG final figure plan: main effects as a reference for LWPC/LWPS*

**Status:** working plan, 2026-09-25. Companion to the
[figure plan](#figure-plan), the
[concurrent-regulation plan](#concurrent-regulation-plan)
and §15 of [`n4_continuous_anatomy.md`](n4_continuous_anatomy.md) (the
all-lPFC and task-significant rewrite). Section numbers below (§15.5, §15.12,
§15.13) refer to that rewrite.

### Summary

Use the main effects (congruency, switch type) as a reference for the adaptation effects, not as results of their own. Main effects in lPFC are well covered in the literature; LWPC and LWPS are what is new in this paper.

The closing question becomes: **is the dorsoventral tilt in LWPC − LWPS inherited from how the base effects are organized?** The planned main-effect anatomy rerun ("go from this to the delta") answers it directly. Every outcome gives a one-sentence, non-combative ending:

| Result | Ending sentence |
| --- | --- |
| Main-effect delta tracks adaptation delta, and the tilt shrinks when it is a covariate | Each adaptation scales with the local strength of the demand it regulates. |
| Main effects show no matching tilt, or the tilt survives the covariate | Adaptation has spatial structure of its own, beyond the base effects. |
| Main effects are clearly organized, but adaptation delta is unrelated to them | The demands are organized in space; their adaptation is shared. |

**Outcome, all lPFC (2026-09-27; §16.6 of `n4_continuous_anatomy.md`).** None of the three rows fits cleanly.
- **Label level:** the main-effect balance differs across Destrieux labels (p = 0.017), in step with the adaptation balance (label r = 0.73).
- **Electrode level:** the main-effect balance tracks the adaptation balance, process-specifically (Test 1, r = 0.09, p = 0.0003).
- **The tilt:** whether it is inherited cannot be determined. The main-effect balance is too noisy (split-half reliability 0.08) for the covariate test to separate none from all.
- **The axis:** the tilt is better described as dorsomedial versus ventrolateral than as dorsoventral, and it is carried by LWPC.

Ending sentence: *each adaptation tracks the local strength of the demand it regulates; whether the spatial gradient in their balance is inherited from the base effects could not be determined.*

**Outcome, task-significant lPFC (2026-10-01; §18 of `n4_continuous_anatomy.md`).** The same picture at lower power, on 171 electrodes from 21 participants.
- **Overlap at both levels:** congruency–switch r = 0.17, p = 0.001; LWPC–LWPS r = 0.08, p = 0.055.
- **Electrode level:** Test 1 r = 0.08, p = 0.049 (0.052 with coordinates). The matched − crossed gaps are the size they are in all lPFC (0.09 and 0.03 against 0.10 and 0.04). Here the congruency and switch maps are equally reliable, so reliability does not explain the LWPC gap.
- **Labels and gradient:** neither balance differs across labels (p = 0.29, 0.12) or with position (p = 0.28, 0.48). Both z slopes match all lPFC's in size. The midline description and "carried by LWPC" do not repeat.
- **Inheritance:** not testable, because delta's own slope is not significant here.

It changes nothing in F5 and supports the ending sentence.

Keep the overlap result (one intermixed population) as the anatomy headline. The tilt is modest and was not predicted, so the closing figure explains it rather than carrying the paper.

**Update 2026-10-01: the closing figure is cut to two panels, and the tilt goes to the supplement.** F5 is now the overlap at both levels (a) and Test 1 drawn as matched vs crossed correlations (b). The dm–delta correlation is kept as the test behind b, because its covariance is the two matched covariances minus the two crossed ones. The main text drops "balance" language and Test 2. Reasons: the tilt explains about 2 % of delta's variance, lies on an unpredicted axis, and its inheritance cannot be resolved, so it cannot carry a figure panel. Score maps cannot replace the correlations either (single-electrode reliability ~0.3). New ending sentence: *LWPC and LWPS are carried by one intermixed lPFC population, and each tracks the local strength of the demand it regulates.* Layout, placement and text: [`paper_draft.md`](paper_draft.md) §1.4 (F5), §3.4 and §3.5.

**Update 2026-10-02: advisor meeting.** The paper is a characterization ("anthropologists / systems neuroscientists"), not a test of one hypothesis. Decisions and what was built for them:
- **F5 combines both anatomy results** in one figure: the LWPC–LWPS scatter coloured by height tertile, the tertile centroids (the gradient is their spread across the identity line, the overlap the spread along it), and the balance by height. The matched-vs-crossed bars leave the figure (one Results sentence, S-N4). The congruency ↔ switch cross-decoding joins F5 as the population-code counterpart of the overlap, once its controls hold. Spec: [`paper_draft.md`](paper_draft.md) §1.4, F5.
- **"Is participant a random effect?"** No: both pre-specified tests treat participant as fixed and electrodes as the units. Participant-level versions, a random-slope mixed model and a leave-one-participant-out sweep of the z slope are coded (§19 of [`n4_continuous_anatomy.md`](n4_continuous_anatomy.md)).
- **A stronger test of "intermixed":** local similarity, cross-half similarity of electrode pairs by distance with the single scores as the positive control (§19.3 there).
- **Brain–behavior** stays a supplementary note.
- **The RT-adjusted check on F3** is coded (`sbb.group_adaptation_rt_check`, `dcc_scripts/stats/f3_rt_adjusted_check.py`).

None of the new analyses has run on the real data; `dcc_scripts/stats/n4_section19_followups.py` runs them on an existing anatomy run.

The other ideas are worth running but belong in the supplement unless they come out strong: main-effect electrode maps, adaptation within main-effect groups, brain–behavior, and congruency ↔ switch cross-decoding with task controls. The cross-proportion transfer stays shelved. The cross-decoding came back partial on 2026-10-01 and stays in the supplement (see its outcome below).

### Where the paper stands

The paper now characterizes concurrent regulation rather than arguing that stability and flexibility use independent substrates. The absent cross-effects (congruency × switch proportion, switch type × incongruent proportion) are a scoping statement, not a figure. This follows the [concurrent-regulation plan](#concurrent-regulation-plan).

*Update 2026-10-01:* the neural cross-effects now appear in F3, as the off-diagonal of a 2 × 2 grid of traces whose diagonal is LWPS and LWPC. They are still scope, not a dissociation claim. They are labelled neutrally and reported as "no cluster survived", not "not modulated" ([`paper_draft.md`](paper_draft.md) §1.4, F3).

| Beat | Claim | Evidence | Status |
| --- | --- | --- | --- |
| N1 | Both adaptations are present in the same subjects and sessions | Behavioral LWPC and LWPS (RT, errors) | Done |
| N2 | lPFC high gamma carries both adaptation effects | LWPC and LWPS power traces in task-significant lPFC electrodes; direction tests | Traces done; direction tests implemented (`docs/archive/n2_direction_tests.md`) |
| N3 | Both adaptations are decodable from distributed lPFC activity | LWPC and LWPS decoding from task-significant lPFC electrodes | Done; block-transfer cross-decoding shelved |
| N4 | How the two effects are organized across lPFC | Continuous per-electrode scores, anatomy (§15 and §16 of `docs/n4_continuous_anatomy.md`) | Done for all lPFC: overlap at both levels, a dorsomedial gradient in the adaptation balance, main effects as the reference (§16.6). Task-significant rerun with main effects done 2026-10-01 (§18): same estimates, lower power |

The gap is a closing figure that ties N2–N4 together. The candidates are the ideas assessed below.

### What the updated anatomy results say

LWPC and LWPS are carried by one intermixed lPFC population, and the balance between them tilts along the dorsoventral axis. Both findings are significant only in all lPFC; the task-significant set gives the same estimates at lower power.

| Result | All lPFC (398 electrodes, 22 participants) | Task-significant (171 electrodes, 21 participants) |
| --- | --- | --- |
| LWPC–LWPS correlation, separate trial halves (pre-specified) | r = +0.097, p ≤ 0.001 | r = +0.077, p = 0.057 |
| Distance between LWPC+ and LWPS+ centroids | 1.4 mm, p = 0.95 | 3.3 mm, p = 0.44 |
| z slope of delta (LWPC − LWPS), SD/mm | −0.0077, p = 0.0075 (Bonferroni over 3 axes: 0.022) | −0.0075, p = 0.24 |
| Tilt replicates across disjoint trial halves | p = 0.005 | p = 0.15 |
| Anterior–posterior slope | p = 0.58 | p = 0.30 |
| Full-data split-half reliability | 0.28–0.30 | 0.26–0.39 |
| Electrodes FDR-significant for LWPC / LWPS | 0 / 0 | 0 / 8 |
| Responsiveness vs LWPC / LWPS, within participant | +0.14 / +0.24 | +0.16 / +0.33 |

**Shape of the tilt.** Ventral lPFC is roughly balanced (mean delta −0.02) and dorsal lPFC leans LWPS (−0.24). Among task-significant electrodes, LWPC falls from d = 0.15 ventrally to 0.08 dorsally, while LWPS stays at 0.17–0.20. It is an effect-type × height interaction: neither effect's own slope is significant, and height explains 2.1 % of delta's variance.

**Two earlier readings no longer hold.**

- "Correlated at the noise ceiling" is withdrawn. The ratio cannot be estimated at these reliabilities; a participant bootstrap gives [0.54, 4.71]. Report the separate-half correlation and the two reliabilities instead.
- "LWPC dominance increases ventrally" is wrong. Delta is negative on average at every height, because LWPS is larger overall. The accurate phrasing is that LWPC is weaker, relative to LWPS, in dorsal lPFC.

**What this means for the new analyses.**

1. Adaptation scales with responsiveness on both effects. Electrodes selected for a main effect are the responsive ones, so they will show more of both adaptations. Any specificity claim must be relative (LWPC versus LWPS within the same electrodes), which cancels responsiveness.
2. Single electrodes are mostly noise (sign agreement between halves is 51–59 %), and no electrode passes FDR for LWPC. Tests must be population-level. Continuous tests across all electrodes beat thresholded groups.
3. The tilt is the one piece of spatial structure found. The base effects are the natural candidate explanation, which is why the main-effect anatomy is the priority.

### Each planned analysis

Only the main-effect anatomy rerun belongs in the main text as a test. The rest are descriptive panels, supplement material, or shelved.

| Analysis | Question it answers | Placement | Priority |
| --- | --- | --- | --- |
| Anatomy on congruency − switch delta | Is the adaptation tilt inherited from the base effects? | Main text, closing figure | 1 |
| Main-effect electrodes on the brain | Where are congruency, switch and both electrodes? | Supplement; defines groups for the next row | 3 |
| Adaptation traces and decoding within main-effect groups | Is each adaptation expressed where its demand is processed? | Supplement, as the picture of the continuous test | 2 |
| Brain–behavior | Does neural adaptation track behavioral adaptation? | Supplement unless striking. Run 2026-09-30: not striking, so supplement (S-BB) | 4 |
| Cross-decoding within main-effect groups | Do congruency and switch share a coding axis inside each group? | Dropped (2026-10-01) | – |
| Congruency ↔ switch cross-decoding with task controls | Are the base-effect codes separable? | Supplement (S5); largely separable, partial late transfer (2026-10-01) | 5 |
| Cross-proportion (block) transfer | Does block context reconfigure the code? | Shelved | – |

#### Anatomy on the congruency − switch delta

This extends the §15 pipeline to the main effects and asks whether the tilt in LWPC − LWPS follows the organization of congruency − switch. It is cheap and reuses existing code; the implementation details are in the next section.

- **If the two deltas track each other and the tilt shrinks with the main-effect delta as a covariate:** each adaptation scales with the local strength of its demand. This is the simplest ending, and it also explains why responsive electrodes adapt more.
- **If the main effects have no matching tilt, or the tilt survives the covariate:** adaptation has spatial organization of its own. More novel, but it rests on a modest, unpredicted tilt.
- **If the main effects are organized but unrelated to adaptation:** the demands are organized; their adaptation is shared.
- **Risk:** main-effect maps will be far more reliable than adaptation maps (more signal, not a difference of differences). Do not read "main effects are more segregated" off raw correlations across the two levels.

#### Main-effect electrodes on the brain (congruency, switch, both)

A useful descriptive panel, and it defines the groups for the next analysis. It is not a claim on its own.

- Thresholded maps look disjoint even under independence. At 49 % and 56 % positive rates, independence alone leaves about 28 % of electrodes in both maps (§15.5).
- The "both" group is inflated by responsiveness: high-signal electrodes pass both thresholds.
- Pick one selection method in advance. The windowed-ANOVA within-electrode clusters already define the significant electrodes, so use them; put other methods in the supplement as robustness. Several methods in the main text invite a garden-of-forking-paths comment.
- Make sure the main effects in that model are balanced over the proportion factors (Type III, with proportion in the model); see the leakage trap in the next section.

#### Adaptation within main-effect groups (traces and decoding)

This is the "select on the main effect, test adaptation inside" design from the retired section of the [figure plan](#figure-plan). It reuses the existing LWPC and LWPS traces and decoders with a different electrode set.

- **If LWPC appears in congruency electrodes and LWPS in switch electrodes, more than in the crossed pairing:** adaptation happens on the substrate of the demand it regulates.
- **If both adaptations appear in every group:** adaptation is a broad modulation of task-responsive lPFC, consistent with the overlap result.
- **Responsiveness:** every main-effect group is more responsive than average, so both adaptations will be larger there. Test the group × effect-type interaction (is LWPC − LWPS larger in congruency electrodes than in switch electrodes?), never "significant here, not there".
- **Selection leakage:** under the 75/25 design, the congruency main effect and LWPC share noise (correlation about +0.05). For electrodes selected on incongruent > congruent, that nudges LWPC toward the predicted sign. Select on trial half A and test on half B (`trial_splitting.py`).
- **Power:** the task-significant tilt is already p = 0.24 with 171 electrodes. Splitting into three groups cuts power further.
- **Verdict:** use it as the picture of the continuous test. Main-effect traces and decoding on their own go to supplement S2.

#### Brain–behavior

Reviewers will ask for it, but it is the least likely to give a clean result. How to run it and read the outputs: [`archive/a6_brain_behavior.md`](archive/a6_brain_behavior.md).

- **Across participants:** one neural score per participant, the mean of its signed per-electrode d, against its behavioral d-o-d on the same trials (`participant_scores`). With n ≈ 18–21, significance needs |r| ≥ 0.43–0.47. Behavioral split-half reliability (full length, `combinedData.csv`) is 0.69 for LWPC but only 0.37 for LWPS, so the "reliability paradox" (Hedge et al., 2018) bites mainly on LWPS; the neural reliability comes from the run. A null is uninformative; a positive result is fragile.
- **The behavioral LWPC was the wrong contrast until 2026-09-27.** The `blockType` map swapped blocks A and D, which turned "LWPC" into a congruency × switch-proportion contrast (mean 46 ms instead of 123 ms). It is fixed and pinned by tests; rerun anything computed with it.
- **RT coupling, across participants.** If HG tracks RT within cells, every electrode's LWPC contains that slope × the participant's own behavioral LWPC. That builds a matched correlation which also passes "matched beats cross" and the joint regression. The job also reports scores with the RT-linked part of HG removed (`rt_adjust_hg`, the pooled within-cell slope): report those, with the raw ones as an upper bound.
- **Trial-wise version, a trap in the current code:** the adjustment is w(t) · RT with w = +1 on the rare cells, so w averages about −0.5. Any plain HG–RT correlation leaks into the "matched" slope. The cross-pairing control cancels it only if both electrode groups are equally tied to RT.
- **Safer model:** RT ~ congruency × incongruent proportion × HG, with a participant random effect; test the three-way term. Same for switch type × switch proportion.
- **Verdict:** supplement unless striking. The direction tests, where the neural sign matches the behavioral sign, link brain and behavior at the group level, but RT coupling predicts that sign too; recheck them on the RT-adjusted electrode scores (`participant_electrode_scores.csv`).
- **Outcome, task-significant lPFC (2026-09-30; §13 of `archive/a6_brain_behavior.md`):** null and uninformative. At n = 17, RT-adjusted LWPC r = 0.10 [−0.40, 0.55] and LWPS r = −0.06 [−0.52, 0.44]. Neural LWPC has no measurable between-participant reliability. The LWPS ceiling (0.46) is below the 0.48 needed, so even a perfect link has about 49 % power. **Supplement S-BB only**, framed as "could not be tested at this n". Manuscript text: §14 of `archive/a6_brain_behavior.md` and [`archive/methods.md` › A6](archive/methods.md#a6-brainbehavior-supplement-s-bb).

#### Cross-decoding within main-effect groups

Training a congruency decoder and testing it on switch-type labels inside each group asks about base-effect geometry, not adaptation. The diagonal cells are circular unless selection and decoding use disjoint trial halves. Drop it unless the whole-lPFC version below produces an interpretable result.

How to run it, with the main-effect decoding and power traces in the same groups: §17.5 of [`analysis_guide.md`](analysis_guide.md).

**Outcome (2026-10-01): drop.** With held-out selection, every group transfers, and `congruency_only` keeps more of its ceiling than `both` (108% against 65%). That is the opposite of the shared-code prediction. Several groups have pre-stimulus windows. The `both` group is 5–9 electrodes and changes with each run's selection trials. Under RT matching its congruency ceiling is gone. Details: [`decoding.md` › A4 §13.8.3](decoding.md#138-results-2026-10-01), "Groups".

#### Congruency ↔ switch cross-decoding with task positive controls

- **Upside:** if congruency ↔ switch transfer fails while a real positive control transfers, the paper can say "separable codes". With the anatomy's "overlapping population", that is the plan's pre-committed headline: overlapping tissue, separable codes.
- **Level mismatch:** this is about the base effects, while N4 is about adaptation. State that explicitly if both appear together.
- **The task controls are weaker than they look.** The colored frame that cues the task is drawn with the stimulus (`src/task/mainTask.m:163`). A stimulus-locked task decoder partly decodes frame color, so it transfers because the signal is large and partly visual. That validates the code path, not the effect-size regime (`decoding.md` › Cross-decoding controls §2).
- **To make the control meaningful:** subsample electrodes or trials until within-condition task accuracy matches congruency's, then report transfer as a fraction of within-condition accuracy.
- **Task × switch type has a real confound:** on switch trials the previous task was the other one, so leftover previous-task activity differs between training and test trials. Task × congruency is the cleaner control.
- **Prerequisite:** within-condition accuracy for both congruency and switch type must clear chance, or a failed transfer means nothing.
- **Verdict:** supplement S5.
- **Implemented** (not yet run on real data): the A4 transfer now reports its within-contrast ceilings, and `submit_task_transfer_dcc.sh` runs task × congruency, task × switch type, and congruency / switch type across task. The accuracy matching is not built; the summary prints task against congruency within-level accuracy instead. Run recipe: §17.5 of [`analysis_guide.md`](analysis_guide.md); rationale: §3.5 of [`decoding.md` › Cross-decoding controls](decoding.md#cross-decoding-controls).

**Outcome (2026-10-01; [`decoding.md` › A4 §13.8](decoding.md#138-results-2026-10-01)).** These runs cover the 171 task-significant lPFC electrodes, unselected: the baseline, RT matching with its random control, `remove_mean`, and both together; plus occipital.

| Question | Answer so far |
| --- | --- |
| Are both base effects decodable? | Yes. Peaks 0.76 and 0.76; congruency from +0.12 s, switch type from +0.31 s (window centres). |
| Do they transfer? | Partly, and only late. From +0.62 s (window 0.5–0.75 s) onward; congruency → switch keeps 47% of its ceiling, switch → congruency 26%. Both sit below their ceilings in most windows. No pre-stimulus windows. |
| Is the transfer a uniform rise in activity? | No. With each subject's mean removed, the transfers barely change while the ceilings fall (81% and 77% kept). `mean_only` not run. |
| Is it response time? | Partly, probably. RT matching cuts it relative to its random control (43% vs 70%, 12% vs 39%), leaving only 0.5–1.1 s, before most responses (median RT 1.17 s). But the half-trial runs have pre-stimulus clusters as large as the surviving transfer, and `kept` moves ~20 points between runs that should agree. Needs seeds. |
| Both controls at once? | Uninterpretable: the congruency ceiling is gone, in the random control as well. |
| Is it specific to lPFC? | Not shown. Occipital keeps a similar share (54%, 23%), though at +1.0 s and later rather than 0.5–1.0 s, and its own ceilings have pre-stimulus windows. Needs lPFC subsampled to occipital's 54 electrodes. |
| Positive controls, response-locked, seeds | Not run. |

What it supports: *the same lPFC electrodes carry both base effects along largely distinct codes, sharing a component that appears only from ~0.5 s and is not a uniform activity increase.* That fits the pre-committed "overlapping tissue, separable codes" headline in a weaker form: *largely* separable. Nothing yet says the shared part is a control code rather than RT or a signal found outside lPFC too.

**Verdict: supplement S5, not the closing figure.**

- **It answers a different question from the paper's.** N2–N4 are about LWPC and LWPS; this is about the base effects. A closing figure on another level of the question opens a thread instead of closing one. F5 already ties N2–N4 together.
- **Its own answer needs qualifiers.** Partial, partly RT-linked, and not shown to be specific to lPFC. A closing figure needs a one-sentence claim, and every honest sentence here needs a caveat.
- **Reviewers will see the statistics.** The inference is across CV repeats of one pseudopopulation, not across subjects. The control runs show artifact clusters at the size of the effect being compared.

The full-trial result supports one sentence in the Discussion, next to the N4 overlap result: same tissue, largely distinct base-effect codes.

**What would move it into the main text:** the RT-matched − random gap larger than the seed spread; lPFC at 54 electrodes still transferring at 0.5–1.0 s where occipital does not; T1 keeping most of its ceiling; and an estimate across subjects. Even then it would be a panel about the base effects, best placed beside the N4 overlap result, not after it.

#### Cross-proportion (block) transfer

Keep it shelved; Tobias's objection holds.

- The rare class holds about 20 trials per participant per block, so within-block accuracy sits near chance and a failed transfer has no ceiling to compare against.
- A drop in transfer is confounded with LWPC itself: a weaker congruency code in one block type is the adaptation effect, not a change of axis.
- If any of it is reported, put it in the supplement with the within-block ceilings and the control table (`decoding.md` › Cross-decoding controls §7).

### How to run the main-effect anatomy cleanly

Compute all four scores per electrode from the same trial halves, with the main effects weighted equally across the proportion levels. Running the existing `contrast_mode='condition'` job separately gets both of those wrong.

#### The four scores

For each process, the same four cell means give both the main effect and the adaptation effect. For congruency, with the simple effect at each incongruent-proportion level:

```math
\text{Congruency} = \tfrac{1}{2}\left[(i-c)_{25\%} + (i-c)_{75\%}\right] \qquad \text{LWPC} = (i-c)_{25\%} - (i-c)_{75\%}
```

Switch type and LWPS follow the same pattern over switch proportion. These are the existing `W_MAIN` and `W_INTERACTION` weights (`stability_flexibility_segregation.py:519`), applied to the congruency × incongruent-proportion cells. Standardize each score across electrodes as §15 does, then define two deltas:

- **Main-effect delta (dm):** congruency − switch. Positive means relatively congruency-dominant.
- **Adaptation delta (da):** LWPC − LWPS, as in §15.

#### Two traps in a separate condition-mode run

1. **The halves won't line up.** `_strata_columns` (`stability_flexibility_segregation.py:274`) builds the split strata from the contrasts. Proportion mode stratifies on congruency, incongruent proportion, switch type and switch proportion; condition mode stratifies on congruency and switch type only. The two runs therefore draw different splits, and "half A" in one is not disjoint from "half B" in the other.
2. **Block effects leak into the main effect.** Condition mode balances congruency over switch type (`BALANCE_MAIN_EFFECTS`, `:610`), but weights it by trial count over incongruent proportion. About 77 % of incongruent trials come from 75 %-incongruent blocks (137 of 179 per participant), and about 75 % of congruent trials from 25 % blocks (152 of 202). So the "congruency" score absorbs about half of any overall HG difference between block types. That is a signal confound; disjoint halves do not remove it.

#### Shared noise on the same trials

Even with equal cell weights, the main effect and the adaptation effect share noise when cell counts are unequal. The covariance is proportional to:

```math
\tfrac{1}{2}\left(\frac{1}{n_{i,25}} + \frac{1}{n_{c,25}} - \frac{1}{n_{i,75}} - \frac{1}{n_{c,75}}\right)
```

With the per-participant counts (42, 152, 137, 50), the noise correlation is about +0.05. That sounds small, but it is half the size of the cross-effect correlations (about 0.1), with reliabilities of only about 0.3. Taking the main effect from one half and the adaptation effect from the other removes it.

#### Code change

- [x] Extend `compute_sensitivities_per_split` (`stability_flexibility_segregation.py:707`) to also return main-effect columns on the same `g1`/`g2` halves: congruency on halves A and B, and switch type on halves A and B. Score them with `W_MAIN` over the proportion cells, in the proportion-mode run, so the splits are shared.
- [x] Add a synthetic check with two planted worlds: an adaptation tilt inherited from a main-effect tilt, and an adaptation tilt with no main-effect tilt. Test 2 below must shrink the slope in the first world and leave it in the second.
- [x] Rerun all lPFC with the new columns (2026-09-26; results in §16.6 of [`n4_continuous_anatomy.md`](n4_continuous_anatomy.md)).
- [x] Rerun the task-significant set with the new columns (2026-10-01; §18 of [`n4_continuous_anatomy.md`](n4_continuous_anatomy.md)).

Implemented; how to run it and read the outputs is §16 of [`n4_continuous_anatomy.md`](n4_continuous_anatomy.md).

#### Test 1: do the two deltas track each other?

Correlate dm from half A with da from half B, and dm from B with da from A, within each split, then average over splits. Mirror `split_resolved_corr`: residualize on responsiveness, centre within participant, Spearman, participants with at least 3 electrodes, within-participant permutation null.

A positive correlation could come from both maps sharing one smooth gradient. That is the "inherited" hypothesis, not a problem. To ask whether the tracking goes beyond shared geography, refit with MNI coordinates as extra covariates.

Secondary, per process: correlate congruency with LWPC, and switch with LWPS, on separate halves. Use the crossed pairings (congruency with LWPS, switch with LWPC) as controls. Residualize on responsiveness here, because it inflates every pairing.

#### Test 2: does the tilt survive the main-effect delta?

1. Check that the main effects have a tilt in the same direction: `relative_score_coordinate_test(value_col='dm')`. If inherited, congruency should be weaker than switch in dorsal lPFC. The swap null is valid for dm because it is a paired difference.
2. Refit the adaptation tilt with dm as a covariate: `relative_score_coordinate_test(value_col='delta', covariates=('resp', 'dm'))`. The function already takes covariates (`stability_flexibility_anatomy.py:1202`).
3. Compare the z slope with and without dm. Use dm from the half opposite to da where you can.

The swap null flips only the adaptation labels, which also destroys the dm relationship. The null is therefore wider than the true null, so the test is conservative, not anticonservative.

#### Reporting cautions

- Report each map's split-half reliability. The main-effect maps will be far more reliable, so compare the raw correlations and reliabilities side by side, never a noise-corrected ratio.
- Treat the adaptation tilt as the thing being explained. It was not predicted, so the three-axis block test (p = 0.032) remains the protected result.

### Which electrode set to report

Recommendation: make all lPFC primary for the anatomy, and report the task-significant set in full as the consistency check. The choice was written down before any results, and the git history dates it.

| Date | Commit | What it says |
| --- | --- | --- |
| 2026-09-16 | `e69d97e` (analysis plan) | "electrode set is anatomical, not effect-selected" |
| 2026-09-17 | `3efaf71` (N4 guide §2.3) | "all electrodes in the predeclared anatomical scope" |
| 2026-09-21 | `0f98504` | First lPFC findings recorded (the all-lPFC run) |

**It is a different question from the traces.** The power traces and decoding ask whether an effect is present, where responsive electrodes make sense. The anatomy asks how an effect is distributed across a region, which needs the whole region.

**The task-significant set agrees; it is just smaller.**

- Same estimates: co-localization r = 0.08 versus 0.10; z slope −0.0075 versus −0.0077 SD/mm.
- The two groups' slopes do not differ (p = 0.67).
- Task significance is unrelated to height (within-participant r = +0.005, p = 0.93), so restricting to it changes the electrode count, not the spatial sampling.
- With the observed slope planted, p < 0.05 is reached 26 % of the time on the task-significant layout versus 66 % on all lPFC. The task-significant null is what that power predicts.
- With main effects (2026-10-01, §18 of `n4_continuous_anatomy.md`): congruency–switch r = 0.17 versus 0.23; Test 1 r = 0.08 versus 0.09, with the same matched − crossed gaps; dm's z slope −0.0035 versus −0.0037 SD/mm.

**Consequences.**

- Swap the order of the two draft Results paragraphs in §15.12, and drop "Because this subset was small".
- Use the same set (all lPFC) for the main-effect anatomy, so the comparison with adaptation is like for like.
- Add a Methods sentence along these lines: "Anatomical analyses used all lPFC electrodes, as specified before analysis, because they ask how effects are distributed across the region rather than whether they are present. Results in the task-responsive subset are reported in full."

Without that justification in Methods, switching populations for one section reads as choosing the set that gives significance.

### Proposed closing figure

*Superseded 2026-10-01 by the two-panel F5 in [`paper_draft.md`](paper_draft.md) §1.4 (see the update under "Summary"). Kept as written below; panels b and c here are now S-N4 panels, and d is the new F5b.*

One anatomy figure (F5) with four panels: the overlap at both levels, the two balances by label, the gradient, and the link between the levels. It ends the paper on the arc: both adaptations in behavior, both in lPFC high gamma, decodable, one shared population, and a balance that tracks the base demands electrode by electrode.

Revised 2026-09-27 after the all-lPFC main-effect run. The data behind each panel, and which parts still need plotting code, are in §16.7.3 of [`n4_continuous_anatomy.md`](n4_continuous_anatomy.md).

| Panel | Content | Status |
| --- | --- | --- |
| a | Congruency against switch beside LWPC against LWPS, on the scores each pre-specified test correlates: LWPC/LWPS from `x_resid`/`y_resid` in the segregation run's `continuous.csv`, congruency/switch the same transform of `mx`/`my`. Each half is annotated with its separate-half r, p and n, and the LWPC/LWPS half with the centroid test. Not `joint_scatter.png`; see "Panel a" below. | Not yet made; needs no rerun |
| b | The two balances by Destrieux label: adjusted dm against adjusted delta, one dot per label, with each omnibus test and the label correlation (r = 0.73) | Data ready (`n4_section16_followups.py`); not plotted |
| c | Congruency, switch, LWPC and LWPS by distance from the midline, participant means ± SEM per tertile, as matched small multiples. Replaces the "by height" panels; the height version goes to the supplement. | Data ready; not plotted |
| d | Test 1: the dm–delta correlation with the matched and crossed pairings | Data ready (`delta_tracking.csv`); not plotted |

**Design notes.**

- Show c as matched small multiples (base effects, adaptation) with shared axes and one legend, so they read as one comparison.
- For c, plot participant-level means with SEM across participants, not electrode-level scatter. Single electrodes are not interpretable; panel a is the one electrode scatter, captioned as in "Panel a".
- Test 2 stays in the text and supplement. It cannot say how much of the gradient is inherited (§16.6.6), so it does not carry a panel.
- Per-electrode dot maps appear only as coverage or illustration, with a legend line saying single electrodes are not interpretable.

#### Panel a

Plot the scores the pre-specified test correlates, not `joint_scatter.png`.

| | `joint_scatter.png` | Panel a | Pre-specified test |
| --- | --- | --- | --- |
| Trials behind each score | all (split-averaged) | all (split-averaged) | LWPC and LWPS from opposite halves of each split |
| Responsiveness removed | no | yes | yes |
| Centred within participant | no | yes | yes |
| Participants with < 3 electrodes | kept | dropped | dropped |

- **Points:** `x_resid` and `y_resid` from the segregation run's `continuous.csv`. They are the points in `segregation_summary.png`'s residualized panel, so no rerun is needed. Check the count against the test's (all lPFC: 397 electrodes, 21 participants).
- **Congruency/switch half:** the same points for the main effects, which the job does not write: `prepare_continuous` (`stability_flexibility_segregation.py`) on the segregation run's `electrodes.csv` with `mx`/`my` as `x`/`y`. Annotate it with the r, p and n in `correlation_main_effects.json` (all lPFC: r = 0.23, p = 0.0001, 397 electrodes, 21 participants). The caption logic below applies unchanged. Take both halves from the same `_main_effects` run, so they share splits.
- **Annotation:** the pre-specified r, p and n, and the centroid test. No fit line, second r or noise-corrected value.
- **Caption:** the points correlate about twice as strongly as r, mostly because half-trial scores are noisier (§15.5), so the caption has to say what r is. Draft: "Each point is one electrode's LWPC and LWPS score from all trials, after regressing out overall responsiveness and subtracting each participant's mean. r is the pre-specified test: LWPC from one half of the trials against LWPS from the other, averaged over 1,000 random splits. Because each half has half the trials, r is smaller than the correlation among the plotted points."
- **Leverage:** if a reviewer asks whether one participant drives r, answer with the pre-specified test rerun leaving out each participant (§15.13). The leave-one-out range on `joint_scatter.png` is for its own, uncorrected correlation.

Why not the existing figures:

- **`joint_scatter.png`:** no number on it is the pre-specified test. The r values, the leave-one-out range and the fit line's slope describe the plotted points (both axes are scaled to SD 1, so the slope is essentially their pooled Pearson r). The ceiling line's r uses separate halves, but it is pooled across participants and not residualised. Its axis labels say "disjoint half", but the points are split-averaged, which rebuilds the full-data scores (§15.2). Keep it as a pipeline diagnostic, in neither the main text nor the supplement.
- **`segregation_summary.png`:** its residualized panel has the right points, but the r in its title is the separate-half test, not those points' own correlation. Its null panel permutes the plotted points, not the statistic whose p it prints. Its categorical panels need FDR labels, and no electrode passes FDR for LWPC.

No scatter can show the separate-half r itself. The r averages two correlations per split (half A against half B and the reverse) over all the run's splits (1,000 in the all-lPFC main-effect run; 200 in the earlier runs), and a plot with one point per electrode shows either one of them or, averaged over splits, the full-data scores. To draw the separate-half relationship directly, bin instead: within each split, residualise and centre the half scores as the test does, bin electrodes by half-A LWPC and average half-B LWPS in each bin, then average over splits and both directions, with participant-bootstrap error bars. That matches the means ± SEM style of b and c but needs new code.

#### Supplement placement

| Item | Content |
| --- | --- |
| S2 | Main effects in lPFC high gamma: traces and decoding |
| S2b | Main-effect electrodes on the brain (one pre-specified method), plus other selection methods as robustness |
| S2c | LWPC and LWPS traces within congruency, switch and both groups, selected on half A and tested on half B, with the group × effect-type test |
| S5 | Congruency ↔ switch cross-decoding, labelled as base-effect geometry: the unselected lPFC transfer with its ceilings, the `remove_mean` and RT-matched / random runs, the occipital comparison, and the accuracy-matched task × congruency control once run (methods and draft text: [`archive/methods.md` › A4](archive/methods.md#a4-congruency--switch-type-cross-decoding)) |
| S8 | Cross-decoding control table for every transfer reported |
| S-BB | Brain–behavior: per-participant correlation, RT-adjusted and raw, with its n, reliabilities, ceiling and the power they imply (text drafted: `archive/a6_brain_behavior.md` §14); the three-way mixed model if it is built |
| S-N4 | Task-significant anatomy in full; parcel test (`delta_by_roi.png`, reordered by mean z); anterior–posterior null |

### Priority order and weekly figure plan

Do the main-effect anatomy first: it is the only new analysis that can change the ending, and it reuses the N4 pipeline.

#### This week, in order

- [x] Add matched-half main-effect columns to `compute_sensitivities_per_split`, with the synthetic inherited/independent check.
- [x] Rerun the proportion-mode score job for all lPFC with the new columns.
- [x] Rerun it for the task-significant set (2026-10-01; §18 of `n4_continuous_anatomy.md`).
- [x] Run Test 1 (delta–delta correlation) and Test 2 (tilt with and without dm), plus the dm label and coordinate tests (all lPFC; §16.6 of `n4_continuous_anatomy.md`).
- [ ] Make panel a from `continuous.csv` (see "Panel a"), and run the leave-one-participant-out check on its r.
- [ ] Plot the revised F5 panels b–d (§16.7.3 of `n4_continuous_anatomy.md`).
- [ ] Carry over the §15.13 open items: rerun segregation with `N_PERM_CORR=10000`; fix `joint_scatter.png`'s axis labels and drop its noise-corrected value (it stays a pipeline diagnostic); switch `between_noise_corrected_ci` to a participant bootstrap. (The Pearson-based value is in the all-lPFC main-effect run's `summary.txt`.)

#### Next, if time

- [ ] Main-effect electrodes on the brain, and adaptation traces within groups on disjoint halves (supplement).
- [x] Per-participant brain–behavior scores (raw and RT-adjusted, shared-split reliability) and the behavioral block-map fix (`archive/a6_brain_behavior.md`).
- [x] Run A6 on task-significant lPFC (2026-09-30; null and uninformative, `archive/a6_brain_behavior.md` §13). Supplement text written (§14 there; `archive/methods.md` › A6).
- [ ] All lPFC and the 0–0.5 s window as checks: only if a reviewer asks (`archive/a6_brain_behavior.md` §14.1).
- [ ] Brain–behavior with the three-way mixed model.
- [x] Congruency ↔ switch cross-decoding on unselected lPFC, with RT matching, `remove_mean` and occipital (2026-10-01; supplement S5, see the outcome above).
- [ ] Its remaining controls: seeds for the baseline, `rt` and `random`; lPFC subsampled to 54 electrodes against occipital; the task positive controls; `mean_only`; response-locked ([`decoding.md` › A4 §13.8.4](decoding.md#138-results-2026-10-01)).

#### Weekly figure-plan template

One row per figure, updated each week: the claim it carries, where it stands, the next step, and the result that would change it. This week's version:

| Figure | Claim | Status | Next step | What would change it |
| --- | --- | --- | --- | --- |
| F1 | Both adaptations present concurrently in behavior | Done | None | – |
| F2 | Coverage and signal validation | Needs coverage table (S1) | Build per-ROI, per-participant table | – |
| F3 | lPFC high gamma carries LWPC and LWPS in the expected directions | Traces done | Confirm direction tests match behavior | A direction opposite to behavior |
| F4 | Both adaptations decodable from distributed lPFC activity | Done; transfer panel dropped | Report trial counts per decoder | – |
| F5 | One intermixed population at both levels; the adaptation balance tracks the base-effect balance and has a dorsomedial gradient | Main-effect anatomy done for all lPFC (§16.6) | Panel a from `continuous.csv`; plot panels b–d; task-significant main-effect rerun | The task-significant replication. Settling whether the gradient is inherited would need a more reliable measure of the base-effect balance than these trial counts give. |

Keep this table here, updated each week, so the repo stays the source of truth. It is the current F1–F5 status; the [figure plan](#figure-plan) below keeps the original sequence.

*Updated 2026-10-01:* the current version of this table, with the panels and the to-do list for each figure, is §1.3 of [`paper_draft.md`](paper_draft.md).

### Open questions for the advisor meeting

- [ ] **Primary electrode set for anatomy:** all lPFC (recommended, pre-specified) or task-significant (consistent with the traces)?
- [ ] **Scope of N4:** the N4 guide (§2.3) names whole-brain N4 as primary and lPFC as a separate, legitimate analysis. Is lPFC-only the paper's scope, given coverage outside lPFC?
- [ ] **Pre-commit to the ending:** are we content if the tilt turns out inherited from the base effects ("adaptation scales with its demand")? Agree now to report whichever outcome appears.
- [ ] **Main-effect electrode definition:** which single method defines congruency, switch and both electrodes (windowed-ANOVA clusters recommended)?
- [x] **Weight of the tilt:** it was not predicted and explains 2 % of delta's variance. Does it appear in the abstract, or only in Results? *Advisors, 2026-10-02: keep it, in F5 with the scatter. Its participant-level test (§19.1 of the N4 doc) decides how strongly it is worded.* *Recommendation (2026-10-01): neither the abstract nor a figure panel. One Results paragraph with the pre-specified parcel and coordinate tests, and the rest in S-N4 ([`paper_draft.md`](paper_draft.md) §1.4, F5).*
- [ ] **Naming the axis:** the pre-specified coordinate model reports height (z), but height and distance from the midline correlate r = −0.58 in lPFC, and a follow-up favours distance (§16.6.4). Report "dorsomedial versus ventrolateral" with both models, or keep height as the headline? *If the tilt recommendation is taken, this only affects S-N4.*
- [x] **Brain–behavior:** supplement, or main text if the three-way mixed model is clear? *Advisors, 2026-10-02: not working; supplement.* The across-participant test came out null and uninformative (2026-09-30). Recommendation: one supplementary note plus one Discussion sentence (`archive/a6_brain_behavior.md` §14). Build the three-way model only if a main-text brain–behavior claim is wanted; it is the only version with plausible power.
- [x] **A4 cross-decoding:** keep in the supplement with the accuracy-matched task control, or drop? *Advisors, 2026-10-02: it complements the anatomy; F5 panel e if its controls hold.* *Recommendation (2026-10-01): supplement S5, not the closing figure, plus one Discussion sentence. The groups are dropped. See the outcome under "Congruency ↔ switch cross-decoding with task positive controls".*

---

## Concurrent-regulation plan

*Analysis plan — concurrent regulation of stability and flexibility*

**Status:** active wrap-up plan (2026-09). One-week scope: close out anatomy, add
the cross-decoding analyses that are cheap, and stop.

**Relationship to the other docs.** This supersedes the *framing* of the
[simplification plan](#simplification-plan) (which
argued shared-vs-independent mechanisms) and the *narrative* of the
[figure plan](#figure-plan) (which was built around a mixed-selectivity
drill-down). Everything those documents say about **estimators and their biases**
still holds and is not re-derived here — §2.2/§2.2b/§2.2c of the simplification
plan in particular. [`analysis_guide.md`](analysis_guide.md) remains the
description of the pipelines as built;
[`walkthroughs/stability_flexibility_battery.md` › Data flow walk-through](walkthroughs/stability_flexibility_battery.md#data-flow-walk-through)
remains the A1–A7 walk-through. Cross-decoding troubleshooting lives in its own
document: [`decoding.md` › Cross-decoding controls](decoding.md#cross-decoding-controls).

---

### 0. The narrative

**We see concurrent regulation of stability and flexibility. The paper
characterizes that concurrent regulation in the brain.**

Four beats, in order:

| # | Beat | Carried by | Status |
|---|---|---|---|
| N1 | **Behavior.** Both adaptations are present in the same subjects, in the same sessions. | RT / error LWPC and LWPS | done |
| N2 | **lPFC high gamma carries both adaptation effects.** | LWPC and LWPS power traces, plus the direction tests (§2) | traces done, directions **missing** |
| N3 | **Those adaptation effects are decodable from distributed lPFC activity**, including information no single electrode supplies. | LWPC / LWPS decoding (§3), block-transfer cross-decoding (§4) | LWPC/LWPS decoding done; transfer **new** |
| N4 | **Are the two effects organized differently across cortex?** | per-electrode continuous scores → anatomy (§5–§8) | **new** |

Three framing rules that follow from it, and they change what gets written:

1. **Not combative.** The absence of cross-effects (congruency × switch
   proportion, switchType × incongruent proportion) is a *scoping* statement —
   "we therefore focus on the two within-process adaptation effects" — not a
   dissociation claim. Do not build a figure or a paragraph around the null
   cross-effects. Do not run the independent-vs-dependent argument at all.
2. **Decoding is not a multivariate-superiority claim.** The claim is the weaker
   and true one: *adding electrode b to electrode a yields information that
   neither provides alone.* That is what a pooled decoder shows, and it is not
   undercut by §1.1 of the simplification plan (cross-electrode covariance is
   destroyed by the pseudopopulation, so there is no trial-level-covariance claim
   to make — and we are not making one). Donos et al. 2022 is the citation for
   "a classifier detects structure the cluster test misses."
3. **"Overlapping tissue, separable codes" is a publishable answer**, and it is
   the most likely one in frontal cortex. Pre-commit to reporting it. The anatomy
   analyses are powered enough to say "we conditioned on coverage and found no
   spatial reorganization" *only if* the noise ceiling is reported alongside
   (§5.4).

---

### 1. What already exists

| Piece | Where | Note |
|---|---|---|
| Behavioral LWPC/LWPS | `stats/erin_linear_mixed_effects_model.py`, `combinedData.csv` | done; **check the source**: that script is a post-error model with no congruency × proportion term, and its `blockType` map swapped blocks A and D until 2026-09-27. Per-participant values come from `behavioral_lwpc_lwps_magnitudes` (both positive on `combinedData.csv`: LWPC +123 ms, LWPS +97 ms; [`archive/a6_brain_behavior.md`](archive/a6_brain_behavior.md) §1.1) |
| LWPC / LWPS power traces | `power/power_traces.py`, `dcc_scripts/power/` | done |
| LWPC / LWPS decoding | `decoding/`, `dcc_scripts/decoding/run_decoding_dcc.py` | done |
| Per-electrode continuous LWPC/LWPS scores | `stats/stability_flexibility_segregation.py` → `compute_sensitivities_per_split` with `contrast_mode='proportion'` | done, **this is the input to all of §5–§8** |
| Split-half noise ceiling | `split_resolved_corr` → `reliability_x`, `reliability_y` | done |
| Scatter + leverage diagnostics | `stats/segregation_scatter.py` | done — this is "my lwpc vs lwps scatterplot" |
| Responsiveness (power) control | `add_responsiveness` + `prepare_continuous` | **already implemented**; see §9.1 |
| Categorical group × ROI enrichment, coverage-conditioned | `stats/stability_flexibility_anatomy.py` → `roi_group_enrichment_test` | done, categorical only |
| Brain rendering of electrode groups | `plot_selectivity_groups_on_brain` | done, categorical colours only |
| Cross-decode machinery (same trials, two labellings) | `decoding/cross_decoding.py` | done — but **not** what §4 needs |
| Two-accuracy-trace comparison | `accuracy_stats.do_time_perm_cluster_comparing_two_true_bootstrap_accuracy_distributions` | done |
| Timing (onsets, jackknifed difference) | `stats/stability_flexibility_timing.py` | done, optional this week |

Everything marked **new** below is the week's work.

---

### 2. N2 — direction tests on the adaptation effects

**Do this first. It is hours, and everything downstream assumes its answer.**

The power traces establish that an LWPC/LWPS interaction exists in lPFC. They do
not say which way it goes, and "concurrent regulation" is a claim about
*direction*: a list-wide manipulation that increases control should **shrink** the
congruency effect in mostly-incongruent blocks and **shrink** the switch cost in
mostly-switch blocks.

Report, per effect, the two simple effects and their difference:

```
LWPC:  (i − c | 25% incongruent)   vs   (i − c | 75% incongruent)
LWPS:  (s − r | 25% switch)        vs   (s − r | 75% switch)
```

- **Unit of inference is the electrode, pooled across subjects — no subject term
  in the null.** Score both simple effects per electrode over the lPFC electrode
  set and the pre-specified window, then a one-sample **sign-flip permutation on
  the per-electrode difference-of-differences**, electrodes exchangeable.

  This matches the power traces §2 exists to interrogate, and that consistency is
  the argument.
  `create_list_of_single_channel_evokeds_across_subjects_for_roi_and_condition`
  (`power/evoked_builders.py`) extracts one trial-averaged evoked per electrode
  and `extend`s them into a flat list — subject identity is discarded at that
  line — and `time_perm_cluster_between_two_evokeds` then runs
  `time_perm_cluster(..., axis=0, permutation_type='independent')` on the
  resulting `(n_electrodes, n_times)` array, permuting condition labels along the
  electrode axis. §2's statistic is the same object: a mean over electrodes whose
  SE comes from between-electrode spread. Holding the kill switch to a stricter
  null than the traces it validates would let it fail a direction those traces
  already reported — an incoherent thing to build.

  Note the §2 test is the **paired** form of that null (the
  difference-of-differences is formed *within* electrode before the test), so it
  is more powerful than the trace null as currently configured, not a relaxation
  of it. §9.4 shows the traces can be switched to the same paired null with one
  line, at which point §2 becomes simply the windowed case of the trace test.
  For the time course, `stability_flexibility_timing.interaction_time_course`
  already produces the per-electrode DoD trace and `_combine_electrode_traces`
  collapses it.
- **State what pooling costs, rather than pretending it is free.** Electrodes
  within a subject are correlated, so the effective N sits below the electrode
  count by roughly the design effect `1 + (m̄ − 1)·ICC`. At ~174 lPFC electrodes
  across 12 subjects (m̄ ≈ 14.5), an ICC of 0.1 puts the effective N near 74 and
  an ICC of 0.3 near 34. **The consequence is an optimistically small p-value,
  not a wrong sign** — and §2's output is a *direction*, cross-checked against
  behavior and against each simple effect's own sign, so an inflated p changes
  nothing about the verdict. This is the general rule for the plan: pooling
  without a subject term costs an optimistic p-value in §2, the power traces and
  the decoding, and that is acceptable. It is **not** acceptable on the
  LWPC–LWPS correlation (§5.1), where between-subject SNR offsets can reverse the
  sign and manufacture the effect outright. Optimistic p on a sanity check and a
  fabricated effect on a headline claim are different categories of error.
- **Report `n_electrodes` and `n_subjects` together**, plus two cheap leverage
  checks — kept as *descriptives*, since they are what actually protects this
  result, not the p-value: the per-subject direction tally (how many subjects'
  electrode averages point the expected way), and a leave-one-subject-out sweep
  (§9.2). lPFC coverage is skewed, so LOSO is what rules out a one-subject
  result. Subject-level aggregation is not the alternative: a paired t over ~12
  subjects has ~11 df and too little power to serve as a kill switch.
- **Report each simple effect's own sign and significance**, not just the
  interaction. Two simple effects with the same sign and different magnitude is
  the expected adaptation pattern; a sign flip is a different (and more
  interesting, and more suspicious) result.
- Use the **cell-balanced** scoring (`_interaction_effect` with equal cell
  weights — the default in `contrast_mode='proportion'`). The 75/25 design makes
  trial-count-weighted contrasts leak the main effect into the interaction; see
  simplification plan §2.2b.

- **Implemented** as `statistical_method='time_perm_cluster_interaction'`
  (`dcc_scripts/power/power_traces_dcc.py`). One run emits all three tests per
  ROI: both simple effects and the difference-of-differences, each cluster-
  corrected across time on the pooled-electrode unit. Orientation is pinned
  LOW-proportion-minus-HIGH by selecting the subtraction pairs by name, so a
  POSITIVE effect is the predicted shrinkage. Note this is the opposite sign
  from `windowed_anova._signed_contrast_per_window` and from
  `W_INTERACTION` in the segregation module, both of which compute high−low.
  Requires `STAT_FUNC_CHOICE = 'ttest_rel'` (→ `permutation_type='samples'`);
  the design is paired and `'independent'` throws the pairing away. Each of the
  three tests gets its own figure (traces + that test's own cluster bar) under
  `n2_direction_tests/<roi>/`, and its own npz with the mask, cluster p-values
  and the signed delta; see `archive/n2_direction_tests.md` §6.

**Kill switch.** If the two adaptation directions disagree with the behavioral
ones, stop and re-read the epoch metadata before running anything in §3–§8. This
check costs an afternoon and protects the whole week.

---

### 3. N3a — LWPC / LWPS decoding (already run; what to add)

Nothing structural. Three reporting additions:

1. **Report trial counts per decoder.** LWPC and LWPS decoders that differ in n,
   class balance, fold count, or feature set cannot have their accuracies
   compared. The limiting cells are known (simplification plan §1.2: `i_MC_MS`
   at 11/class caps the 25%-incongruent decode). If the two decoders are not
   matched, either match them by subsampling to the common minimum and averaging
   over subsamples, or state that the accuracies are not compared to each other.
2. **The two-true-traces test is legitimate.** Comparing two above-chance
   accuracy traces is fine —
   `do_time_perm_cluster_comparing_two_true_bootstrap_accuracy_distributions`
   already does it. One caveat that decides whether the p-value means anything:
   the exchangeability unit must be the resample that both traces share, and
   folds/repeats/bootstraps are **resampling replicates, not biological
   observations**. Do not report n = (folds × repeats × bootstraps).
3. **Pre-stimulus window is the artifact meter.** Congruency cannot be decodable
   before the stimulus. Any pre-stimulus cluster in a congruency decode is a
   confound readout, not a result — see `decoding.md` › Cross-decoding controls §5 and
   analysis_guide §17's standing caveat.

---

### 4. N3b — block-transfer cross-decoding (the new analysis)

> **Implemented for X1, X2, X2b, and X3.** See `decoding.md` › N3b block transfer for what was
> built, how to run it (`dcc_scripts/decoding/submit_block_transfer_dcc.sh`)
> and how to read the output. The build differs from the §4.2 sketch in two
> ways. It uses a `test_only` mask on the existing decoder instead of a
> `groups=` splitter. It loads a pooled, design-specific 2×2 condition set and
> balances the four contrast × transfer-level cells.

This is the analysis worth adding, because it is the *decoding analogue of the
adaptation effect itself*, which the existing A4 (train congruency → test
switchType) is not. A4 asks whether conflict and switching share a coding axis;
that is a base-effect question and it belongs in the supplement.

#### 4.1 The designs

| Design | Train | Test | Reads as |
|---|---|---|---|
| **X1 (primary)** | congruency, in 25%-incongruent blocks | congruency, in 75%-incongruent blocks (and reverse) | LWPC as a **cross-condition generalization failure**: if block context reconfigures the congruency code, transfer drops below the within-block ceiling |
| **X2 (primary)** | switchType, in 25%-switch blocks | switchType, in 75%-switch blocks (and reverse) | the same for LWPS |
| **X2b (reciprocal control)** | switchType, in 25%-incongruent blocks | switchType, in 75%-incongruent blocks (and reverse) | switch coding across the block factor used by X1; reciprocal counterpart to X3 |
| **X3 (positive control)** | congruency, in 25%-switch blocks | congruency, in 75%-switch blocks | congruency across a factor that should **not** reconfigure it. Same ROI, same trial-count regime, same effect-size regime as X1 — this is what makes a null X1 interpretable |
| **X4 (positive control)** | big letter, task = global | big letter, task = local (occipital) | validates the transfer **code path** on a signal that must be there. Caveat: on congruent trials big and small letter are confounded, so this is a code-path control, not a claim about global-specific coding |
| **X5 (optional)** | incongruent proportion (25 vs 75, collapsing congruency) | switch proportion (25 vs 75, collapsing switchType) | do the two block-context signals share an axis? Orthogonal factors of the same 2×2, so it is well posed |

X1, X2, X2b, and X3 are implemented. The letter-identity X4 remains a proposed
code-path control; X5 remains optional.

#### 4.2 Implementation

`build_cross_decoding_arrays` constructs **two labellings of the same trials**
and lets `StratifiedKFold` inside `cv_cm_jim_window_shuffle` make train and test
disjoint. N3b is the other shape: **one labelling, two disjoint trial
populations** (the blocks), where which trials train and which test is *fixed by
the design*, not by the fold.

The implemented path keeps the existing splitter but restricts it to the
training population. Concretely:

```
block_transfer.prepare(...)
    -> data, labels, transfer level, condition strata, balance group

Decoder.cv_cm_jim_window_shuffle(..., test_only=mask)
    -> cut folds only among unmasked training-level trials
    -> score every fold's classifier on all masked test-level trials
```

`shuffle=True` keeps working unchanged and remains the right null (permute train
labels, refit). Each resample balances the four contrast × transfer-level cells,
then optionally centers each transfer level. Synthetic tests assert that a
planted shared code transfers and a planted block-specific code does not.

#### 4.3 Two things that will decide whether X1/X2 mean anything

**(a) Block offset is the dominant threat, and it is specific to this design.**
Training in one block and testing in another means any tonic, block-level HG
difference shifts the test cloud along a direction the classifier never intended
to use. The baseline in this dataset carries exactly that confound by
construction (simplification plan §1.4: a random 0.5 s pre-stimulus baseline,
z-scored with statistics pooled across all trials, in a design where
`incongruentProportion` *is* the block). So:

> **Center features within block** — per channel, per block, subtract that
> block's mean over trials — before the transfer, and report the transfer with
> and without.

Without centering, a null transfer is uninterpretable: it could be code
reconfiguration or it could be a DC shift. With centering, the block-identity
information is removed by construction and what remains is the geometry
question. Note that this deliberately discards the tonic block effect, which may
itself be the proactive-control signal — that is undecidable in a blocked design,
which is why both versions get reported.

**(b) The within-block ceiling is mandatory.** A transfer accuracy is only
readable against the within-block accuracy on the *same* trials, matched for n:

```
report, always, as a pair:
  within-block congruency decoding, 25% blocks     (trained and tested in 25%)
  transfer 25% → 75%
```

If within-block congruency decoding sits at 0.57 against a 0.5 null, a null
transfer says nothing — there was not enough signal to transfer. This is the same
logic as the split-half noise ceiling in the segregation analysis (§5.4), and
`decoding.md` › Cross-decoding controls §2 states the decision rule.

#### 4.4 Check the joint cell counts before running anything

X1 splits an already-thin design. The four-way joint cells (congruency ×
switchType × inc-proportion × switch-proportion) lose trials fast, and
`subsample_to_min_trials_per_condition` takes the minimum **across channels**, so
one bad electrode caps the ROI. Known limiting cells put the 25%-incongruent
congruency decode at ~22/class *pooled over switch proportion*; X1 restricted
within block is where that binds.

Run the count first (`tests/analysis/decoding/test_cross_decoding.py::test_all_four_joint_cells_are_populated_and_balanced`
is the shape of the check; the real version reads the per-stratum counts out of
the run log). **If the within-block decode is itself at chance, X1 is not
runnable and no amount of control analysis fixes that** — say so and move the
week's remaining time to §5–§8.

---

### 5. N4 — per-electrode continuous scores → anatomy (the primary anatomical test)

#### 5.1 Scores

Already implemented. `compute_sensitivities_per_split(df, contrast_mode='proportion')`
gives, per electrode, an LWPC score (`x`) and an LWPS score (`y`) on disjoint
halves, and `average_over_splits` collapses them for mapping and plotting.

Requirements that are already met and should be stated in Methods rather than
re-engineered:

- **signed, balanced effect size**, not a p-value (sample-size dependent) and not
  a raw F (unsigned). `_interaction_effect` is an equal-cell-weight
  difference-of-differences divided by the pooled within-cell SD.
- **cross-validated / disjoint-half estimation**, so the score is not read at a
  peak selected by the same contrast.
- **electrode set is anatomical**, not effect-selected (simplification plan §2.6).
  Do not select LWPC- or LWPS-significant electrodes before asking where the
  effects are — that makes the answer partly a property of the selection rule.
  Note also the practical reason: there are too few individually significant
  LWPC/LWPS electrodes to do anatomy on directly.

**Pool electrodes across subjects for the maps and the anatomy model, and put
the two effects on a common scale with ONE pooled scaling per effect — not a
within-subject z-score:**

```python
# one scale factor per EFFECT, computed across all electrodes pooled
for src, dst in (("lwpc_score", "lwpc_s"), ("lwps_score", "lwps_s")):
    sd = brain_table[src].std(ddof=1)
    brain_table[dst] = brain_table[src] / sd if np.isfinite(sd) and sd > 0 else np.nan
```

Three reasons this is the right shape, in descending order of how much they cost
if ignored:

1. **A within-subject z-score is degenerate at these electrode counts.** With
   **2 electrodes** in a subject, `std(ddof=1)` forces the two z-scores to
   *exactly* ±0.707 whatever the data — all magnitude information in that
   subject is destroyed and replaced by a symmetric pair of extremes. With **1
   electrode** the SD is `NaN`, so the subject is **silently dropped from the
   brain map**. lPFC has several subjects in exactly that range, so this is not a
   hypothetical. Pooled scaling has neither failure mode.
2. **The scores are already commensurate.** `_interaction_effect` is a
   difference-of-differences divided by the pooled within-cell SD — a
   standardized, unit-free, *d*-like effect size for both LWPC and LWPS. The only
   thing left to equalize before differencing is their overall marginal spread,
   and a single pooled scale factor per effect does exactly that.
3. **Subject gain is handled by the null, not by rescaling.** §5.2's null is a
   within-electrode swap of the two effect labels, which preserves subject,
   coverage, location and the electrode's own responsiveness *exactly*. A subject
   with better SNR has larger |LWPC| **and** larger |LWPS|, and the swap carries
   that through untouched, so it cannot manufacture an anatomy × effect-type
   interaction. The `(1 | subject)` term in §5.2 and the LOSO sweep in §9.2 are
   the remaining guards, and they are the right ones.

This is consistent with §9.2: electrode-weighted inference pooled across subjects
is acceptable and standard — what makes it safe is the leverage check, not
per-subject normalization.

**The one place a within-subject operation stays is the LWPC–LWPS correlation
(§5.4 / the scatter), and there it is centering, not z-scoring.** That is the one
number pooling can genuinely invent: a subject high on both axes for SNR reasons
produces a positive pooled correlation that is a subject-level gain effect, not
electrode-level co-localization. `prepare_continuous` already centers within
subject, and centering is safe at small n in a way z-scoring is not — a
1-electrode subject lands at (0, 0), contributing zero to the covariance
numerator and to both variance sums, so it leaves `r` numerically unchanged
instead of being dropped. You do not have to take a position on this in the
abstract: `joint_scatter_diagnostics` already returns `corr` and
`corr_within_subject` side by side. Report both; if they agree, say so in
Methods and pool.

**Check `min_elec` before reading any correlation.** `prepare_continuous` and
`split_resolved_corr` both default to `min_elec=3`, which drops **whole
subjects**, not marginal electrodes. That filter is a bigger lever on the
effective N than anything in the pooling question above, so sweep it over
{1, 2, 3} and report the sensitivity alongside the primary correlation.

#### 5.2 The test, and the fallacy it has to avoid

**The question is an interaction: effect type × anatomy.** Showing LWPC is
significant in region A while LWPS is not, and concluding a dissociation, is the
difference-of-significance fallacy (Nieuwenhuis, Forstmann & Wagenmakers 2011).
Whatever the model, effect type and anatomy go in the same model with an explicit
interaction term.

Two forms, both worth reporting:

**Categorical (primary).** Relative score `Δ = lwpc_s − lwps_s` per electrode
(the pooled-scaled scores of §5.1), tested against ROI / Destrieux parcel:

```
Δ_ij  ~  roi_j  +  responsiveness_ij  +  (1 | subject_i)
```

conditioned on coverage exactly as `roi_group_enrichment_test` already does:
drop ROIs covered in fewer than `min_subjects` subjects, and build the null by
permutation that holds each electrode's ROI fixed.

**The null is a within-electrode swap of the two effect labels.** For each
electrode, randomly exchange its LWPC and LWPS score, recompute Δ, recompute the
statistic. This is the right null because it preserves — exactly, not
approximately — every nuisance structure: subject, coverage, electrode location,
the electrode's overall responsiveness, and the marginal distribution of both
effects. Only the *assignment of effect type* moves, which is precisely the
interaction being tested. Do **not** shuffle locations between LWPC and LWPS;
that null breaks coverage and answers a different question.

**Continuous (secondary).** Regress Δ on MNI coordinates:

```
Δ_ij ~ y_ij + z_ij + x_ij + responsiveness_ij + (1 | subject_i)
```

separately per hemisphere. This is the "LWPC sits anterior to LWPS" claim stated
as an axis rather than as a point, and it is more robust than any centroid (§7).
Coordinates come from `jim_mri.subject_to_info(subject)` → montage `ch_pos`
(after `force2frame`), the same path `plot_selectivity_groups_on_brain` uses to
place electrodes.

#### 5.3 Implementation gap

`stability_flexibility_anatomy.py` is categorical throughout — `attach_roi`
derives a 4-way `group` from binary S/F flags, and `roi_group_enrichment_test`
takes a contingency table. The continuous arm needs:

```
new in stability_flexibility_anatomy.py:
  attach_scores(elec_df, electrodes_to_rois, electrodes_to_anat=None,
                electrodes_to_coords=None)      # same join as attach_roi, no S/F
  relative_score_roi_test(scores_with_roi, coverage, min_subjects=3,
                          n_perm=10000)          # Δ ~ roi, within-electrode swap null
  relative_score_coordinate_test(scores_with_roi, n_perm=10000)  # Δ ~ coords
```

Reuse `electrode_ids`, `build_electrode_roi_map`, `build_electrode_anat_map`,
`build_coverage_matrix` and `restrict_to_roi` unchanged — the join and the
coverage bookkeeping are the fiddly parts and they already work.

#### 5.4 The noise ceiling decides what a null means

`split_resolved_corr` already returns `reliability_x` and `reliability_y`. The
spatial version of the same argument:

> If within-LWPC split-half spatial r = 0.40 and LWPC-vs-LWPS spatial r = 0.35,
> the two maps are **as similar as the noise permits** — same anatomy. If within
> is 0.40 and between is 0.05, they are distinct.

Without the ceiling, "the maps do not correlate" is indistinguishable from
"neither map is measured well enough to correlate with anything" (Nili et al.
2014). Report the ceiling next to every spatial comparison in §5–§8. This is
non-optional and it is the single most common way this kind of analysis gets
rejected.

---

### 6. N4 — brain maps of the continuous scores

Five surfaces, from the same table:

1. signed LWPC effect
2. signed LWPS effect
3. |LWPC|
4. |LWPS|
5. `lwpc_s − lwps_s` (the relative map)

Map 5 is the one that carries the argument; 1–4 are what a reader needs to check
that 5 is not being driven by one effect's magnitude alone.

**Implementation.** `plot_selectivity_groups_on_brain` colours by discrete group.
It needs a continuous sibling that takes a per-electrode scalar and a diverging
colormap, reusing the same `plot_on_average` / global-index path so the figures
stay comparable with the existing coverage figures. Keep the graceful
off-cluster degradation (the renderer needs MNE + PyVista + the recon templates).

Note for the centroid step: a center of mass needs **non-negative** weights, so
it uses maps 3–4, never 1–2.

---

### 7. Centroids — descriptive only

Demote this. A single pooled cross-subject centroid is not a defensible primary
test, for four reasons that all apply here:

1. Subjects with more electrodes dominate the **location estimate itself** — a
   pooled centroid is pulled toward wherever the densest implant happens to sit.
   Note this is *not* the electrode-weighting question settled in §2 and §5.1: a
   pooled effect score with a within-subject null and a LOSO sweep (§9.2) is
   fine, whereas coverage moves a centroid's estimate and not merely its
   variance, which no null can undo.
2. Coverage is clinically determined, so a pooled centroid can reflect
   implantation strategy rather than physiology.
3. A centroid need not land in cortex at all (bilateral distributions put it near
   the midline; it can fall in white matter or a ventricle).
4. Signed scores cancel — as the denominator approaches zero the "center" leaves
   the electrode distribution entirely.

The defensible version, as a **secondary descriptive** panel:

- one LWPC center and one LWPS center **per subject**,
- **separately per hemisphere**,
- over the **same electrodes**, with **non-negative weights** (|scores|),
- compared **within subject**,
- null = **within-electrode swap of the two effect labels** (same null as §5.2),
- prefer a **medoid** — the observed electrode with the smallest weighted
  distance to the others — so the reported location is a real recording site.

Report it as "LWPC's weighted center sits N mm anterior to LWPS's, within
subject" with the permutation p. The coordinate regression in §5.2 makes the same
claim without a centroid, and it is the one to lead with.

---

### 8. Haufe-transformed decoder patterns — convergent evidence, run last

Worth doing (it is what the advisor asked for) and worth labelling honestly:
**complementary evidence that distributed populations carry each form of
adaptation, not the primary anatomical localization.**

#### 8.1 Why raw weights will not do

Raw LDA weights answer "which linear combination best separates the classes,"
not "which electrodes carry the activity." With correlated features a decoder can
assign a large weight to a noise-cancelling electrode with no class information,
a small weight to a strongly informative but redundant one, opposite signs to
correlated neighbours, and unstable signs across folds. The fix is the forward
model (Haufe et al. 2014): multiply the covariance of the training features by
the weight vector, in the original input space.

#### 8.2 The procedure, in the order the pipeline forces

Per fold, per window:

1. **Unwind PCA**: `w_scaled = clf.coef_ @ pca.components_` → length n_channels ×
   n_timepoints.
2. **Unwind the scaler**: divide by the scaler's per-feature scale
   (`scaler.scale_`). The project pipeline is `scaler → pca → clf`
   (`decoder.py:82`, `named_steps['scaler'|'pca'|'clf']`), so both steps are
   needed.
3. **Haufe transform**: `a = Σ_X w`, with `Σ_X` the covariance of that fold's
   **training** features in raw electrode × time space.
4. **Pin the sign**: fix the LDA class order explicitly (the same class is
   always +1) so patterns are sign-comparable across folds.
5. **Average across folds in raw feature space, never in PC space.** The PCA is
   refit every fold, so the basis rotates and flips between folds and averaging
   PCA coefficients is meaningless.
6. Reshape to channels × time, reduce over the analysis window to **one scalar
   per electrode**, and L2-normalize the pattern to unit norm — this removes the
   overall accuracy/scale difference between the LWPC and LWPS decoders, which
   otherwise dominates any comparison.

Compare the two patterns by **spatial correlation** and by the §5 anatomy tests,
against the **within-electrode swap null** and the **split-half ceiling**. You
cannot back-project a *difference of accuracies* — that has no weight vector. Two
decoders, two patterns, normalize, then compare.

Back-project each effect at **its own peak window** (the effects have different
timing) and report a common-window version as a robustness check. Match the two
decoders on trial count, class balance, CV folds, and feature set before
comparing.

#### 8.3 Implementation gap and the standing caveat

`_window_and_predict_minimal` calls `self.fit(...)` then `self.predict(...)` and
discards the model each fold. Collecting patterns needs a variant of that loop
that stores the unwound, sign-pinned pattern per (fold, window). Budget most of a
day including the round-trip test: plant a known pattern in
`synthetic_roi_labeled_arrays`, back-project, confirm recovery.

**Caveat to write into the figure caption.** PCA at 80% explained variance mixes
channels, so the back-projection is spatially blurred and is therefore *weaker*
evidence about anatomy than the per-electrode effect maps. Keep it convergent.

---

### 9. Controls that apply across the whole plan

#### 9.1 Power / responsiveness

Already implemented, and the answer to "this needs to be controlled for power" is
that it largely already is: `add_responsiveness` computes `mean |HG|` per
electrode (a gain proxy, and deliberately **not** `|mean HG|`, which is a
function of the very effects being controlled — simplification plan §2.2c), and
`prepare_continuous` residualizes both scores on it before correlating.

Two upgrades for the manuscript:

- Pass an **explicit** `responsiveness=` — the baseline-vs-signal cluster
  statistic — rather than relying on the default proxy.
- Add responsiveness as a **covariate** in the §5.2 anatomy models, not only as a
  pre-residualization of the scores. A region with globally larger HG would
  otherwise show up as a region with larger scores.

If a reviewer asks for a stronger version: regress the electrode's mean HG out of
each trial's HG before scoring. Report it as a robustness check, not the primary.

#### 9.2 Subject-level sanity on every pooled number

`segregation_scatter.joint_scatter_diagnostics` already computes per-subject
correlations, leave-one-subject-out range, the most influential subject, the
drop-top-2%-of-electrodes value, the within-subject correlation, and the maximum
subject share of electrodes. Run it on the anatomy tables too, or at least
report per-subject counts and a leave-one-subject-out sweep next to every pooled
anatomical statistic. Electrode-weighted inference across subjects is acceptable
and standard — but only after checking that two subjects are not supplying the
result.

#### 9.3 Baseline / block effects

Two checks, both already specified:

- **Per-trial baseline re-run** of the power traces as a robustness check
  (simplification plan §2.4): subtract each trial's own baseline mean, keep a
  pooled per-channel SD. Do not read the flattened pre-stimulus window as
  evidence — the baseline is drawn from inside it.
- **Show the block effect directly** rather than treating it only as nuisance:
  compare blocks in the power traces and in decoding, and compare the first ~10
  trials of a block against the last ~10 as a within-block adaptation-time
  descriptive. `power/block_diagnostics.py` and
  `dcc_scripts/power/diagnose_block_effects.py` already exist for this.

The block-centering decision in §4.3(a) is the same issue reaching the decoder.
Keep the treatment consistent across §3, §4 and §5, and say which one the primary
numbers use.

#### 9.4 The power traces run an independent permutation on a paired design

**Verified against `ieeg.calc.stats.time_perm_cluster`.** `permutation_type` is
forwarded unchanged into `scipy.stats.permutation_test`, so `'independent'`
pools the observations of both samples along `axis` and randomly re-partitions
them. Every electrode contributes an evoked to **both** conditions, so the design
is paired and the null is carrying between-electrode variance — electrodes differ
enormously in overall HG amplitude — that pairing would cancel. The traces are
therefore **losing sensitivity**. This is conservative, not anti-conservative:
nothing already reported is called into question by it.

**This is a configuration choice, not a bug, and the paired path is already
wired.** `dcc_scripts/power/run_power_traces_dcc.py` sets
`STAT_FUNC_CHOICE = 'ttest'`, which resolves to `PERMUTATION_TYPE =
'independent'`. The `'ttest_rel'` branch in the same block resolves to
`PERMUTATION_TYPE = 'samples'`, and the `mean_diff` branch carries the comment
"Choose based on whether the observations are matched." One line switches the
statistic and the permutation type together.

**The switch also makes §2 and the traces the same procedure.** For two samples,
scipy's `'samples'` permutation randomly swaps the paired observations, which for
a difference statistic is exactly a sign-flip on the per-pair difference — the
test §2 specifies. Under `'ttest_rel'` / `'samples'`, §2 stops being "the paired
form of the trace null" and becomes the windowed case of it: same unit (electrode,
pooled across subjects), same null family.

Two checks before flipping, neither yet done:

1. **Assert the pairing is real.** `time_perm_cluster` calls
   `make_data_same(sig2, sig1.shape, axis, -1, True, rng)` before testing, and
   `'samples'` pairs whatever sits at matching indices. The two evokeds are built
   by the same loop over the same subjects and electrode dict so the order should
   match, but a mismatch would make the paired test *wrong* rather than merely
   conservative. Add `assert evoked_cond1.ch_names == evoked_cond2.ch_names` to
   `time_perm_cluster_between_two_evokeds` — worth having under either mode.
   
   **Check 1 is now implemented** as a `ValueError` at the top of
  `time_perm_cluster_between_two_evokeds`, raised only under
  `permutation_type='samples'`.

2. **Smoke-test `ttest_rel` through the vectorized path** on one ROI before a
   full sweep. `_handle_stat_func` will take its "stat_func returns a tuple"
   branch for scipy's `ttest_rel`, and `vectorized=True` batches the input.

Minor, unrelated, and not worth fixing on its own: `time_perm_cluster_between_two_evokeds`
defaults to `stat_func=None` and forwards it, overriding `time_perm_cluster`'s own
`stat_func=ttest` default and reaching `inspect.signature(None)`. The DCC path
always passes `stat_func` explicitly, so this only bites a direct call with
defaults from a notebook.

---

### 10. Schedule (one week)

Sequenced so the cheap things that can invalidate expensive things run first.

| Day | Work | Gate |
|---|---|---|
| 1 | §2 direction tests. §4.4 joint-cell trial counts. §9.2 per-subject sanity on the existing scatter. | Directions match behavior? Is the within-block decode above chance? |
| 2 | §5.1 build the score table; §5.3 `attach_scores` + the join to ROI/anat/coords. §6 continuous brain maps (maps 1–5). | Score table joins cleanly to coordinates for every subject |
| 3 | §5.2 the categorical ROI interaction test + within-electrode swap null; §5.4 the ceiling. | Ceiling reported next to every r |
| 4 | §4.2 implement the block-transfer splitter + synthetic test. | Planted shared code transfers; planted block-specific code does not |
| 5 | Run X1, X2, X3 with the §4.3 pair (within-block ceiling + transfer), centered and uncentered. X4 if time. | `decoding.md` › Cross-decoding controls checklist filled in |
| 6 | §8 Haufe back-projection + round-trip test; spatial comparison against the §5 maps. | Recovery test passes before touching real data |
| 7 | §5.2 continuous coordinate model, §7 descriptive centroids/medoids, figures, Methods paragraphs. | — |

**Cut in this order if the week compresses:** §7 centroids → §5.2-continuous
(coordinates) → §8 Haufe → X4/X5. Do not cut §2, §5.4, or the §4.3 ceiling —
those are what make the rest reportable.

---

### 11. What is deliberately not in this plan

| Dropped | Why |
|---|---|
| Independent-vs-dependent framing; cross-effect nulls as a result | Not the narrative. Scope statement only. |
| Electrode-count pie charts per group | Weak evidence, and counts are small. The continuous score map answers the same question better. |
| Anatomy restricted to individually-significant LWPC / LWPS electrodes | Too few electrodes, and selecting on the effect biases the location question. |
| Pooled cross-subject centroid as a primary claim | §7's four failure modes. |
| Per-electrode single-channel decoding accuracy maps | Answers §5's question at ~n_electrodes× the compute. |
| ROI-restricted decoding with electrode-count matching; ROI ablation / knockout | Genuinely good analyses (they capture multivariate contribution the univariate map misses) — but each is a full decoding sweep, and the week does not have room. Note them as the obvious extension if a reviewer asks "which electrodes *uniquely* drive decoding." |
| A4 label transfer (congruency ↔ switchType) in the main text | Base-effect geometry, not adaptation. Supplement, honestly labelled. |
| Low-frequency bands | Needs the longer / pre-block baseline re-run first (the [figure plan](#figure-plan)). Not this week. |

---

### 12. What to claim, and what not to

**Can claim, if the results support it:**

- Both adaptations are present concurrently, in behavior and in lPFC high gamma,
  with their directions reported.
- Distributed lPFC activity carries decodable information about each adaptation —
  including information not available from any single electrode.
- Where a transfer is run *and* its within-block ceiling is above chance: block
  context does (or does not) reconfigure the congruency / switch code.
- Where anatomy is tested as an interaction, conditioned on coverage, with the
  ceiling reported: the two effects are (or are not) organized differently across
  lPFC.

**Cannot claim:**

- "The mechanisms are independent." A null correlation plus two significant main
  effects is not a dissociation. Independence needs reliable within-domain
  patterns for both effects *and* an interval excluding a meaningful shared
  effect.
- A dissociation from two separate significance tests without the interaction
  term (Nieuwenhuis et al. 2011).
- Anything about trial-level cross-electrode covariance. The pseudopopulation
  destroys it by construction (simplification plan §1.1).
- That back-projected decoder patterns localize the effects. They are convergent
  evidence, blurred by the PCA.
- That a null transfer means no shared code, without the within-block ceiling.

**Most likely honest headline:** *overlapping lPFC tissue, separable coding
axes* — concurrent regulation implemented in an intermixed population rather than
in segregated substrates, with the anatomical analysis (continuous scores,
coverage-conditioned, interaction-tested) reported as convergent evidence that
the overlap is not an artifact of electrode coverage.

---

### 13. References this plan leans on

- **Haufe et al. 2014, NeuroImage** — forward activation patterns are
  interpretable, extraction filters (LDA weights) are not. §8.
- **Nili et al. 2014, PLoS Comput Biol** — noise ceiling; why a null pattern
  correlation needs one before it means "same anatomy." §5.4.
- **Nieuwenhuis, Forstmann & Wagenmakers 2011** — the difference-of-significance
  fallacy; why the anatomy test is an interaction. §5.2.
- **Bernardi et al. 2020, Cell** — cross-condition generalization performance,
  operationally defined. §4.
- **Kriegeskorte, Goebel & Bandettini 2006, PNAS** — "where is the information"
  framing, if ROI-restricted decoding is added later. §11.
- **Donos et al. 2022** — uni- vs multivariate methods on iEEG; the citation for
  "decoding detects structure the cluster test misses." §0.
- **Fu et al. 2022** — same/different populations for multiple conflict types,
  framed geometrically. The nearest template for the geometry arm.

---

## Simplification plan

*Analysis simplification plan — stability/flexibility shared vs. independent mechanisms*

Working plan produced from a diagnostic pass over the decoding and power-trace
pipelines (2026-09). Records what the diagnosis found, what to do instead, and
why. Companion to `analysis_guide.md` (which describes the pipelines as built);
this document argues for changing which of them is primary.

> **Framing superseded (2026-09).** The paper's narrative has moved from
> *shared vs. independent mechanisms* to **concurrent regulation of stability and
> flexibility, characterized in the brain** — see the
> [concurrent-regulation plan](#concurrent-regulation-plan),
> which is the active plan. Two consequences for this document: the
> independent-vs-dependent argument is retired (the absent cross-effects are a
> scoping statement, not a result), and §2.8's "optional, and probably omit"
> verdict on cross-decoding no longer holds — the *block-transfer* form of it
> (train congruency in one incongruent-proportion block, test in the other) is
> now a planned analysis, for the reason §2.8 itself gives. **Everything else
> here still stands**, in particular the estimator diagnoses in §1.1–§1.4 and the
> three bias fixes in §2.2/§2.2b/§2.2c, which the new plan depends on and does
> not re-derive.

**Scientific question (as originally posed).** Do stability adaptation (LWPC) and
flexibility adaptation (LWPS) rely on shared or independent neural mechanisms in
lPFC? Under the current narrative this becomes the descriptive question of
whether the two adaptation effects are expressed by overlapping or distinct
electrode populations — asked and reported without the dissociation framing.

---

### TL;DR

1. **The decoding pipeline, as constructed, cannot answer the question.** It
   builds synthetic pseudotrials by sampling each channel's trials
   independently, which destroys the trial-level cross-electrode covariance that
   would make it multivariate. What remains is close to a weighted univariate
   analysis wearing MVPA clothing.
2. **The analysis that does answer the question already exists in this repo**:
   `src/analysis/stats/stability_flexibility_segregation.py`, run via
   `run_joint_distribution_analysis(..., contrast_mode='proportion')`. Make it
   primary.
3. **Four estimator improvements are now implemented, but they do not close the
   confirmatory-analysis checklist.** Two were planned: the split aggregation is
   fixed (§2.2 — the
   disjoint-half correction was being forfeited by averaging the estimates
   before correlating them) and split-half reliabilities are reported (§2.3 —
   without them a null result is uninterpretable; with them, an equivalence test
   can potentially supply positive evidence for distinct patterns). Two more
   turned up while testing those, both
   invisible to the split because they bias the *signal* rather than the noise:
   main-effect contrasts are now cell-balanced (§2.2b), and the default
   responsiveness proxy no longer double-counts the effects it is meant to
   control for (§2.2c). Under a simulated true null the estimator moved from
   −0.25 … +0.62 to roughly ±0.07. The remaining load-bearing issues are
   block-aware splitting/permutation, subject-level population inference,
   time-binned similarity with across-time correction, optional rather than
   mandatory responsiveness adjustment, and calibrated interpretation of null
   estimates. The categorical arm also still scores main effects the old way
   (§2.2b, "What is still open"). See the implementation-status table in
   `archive/methods.md` › Segregation Methods.
4. **Leave the power traces alone.** Their structure is fine; the pain we found
   is specific to the pseudopopulation, which they don't use.
5. **Retire the block-context accuracy comparisons.** They are confounded by
   trial count and SNR, and they were never a direct test of shared mechanism.

---

### Part 1 — Diagnostic findings

Each finding is tagged with how confident to be: **[verified]** = read in the
code and traced; **[derived]** = arithmetic from verified values; **[open]** =
needs checking before relying on it.

#### 1.1 The pseudopopulation destroys cross-electrode covariance — [verified]

`labeled_array_utils.py:822-826`, inside the constructor that
`process_bootstrap` actually calls:

```python
for channel in all_channels_in_roi:
    channel_data = nan_removed_data_dict[condition_name][channel]
    sample_indices = rng.choice(len(channel_data), size=n_samples, replace=False)
    resampled_channels_for_condition.append(channel_data[sample_indices])
concatenated_chans = np.stack(resampled_channels_for_condition, axis=chans_axs)
```

Each channel draws its own trial indices. Pseudotrial row *i* is therefore a
chimera — channel A's trial 17 beside channel B's trial 4 — **even for two
electrodes in the same patient recorded simultaneously**.

What survives: each channel's condition-dependent mean and variance, and the
temporal structure within that channel's selected trial.

What is destroyed: simultaneous trial-by-trial covariance between electrodes,
coordinated population fluctuations, trial-level network states.

**Why this is the decisive finding.** A linear classifier on data with no
cross-channel covariance can only exploit each channel's marginal tuning. Its
information content is therefore close to that of a weighted sum of
per-electrode effects — which is what the power traces already measure, minus
the weighting. It is a legitimate form of pseudopopulation decoding, but it
answers "do electrodes collectively have condition-dependent tuning?" rather
than "does the trial-level population state carry the information?" Only the
second question justifies MVPA over a univariate contrast.

This also explains, retrospectively, why the block-split decoding accuracies
tracked trial count and SNR so closely: there was little genuine multivariate
signal for them to track instead.

#### 1.2 Trial counts are set by the worst channel, and differ across the cells being compared — [verified/derived]

`subsample_to_min_trials_per_condition` (`labeled_array_utils.py:761`) takes the
minimum valid trial count **across all channels in the ROI** for each condition.
One bad electrode caps the trial count for the whole ROI in that cell.
Conditions then land at different heights, `LabeledArray.from_dict` pads them to
a common height with NaN, and `data_prep.py` strips the padding — which is why
the `[NaN filter]` log lines report "79.4% dropped" for rare cells. That figure
is padding removal, not artifact rejection.

Because the surviving count per stratum is a property of the dataset rather than
of the run, the final n for any block-restricted split can be reconstructed by
replaying the balancing (`data_prep.py` steps 3–4) over the per-stratum counts
printed in the run logs. Doing so reproduces four actual runs exactly, so the
two unobserved cells below are trustworthy:

| contrast | block | final n/class | limiting cell |
|---|---|---|---|
| c vs i | MC (25% I) | 22 | `i_MC_MS` (11) |
| c vs i | MI (75% I) | 30 | `c_MI_MR` (15) |
| c vs i | MR (25% S) | 26 | `i_MC_MR` (13) |
| c vs i | MS (75% S) | 22 | `i_MC_MS` (11) |

Consequences for the four decoding panels:

- **Congruency × switchProportion** — MR = 26 vs MS = 22. The observed effect
  (25% S decodes better) runs *the same direction as the n difference*. That
  panel also carries a significant **pre-stimulus** cluster, in a window where
  congruency information cannot exist. Treat as a trial-count artifact.
- **Congruency × incongruentProportion** — MC = 22 vs MI = 30. The observed
  effect (25% I decodes better) runs *against* the n difference, so it survives
  this confound and is if anything understated.

#### 1.3 The parameter surface — [verified]

~20 parameters materially change the result before counting the optional
electrode-selection modes; ~45 with them. Two specific problems:

- `N_SHUFFLE_PERMS = 50` bounds the smallest resolvable p at 1/51 ≈ 0.02, while
  inference runs at one-tailed α = 0.025. That is at the resolution floor.
- `PERCENTILE`/`CLUSTER_PERCENTILE` (both 95) and `P_THRESH`/`P_CLUSTER` (both
  0.025) express two decisions in four parameters.

Feature count is also extreme: 174 electrodes × 64 samples = **11,136 features**
per pseudotrial against 22–30 observations per class. PCA is not optional at
that ratio, which makes `EXPLAINED_VARIANCE` consequential rather than cosmetic.

#### 1.4 The baseline carries a block-level confound — [verified]

`make_epoched_data.py:195` draws a random 0.5 s baseline window from within
−1.0–0 s; line 322 rescales with `mode='zscore'` using statistics **pooled
across all trials** per channel. So tonic block-level differences in HG survive
into the pre-stimulus window by construction. Since `incongruentProportion` *is*
the block in a blocked design, a sustained pre-stimulus separation is the
expected result, not a finding.

The asymmetry in the power traces confirms it: the switchType panel (varies
*within* block) shows no pre-stimulus cluster; the incongruentProportion panel
(block-level) shows one spanning the entire baseline. A single bad electrode
would contaminate both.

**Recommended control, not replacement:** per-trial baseline mean subtraction
with a pooled SD (see §2.4). Run it as a robustness check, because you cannot
determine from these data whether the tonic block difference is nuisance or is
itself the proactive-control effect — that is undecidable in a blocked design.

#### 1.5 Corrections — do NOT act on these earlier suggestions

Recorded so they aren't repeated:

- **"Uncomment the trial shuffle at `labeled_array_utils.py:236-240`."** Wrong.
  That code sits in `process_single_subject_labeled_array`, which
  `process_bootstrap` does not call. Trial sampling in the active path is
  already random. The fix would be a no-op.
- **"Surviving trials are each subject's chronologically first *k*."** Wrong,
  and it followed from the same misidentified path. Sampling is random
  (`rng.choice`).
- **"The minimum is across subjects."** It is across *channels* — stricter.
- **"Bootstraps are redundant with `N_REPEATS`."** Wrong. `N_REPEATS` re-splits
  the same trials into folds; `BOOTSTRAPS` changes which trials enter. They
  measure different variance components.
- **"Decode per subject instead of pooling."** Too aggressive for this dataset.
  lPFC electrode counts are heavily skewed and a per-subject decoder on 1–2
  electrodes sits at chance. The plan below keeps electrodes pooled and moves
  the *inference* unit to subject instead.

---

### Part 2 — The plan

#### 2.1 Primary analysis: joint-distribution segregation (already implemented)

`src/analysis/stats/stability_flexibility_segregation.py`, entry point
`run_joint_distribution_analysis`, with **`contrast_mode='proportion'`**.

This is **A2-continuous** in the existing battery. What it computes and why the
estimator is shaped the way it is are already documented — do not re-derive them
here:

| For | Read |
|---|---|
| what A2 does, step by step | `walkthroughs/stability_flexibility_battery.md` › Data flow walk-through §3b, §8 |
| how it relates to (and differs from) RSA | `walkthroughs/stability_flexibility_battery.md` › Data flow walk-through §10 |
| manuscript-ready Methods prose | `archive/methods.md` › Segregation Methods |
| where it sits among A1–A7 | `walkthroughs/stability_flexibility_battery.md` › Data flow walk-through §11 |

This document adds only the argument for making it **primary**, plus two defects
found in the implementation (§2.2, §2.3).

Why it is the right primary test:

- **It targets the adaptation question directly.** LWPC and LWPS are
  interactions — how the base effect changes with block proportion. That is what
  "stability/flexibility adaptation" means. Accuracy-in-context-A vs.
  accuracy-in-context-B is an indirect proxy for the same thing, mediated by
  signal, noise, trial count, and estimator behaviour.
- **It recovers what the ROI mean throws away — without needing trial-level
  covariance.** The ROI mean cancels when some electrodes push positive and
  others negative; asking whether the two effects land on the *same electrodes,
  in the same direction* does not. Note the vocabulary: this is **not**
  multivariate — each electrode's sensitivity is a scalar and there is no
  pattern dimension (`walkthroughs/stability_flexibility_battery.md` › Data flow walk-through §10 is right about this, and the
  representational-geometry question lives in A4). Its virtue here is precisely
  that it needs no within-trial cross-electrode structure, so §1.1 does not
  touch it.
- **It already handles two confounds that would otherwise dominate** — shared
  trial noise via disjoint halves, shared gain/SNR via responsiveness
  residualisation. *(As originally implemented the shared-noise correction did
  not survive the aggregation; fixed — see §2.2.)*
- **Inference already respects subjects** — within-subject centering plus
  within-subject permutation (`subject_clustered_corr`), and CMH stratification
  for the categorical conjunction. This is the piece the decoding pipeline never
  had: CV folds, repeats and bootstraps are resampling replicates, not
  independent biological observations, and treating ~25 accuracy curves as n=25
  overstates evidence badly.

Interpretation:

| result | reading |
|---|---|
| corr > 0 | shared / domain-general core |
| corr ≈ 0 | no evidence of a common spatial pattern |
| corr < 0 | segregated subpopulations |
| both effects reliable, corr ≈ 0 | adaptation happens in lPFC via spatially distinct electrode sets |

That last row is precisely what an ROI-mean power trace cannot reveal, and it is
the scientifically interesting outcome.

**Verified in code** (`compute_sensitivities_per_split`, `_stratified_half_split`,
`split_resolved_corr`): the half-split is stratified on the contrast cells and
genuinely disjoint; both cross directions are used, so the halves enter
symmetrically; the permutation null shuffles y within subject, preserving
between-subject structure. All as documented. The aggregation problem found in
the original implementation is fixed — see §2.2, and §2.2b for a further bias
found while testing that fix.

#### 2.2 The split aggregation — **fixed**

**Status: implemented.** `compute_sensitivities_per_split` + `split_resolved_corr`,
wired into `run_joint_distribution_analysis` as the primary `correlation`.

**The bug.** `compute_sensitivities` averaged x over the 200 splits and y over
the 200 splits, then returned one `(x, y)` per electrode which
`subject_clustered_corr` correlated. That aggregation forfeited the
disjoint-half correction entirely.

Within one split *k*, `x_k` and `y_k` come from disjoint trial sets, so their
sampling noise is independent — which is the whole design. But the average
contains K·(K−1) cross terms `cov(x_j, y_k)` with *j ≠ k*, computed on trial
sets that overlap by ~50%. Those terms do not vanish and they swamp the K
disjoint ones.

How completely they swamp them is the striking part. Across three simulated
regimes, the split-averaged estimator and the naive same-trial estimator agree
to three decimal places:

| regime | naive (all trials) | split-averaged (old) | within-split (new) |
|---|---|---|---|
| A | −0.2777 | −0.2780 | −0.2074 |
| B | +0.6153 | +0.6157 | +0.4866 |
| C | +0.0591 | +0.0609 | +0.0535 |

200 splits bought nothing at all. (Regimes defined in §2.2b; truth is 0 in all
three.)

**The fix.** Correlate *within* each split, then average the correlations:

```
S = mean_k  ½ [ corr(x_A,k , y_B,k) + corr(x_B,k , y_A,k) ]
```

Both cross directions are used, so the halves enter symmetrically and the coin
flip in the old code is unnecessary. Residualisation on responsiveness and
within-subject centring are applied *per split*, matching `prepare_continuous`.
The permutation null uses one within-subject electrode permutation applied
identically across all splits. Because each split's vectors are centred and
unit-normed, a correlation is a dot product, so the whole thing collapses to a
lookup in one precomputed n_elec × n_elec matrix — 10,000 permutations cost
O(n_elec) each rather than O(n_splits × n_elec).

**What the fix does and does not buy.** Isolated in simulation (`bx = by = 0`,
so the *only* coupling is shared sampling noise, with a non-proportional 2×2
cross-tab so that noise actually covaries):

| | naive | within-split |
|---|---|---|
| pure shared-trial noise | −0.46 … +0.40 | +0.002 … +0.068 |

That is the mechanism the disjoint split was designed for, and it is removed
essentially completely. It is *not* the only mechanism — see §2.2b.

**A correction to an earlier version of this section.** It said the bias
"appears when the cells are unbalanced." That is imprecise. Unequal *marginals*
(25%/75%) are harmless on their own: what matters is whether the 2×2 cross-tab
is **proportional**. Writing the per-trial contrast weights

```
w_x(t) = +1/n_i if incongruent else −1/n_c
w_y(t) = +1/n_s if switch      else −1/n_r
```

the shared-noise covariance of the two effects is `σ² · Σ_t w_x(t) w_y(t)`,
which is exactly zero when `n_is = n_i·n_s/N` and so on, however lopsided the
marginals are. Simulated with independent 25%/75% factors, all estimators sit at
0 and there is nothing to fix. The bias needs congruency and switchType to be
*correlated in the trial table*. **Check this in your own data before assuming
either way** — compute the four cell counts per subject and test the cross-tab
for proportionality. That number, not the marginals, says how much of this
mattered.

#### 2.2b Cell-balanced main effects — a third bias the split cannot remove

**Status: implemented** (`BALANCE_MAIN_EFFECTS`, `W_MAIN`). Found while testing
§2.2; not in the original plan.

Testing the §2.2 fix against a true null in three regimes turned up two further
couplings, both of which survive the disjoint split untouched, because both are
**signal** confounds rather than noise confounds — they are present identically
in every trial and therefore in every half.

- **Regime B — design non-orthogonality.** If congruency and switchType are
  correlated in the trial table, an electrode with a purely congruency-driven
  response still scores a switch effect, because its incongruent trials are
  disproportionately switch trials. Every electrode inherits the same leakage,
  which is precisely what a spurious across-electrode correlation is made of.
- **Regime A — the shared pooled SD.** Cohen's *d* divides by an SD estimated
  from the same trials. A large stability effect inflates the within-group
  variance that the flexibility contrast divides by, deflating it — a *negative*
  coupling, which is the direction that would masquerade as segregation. (Regime
  A turned out to have a second, larger contributor as well; see §2.2c.)

Both are fixed at the contrast level, not the split level. Scoring a main effect
as the equal-weight mean of the within-cell differences makes the two contrasts
orthogonal in cell-mean space *by construction*, whatever the cell counts:

```
x = ½[(m_is − m_cs) + (m_ir − m_cr)]        # congruency, equal weight over switch
y = ½[(m_cs − m_cr) + (m_is − m_ir)]        # switch, equal weight over congruency
```

Simulated under a true null, ~330 electrodes, 12 subjects:

| regime | scoring | naive | within-split |
|---|---|---|---|
| B (non-orthogonal design) | pooled two-group (old) | +0.58 | +0.44 |
| B | cell-weighted (new) | −0.21 | **−0.07** |
| A (shared pooled SD) | pooled two-group (old) | −0.23 | −0.18 |
| A | cell-weighted (new) | −0.09 | **−0.09** |
| C (clean control) | either | ≈ 0 | ≈ 0 |

Neither change alone suffices: cell-weighting removes the signal-mediated
coupling, the split removes the noise-mediated coupling, and only together do
all four regimes land near zero.

**Note this only applies to `contrast_mode='condition'`.** The interaction path
(`contrast_mode='proportion'`, the manuscript's primary mode) has always used an
equal-cell-weight difference-of-differences, and is protected already. This
extends the same treatment one level down, to main effects.

Also tested and **rejected**: dropping the denominator entirely (a raw
cell-balanced mean difference). It fixes regime B equally well but is markedly
*worse* in regime A (−0.25 … −0.29 vs −0.09), because without standardisation
the sensitivities scale with per-electrode gain and the linear responsiveness
residualisation does not fully remove a multiplicative gain term. Keep the
pooled within-cell SD.

**One cost: it needs more trials per cell.** The balanced form requires ≥ 2
trials in each of the four 2×2 cells *of each half*, i.e. **≥ 4 per cell before
splitting**, where the old two-group form needed only 2 per group. Your cells
run 11–63, so halves give roughly 5–31 and this is not close to binding — but it
binds hard in sparser configurations, and when it does the electrode is dropped
from the correlation entirely (an effect must be defined on *every* split for the
per-split vectors to be comparable). `split_resolved_corr` reports
`n_electrodes_dropped` and warns when more than 10% go. If that warning fires,
the correlation is being computed on a non-random subset of electrodes and the
cell counts need looking at before the number means anything.

#### 2.2c The responsiveness proxy was a function of the effects — **fixed**

**Status: implemented** (`add_responsiveness`). A plain bug, found by chasing the
residual regime-A bias after §2.2b.

`prepare_continuous` residualises *x* and *y* on `resp` to remove the shared
gain/SNR confound. That only works if `resp` measures **gain** and nothing else.
The scalar-HG branch computed `|mean HG|` — the absolute value of the
electrode's mean — while the docstring, and the time-resolved branch, said
`mean |HG|`. Those are very different quantities. When both contrasts push the
electrode's mean the same way (which is what a population-level effect *means*),
`|mean HG|` behaves like `x + y`. Regressing *x* and *y* on their own sum drives
the two residuals apart, so the correction manufactures a **negative**
correlation — spurious *segregation*, the more publishable direction.

Regime A, naive estimator, three seeds:

| responsiveness proxy | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| `\|mean HG\|` (scalar branch, as written) | −0.120 | −0.209 | −0.161 |
| `mean \|HG\|` (as documented; now both branches) | +0.025 | −0.066 | −0.020 |
| true per-electrode gain (oracle) | +0.058 | −0.052 | +0.012 |

The documented proxy lands level with the oracle. Both branches now compute
`mean |HG|`.

This only affects runs that used the **default** proxy. `add_responsiveness`
takes an explicit `responsiveness=` argument and the guide already recommends
passing a baseline-vs-signal cluster statistic; runs that did so are unaffected.

Taken together over regime A, the three fixes compose:

```
−0.25   original
−0.12   + cell-weighted main effects  (§2.2b)
+0.03   + corrected responsiveness proxy  (§2.2c)
```

**What is still open.** `per_electrode_labels` — the categorical (A3) arm —
scores simple contrasts through `_effect_from_arrays`, not `_effect_for`, so it
still uses the old pooled two-group form and is still exposed to the regime-B
leakage. It was left alone deliberately: changing it would change the S/F label
counts and the conjunction table, i.e. published numbers, and its
within-electrode permutation null is a separate design with its own documented
caveats. The consequence is an asymmetry worth knowing about when reading
`electrodes.csv`: `x`/`y` are now cell-balanced, `S`/`F` are not. Resolve before
the categorical arm is used for anything load-bearing in `condition` mode.

#### 2.3 Split-half noise ceiling — **added**

**Status: implemented.** `split_resolved_corr` returns `reliability_x`,
`reliability_y` and `corr_noise_corrected`; the launcher writes them to
`correlation.json` and prints them in `summary.txt` with an explicit
"a null corr is NOT evidence of independence" warning when either reliability is
low.

The trials are already split into disjoint halves A and B to estimate the two
sensitivities. From those same halves, also compute:

```
r_LWPC = corr(β_LWPC,A , β_LWPC,B)     # is the stability pattern reliably measured?
r_LWPS = corr(β_LWPS,A , β_LWPS,B)     # is the flexibility pattern?
S_corrected = S / sqrt(r_LWPC × r_LWPS)
```

**Why it is essential.** Without it, `S ≈ 0` cannot be distinguished from
"neither pattern is measured well enough to correlate with anything." With it,
high `r_LWPC` and `r_LWPS` alongside `S ≈ 0` is *positive evidence* that the
patterns are reliable **and** unrelated — which is the only honest route to an
"independent mechanisms" claim (see Part 6).

This matters more, not less, under the recommended anatomical electrode set
(§2.6), because including mostly-unresponsive electrodes attenuates `S` toward
zero and the ceiling is what makes the attenuated number readable.

Cost: it came free. Computing each contrast on *both* halves rather than one
(four effect evaluations per split instead of two) yields the reliabilities
directly and removes the need for the coin flip. The only price is 2× the effect
evaluations, which matters solely for `effect_measure='cluster'`, where each
evaluation runs its own permutation test — halve `n_splits` there.

`p` is reported for `S`; it applies to `S_corrected` unchanged, since the two
differ only by a fixed positive denominator and so order the null identically.

One operational note: an electrode whose effect is undefined on even a single
split (a contrast cell emptied by that split) is dropped from the correlation
entirely, so that the per-split vectors are comparable and the permutation
applies to a fixed electrode set. `n_electrodes_dropped` reports how many. With
few trials per cell this can bite; check it before interpreting `n_electrodes`.

#### 2.4 Supporting: power traces — keep as they are

No structural change needed. The pseudopopulation is a *decoding-specific*
requirement: decoding needs one trial carrying a value on all 174 channels
simultaneously, so it must synthesise them. Power traces average within each
electrode first, so heterogeneous trial counts never have to line up and none of
§1.1–1.2 applies.

Their role in the paper: establish that each adaptation exists in mean activity.
That is a different and complementary claim from whether they share a pattern.

Two changes worth making anyway:

1. **Re-run with per-trial baseline** as a robustness check (§1.4). Subtract
   each trial's own baseline mean, keep a pooled per-channel SD:

   ```python
   base = HG_base._data                                       # (trials, ch, base_times)
   per_trial_mean = np.nanmean(base, axis=-1, keepdims=True)
   pooled_sd = np.nanstd(base - per_trial_mean, axis=(0, -1), keepdims=True)
   HG_ev1_rescaled._data = (HG_ev1._data - per_trial_mean) / pooled_sd
   ```

   Mean-centre before taking the SD so the denominator describes the same
   quantity the numerator now contains (within-trial fluctuation), otherwise
   each channel's normalised baseline lands on a different scale set by how much
   tonic drift it happened to carry. Note Response epochs have fewer trials than
   the baseline array (434 vs 448 for D0121), so align on `TrialCount` metadata
   rather than position.

   Report the post-stimulus effect *with and without*. Do not read the flattened
   pre-stimulus window as evidence — the baseline is drawn from inside it, so
   flatness there is near-tautological.

2. **Report effect sizes alongside cluster presence.** The current
   double-dissociation claim rests on two *non-significant* interaction
   clusters, and non-significance is not evidence of specificity.

#### 2.5 Supporting: the scatterplot — **implemented**

**Status: implemented.** `src/analysis/stats/segregation_scatter.py`
(`plot_joint_scatter`, `joint_scatter_diagnostics`), wired into the launcher as
`segregation_joint_scatter.png`. It is written by every run, and can be produced
*on its own* — no splits, no permutations, minutes instead of hours — with
`SCATTER_ONLY=1 bash submit_stability_flexibility_segregation_dcc.sh`.

Before any inference machinery:

- x-axis: each electrode's LWPC interaction
- y-axis: the same electrode's LWPS interaction
- colour by subject; marginal histograms on both axes

Read it as: positive diagonal → shared; spread on both axes with no
correspondence → independent; spread on one axis only → one mechanism; negative
diagonal → opponent; **all the structure in one colour or a few points →
artifact**.

This is an afternoon's work and will tell you most of the answer before you
commit to anything. It also gives reviewers a direct view of the data instead of
asking them to trust a pipeline.

**The last reading is a number, not an impression.** "One colour or a few
points" is exactly the kind of judgement that gets made generously when you
already like the answer, so `joint_scatter_diagnostics` computes it and the
figure prints it:

| quantity | catches |
|---|---|
| `per_subject` correlations + the bar panel | structure carried by one subject |
| `loso_min` / `loso_max`, `most_influential_subject` | how much the pooled r moves when any one subject is dropped |
| `corr_drop_top` | how much survives without the most influential ~2% of electrodes |
| `corr_within_subject` | whether the structure is within subjects or *between* them — a pooled r much larger than this one is a subject-level offset, which the pipeline centres out and the raw scatter does not |
| `max_subject_share` | one subject supplying most of the electrodes |

Any of these crossing a threshold is raised as a `flags` entry and drawn on the
figure. They are gated on |r| ≥ 0.1: below that there is no apparent structure
to attribute to anything, and a flat cloud is a *result* (the "independent"
reading), not a suspect figure — what makes it interpretable is the §2.3 noise
ceiling, not this panel.

**Two cautions on reading the scatter's number.** It is descriptive: no
responsiveness residualisation, no within-subject centring, no permutation, and
— on the default `SCATTER_N_SPLITS=0` path — x and y are scored on *all* of the
electrode's trials, so they share trial noise (§2.2). Expect it to sit above the
pipeline's estimate, and read it as an upper bound; the figure annotates the
pipeline's corrected `corr` beside it when both are available.
`SCATTER_N_SPLITS=200` scores the sensitivities on disjoint halves instead, at
the full estimator's cost. Second, the default correlation is Spearman, which is
rank-based and therefore resists exactly the few-extreme-points failure the last
reading warns about; a large Pearson/Spearman gap is itself the outlier signal.

#### 2.6 Electrode set: anatomical, not condition-selected

Use one anatomically defined lPFC set with recording-quality exclusions only.

Do **not** pre-select LWPC-significant, LWPS-significant, their union, or their
intersection before measuring co-localization — selecting on the effects whose
overlap you are about to test makes the overlap partly a property of the
selection rule. The current decoding runner defaults to `ELECTRODES='sig'` with
`ELECTRODE_DEFINITION_SPLIT` off, and offers several further selection modes;
none of them belong upstream of this analysis.

The bias this avoids, and the nested-selection machinery for cases where you
*must* select, are worked out in the [nested electrode selection plan](#nested-electrode-selection-plan) — see "Where
the bias sits" and "The null must run selection too". The recommendation here is
simply to sidestep it: an anatomical set needs no nested selection at all.

Trade-off: including unresponsive electrodes attenuates `S`. That is
conservative and acceptable — and it is exactly why §2.3 is not optional.

#### 2.7 Timing

You can keep timing without the decoding machinery. `S` is a scalar per time
window, so compute it in sliding windows and plot a time-resolved
shared-pattern curve. Correcting over time for one scalar is far simpler than
cluster-correcting differences between accuracy curves.

For the primary *inferential* claim, use one pre-specified window and show the
time course descriptively: "we show the full time course for completeness;
statistical inference was performed on a pre-specified window." If you want an
actual timing claim ("stability adapts earlier than flexibility"), onset latency
with a bootstrap CI on the difference is a sharper instrument than a cluster bar.

#### 2.8 Cross-decoding — ~~optional confirmatory~~ **now planned, in a different form**

> **Updated 2026-09.** The caveat at the end of this section (a transfer between
> *congruency* and *switchType* asks a base-effect question, not the adaptation
> question) is correct and is exactly why the analysis has been re-specified
> rather than dropped. The planned form transfers **across block levels within one
> contrast** — train congruency in the 25%-incongruent blocks, test in the 75%
> blocks — which makes LWPC a cross-condition generalization failure and *is* the
> adaptation question, stated multivariately. Designs, the mandatory
> within-block ceiling, the block-centering control, and the implementation gap
> (train and test come from different trials, so the fold splitter has to be
> replaced) are in the
> [concurrent-regulation plan](#concurrent-regulation-plan)
> §4; the troubleshooting protocol is in
> [`decoding.md` › Cross-decoding controls](decoding.md#cross-decoding-controls). The
> leave-one-block-out recommendation below applies to it unchanged, and matters
> more, not less. The A4 congruency ↔ switchType transfer stays optional and
> supplementary, labelled as the base-effect question this section says it is.

This is **A4** in the existing battery, and it is already specified in depth —
designs, the double-dipping guard, the within-block 2×2, temporal generalization
— in `walkthroughs/stability_flexibility_battery.md` › Data flow walk-through §5, implemented in
`dcc_scripts/decoding/stability_flexibility_cross_decoding_dcc.py`. Read those
first; this section only says what to strip out and one framing problem.

Only if reviewers expect MVPA. Keep it small: per-subject, one mean value per
electrode in the fixed window (no time samples as separate features), shrinkage
LDA (`solver='lsqr', shrinkage='auto'`, no PCA, no hyperparameter search),
**leave-one-block-out CV**, subject as the unit of inference, 1000+ permutations
within valid exchangeability strata.

Leave-one-block-out matters specifically: random trial splits within a block let
the classifier exploit block-level drift — the same tonic confound as §1.4.

**Caveat on framing.** Training i-vs-c and testing s-vs-r asks whether
*congruency* and *switch type* share a coding axis. That is **not** the
adaptation question — a region could code conflict and switching on a shared
axis while their block-level adaptations are independent. Cross-decoding
adaptation directly is awkward in principle, because an interaction is not a
trial-level class label; that awkwardness is itself a reason the
pattern-correlation approach is the better primary instrument. Label this
analysis honestly as the base-effect question, or omit it.

---

### Part 3 — What to retire

From the primary result:

- cross-subject synthetic pseudotrials and independent per-channel sampling
- PCA explained-variance threshold
- 250 ms sliding windows at 62.5 ms steps (75% overlap) as an inferential object
- block-context accuracy comparisons (`C/I (25% S) > C/I (75% S)` etc.)
- folds / repeats / bootstraps as inferential sample size
- the multiple electrode-selection variants
- two-stage percentile + cluster-percentile procedures
- accuracy plots carrying several different significance bars

Remaining major decisions, all statable in a short Methods paragraph:
anatomical ROI · time window · baseline definition · minimum trial/electrode
criterion · similarity metric · permutation scheme.

---

### Part 4 — Open questions to resolve first

1. **What does `ELECTRODES='sig'` actually mean?** [open] If significance was
   defined on the same trials, contrast, or window subsequently analysed, any
   downstream effect is partly circular. If it is a condition-independent
   responsiveness criterion, the problem is much smaller. Resolve before
   reporting anything conditioned on it. (§2.6 sidesteps this for the primary
   analysis by using anatomical electrodes.)
2. **Which subjects cap the trial counts, and how many electrodes do they
   contribute?** A subject contributing 1–2 of 174 electrodes while capping a
   cell at 11 is worth excluding; one contributing 8 is not. Needs a
   leave-one-subject-out sweep on the real per-subject counts (the electrode
   distribution in `sig_electrodes_per_subject_roi.json` is stale — 44
   electrodes / 12 subjects vs. the 174 actually used).
3. **Does the incongruentProportion decoding crossover survive per-trial
   baselining?** It is the one decoding result that ran against its trial-count
   confound, so it is worth one clean check before discarding the decoding
   results wholesale.

---

### Part 5 — Order of operations

Within the A1–A7 sequence of `walkthroughs/stability_flexibility_battery.md` › Data flow walk-through §11 this is a
re-prioritisation, not a new pipeline: A2-continuous is promoted to primary, A4
demoted to optional confirmation.

1. ~~Make the §2.5 scatterplot~~ — **done, and it is the cheapest thing to
   run.** `SCATTER_ONLY=1 bash submit_stability_flexibility_segregation_dcc.sh`
   writes `segregation_joint_scatter.png` plus its leverage diagnostics without
   running any inference. Look at it, and at the `flags` it prints, before
   spending a full run.
2. ~~Fix the §2.2 split aggregation~~ — **done.** Correlation is now computed
   per split and averaged.
3. ~~Add the §2.3 noise ceiling~~ — **done.** Reliabilities and the
   noise-corrected estimate come back in `correlation.json` and `summary.txt`.
4. **Check the 2×2 cross-tab in your own data** (§2.2, end). Per subject, the
   four congruency × switchType cell counts, tested for proportionality. This is
   a few lines and it tells you how much §2.2b was actually buying — cheap, and
   it should be in the Methods either way.
5. **Run** `run_joint_distribution_analysis(..., contrast_mode='proportion')` on
   anatomical lPFC electrodes. Read `reliability_x`/`reliability_y` *before*
   reading `corr`: if either is near zero, the correlation is uninterpretable
   whatever it says, and the electrode set or the effect measure is the problem
   to fix first. Also check `n_electrodes_dropped` (§2.3).
6. Re-run power traces with per-trial baseline as a robustness check (§2.4).
7. Add the time-resolved `S` curve if the timing claim is wanted (§2.7).
8. Only then, if desired, the §2.8 minimal cross-decoder.

Steps 1 and 4–5 are the paper. Everything after is support.

Before the categorical arm is used for anything load-bearing in `condition`
mode, resolve the §2.2b open item (`per_electrode_labels` still scores main
effects the old way).

---

### Part 6 — What not to claim

If pattern similarity or cross-decoding comes out null, the honest statement is:

> We found no evidence that the measured linear HG pattern was shared between
> stability and flexibility adaptation.

**Not:** "the mechanisms are independent." Independence requires positive
evidence — reliable within-domain patterns for *both* effects (this is what the
§2.3 noise ceiling supplies, now reported as `reliability_x`/`reliability_y`),
adequate measurement quality, and a confidence interval excluding a
theoretically meaningful shared-pattern effect. Two significant main effects
plus a non-significant correlation is not a dissociation.

One further caution now that §2.2b is known: a *negative* correlation is the
easiest result to over-read, because two of the three biases documented there
push in that direction. Before reading `corr < 0` as segregation, confirm it
survives on the cell-weighted contrast (it now does by default) and check the
cross-tab proportionality per §2.2 step 4.

The same caution applies to the existing power-trace double dissociation, which
currently rests on two non-significant interaction clusters (§2.4).

---

## Nested electrode selection plan

*Nested electrode selection — design plan*

How to make the drill-down **diagonal** (select on congruency → measure
congruency) reportable instead of circular, by estimating selection and effect on
disjoint trials. Covers both the decoding (nested inside the CV loop) and the
power traces (repeated split-half), plus how to reconcile them with the
full-trial selection used for the anatomy panel.

Companion to [`analysis_guide.md`](analysis_guide.md) §14.1 (the "ignore the
diagonal" rule), §17 (the decoding designs), and §21 (disjoint trial splits).
Figure context is in the [figure plan](#figure-plan), F3/F4.

### Which cells actually need a split

The rule is the same for decoding and for power traces, so apply one table, not
two procedures. A cell is circular only when the **selection contrast and the
measured contrast are the same**:

| Selection | Measured | Circular? | Why |
|---|---|---|---|
| task-responsiveness | congruency or switch main effect | **no** | responsiveness is the condition *mean*, the contrast is the *difference* — orthogonal |
| congruency main effect | congruency main effect | **yes** | selection contrast = measured contrast |
| congruency main effect | switch main effect | **no** | off-diagonal |
| congruency main effect | LWPC / LWPS interaction | **no** | Type III interaction row is orthogonal to both main effects (§14.1) |

Two consequences worth internalizing before writing any code:

- **F3 needs nothing.** Its electrodes are selected on task-responsiveness, which
  is orthogonal to every condition contrast plotted there.
- **Under the hierarchical design** (define groups on main effects, test
  adaptation within them — see the [figure plan](#figure-plan)), the **adaptation traces carry
  the paper's claim and are already clean.** Only main-effect-on-its-own-selection
  needs a split: roughly 2 cells out of 12.

The orthogonality claims rest on balanced cells, and the design is deliberately
75/25. Verify empirically with the permutation check in the [figure plan](#figure-plan) rather
than assuming it.

#### Where the bias sits

Selection bias is concentrated in the **selection window**. Selecting on a 0–1 s
window mean and plotting −1 to 1.5 s leaves the pre-stimulus portion only
indirectly inflated (through overall electrode responsiveness), while the 0–1 s
portion is directly inflated. This is why an uncorrected trace can look entirely
plausible and still be unusable for statistics — the distortion is local and does
not announce itself.

### Why this is correct, and why it is the *conservative* choice

Selection is part of the fitting procedure. If the entire procedure — selection
**and** classifier training — sees only the training trials, and the held-out
trials are used solely for scoring, the accuracy estimate is unbiased. Training
the classifier on the same trials used to select electrodes is fine; only the
*test* trials must be untouched.

**Nested feature selection is the standard correction, not a novel risk.** The
pattern reviewers flag is selection performed *outside* the CV loop, on all
trials — which is what the pipeline does today. One sentence in Methods settles
it:

> Electrode selection was nested within the cross-validation loop: for each fold,
> electrodes were selected using only that fold's training trials, and the
> held-out trials were used solely for evaluation.

Standard reference for the failure mode this fixes: Kriegeskorte et al. (2009),
circular analysis in systems neuroscience.

**5-fold already gives the 80% train fraction.** `StratifiedKFold(n_splits=5)`
trains on 80% and tests every trial exactly once. Do **not** reach for
`frac_train` / `StratifiedShuffleSplit` — those resamples are not a partition, so
trials are tested a variable number of times for no benefit here.

### The insertion point

`Decoder.cv_cm_jim_window_shuffle` in `src/analysis/decoding/decoder.py`
(fold loop at ~line 317). The loop already forms exactly what is needed:

```python
for f, (train_idx, test_idx) in enumerate(splitter.split(data, strat)):
    x_train = data[train_idx]
    y_train = labels[train_idx].copy()
    x_test  = data[test_idx]
    y_test  = (labels if labels_test is None else labels_test)[test_idx]

    if shuffle:
        rng.shuffle(y_train)

    cm_windowed = self._window_and_predict_minimal(...)
```

**Electrode selection is a channel-axis mask; the CV split is a trial-axis
partition.** They are orthogonal, so nothing about the fold structure changes.
Insert a mask computation after the train/test arrays exist and apply it to both.

Two facts make this much cheaper than a restructure:

**1. `stratify_labels` already carries the condition cell.** Per §17,
`build_cross_decoding_arrays` returns `strat` = the joint
`congruency × switchType × incongruent_proportion × switch_proportion` cell. So
`strat[train_idx]` *is* the selection ANOVA's design, already in scope. The only
new argument is the selection callback itself.

**2. Compute the ANOVA from `x_train` directly — not from A1's long table.**
`put_data_in_labeled_array_per_roi_subject` **randomizes trial ordering within
each subject** before NaN-padding and concatenating along channels. Decoding-array
rows therefore do **not** map back to the segregation module's table by index, and
trying to join them is where this task would turn expensive. Computing a
window-mean 2×2 ANOVA per channel straight off `x_train` avoids the mapping
entirely, and has the side benefit that selection and decoding share
preprocessing.

#### Proposed API

Keep the ANOVA logic where it lives and pass it in:

```python
def cv_cm_jim_window_shuffle(..., select_fn=None, select_window=None):
    """
    select_fn : callable or None
        ``select_fn(x_train, cells_train) -> bool ndarray (n_channels,)``
        Called once per fold on training trials only. ``None`` keeps the
        current behaviour (decode every channel passed in).
    select_window : (start, stop) sample indices, or None
        Time window the selection statistic is computed over. Fixed a priori;
        see "One selection per fold" below.
    """
```

Inside the loop:

```python
    if select_fn is not None:
        cells_train = strat[train_idx]
        mask = select_fn(x_train[..., sl], cells_train)   # sl = select_window
        if mask.sum() == 0:
            n_empty_folds += 1
            continue                     # record, don't silently average it in
        x_train = x_train[:, mask]
        x_test  = x_test[:, mask]
        fold_masks.append(mask)          # for the stability report
```

### Four design decisions that are not optional

#### 1. The null must run selection too

`shuffle=True` currently permutes `y_train` *after* the split. If `select_fn`
reads `cells_train`, permuting `y_train` leaves selection untouched — the null
holds selection fixed while the observed pipeline does not.

Point estimates stay unbiased either way. The problem is **variance**: the guide's
whole rationale for the refit-under-shuffle null is that it "carries the variance
of the entire estimation pipeline," and `time_perm_cluster` forms its cluster
threshold from that variance. A null missing the selection step is too tight, and
significance is inflated.

Fix: draw **one permutation of trial indices per fold and apply it to both**
`y_train` and `cells_train`. Because `y_train` is a component of the cell,
permuting them together keeps the two coherent while decoupling both from the
neural data:

```python
    if shuffle:
        perm = rng.permutation(len(y_train))
        y_train = y_train[perm]
        cells_train = cells_train[perm]      # select_fn sees the permuted cells
```

For the **off-diagonal** cells, selection is already orthogonal to the scored
contrast, so holding selection fixed and permuting only the decoded labels is a
valid and slightly more powerful null. Permuting both is conservative and uniform
across cells — prefer it unless power becomes limiting, and say which you used.

#### 2. Top-k, not a threshold

An FDR-thresholded mask yields a different channel count per fold — sometimes
zero. Consequences: PCA-at-X%-variance operates on a different feature space each
fold, and the null's dimensionality can differ systematically from the observed
(shuffled labels select fewer channels), which biases the comparison the null
exists to make.

**Select the top-k channels by F statistic instead.** Constant `k` across folds
*and* across the null removes both problems and makes the empty-mask case
impossible. Choose `k` from the full-data selection (e.g. the count at your
reported α) and state it as fixed a priori. Report the threshold-based version in
supplement for continuity with the classification panel.

#### 3. One selection per fold, on a fixed a priori window

Do **not** re-select per sliding time window. Per-window selection multiplies cost
by `n_windows` and makes the electrode set time-varying, so the accuracy trace no
longer describes a single population.

Select once per fold on a fixed window — use A1's post-stimulus window (0–1 s) so
the selection matches the taxonomy — and apply that mask across all time windows,
including pre-stimulus. Evaluating pre-stimulus accuracy on post-stimulus-selected
electrodes is still unbiased (selection used training trials only), and it is
*diagnostically useful*: it gives a clean read on §17's impossible pre-stimulus
congruency decoding without selection as a confound.

#### 4. NaN padding makes per-fold selection noisy, asymmetrically

Subjects are NaN-padded to the per-condition max trial count. A low-trial
subject's fold-training rows can be mostly padding, so its per-electrode ANOVA in
that fold rests on very few real trials — and this is **worse in the 25% cells**,
which have fewer real trials to begin with.

Top-k contains the downstream damage but not the underlying noise. Before
trusting any diagonal result:

- log the per-fold count of real (non-NaN) trials per channel per condition cell,
- set a minimum-real-trials floor per channel and drop channels below it *before*
  ranking,
- report the distribution.

### Power traces — repeated split-half, not cross-validation

The diagonal power traces need the same independence, but **not** the same
machinery. Nothing is being fitted, so there are no folds and no train/test
asymmetry — just repeated random splits with the held-out traces averaged.

```
for split in range(n_splits):
    sel_trials, trace_trials = stratified_half_split(trials, cells, rng)
    mask  = select_electrodes(x[sel_trials],   cells[sel_trials])
    trace = condition_effect(x[trace_trials, mask], cells[trace_trials])
    traces.append(trace)
grand = mean(traces)
```

Three differences from the decoding case:

**Use 50/50, not 80/20.** For decoding, more training data buys a better
classifier, so the (k−1)/k of 5-fold is right. For a trace there is no model —
selection only needs enough trials to rank electrodes stably, and the trace wants
as many trials as it can get. 50/50 balances those far better. Stratify the split
on the full condition cell so both halves keep the 75/25 structure.

**The null goes through the same procedure.** As with the decoding null: if the
observed trace is select-then-average-over-splits, the permutation null must be
too, or `time_perm_cluster` forms its threshold from variance the observed
statistic does not have. Permute the cells once per split and run the identical
select-then-average path.

**Check the rare cells survive halving first.** The 25%-incongruent-within-
25%-switch cell is the binding constraint. Count real (non-NaN) trials per cell
per subject before choosing the fraction; if halving empties that cell for several
subjects, either raise the selection fraction or restrict the split-based
treatment to the cells that can support it and mark the rest descriptive.

Splits overlap — each trial lands in many held-out halves — so the averaged trace
is unbiased but its across-split spread is **not** an independent-sample variance.
Do not build error bars from the split distribution; get inference from the
matched permutation null above.

### What changes in the reporting

With per-split selection there is no single "n=27 congruency-sensitive electrodes"
being measured — there is a distribution of per-split sets. This creates a real
inconsistency with the anatomy panel, which uses full-trial selection, and it has
to be addressed rather than hoped past.

**The inconsistency is principled.** The two panels are doing different jobs:

- The **anatomy/count panel** claims something about the *electrodes themselves* —
  how many are selective and where they sit. Full-trial selection is the *correct*
  estimator here, and it is not circular: the selection contrast is never
  re-tested, and the spatial distribution being tested is orthogonal to the
  selection statistic.
- The **decoding and trace panels** claim something about *effect magnitude within
  selected electrodes*. That is circular on the diagonal, hence the split.

Selection-for-description and selection-for-testing have genuinely different data
requirements. The problem is not using two procedures; it is showing two electrode
sets in one figure without saying so.

**The fix that does the most work: encode selection stability in the anatomy
panel.** Rather than binary membership, size or color each electrode by how often
it is selected across splits. This unifies the panels — the anatomy now displays
the same per-split selection the decoding consumes — adds information, and
answers the reviewer question before it is asked. It is nearly free once
`fold_masks` is stored.

It is also a result in its own right. If full-trial-selected electrodes are
recovered in ~90% of splits, the two panels describe the same population and the
mismatch is cosmetic. If it is ~40%, the taxonomy is much less stable than a
binary map implies, and you need to know that before writing conclusions from it.

The continuous effect-size correlation (§14) is the other bridge: it never
thresholds, so it has no set to mismatch. Reporting it alongside makes the
threshold-dependence of the taxonomy visible.

Concretely:

- **Classification / anatomy panel (F4a):** full-trial selection, electrodes
  encoded by selection frequency.
- **Trace and decoding panels (F4b/c):** per-split selection. Report median
  [min, max] set size, and state in the caption that selection differs from F4a
  and why.
- **Methods:** one sentence distinguishing the two uses. See the Methods sentence
  in the first section.

### Cost

Selection runs `n_repeats × n_splits × n_bootstraps × 2` (observed + null) times.
A window-mean 2×2 ANOVA per channel is cheap and fully vectorizable over channels
— budget it as negligible against the existing PCA→LDA fits.

**Use the window-mean ANOVA, not the per-timepoint cluster variant** (§14.2). The
cluster version inside a nested loop is not worth the compute, and the selection
statistic does not need to be the same one used for the taxonomy figure — it needs
to be cheap, fixed a priori, and computed on training trials.

### Acceptance tests

The first is the one that actually proves the change works; write it first.

1. **Planted selection bias returns to chance.** Generate data with *no* real
   condition effect. The current non-nested pipeline (select on all trials, then
   decode) must come out **above chance** — that is the bug being fixed. The
   nested pipeline must come out **at chance**. If the nested version is above
   chance on pure noise, the nesting is broken somewhere.
2. **Planted real effect is recovered.** Plant an effect on a known channel
   subset. Nested decoding must exceed chance, and `fold_masks` must overlap the
   planted set well above the rate expected by chance.
3. **Constant dimensionality.** With top-k, assert every fold's mask sums to `k`.
4. **Null matches the pipeline.** With `shuffle=True`, confirm `select_fn` is
   called with permuted cells — a spy/counter assertion is enough. Guards against
   silently regressing to a fixed-selection null.
5. **Off-diagonal unchanged.** Cross-decode results with `select_fn=None` must
   match the current implementation bit-for-bit. This change must not perturb the
   results that were already valid.

### Fallback if this is not built

The **off-diagonal is the load-bearing result and needs none of this** — selection
on congruency is already orthogonal to decoding switch type, so those cells are
valid today. The specificity claim ("process-specific electrodes fail to decode
the other process") is fully supported without any code change.

If the nested selection is skipped, report the diagonal explicitly as
selection-inflated and descriptive — label it in the panel, not just the caption —
and make the off-diagonal carry the inference. That is defensible; it just makes
F4 a weaker payoff figure, because the diagonal is the half a reader finds
intuitive.

**Recommendation: build it.** Roughly a day given that `stratify_labels` already
supplies the cells and the fold loop already forms `x_train`, and it converts the
intuitive half of the paper's punchline figure from "descriptive" to "reportable."

---

## Figure plan

*Figure plan — Intracranial EEG correlates of concurrent demands on stability and flexibility*

Working plan for the main-text figure sequence. Companion to
[`analysis_guide.md`](analysis_guide.md) §12 (the analysis-side figure sequence),
§14.1 (the four interaction groups), and §21 (disjoint trial splits).

### The narrative

> **Revised 2026-09** to match the
> [concurrent-regulation plan](#concurrent-regulation-plan).
> The earlier spine — characterize LPFC as a whole, then drill into
> process-specific vs. process-general subpopulations — is retired along with
> the independent-vs-dependent framing. What follows is the current sequence.
> The retired version is preserved below under "Retired: the subpopulation
> drill-down", because its two structural arguments (select on main effects, test
> interactions within them; rescue the diagonal with disjoint halves) are still
> correct and still apply if any subpopulation figure comes back.

**Concurrent regulation, then characterization.** Behavior shows stability and
flexibility being regulated at the same time in the same subjects → lPFC high
gamma carries both adaptation effects → decoding shows distributed lPFC activity
carries information about each adaptation → anatomy asks whether the two effects
are organized differently across cortex.

**Organize figures by claim, not by measure.** Power and decoding for the same
claim belong in the same figure.

### The claim stack

| # | Claim | Carried by |
|---|---|---|
| C1 | Stability and flexibility are regulated **concurrently in behavior** | F1 |
| C2 | lPFC high gamma carries **both adaptation effects**, in the expected directions | F3 |
| C3 | **Distributed lPFC activity carries decodable information about each adaptation**, including information no single electrode supplies | F4 |
| C4 | The two adaptation effects are **(not) organized differently across lPFC**, conditioned on coverage and read against a noise ceiling | F5 |

**"Independent" is a behavioral word in this paper — and now it is barely used at
all.** C1 is a concurrency claim, not an independence claim. For the neural
results, describe what was measured: adaptation effects, their directions, their
decodability, their spatial organization. The **absent cross-effects**
(congruency × switch proportion, switchType × incongruent proportion) are a
*scoping* statement in the text — "we therefore focus on the two within-process
adaptation effects" — and do not get a figure or a dissociation claim.

### Retired: the subpopulation drill-down

*Kept for the reasoning, not as the plan. The two decisions below govern any
figure that defines electrode groups and then tests something within them.*

#### Two structural decisions

##### Define groups on main effects, test adaptation within them

The torn-ness between main-effect and interaction electrodes resolves
hierarchically, and the resolution is better than either option alone:

- **Main effects define the subpopulations.** Congruency-sensitive,
  switch-sensitive, both. Well-powered — this is where the electrode counts are.
- **Interactions are tested *within* those groups.** "Do the congruency-sensitive
  electrodes show LWPC? Do the switch-sensitive ones show LWPS?"

**This is non-circular by construction.** Under sum coding, main-effect and
interaction contrasts are orthogonal, and §14.1 already uses Type III SS for
exactly this reason — the interaction row is orthogonal to both main effects. So
selecting on a main effect and testing the interaction does not double-dip.

*Caveat, and it needs checking:* the cells are deliberately unbalanced (75/25),
so the orthogonality is approximate rather than exact. Verify empirically before
relying on it — permute labels, run the full select-on-main-effect →
test-interaction pipeline, and confirm the false-positive rate is nominal. Cheap
to run, and it converts an assumption into a reported control.

The payoff: this keeps the **adaptation** framing (which is the novel claim)
while selecting on the **main effects** (which is where the power is). Report the
interaction-defined counts in the supplement as convergent evidence — with the
threshold sweep and the continuous effect-size correlation (§14), which is the
real answer to low counts. The counting analysis is what's underpowered; the
correlation is not, because it never thresholds.

##### The drill-down's diagonal is circular — fix it with disjoint halves

The expected result as stated — *congruency electrodes decode congruency but not
switch type; switch electrodes the reverse; both electrodes decode both* — is half
guaranteed and half a real test:

| Cell | Status |
|---|---|
| congruency electrodes → decode congruency | **circular** (selection contrast = decode contrast) |
| congruency electrodes → decode switch type | **real test** — this is the specificity claim |
| switch electrodes → decode switch type | **circular** |
| switch electrodes → decode congruency | **real test** |
| both electrodes → decode both | **circular on both** |

This is §14.1's "ignore the diagonal" rule. The load-bearing result is the
**off-diagonal**: process-specific electrodes *fail* to decode the other process.

But don't just drop the diagonal — the diagonal is the intuitive half of the
story and a reader will want it. **Rescue it with disjoint trial halves** (§21,
`_stratified_half_split`): select electrodes on half the trials, decode on the
other half. The diagonal then becomes legitimate and the full 3×2 reads cleanly.
Cross-validation alone does *not* fix this — selection happened before the CV
split, on every trial.

### Main-text sequence

#### F1 — Task, manipulation, behavior *(C1)*
`a` paradigm · `b` 2×2 block proportion manipulation · `c` RT · `d` error rate.

Unchanged, except in emphasis: the point is that **both adaptations are present
in the same subjects and the same sessions** — concurrent regulation. The absent
behavioral cross-effects belong in the text as scope (and in S4), not as a
visual centrepiece.

#### F2 — Coverage and signal validation
`a` all electrodes on the MNI surface, colored by ROI · `b` per-electrode HG
traces for one example subject, task-responsive electrodes outlined · `c` example
spectrogram.

Add a per-ROI, per-subject coverage table to the supplement and cite it here
(see "Anticipated reviewer objections" below).

#### F3 — Adaptation effects in lPFC high gamma *(C2)*
`a` task-responsive lPFC electrodes on the surface, with counts · `b` HG traces:
LWPC — congruency effect in 25% vs. 75% incongruent blocks · `c` HG traces:
LWPS — switch cost in 25% vs. 75% switch blocks · `d` the two simple effects per
subject with their difference (the **direction tests**, plan §2).

Panel `d` is what makes this figure a claim rather than a display: it reports the
*sign* of each adaptation, subject by subject, against the behavioral direction.
An interaction cluster without a direction is not a regulation result.

Main effects (incongruent vs. congruent, switch vs. repeat) move to the
supplement unless space allows a row — they are context, and the paper is about
the adaptation effects now.

#### F4 — Decoding the two adaptations *(C3)*
`a` LWPC decoding · `b` LWPS decoding, both across anatomically-defined lPFC
electrodes, each against its refit shuffle null and with n per class printed ·
`c` block-transfer: within-block accuracy beside 25% ↔ 75% transfer, for both
primary effects — congruency across incongruent proportion (X1) and switch type
across switch proportion (X2) — plus their reciprocal controls, congruency
across switch proportion (X3) and switch type across incongruent proportion
(X2b).

The caption's job is the claim in C3: adding electrodes yields information
individual electrodes do not carry. Not "multivariate beats univariate" — the
pseudopopulation cannot support that (simplification plan §1.1).

Panel `c` only appears if the within-block ceiling clears chance
([`decoding.md` › Cross-decoding controls](decoding.md#cross-decoding-controls) §2). If it does not,
drop the panel rather than showing a null with no ceiling.

**Layout is what controls the bloat here, not panel count.** A trellis with
shared axes, one row label, one column label, and no per-cell legends or titles
reads as *one panel*. The same plots given individual titles, axes, and legends
read as six subpanels and look like bloat. Small multiples are cheap;
independently-decorated subpanels are expensive.

#### F5 — Anatomy of the two effects *(C4)*
`a` per-electrode signed LWPC and LWPS scores on the MNI surface · `b` the
relative map (`lwpc_s − lwps_s`) · `c` the ROI × effect-type interaction test,
coverage-conditioned, with the within-electrode swap null · `d` split-half
spatial reliability beside the between-effect similarity — **the noise ceiling,
which is what makes `c` readable in either direction**.

Haufe-transformed decoder patterns go in the supplement as convergent evidence,
labelled as such (plan §8.3: PCA blurs the back-projection, so it is weaker
evidence about anatomy than the per-electrode maps).

#### Timing — fold in or drop
`a` LWPC vs. LWPS interaction onsets, each normalized to its own peak (the
latency–amplitude guard, §12.1 principle 6) · `b` jackknife onset difference with
the Ulrich–Miller corrected test, overlaid on the permutation null.

Under the current narrative this is a row in F3, not a figure — and only if the
ordering is significant. A null folds it away entirely.

### Anticipated reviewer objections

#### "Why only LPFC?"

Coverage genuinely does not support more, but **show it, don't hand-wave it.**
From `sig_electrodes_per_subject_roi.json` (an older run — the relative picture
holds, the absolute counts are stale):

| ROI | sig. electrodes | subjects with ≥1 |
|---|---|---|
| lpfc | 44 | 12/17 |
| dlpfc | 25 | 8/17 |
| occ | 18 | 5/17 |
| acc | 8 | 4/17 |
| v1 | 6 | 3/17 |
| parietal | 5 | 3/17 |

That is a defensible answer *as a table*. State the minimum coverage you required
and show the ROIs that failed it. Reviewers accept coverage limits; they do not
accept unexamined ones.

**Better: turn it into a specificity control.** If any control ROI clears your
threshold, run the same partition there. "The partition is LPFC-specific, not a
global property of task-responsive cortex" converts your weakest point into a
result. Occipital is the natural choice — decent counts, and no one expects
control-signal structure in visual cortex, so a null there is exactly what you
want. ACC would be the more interesting positive control but is likely too thin.

#### "Why only high gamma?"

Your suspicion that the low bands are a preprocessing artifact is probably
right, and there are two specific mechanisms in the current pipeline. Both are
worth resolving *before* deciding what the low-band supplement says, because
right now you cannot distinguish "no low-frequency effect" from "the pipeline
removed it."

**1. The baseline is too short for low frequencies.**
`make_epoched_data.py` uses `base_times_length=0.5` — a 0.5 s baseline. That is
35–75 cycles at 70–150 Hz, and **2–4 cycles at 4–8 Hz**. Z-scoring against a
two-cycle baseline puts enormous variance in the denominator for theta, which
would flatten exactly the effects you are looking for while leaving HG untouched.
This is arithmetic, not speculation. Fix: use a longer baseline for the low bands
(≥1 s, ideally scaled to cycles rather than fixed seconds).

**2. The baseline may be subtracting the signal itself.** `within_base_times=(-1, 0)`
draws the baseline from the pre-stimulus period. Your own §12.1 principle 7 notes
that list-wide manipulations induce a *sustained block-level state present before
stimulus onset* — and sustained state is, by definition, low-frequency. So for
theta/alpha/beta the baseline is not neutral: it plausibly contains the effect,
and normalizing against it removes it. This bites the low bands far harder than
HG, and the guide flags the mechanism for HG without noting that it is worse
downstream. Fix: baseline against `experimentStart` (the code already supports
`baseline_event="experimentStart"`), which predates the block context.

Re-run one low band with both fixes. Then:

- **Still null** → report it in the supplement with the fixed pipeline. A clean
  null in theta costs you nothing, and "we checked, with an appropriate baseline"
  is a complete answer. HG being the informative band is the expected result and
  is well-precedented.
- **Not null** → you have a new result, and you would have shipped without it.

Either way you are answering from evidence rather than hand-waving, which is the
entire point. Do not put the *current* low-band results in the supplement — a
reviewer who spots the 0.5 s baseline will discount the whole supplement.

### Compression points

Five main figures (F1–F5). To adjust:

- **→ 4:** fold F5's panels `a`/`b` (the score maps) into F4 and move the
  interaction test to the supplement — only if the anatomy result is null *and*
  the ceiling says the null is uninterpretable.
- **→ 4:** drop F4`c` if the within-block ceiling does not clear chance.
- **→ 6:** split F5 into maps and inference, if `a`/`b` crowd `c`/`d`.

### Supplement

| S | Content |
|---|---|
| S1 | Per-ROI, per-subject coverage table with the inclusion threshold |
| S2 | Main effects (congruency, switch type) in lPFC HG; continuous LWPC/LWPS effect-size correlation and its leverage diagnostics |
| S3 | Low-frequency bands, re-run with the fixed baseline |
| S4 | Absent cross-effects (congruency × switch proportion, switchType × incongruent proportion) — reported as scope, not as a dissociation |
| S5 | A4 label transfer (congruency ↔ switchType), labelled as the base-effect geometry question, with the pre-stimulus caveat stated |
| S6 | Haufe-transformed decoder patterns and their spatial comparison with the univariate maps |
| S7 | Per-subject HG traces; demographics, electrode counts, exclusions |
| S8 | Cross-decoding control table ([`decoding.md` › Cross-decoding controls](decoding.md#cross-decoding-controls) §7) for every transfer reported |
| S9 | Descriptive within-subject centroids/medoids per hemisphere, with the within-electrode swap null |
| S10 | Per-trial-baseline robustness re-run of the power traces; direct block comparisons |

### Open items before this plan freezes

1. Direction tests on both adaptation effects (plan §2) — F3`d` stands on them.
2. Joint-cell trial counts (plan §4.4) — F4`c` stands or falls on the within-block
   ceiling.
3. Implement the block-transfer splitter (plan §4.2) and its synthetic test.
4. Implement the continuous-score anatomy arm (plan §5.3) and report the spatial
   noise ceiling (plan §5.4) — F5`d`.
5. Re-run one low band with a longer, pre-block baseline before deciding what S3
   says.
6. Check whether any control ROI clears threshold for the specificity analysis.
