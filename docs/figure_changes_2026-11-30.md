# Figure update of 2026-11-30: every change, where it is, how to redo it

Made by Claude on 2026-11-30 (learning day, user override "no preview" for
this task). Not yet reviewed. This file is the record to go back through: each
change says **what** changed, **why** (the reviewer/PI comment it answers),
**where** in the code, and what it **does to the results**. The download
folder is `figs_download_2026-11-30/` at the repo root (README, this file
and the Illustrator instructions are copied into it).

Figure numbers are the ones in the 2026-11-30 comments: Fig 2 = univariate
electrodes + decoding by electrode count; Fig 3 = power traces and decoding;
Fig 4 = main-effect coding axes (with schematic); Fig 5 = adaptation coding
axes (with schematic).

Inputs everywhere: the power-sigtest epochs with the fixed −0.5–0 s baseline
(`<E>` = `Stimulus_-1.0to1.5sec_decFactor_8_outliers_10_drop_and_nan_thresh_perc_5.0_70.0-150.0_Hz_padLength_1.5s_filterbank_hilbert_stat_func_ttest_zmax_20_base_Stimulus_-0.5to0s_len0.5s_sigtest_power`),
good subject set (23), `lpfc_no_insula`. These are the 2026-11-24/25/28/29
reruns; no figure in the folder comes from the older amplitude-test epochs.

---

## 1. Code changes

### 1.1 Fig 3 decoding bars now use the block-permutation test

- **Comment:** "Keep the 75% > 25% bar in but just say that during this
  period neither trace was above chance." While checking it: the Fig 3
  decoding panels were still drawn with the results file's own 25 % vs 75 %
  test, not the block-permutation test the Methods describe (decided
  2026-11-17; `results_log.md` said `paper_panels.py` still needed the switch).
- **Decision (user, 2026-11-30):** use block permutation everywhere, and run
  it for the two cross-effect panels too.
- **Code:** `dcc_scripts/vis/paper_panels.py`, new `with_block_permutation()`:
  each panel's two contrast rows take their clusters from
  `decoding/figs/<E>_subjects-good/block_permutation/<condition>_sig_elecs_lpfc_no_insula_5bts_5splts_5rps_channels_x_time_seed42/test_lpfc_no_insula.csv`
  (`cluster` column: +1 = 25 % > 75 %, −1 = the reverse). It checks the windows
  match the results file. If a panel has no block-permutation run, it keeps the
  old test and prints a warning; `paper_panels_config.json` records the test
  behind every panel (`contrast_tests`).
- **Effect on results (sig lPFC, 137 electrodes):**

  | Panel | Old test (in the figure until today) | Block permutation (1000) |
  |---|---|---|
  | LWPC, 25 % I > 75 % I | 0.56–1.38 s | **0.75–1.38 s** (min p = 0.002) |
  | LWPS, 25 % S > 75 % S | 0.50–1.38 s | **0.94–1.25 s** (min p = 0.008) |
  | LWPS, 75 % S > 25 % S | −0.69–0.06 s (pre-stimulus) | **none** |

  So the pre-stimulus 75 % > 25 % bar the comment was about is gone: it came
  from the old test, which treats CV repeats × bootstraps as independent.
  Nothing to explain in the caption for the main panels any more.
- **Cross-effect panels** (`sfig4_*`, supplement): the registry had no block
  permutation for them, so `src/analysis/config/condition_registry.py` now
  gives `stimulus_congruency_by_switch_prop_block_balanced_conditions` and
  `stimulus_switch_type_by_inc_prop_block_balanced_conditions` a
  `block_permutation` entry (shuffle the other proportion's block label among
  trials that share the other three factors, as LWPC/LWPS). Jobs submitted
  (§3). **Result (2026-12-01):** neither cross-effect has a block-permutation
  cluster in either direction, so the redrawn `sfig4_*` panels have no 25 %
  vs 75 % bars (the old test had given congruency × swi. prop. 0.62–1.06 s and
  task seq. × inc. prop. 75 % > 25 % 0.31–1.38 s). All four decoding panels now
  use block permutation (`contrast_tests` in the config).

### 1.2 Fig 3: second-direction contrast bar in grey

- **Comment:** "pick different colors" for the panel with both a
  25 % > 75 % and a 75 % > 25 % bar (both were black).
- **Code:** `paper_panels.py`, `REVERSE_COLOR = '#8c8c8c'`, used by
  `paper_sig_entries` for the second direction. Black stays "25 % > 75 %";
  coloured bars stay "> chance" in the block's colour.
- **Note:** with block permutation no main-text panel has both directions any
  more; the grey only shows if a cross-effect panel has a reverse cluster.

### 1.3 Fig 3: main-effect decoding (new analysis)

- **Comment:** "Put in the main effect power traces and decoding here."
- **Power:** already made on 2026-11-28 (`fig3_congruency_main_effect`,
  `fig3_switch_main_effect`: equal-weight over blocks, with the main-effect
  term's cluster bar). Redrawn today.
- **Decoding:** there was none on the new epochs. New condition sets in
  `condition_registry.py`: `stimulus_congruency_block_balanced_conditions`
  (i vs c) and `stimulus_switch_type_block_balanced_conditions` (s vs r). Each
  class is the four block cells with `balance_strata`, so every block weighs
  the same in both classes and a block difference cannot leak into the main
  effect (it can in `stimulus_congruency_conditions`, whose i trials come
  mostly from 75 % I blocks; same reasoning as the 2026-11-28 power panels).
  Sig electrodes, `channels_x_time`, 1000-trace null, seed 42, the Fig 3
  decoding settings.
- **Drawing:** `paper_panels.py`, `MAIN_EFFECT_DECODING_JOBS` and
  `main_effect_decoding_panel()`: true accuracy (grey, like the main-effect
  power lines), shuffle dashed, "> chance" bar. Files `fig4_congruency_main_effect*`,
  `fig4_switch_main_effect*`. Jobs 63013961/62, COMPLETED 2026-11-30. **Result
  (137 electrodes):** i vs c above chance 0.44–1.38 s (peak 0.72 at 1.12 s);
  s vs r above chance 0.75–1.38 s (peak 0.71 at 1.06 s).

### 1.4 Fig 2: task-significant electrodes in green

- **Comment:** "Pick a different color for the task sig elecs."
- **Code:** `src/analysis/config/plotting_parameters.py`,
  `ELECTRODE_SET_COLORS`: sig `#F0E442` (Wong yellow) → `#1B7837` (dark
  green); all `#857300` (dark olive) → `#7FBF7B` (light green, same hue: sig ⊂
  all). Used by the electrode-count curves, the matched bars and the coverage
  brain. `group_bars.py`: the chance dash got a white underlay so it shows on
  the dark green bar.
- Fig 1 coverage brain re-rendered with it (§2).

### 1.4b Fig 2: all-trials power trace in the same green (2026-12-01)

- **Request (user, 2026-12-01):** give the all-trials HG power trace on the
  task-significant electrodes the task-significant colour, and add it to the
  download.
- **Code:** `src/analysis/config/plotting_parameters.py`,
  `plotting_parameters['Stimulus']['color']` = `ELECTRODE_SET_COLORS['sig']`
  (was Wong yellow `#F0E442`). Only the all-trials trace uses this key.
- **Rerun (COMPLETED, 9 min):** the power-trace job has no redraw path, so the run was repeated
  with the original settings (`SUBJECT_SET=good CONDITIONS=stimulus_all_conditions
  ELECTRODES=sig ROIS=lpfc_no_insula bash submit_specific_conditions_power_traces_dcc.sh`,
  job 63067565; the 11-24 run was 62606186). It is deterministic (one
  condition, no test), so only the colour changes; it rewrites the files in
  `power/figs/<E>/anova_within_roi_subjects-good/lpfc_no_insula/` in place.
- **Download:** `Fig2_power_trace_all_trials/`.

### 1.5 Fig 2: relabelled univariate groups

- **Comment:** "Relabel the 'congruency only', 'switch type only', and 'both
  elecs'."
- **Code:** `dcc_scripts/vis/condition_plot_specs.py`: `anova_label_set` takes
  a `label`; legends now read **"Congruency effect only", "Task-sequence
  effect only", "Both effects"** (and "LWPC only", "LWPS only", "LWPC",
  "LWPS", "Congruency effect", "Task-sequence effect" for the other sets).
  Change the wording there if you prefer another.

### 1.6 Fig 2: univariate line out of the main text

- **Comment:** "Get rid of the univariate line for the main text — can put it
  in a supplement."
- The main-text curves (`..._0perm_seed42_unmatched`) never had it on these
  epochs; they were redrawn with the new colours.
- **Code:** `dcc_scripts/decoding/window_mean_groups_dcc.py`: a run with a
  univariate group now writes to a tag ending `_univariate`, so it lands
  beside the main-text run instead of overwriting it. Tests updated
  (`tests/analysis/decoding/test_window_mean_decoding.py`, 13 pass).
- Supplement version: jobs 63014061/62, COMPLETED. They save under the label
  selection's folder, `decoding/figs/<E>_subjects-good/anova_label_selections/window_0.0to1.5s_sig_lpfc_no_insula_condition_cohens_d_fdr_bh_subjects-good__effect-union__…/<condition>/window_mean_groups/…_unmatched_univariate/`
  (the collector looked in the wrong place until 2026-12-01). Whole-group
  window-mean accuracy, congruency: univariate (63 electrodes) 0.86
  [0.82, 0.90], sig (137) 0.84, all (332) 0.86, nonsig (195) 0.69.
- **Your own note** ("Though I should do this. See what I get." — running
  everything on the univariate electrodes) was not done; it is yours.

### 1.7 Fig 2b: spectrogram axis labels away from the plot

- **Comment:** "The text is too close to the figure for panel b." Panel b is
  the example spectrogram; the user clarified on 2026-12-01 that the time,
  frequency (Hz) and power (dB) axis labels sat against the plot.
- **Code:** `dcc_scripts/spec/plot_example_spectrogram_dcc.py`, `LABEL_PAD = 16`
  (pt) for the x label, the y label and the colourbar label (matplotlib's
  default is 4). Redrawn with `python dcc_scripts/spec/plot_example_spectrogram_dcc.py`
  (20 s; overwrites `dcc_scripts/spec/figs/example_spectrogram_D0133_LFAI9_…_vlim2.0dB.*`;
  the 11-19 version is in `figs_download_2026-11-19/`). Download folder
  `Fig2_example_spectrogram/`.
- **Undone:** on 2026-11-30 I had read the comment as the electrode-count
  curves' line-end labels and moved them from 4 to 7 pt
  (`src/analysis/decoding/plots/electrode_curve.py`); that is reverted to
  4 pt and the curves redrawn. The download's Fig 2 folders lost their
  misleading a/b letters (`Fig2_brain_univariate_main_effects`,
  `Fig2_decoding_by_electrode_count`).

### 1.8 Fig 2 / supplement: LWPC and LWPS electrodes

- **Comment:** "Show the LWPS/LWPC elecs or talk about them at least and say
  they didn't survive FDR correction."
- Brain render of the electrodes with an LWPC or LWPS effect at uncorrected
  p < .05 (permutation test, task-significant lPFC without insula, 137
  electrodes): **15 LWPC only, 6 LWPS only, 3 both; 0 / 0 / 0 after FDR**
  (labels table `stats/results/<E>/segregation_results/window_0.0to1.5s_sig_lpfc_no_insula_proportion_cohens_d_fdr_bh_main_effects_shared_split_subjects-good/labels.csv`).
  In the supplement folder. Draft sentence in §4.

### 1.9 Brain plots on lpfc_no_insula, written to a dated folder

- `condition_plot_specs.py`: the LPFC sets were cut to `lpfc` (with the
  insular sulci) whatever the analyses used; now `LPFC_ROI` (environment),
  default `lpfc_no_insula`, the paper's ROI.
- `tests/analysis/vis/test_condition_plot_specs.py`: its two ROI asserts now
  expect `lpfc_no_insula` (they pinned the old `lpfc` default).
- `run_plot_sig_electrodes_dcc.py`: `BRAIN_SAVE_DIR` (environment) writes
  somewhere else; today's renders are in
  `dcc_scripts/vis/figs_subjects-good_2026-11-30/` so the 11-19 renders are
  untouched.

### 1.10 Fig 4: colour for the trajectory cells

- **Comment:** "They really want colors here!" (colour-blind safety not
  required).
- **Decision (user):** hue = congruency, dash = switch type.
- **Code:** `dcc_scripts/subspace/subspace_figures.py`, `INCONGRUENT, CONGRUENT
  = '#D62728', '#1B9E9E'` (red, teal) in `CELL_STYLE`; switch dashed, repeat
  solid as before. The schematic's main row reads the same constants, so its
  HG traces, legend and trajectory rays match.

### 1.11 Figs 4–5: schematic squished, legend under "HG per channel", t₀

- **Comments:** squish the schematic so its columns don't seem to line up with
  the data columns; move the legend under "HG per channel"; say that "scores
  as vectors, on the same axes" is one time point, and write t₀ on that plot.
- **Code:** `dcc_scripts/subspace/schematic_figure.py`:
  - `ROW_WIDTH, GAP = 8.0, 0.05` (was 10.3 in wide, gap 0.06): same fonts, 22 %
    narrower.
  - `_row_legend(fig, entries, y, rect)`: two columns, centred under the HG
    panel (was one line under the whole row). Panels start a little higher
    (`y(0.22)`) to make room.
  - Headings: "Scores as vectors, at one time point (t₀)" (main) and "Scores
    as vectors, on the same axes, at one time point (t₀)" (adaptation); each
    vector panel has "t = t₀" in its corner (`_t0_label`, math text because the
    font has no subscript 0). Applied to both rows: the main row's vectors are
    one time point too.
- Outputs: `dcc_scripts/subspace/figs/schematic_2026-11-30/` (the 11-20
  versions in `figs/schematic/` are untouched).
- **Still for Illustrator:** the space between schematic and data panels
  (see the Cowork instructions).

### 1.12 Fig 5: 25 % S > 75 % S bar closer to the plot

- **Code:** `subspace_figures.py`, `_change_bars`: rows start 1.5 % of the axes
  height above the top (was 5 %), 6 % apart (was 8 %). The label stays to the
  right of the axes, as in every other figure; nudge it in Illustrator if you
  want it next to the bar.

### 1.13 Fading (Figs 4–5)

Not changed here: per the user, the time-fading of the trajectories was
already handled in their own code. The figures redrawn today have **no**
fading (the repo's `subspace_figures.py` never had it), so check the
trajectory panels when you swap them in.

### 1.14 Download collector

`dcc_scripts/vis/collect_figure_download.py --out figs_download_2026-11-30`
copies every file of the folder from its source and lists what is missing
(`MISSING.txt`). Rerun it after the pending jobs.

---

## 2. What was redrawn or rendered (no analysis rerun)

| What | Command | Output |
|---|---|---|
| Fig 3 panels | `python dcc_scripts/vis/paper_panels.py --baseline fixed --subject-set good --out dcc_scripts/vis/paper_panels_lpfc_no_insula_fixed_2026-11-30` | that folder (the 11-28 panels stay in `paper_panels_lpfc_no_insula_fixed/`) |
| Figs 4–5 coding axes | `python dcc_scripts/subspace/redraw_figures.py --run-dir <paper run> --out-dir <paper run>/figures_2026-11-30` | `subspace/results/<E>/coding_axes/windows_0.0to1.5s_w64s16_all_lpfc_no_insula_mean_diff_splits200_perm1000x200_seed0_blocknull1000x200_bootelectrode_subjects-good/figures_2026-11-30/` |
| Schematic | `python dcc_scripts/subspace/schematic_figure.py --out dcc_scripts/subspace/figs/schematic_2026-11-30/pipeline_schematic` (and `_nobars --no-bars`) | `subspace/figs/schematic_2026-11-30/` |
| Fig 2 curves and bars | `python dcc_scripts/decoding/redraw_window_mean_figures.py --root dcc_scripts/decoding/figs/<E>_subjects-good/window_mean_groups` | in place (PNG/PDF only; tables untouched) |
| Brains (jobs 63014007–09, COMPLETED) | `sbatch_plot_sig_electrodes_dcc.sh` with `PLOT_SETS` = coverage / univariate (FDR flags) / LWPC-LWPS (`ANOVA_LABELS_CORRECTION=none`), `BRAIN_SAVE_DIR=…/figs_subjects-good_2026-11-30/<set>`; exact environment in `dcc_scripts/out/fig_update_jobs_20261130_brains.log` | `dcc_scripts/vis/figs_subjects-good_2026-11-30/` |
| Anatomy scatters | none: the 11-29 shared-split anatomy run (62907332) is current | `stats/results/<E>/anatomy_a1_lpfc_no_insula_window_0.0to1.5s_all_shared_split_subjects-good/continuous/` |

## 3. Jobs submitted 2026-11-30 (all COMPLETED that afternoon)

On 2026-12-01 (user override to finish the task) the Fig 3 panels were redrawn
with these results and the download folder rebuilt (268 files, nothing
missing). The 11-30 background watcher that should have done this died with
the session.

Log: `dcc_scripts/out/fig_update_jobs_20261130_102122.log`.

| Jobs | What | When done |
|---|---|---|
| 63013961, 63013962 | main-effect decoding, block-balanced i vs c / s vs r | rerun `paper_panels.py` (command in §2), then the collector |
| 63013963 (50 tasks) + 63013964 combine; 63013965 (50 tasks) + 63013966 combine | block permutation for the two cross-effect decoding panels, 1000 permutations | rerun `paper_panels.py`; the `sfig4_*` panels then switch test by themselves (check `contrast_tests` in the config) |
| 63014061, 63014062 | electrode-count curves with the univariate line (supplement), unmatched, no tests | rerun the collector |

## 4. Key numbers and draft text (for Results / captions)

All good set, `lpfc_no_insula`, power-sigtest epochs.

- **Electrodes:** 332 analyzed lPFC, 137 task-significant. Univariate main
  effects (permutation, FDR): 30 congruency only, 19 task-sequence only, 14
  both. LWPC/LWPS: 0 after FDR; at uncorrected p < .05, 18 LWPC and 9 LWPS
  (15 / 6 / 3 only / only / both).
- **Power (Fig 3, 137 electrodes):** LWPC interaction 0.56–1.50 s; LWPS
  0.50–1.50 s; no cross-effect cluster. Congruency main effect 0.19–1.50 s;
  task-sequence main effect 0.44–1.50 s.
- **Decoding (Fig 3):** block permutation as in §1.1; no cross-effect
  cluster. Main effects: i vs c > chance 0.44–1.38 s, s vs r 0.75–1.38 s.
- **Coding axes (Figs 4–5, 332 electrodes, 20 participants):** shared
  0.56–1.38 s; ceiling > cross 0.50–1.31 s; alignment over reliable windows
  0.65 [0.56, 0.76]. Block contrasts (0–1.5 s axes, block null 1000):
  task-seq. separation larger in 25 % S, +0.41 [0.24, 0.58], p = 0.011;
  congruency separation larger in 25 % I, +0.21 [0.04, 0.38], p = 0.31.

Draft sentences:

- *LWPC/LWPS electrodes:* "No task-responsive electrode showed an LWPC or an
  LWPS effect after FDR correction (permutation test; 18 and 9 of 137 at
  uncorrected p < .05, 3 with both; Supplementary Fig. X)."
- *Schematic caption:* "Scores are shown as vectors for one time window (t₀);
  the analysis repeats this in every window."
- *Fig 3 caption:* "Black bars: 25 % vs 75 % block, block-permutation test
  (1000 permutations, cluster-corrected); coloured bars: each block against
  the shuffled-label null."
- *Methods, main-effect decoding:* "Congruency (task sequence) was decoded
  from all four block types, with each block's trials subsampled to the same
  number in both classes, so that block differences could not contribute."

## 5. Not done

- Your univariate-electrode decoding analysis ("see what I get").
- Illustrator-only items (layout, panel titles, spacing): see
  `COWORK_INSTRUCTIONS.md` in the download folder.
- ~~`paper_draft.md` was not edited.~~ **2026-12-01 (user override, "update
  the results section"):** Results updated in `paper_draft.md`. §3.2 (power)
  and §3.3 (decoding) are now drafted from the numbers above. §3.4 has every
  number moved to the power-epoch reruns (332 / 137 electrodes, coding-axes
  controls on the electrode bootstrap, trajectories in oblique coordinates,
  block-separation bracket). §3.5's first paragraph is now headed "varies
  modestly with height", because the parcel test went to p = 0.087. Every
  change carries a dated italic source note. Still in brackets: cluster
  p-values (not saved by the power runs), per-participant tallies, the RT
  check, trial counts, and the task-responsive coding-axes and anatomy
  controls (no power-epoch runs). §3.1, the rest of §3.5, §3.6 and §3.7 are
  unchanged and still come from older runs.
- Nothing committed to git.
