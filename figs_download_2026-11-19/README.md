# Figures made since the 2026-11-13 PI meeting

Collected 2026-11-19. Grouped by the figure numbers from the 11-13 meeting notes
(`docs/paper_draft.md` §1.7). Only figure files: every figure is a PDF, and most
also have an SVG.

## Formats

- **PDF and SVG.** Most PDFs are vector. Their SVGs were converted from the PDF
  with PyMuPDF and keep the text editable (font: DejaVu Sans, as matplotlib
  drew it).
- **PDF only, raster inside (no SVG).** These figures were only ever saved as
  PNG, so the PDF just wraps the image (300 dpi):
  - Fig 2 `univariate_label_tests/`
  - Fig 3 `7_decoding_each_block_vs_shuffle/`
  - part of `Supplement/anatomy_all_figures_no_insula/`
  - all of `Reviewer_extras_score_selected_sets/`

  A vector version needs a redraw from the saved tables.
- **Brain renders and the wavelet:** the PDF holds a screenshot or raster
  image. Only the brain legends are true vector.
- **Schematic** (`Fig4_schematic_draft/`): the SVGs are the originals from
  `schematic_figure.py`, with live text, so use those in Illustrator.

## Baselines

Most results come from the `lpfc_no_insula` rerun, which used the good subject
set (23).

- `old_baseline`: the current epochs, with a random 0.5 s baseline inside −1 to
  0 s.
- `new_baseline`: re-epoched with a fixed −0.5 to 0 s baseline.

Nothing has decided between them yet. Folders marked `lpfc_with_insula_reference`
hold the earlier `lpfc` results, for comparison.

## Folders

### Fig1_behavior_and_brain

- `brain_coverage/`: all recon, all lPFC and sig lPFC electrodes, rendered
  2026-11-19, with legends.
- `brain_univariate_main_effects/`: congruency only, switch type only and both
  (FDR, condition mode, sig `lpfc_no_insula`, old baseline). The combined plot
  is `..._congruency_only_labels__switch_type_only_labels__both_labels`.
- `roi_histograms/`: electrodes per parcel for each set.
- `wavelet_D0133_LFAI9/`: the new example electrode, ±2 dB.

### Fig2_univariate_and_decoding_by_electrode_count

Window-mean decoding (0–1.5 s), congruency and switch type, `lpfc_no_insula`.

- `univariate_line_same_trials_circular/`: the curve with the univariate group
  as a fourth line. The univariate electrodes were selected on the same trials,
  so this line is inflated. Descriptive only.
- `univariate_line_heldout_fdr/` and `univariate_line_heldout_uncorrected/`:
  the univariate set is selected on 30 % of trials and every group is decoded
  on the other 70 %. These have no circularity, but every line is lower because
  there are fewer trials.
- `sig_nonsig_all_no_insula/`: the sig / nonsig / all curves.
  `matched_bars_with_tests` has the matched-count bars and membership tests;
  `unmatched_curve` has the full curves.
- `univariate_label_tests/`: the per-electrode permutation tests behind the
  univariate electrodes.
- `univariate_electrode_ANOVA_power_traces/`: power traces from the
  electrode-level ANOVA.

### Fig3_power_traces_and_decoding

Task-significant `lpfc_no_insula`, both baselines. The numbered subfolders
follow the paper's order: main effect first, then adaptation.

**Power traces**
1. `1_power_main_effects_I_vs_C_and_S_vs_R/`: congruency and switch type.
2. `2_power_adaptation_LWPC_LWPS/`: the pooled two-way ANOVAs and their
   subtraction versions.
3. `3_power_cross_effects/`: congruency × switch proportion and switch type ×
   incongruent proportion.

`other_views_16cond_and_plain/` inside 2 and 3 holds the same runs drawn
another way.

**Decoding**

4. `4_decoding_main_effects/`: congruency (I vs C) and switch type (S vs R)
   against shuffle (jobs 62175084–87, 2026-11-19 evening). `true_v_shfle` is
   the main panel. **Missing: switch type with the old baseline.** Job
   62175085 failed with `SVD did not converge` in the LDA fit, the same
   failure seen in October. The fit fails on float32 data and works in
   float64, so a rerun with the same seed fails again.
5. `5_decoding_adaptation/`: the LWPC and LWPS traces, plus
   `*_block_permutation_test`, which is the test the paper reports.
   `sig_elecs` is the main panel. `all_elecs` (from 11-18) is for the
   supplement.
6. `6_decoding_cross_effects/`: the two cross-effects.
7. `7_decoding_each_block_vs_shuffle/`: each block against the shuffle.

**Reference:** `lpfc_with_insula_reference/` has the lPFC block-permutation
figures from 11-17.

Not included: the assembled `paper_panels` (last drawn 11-12, before the
crop, title and font changes).

### Fig4a_main_effects and Fig4b_adaptation_effects

All lPFC (no insula); the coding axes use the paper settings (200 null splits,
block null 500 × 200).

- **4a, main effects:** congruency–switch anatomy scatter, coding-axis cosine
  and alignment, trajectories, subspace test.
- **4b, adaptation effects:** LWPC–LWPS anatomy scatter, proportion
  trajectories, block separations (all axes, unique axes, the 25 − 75 %
  changes).
- **Reference:** `lpfc_with_insula_reference/coding_axes` is the lPFC paper
  run, redrawn 11-17 after the run-length rescore.

### Fig4_schematic_draft

The pipeline schematic (main, adaptation, with and without score bars) and the
SVD schematic, still being edited.

### Supplement

- all `lpfc_no_insula` anatomy figures
- coding-axes controls: `remove_mean`, `rt_adjust`, and RT match / random over
  seeds 0–4
- the occipital control
- the response-locked coding axes
- DLPFC anatomy scatters and power traces (rerun 11-19)

### Reviewer_extras_score_selected_sets

Top-20 % score sets from the 11-18 review. They are circular by design:
selected and tested on the same trials. Today's power-trace runs for these
sets failed (see the session notes), so these are the 11-18 versions.

## Rebuild

Rebuilt by `collect_figs.py` (session scratchpad, 2026-11-19). It copies the
newest output of each run from `dcc_scripts/`.
