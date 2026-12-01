# Instructions for Claude Cowork: update the paper figures in Illustrator

You are working on the user's Mac, in Adobe Illustrator, on the user's
existing paper figure files (Figs 2–5 of a paper on lateral prefrontal
high-gamma activity). New panel files are in the downloaded folder
`figs_download_2026-11-30/` (one subfolder per figure). Your job is to swap the
new panels into the existing layouts and make the layout edits listed below.
The plots themselves were already changed in code; do **not** redraw data,
recolour data or edit numbers.

## Ground rules

1. Before changing anything, save a copy of each Illustrator file as
   `<name>_before_2026-11-30.ai` in the same folder.
2. Place the **PDF** of each new panel (File > Place, or open and copy).
   PNGs are previews only. Text in the PDFs is live text (TrueType); keep it
   editable, do not outline it.
3. **Replace, don't rescale.** When swapping a panel, put the new PDF in the
   old one's place at the **same scale** the old panel had (match its scale
   percentage, not its bounding box: some new panels have a different
   width). If a new panel no longer fits its slot, tell the user rather than
   squeezing it; scaling changes the font sizes.
4. File names ending `_noxlabel`, `_noylabel` or `_nolabels` are the same
   panel without its x and/or y axis label. Use whichever variant the old
   layout used in that slot.
5. Keep panel letters, font (the figures use Arial / Helvetica-like sans) and
   font sizes as they are in the layout. New text you add: same font, 7 pt
   unless the figure's other titles use a different size; match them.
6. If something below doesn't match what you see (a panel is missing, a file
   name differs), stop and ask the user instead of guessing.
7. When done, list for the user every change you made, per figure, and
   anything you could not do.

## Figure 1 (coverage brain), if it is in the files you were given

- Replace the coverage brain with
  `Fig1_brain_coverage/brain_all_recon_elecs__all_lpfc_elecs__sig_lpfc_elecs.pdf`
  and its legend with `legend_all_recon_elecs__all_lpfc_elecs__sig_lpfc_elecs.pdf`.
  Task-significant electrodes are now **dark green**, all analyzed lPFC
  electrodes **light green** (they were yellow and olive). The brain image is
  a raster inside the PDF; the legend is vector.

## Figure 2

1. **Univariate brain (the congruency only / switch type only / both
   electrodes):** replace the brain with
   `Fig2_brain_univariate_main_effects/brain_congruency_only_labels__switch_type_only_labels__both_labels.pdf`
   and its legend with the `legend_…` PDF in the same folder. The legend now
   reads "Congruency effect only (n = 30)", "Task-sequence effect only
   (n = 19)", "Both effects (n = 14)". If the layout has these labels typed
   in Illustrator instead of the legend file, retype them with these words.
2. **All-trials power trace:** replace the high-gamma power trace (all
   stimulus trials, task-significant electrodes) with
   `Fig2_power_trace_all_trials/lpfc_no_insula_stimulus_all_conditions_23_subjects_sig_elecs_sem_shading.pdf`.
   The trace is now dark green (it was yellow), matching the task-significant
   electrodes. It may sit in Figure 1 in the user's layout; replace it there.
3. **Example spectrogram (panel b):** replace it with
   `Fig2_example_spectrogram/example_spectrogram_D0133_LFAI9_Stimulus_c+Stimulus_i_wavelet_-0.5to1.5s_vlim2.0dB.pdf`.
   This answers "the text is too close to the figure for panel b": the axis
   labels "Time from stimulus onset (s)", "Frequency (Hz)" and the colour
   bar's "Power (dB)" now sit clearly away from the tick numbers. Place it at
   the same scale as the old one (the canvas grew a little around the
   labels; align the plot area, not the bounding box). If the old panel's
   axis labels were retyped in Illustrator, delete those and keep the ones in
   the new file.
4. **Decoding-by-electrode-count panel:** replace the curves with
   `Fig2_decoding_by_electrode_count/congruency_electrode_curve.pdf` and
   `task_seq_electrode_curve.pdf`. These have **no univariate line** (it moves
   to the supplement) and the task-significant line is now dark green.
5. If a supplementary figure exists for Fig 2: the curves with the univariate
   line will be in `Supplement/electrode_count_with_univariate_line/` once a
   cluster job finishes (it is in this download).
6. **LWPC/LWPS electrodes:** add a supplementary panel from
   `Supplement/brain_lwpc_lwps_uncorrected/brain_lwpc_only_labels__lwps_only_labels__both_labels.pdf`
   with its legend ("LWPC only (n = 15)", "LWPS only (n = 6)", "Both effects
   (n = 3)"). Add a small note under the legend: "p < .05, uncorrected; none
   survive FDR". If there is no supplement file to put it in, leave the PDF
   for the user and say so.

## Figure 3 (power traces and decoding)

New panels: `Fig3_power_and_decoding/`. Power panels start `fig3_`, decoding
panels `fig4_` (old file names; they are all Figure 3 now).

1. **Replace** every power and decoding panel with the file of the same name.
   The decoding panels' black 25 % vs 75 % bars changed (a stricter test):
   LWPS now has one short bar (about 0.94–1.25 s) and the pre-stimulus
   "75% > 25%" bar is **gone**. Delete any text in the layout that refers to
   that bar (for example a note that neither trace was above chance).
2. **Add the main-effect power panels:** `fig3_congruency_main_effect.pdf`
   and `fig3_switch_main_effect.pdf` (grey lines, c / i and r / s). Put them
   as a new first row or first column of the power-trace part, so the figure
   reads main effect, then adaptation. If there is no room, make a row above
   the existing panels and report the new figure height.
3. **Add the main-effect decoding panels** (`fig4_congruency_main_effect.pdf`,
   `fig4_switch_main_effect.pdf`: grey accuracy trace, dashed shuffle,
   "> chance" bar) in the decoding part, in the same row or column position as
   the main-effect power panels.
4. **Panel titles** (comment: "label these panels to help the reader"). Add a
   short title above each panel, left-aligned with its axes:
   - `fig3_congruency_main_effect` / `fig4_congruency_main_effect`: "Congruency"
   - `fig3_switch_main_effect` / `fig4_switch_main_effect`: "Task sequence"
   - `*_congruency_x_incprop_LWPC` and `fig4_LWPC`: "Congruency × inc. prop. (LWPC)"
   - `*_switch_x_switchprop_LWPS` and `fig4_LWPS`: "Task sequence × swi. prop. (LWPS)"
   - `*_congruency_x_switchprop_cross`: "Congruency × swi. prop."
   - `*_switch_x_incprop_cross`: "Task sequence × inc. prop."
   If the layout already has column/row headers that say this, don't add
   duplicates; also keep (or add) the two section headers "Power traces" and
   "Decoding" over their parts of the figure.
5. The supplementary cross-effect decoding panels are in
   `Supplement/decoding_cross_effects/` (`sfig4_*`). They now have **no** black
   25 % vs 75 % bars (the stricter test found none); delete any old labels in
   the layout that referred to those bars.

## Figure 4 (main effects: schematic + coding axes)

1. **Schematic:** replace the old schematic with
   `Fig4_main_effects_coding_axes/pipeline_schematic_main.svg` (or `.pdf`;
   the SVG has the cleanest live text). Use `pipeline_schematic_nobars_main`
   instead if the current layout has no score-bar column. The new one is
   narrower (8 in wide instead of 10.3 in at full size), its legend
   (i-s, i-r, c-s, c-r) is already **under the "HG per channel" column**, and
   the vector panel now says "at one time point (t₀)" with "t = t₀" in its
   corner. Delete the old legend if it was a separate object in the layout.
   Colours: incongruent red, congruent teal.
2. **Separate the schematic from the data panels:**
   - Put at least 6 mm of vertical white space between the bottom of the
     schematic (its legend) and the top of the data panels; increase the
     figure height if needed.
   - Do **not** align the schematic's four columns with the data panel
     columns: centre the narrower schematic over the figure (or left-align it
     with the panel letter) so its columns visibly do not line up with the
     data below.
   - Optionally, add a thin light-grey (30 % black, 0.25 pt) horizontal rule
     between schematic and data.
3. **Data panels:** replace
   - the trajectory panel with `trajectories_0.0-1.5s_below.pdf` (or
     `trajectories_0.6-1.4s_below.pdf`, whichever axis window the current
     layout uses: check the old file name or ask the user). Cells are now red
     (incongruent) / teal (congruent), dashed = switch.
   - the cosine panel with `coding_axis_cosines.pdf`.
   - the congruency–task-sequence scatter with
     `fig5_height_main_effects_scatter.pdf`.
4. **Fading:** the user handles the trajectory fading themselves. Do not add
   or remove any opacity effects.

## Figure 5 (adaptation: schematic + coding axes)

1. **Schematic:** replace with
   `Fig5_adaptation_coding_axes/pipeline_schematic_adaptation.svg` (or the
   `nobars` version, as for Fig 4). Same changes as Fig 4: narrower, legend
   under "HG per channel", heading "Scores as vectors, on the same axes, at
   one time point (t₀)" and "t = t₀" on the vector panel. Then apply the same
   separation from the data panels as in Fig 4, step 2.
2. **Data panels:** replace each with the file of the same name in this
   folder: `fig5_height_scatter` (LWPC–LWPS scatter),
   `proportion_trajectories_*` / `proportion_differences_*`,
   `block_separations_*`, and `block_separations_*_changes_stacked` (or the
   single `_changes_congruency` / `_changes_task_seq` panels if the layout
   uses them). Match the axis window (`0.0-1.5s` or `0.6-1.4s`) to what the
   layout already uses.
3. **"Move the 25% S > 75% S sig bar to be closer to the plot":** in the new
   change panels the blue bar already sits right on top of the axes. Its label
   "25% S > 75% S" is still at the right edge of the panel; move that label
   so it starts about 1 mm right of the bar's right end, on the same
   baseline as the bar's centre.
4. **Fading:** as in Fig 4, leave opacity alone.

## Caption sentences the user may want (do not put them in the figures)

- Fig 3: "Black bars: 25 % vs 75 % block, block-permutation test (1000
  permutations, cluster-corrected); coloured bars: each block against the
  shuffled-label null."
- Figs 4–5 schematic: "Scores are shown as vectors for one time window (t₀);
  the analysis repeats this in every window."
- Supplement, LWPC/LWPS brain: "No task-responsive electrode showed an LWPC or
  an LWPS effect after FDR correction (18 and 9 of 137 at uncorrected p < .05,
  3 with both)."
