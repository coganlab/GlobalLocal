# Instructions for Claude Cowork: update the paper figures in Illustrator (2026-12-10)

You are working on the user's Mac, in Adobe Illustrator, on the user's
existing paper figure files (Figs 1–5 of a paper on lateral prefrontal
high-gamma activity, plus supplementary figures). New panel files are in the
downloaded folder `figs_download_2026-12-10/`, one subfolder per figure. Your
job is to swap the new panels into the existing layouts and to build the new
supplementary figures listed below. The plots themselves were already changed
in code: do **not** redraw data, recolour data or edit numbers inside a plot.

This update follows the 2026-11-30 one. If the user's files still hold panels
from before 2026-11-30, do the 2026-11-30 instructions first.

## What changed, in one paragraph (for your orientation, not for the figures)

The task-responsive electrodes are now defined on correct trials only: 129
electrodes in 19 participants (it was 137). Every panel that uses them was
redrawn: the brain plots, the all-trials power trace, Fig 3's power traces and
decoding, and the electrode-count curves. The electrode-count decoding now
balances the proportion blocks, so its curves changed. The two cross-effect
decoding panels moved from the supplement into Fig 3. There are new
supplementary figures that repeat Fig 3 on all lPFC electrodes (332) and
Figs 4–5 on the task-responsive electrodes (129).
Figs 4 and 5 themselves did not change.

## Fixes after your first pass (2026-12-10, later the same day)

Some panels were re-exported to fix what you reported, and the Fig 3 power
panels were redrawn with a new trial grouping (item 4). Do these first if you
already did the steps below; the folder was re-downloaded with them.

1. **Fig 2 all-trials power trace:** the tick labels no longer collide. The
   y axis still runs to −0.1 but is labelled from 0, as in your hand fix and
   the older panel. Replace the panel with the new
   `Fig2_power_trace_all_trials/…_sem_shading.pdf` (same name, same scale);
   this replaces your placeholder deletion.
2. **New S5 (Fig 4 on the task-responsive electrodes):** rebuild it as a copy
   of Fig 4, not the custom layout. `Supplement/Fig4_task_responsive/` now
   has the side-by-side trajectories (`trajectories_0.0-1.5s.pdf`,
   `trajectories_0.6-1.4s.pdf`), the same size as Fig 4's. Use the same
   window Fig 4 uses. The cosine panel there (`coding_axis_cosines.pdf`) was
   re-exported with "Ceiling > cross" and "Cross > shuffle" spaced apart, so
   no hand spacing is needed: place it as it is.
3. **Fig 4d (coding-axis cosines, all lPFC) and no swap-test panel:** the
   axis-exchange ("swap") test no longer has a panel of its own. It now
   supplies the green "Ceiling > cross" bar of the cosine panel, which is
   therefore **shorter** in Fig 4d (0.69–1.06 s; that is the result).
   Replace Fig 4d with `Fig4_main_effects_coding_axes/coding_axis_cosines.pdf`
   (same name, same scale); its row names are spaced in the file, so drop
   your hand spacing. If you placed a swap-test panel anywhere (supplement,
   "Axis-exchange test"), delete it and its title. The swap-test files were
   removed from this folder; if your local copy still has
   `Supplement/coding_axes_swap_test/` or `swap_test.*` files, ignore them.

4. **Fig 3 power panels, both versions (main Fig 3 and the all-lPFC
   supplement):** all `fig3_*` power panels were redrawn with a different
   trial grouping (each block type weighted equally, matching the decoding).
   Replace every `fig3_*` file again, with the same names and the same scale,
   in `Fig3_power_and_decoding/` and in `Supplement/Fig3_all_lpfc/`. The
   decoding panels (`fig4_*`) did not change. Bars change slightly in the main
   figure (the LWPS bar now starts at 0.56 s instead of 0.50 s). In the
   all-lPFC supplement, the two cross-effect power panels
   (`fig3_congruency_x_switchprop_cross`, `fig3_switch_x_incprop_cross`) now
   have **no** bar; that is the result, not a missing file. The power bars
   also no longer carry a name ("Interaction" / "Main effect"): what each bar
   tests belongs in the panel title. If the layout has those names as
   separate text, delete them.
5. **Fig 1 coverage brain:** re-rendered with the grey "All electrodes"
   contacts drawn smaller, so the brain and the green LPFC electrodes show
   through. Replace `Fig1_brain_coverage/brain_all_recon_elecs__all_lpfc_elecs__sig_lpfc_elecs.pdf`
   (same name, same scale). The legend was also redrawn so the grey "All
   electrodes" dot is smaller, like the grey contacts on the brain: replace
   `Fig1_brain_coverage/legend_all_recon_elecs__all_lpfc_elecs__sig_lpfc_elecs.pdf`
   (same name, same scale; text and colours unchanged).
6. **Legends that touch data (hand fix in Illustrator, both new
   task-responsive supplements):** no new files for this. Move each legend
   into empty space in its panel (or just outside the axes, beside the
   panel), keeping its size and order. Move legends only, never data, axes
   or bars.
   - S5 (Fig 4 on task-responsive electrodes): in the cosine panel, the
     "cross / ceiling / shuffle" legend runs into the coloured lines; in the
     trajectory panels, the legend overlaps the trajectories.
   - S6 (Fig 5 on task-responsive electrodes): the legends overlap the data
     in the block-separation panel and in the trajectory panel.
   Check the matching main-text Fig 4 and Fig 5 panels too, and move any
   legend there that touches data in the same way.
7. **Axis titles and the task-significant colour (2026-12-11):** every
   decoding axis now reads "accuracy" and every power axis "HG power (z)"
   (some read "Decoding accuracy" or "High gamma (z)"), and the
   task-significant electrodes are the brain's dark green in the line plots.
   Replace again, same names and scale:
   - all `fig3_*` and `fig4_*` panels in `Fig3_power_and_decoding/` and
     `Supplement/Fig3_all_lpfc/`;
   - `Fig2_decoding_by_electrode_count/` (both curves) and the
     `Supplement/electrode_count_*_bars/` files;
   - `Fig2_power_trace_all_trials/` (dark-green trace).
   If the layout has hand-typed axis titles, change them to the same words.
8. **Figure 3: new layout, two columns (2026-12-11).** The single long column
   is replaced by two columns: **a**, power (`fig3_*`), left; **b**, decoding
   (`fig4_*`), right. Every panel was re-exported shorter (89 x 40 mm, was
   89 x 60) with the time axis from −0.5 s (was −1.0 s), so six rows fit one page **at 100 %: do not scale the panels**;
   the text is then at its real size against the data. Rows, top to bottom,
   each power panel beside its decoding panel:
   1. task sequence main effect: `fig3_switch_main_effect` | `fig4_switch_main_effect`
   2. congruency main effect: `fig3_congruency_main_effect` | `fig4_congruency_main_effect`
   3. LWPS: `fig3_switch_x_switchprop_LWPS_difference` | `fig4_LWPS`
   4. LWPC: `fig3_congruency_x_incprop_LWPC_difference` | `fig4_LWPC`
   5. task sequence x inc. prop.: `fig3_switch_x_incprop_cross_difference` | `fig4_switch_by_incprop_cross`
   6. congruency x swi. prop.: `fig3_congruency_x_switchprop_cross_difference` | `fig4_congruency_by_switchprop_cross`

   **Correction (2026-12-14):** rows 3-6 of the power column use the
   `_difference` panels (two traces: the i − c or s − r effect in each block
   type), as the main figure always has. The four-trace `fig3_<term>` files
   (without `_difference`) belong only in the supplement. If you already
   placed four-trace panels in main Fig 3, replace them. The decoding column
   keeps the plain `fig4_*` panels, not their `_difference` versions.

   Use the `_noxlabel` files for rows 1-5 and the full files for row 6, so
   only the bottom row carries "Time from stimulus onset (s)". Put the row
   names (e.g. "LWPS") at the left edge of each row, and "a" / "b" above
   the two columns ("High-gamma power" / "Decoding" as column titles). Leave
   about 2 mm between rows so each panel's significance bars clear the row
   above. The whole figure is about 180 x 245 mm. Build
   `Supplement/Fig3_all_lpfc/` the same way, with the same choice of files.

## Ground rules

1. Before changing anything, save a copy of each Illustrator file as
   `<name>_before_2026-12-10.ai` in the same folder.
2. Place the **PDF** of each new panel (File > Place, or open and copy). PNGs
   are previews only. Text in the PDFs is live text: keep it editable, do not
   outline it.
3. **Replace, don't rescale.** Put each new PDF in the old one's place at the
   **same scale** the old panel had (match its scale percentage, not its
   bounding box). If a new panel no longer fits its slot, tell the user rather
   than squeezing it; scaling changes the font sizes.
4. File names ending `_noxlabel`, `_noylabel` or `_nolabels` are the same
   panel without its x and/or y axis label. Use whichever variant the old
   layout used in that slot. Files ending `_difference` are the difference
   panels (25 % minus 75 %); use them only where the layout already has
   difference panels.
5. Keep panel letters, font and font sizes as they are in the layout. New
   text you add: same font, 7 pt unless the figure's other titles use another
   size; match them.
6. If something below doesn't match what you see (a panel is missing, a file
   name differs, a subfolder is empty), stop and ask the user instead of
   guessing. A subfolder can be missing or empty if a cluster job had not
   finished when the user downloaded; check `MISSING.txt` at the top of the
   folder (it should say "nothing missing").
7. Folders under `Numbers/` hold tables for the user's text. They are not
   figures: do not place them.
8. When done, list for the user every change you made, per figure, and
   anything you could not do.

## Figure 1

- **Coverage brain:** replace the brain with
  `Fig1_brain_coverage/brain_all_recon_elecs__all_lpfc_elecs__sig_lpfc_elecs.pdf`
  and its legend with `legend_all_recon_elecs__all_lpfc_elecs__sig_lpfc_elecs.pdf`.
  Fewer dark-green (task-responsive) electrodes than before (129). If the
  layout has the counts typed in Illustrator rather than in the legend file,
  retype them from the new legend.

## Figure 2

1. **Univariate brain:** replace the brain with
   `Fig2_brain_univariate_main_effects/brain_congruency_only_labels__switch_type_only_labels__both_labels.pdf`
   and its legend with the `legend_…` PDF in the same folder. The legend now
   reads "Congruency effect only (n = 27)", "Task-sequence effect only
   (n = 17)", "Both effects (n = 15)" (was 30 / 19 / 14). If these labels are
   typed in the layout, retype them.
2. **All-trials power trace:** replace with
   `Fig2_power_trace_all_trials/lpfc_no_insula_stimulus_all_conditions_23_subjects_sig_elecs_sem_shading.pdf`
   (same look; now the 129 correct-trial task-responsive electrodes). It may
   sit in Figure 1 in the user's layout; replace it there.
3. **Decoding by electrode count:** replace both curves with
   `Fig2_decoding_by_electrode_count/congruency_electrode_curve.pdf` and
   `task_seq_electrode_curve.pdf`. **The result changed:** the dark-green
   task-responsive curve now ends highest, and the light-green "all" curve ends
   below it (before, "all" ended highest). If the layout has any text, arrow
   or annotation saying that all electrodes decode best, or that adding the
   other electrodes improves accuracy, do not edit it: point it out to the
   user in your final report.
4. **Example spectrogram:** unchanged; leave it.

## Figure 3 (power traces and decoding)

New panels: `Fig3_power_and_decoding/`. Power panels start `fig3_`, decoding
panels `fig4_` (old file names; they are all Figure 3).

1. **Replace** every existing power and decoding panel with the file of the
   same name (all 10 power and the 6 old decoding files, with their
   `_difference` / `_no…` variants where used).
2. **Add the two cross-effect decoding panels to the main figure:**
   `fig4_congruency_by_switchprop_cross.pdf` and
   `fig4_switch_by_incprop_cross.pdf`. Put each in the decoding part, in the
   same row or column position as its power panel
   (`fig3_congruency_x_switchprop_cross` and `fig3_switch_x_incprop_cross`),
   so every power panel has its decoding panel. Titles, as for the other
   panels: "Congruency × swi. prop." and "Task sequence × inc. prop.". These
   two panels have no black 25 % vs 75 % bars; that is correct. If the layout
   uses difference panels, add `fig4_congruency_by_switchprop_cross_difference`
   and `fig4_switch_by_incprop_cross_difference` too. If the figure gets
   taller, report the new height.
3. If a supplementary figure holds the old cross-effect decoding panels
   (`sfig4_*`), remove them from it: they are now in Fig 3.

## Figures 4 and 5

No change. Do not touch them.

## Supplementary figures

If the user has one Illustrator file per supplementary figure, add new files
for the new ones, named as below. If there is no supplementary file yet, make
one artboard per figure in a new file `Supplementary_figures_2026-12-10.ai`
and say so.

1. **Fig 3 on all lPFC electrodes (new).** `Supplement/Fig3_all_lpfc/` has
   every Fig 3 panel under the same file names. Duplicate the finished
   Figure 3 artboard, then replace each panel with the same-named file from
   this folder. Change the header to "All lateral prefrontal electrodes
   (n = 332)". Panels can differ from Fig 3's (different bars, some with none):
   that is the result, do not "fix" it. If this folder is missing or empty,
   its panels were not drawn yet: skip this figure and tell the user.
2. **Fig 4 on the task-responsive electrodes (new).** Duplicate the finished
   Figure 4 artboard **without the schematic** (data panels only), then
   replace each data panel with the same-named file from
   `Supplement/Fig4_task_responsive/` (`coding_axis_cosines`, the
   trajectories in the same variant Fig 4 uses (side by side
   `trajectories_<window>.pdf` or stacked `…_below.pdf`),
   `fig5_height_main_effects_scatter`). Header:
   "Task-responsive electrodes (n = 129)".
3. **Fig 5 on the task-responsive electrodes (new).** Same as 2, from the
   Figure 5 artboard and `Supplement/Fig5_task_responsive/`
   (`fig5_height_scatter`, `proportion_trajectories_…`,
   `proportion_differences_…`, `block_separations_…`).
4. **Coding-axes supplement:** keep the existing `subspace_test` /
   `coding_axis_cosines_alignment` panels (all lPFC). The task-responsive
   versions of these two panels are in `Supplement/Fig4_task_responsive/`;
   put them in a second row titled "Task-responsive electrodes (n = 129)".
   (No axis-exchange panel: see fix 3 above.)
5. **Electrode-count bars:** replace the bars with
   `Supplement/electrode_count_matched_bars/{congruency,task_seq}_group_bars.pdf`
   (groups matched to 129 electrodes). `Supplement/electrode_count_whole_group_bars/`
   is the same comparison at each group's full size; add it as a second row
   only if the user's supplement has room, otherwise leave it and mention it.
6. **LWPC/LWPS electrodes on the brain:** replace with
   `Supplement/brain_lwpc_lwps_uncorrected/brain_lwpc_only_labels__lwps_only_labels__both_labels.pdf`
   and its legend (now "LWPC only (n = 13)", "LWPS only (n = 5)", "Both
   effects (n = 3)"; check against the legend file). Keep the note
   "p < .05, uncorrected; none survive FDR".
7. **Do not use** `Supplement/electrode_count_with_univariate_line/`. Those
   curves were not redone with block balancing; tell the user they are
   outdated.
8. `Supplement/electrode_set_table/` is a table (CSV / Markdown), not a
   figure. Leave it for the user.
9. **New supplementary figure: decoding along the coding axes.** Use
   `Supplement/axis_decoding/all_lpfc_axis_readouts.pdf` (one row, two
   panels, legend at right) as its own supplementary figure, placed as is;
   the caption is in `axis_decoding_supplement.md` ("Supplementary figure:
   the two parts of each axis"). `task_responsive_axis_readouts.pdf` goes beside it or
   below it as panel b if the user wants both sets; ask. Do not use the
   four-panel `*_axis_decoding.pdf` files; they are for reference.
   **Updated 2026-12-14:** both `*_axis_readouts.pdf` files were redrawn with
   each readout's shuffle null as a shaded band in its colour, and the shared
   readout's one-code reference as dashed pink lines with thin pink bars
   (task-responsive only). If an older version was already placed, replace it.
