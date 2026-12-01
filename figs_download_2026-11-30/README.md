# Paper figures, 2026-11-30

Every panel for Figs 1–5 and the supplement, redrawn from the latest reruns
(HG-power task test, fixed −0.5–0 s baseline, good set, lPFC without insula;
the 2026-11-24 → 11-29 runs) with the 2026-11-30 reviewer/PI comments applied.

- `CHANGES_2026-11-30.md`: every change, why, where in the code, what it does
  to the results, and the key numbers (copy of `docs/figure_changes_2026-11-30.md`).
- `COWORK_INSTRUCTIONS.md`: the Illustrator edits, written for Claude Cowork.
- `MISSING.txt`: files whose cluster jobs were still running when this was
  built.

## Folders

| Folder | What |
|---|---|
| `Fig1_brain_coverage` | all contacts (grey), analyzed lPFC (light green, 332), task-significant lPFC (dark green, 137) + legend |
| `Fig2_brain_univariate_main_effects` | congruency effect only (30) / task-sequence effect only (19) / both (14), FDR + legend |
| `Fig2_power_trace_all_trials` | HG power, all stimulus trials, task-significant lPFC (137), mean ± SEM, now in the task-significant green (added 2026-12-01) |
| `Fig2_example_spectrogram` | panel b, D0133 LFAI9 wavelet, ±2 dB, axis labels moved off the tick numbers (2026-12-01) |
| `Fig2_decoding_by_electrode_count` | accuracy by electrode count, sig / nonsig / all, **no univariate line** |
| `Fig3_power_and_decoding` | `fig3_*` power (main effects new in the figure; LWPC, LWPS, cross; `_difference` = i − c / s − r), `fig4_*` decoding with **block-permutation** bars; `paper_panels_config.json` = inputs and test per panel |
| `Fig4_main_effects_coding_axes` | schematic main row (+ legend alone, + no-bars version), cosine, trajectories (red/teal; two axis windows; `_below` = strips under the plane), congruency–task-seq. scatter |
| `Fig5_adaptation_coding_axes` | schematic adaptation row (+ legend, + no-bars), LWPC–LWPS scatter, proportion trajectories / differences, block separations and their 25 − 75 % changes (both axis windows) |
| `Supplement/` | cross-effect decoding (`sfig4_*`), matched-count bars, LWPC/LWPS brain at uncorrected p < .05 (15 / 6 / 3; 0 after FDR), subspace test, alignment |

Every panel is PDF (use in Illustrator; live text) + PNG (preview); the
schematic also SVG. `_noxlabel` / `_noylabel` / `_nolabels` = the same panel
without those axis labels.

## Complete (rebuilt 2026-12-01)

Everything is in, `MISSING.txt` says "nothing missing":
- Fig 3 main-effect **decoding** panels (`fig4_congruency_main_effect`,
  `fig4_switch_main_effect`).
- Cross-effect decoding panels (`sfig4_*`) with the block-permutation test:
  no 25 % vs 75 % cluster in either, so no contrast bars.
- `Supplement/electrode_count_with_univariate_line/`.

To rebuild: `python dcc_scripts/vis/paper_panels.py --baseline fixed --subject-set good --out dcc_scripts/vis/paper_panels_lpfc_no_insula_fixed_2026-11-30`
then `python dcc_scripts/vis/collect_figure_download.py --out figs_download_2026-11-30`.

## Download

```bash
rsync -av jz421@dcc-login.oit.duke.edu:/hpc/group/coganlab/jz421/GlobalLocal/figs_download_2026-11-30 ~/Downloads/
```
