# Editing the paper figures yourself

How to change the look of the subspace (coding-axes), Figure 5 anatomy and
window-mean decoding figures, and redraw them **without rerunning any analysis**.
Written 2026-11-07; §2–4 and §8 updated 2026-11-09 for the restyled subspace
figures, and §10 (notebook) added. Line numbers are as of that date; if one has
moved, search for the name instead.

**2026-11-30:** colours, the schematic layout and the Fig 3 tests changed;
the record is [`figure_changes_2026-11-30.md`](figure_changes_2026-11-30.md).
Line numbers below are older still.

Contents:

1. [The loop: edit, redraw, look](#1-the-loop-edit-redraw-look)
2. [Where each figure is drawn](#2-where-each-figure-is-drawn)
3. [Changes that apply to every figure](#3-changes-that-apply-to-every-figure)
4. [Subspace figures, one by one](#4-subspace-figures-one-by-one)
5. [Figure 5 anatomy figures](#5-figure-5-anatomy-figures)
6. [Window-mean decoding: bars and electrode-count curves](#6-window-mean-decoding-bars-and-electrode-count-curves)
7. [Colours already in use (avoid recycling)](#7-colours-already-in-use-avoid-recycling)
8. [Decisions from 2026-11-06 and where they are in the code](#8-decisions-from-2026-11-06-and-where-they-are-in-the-code)
9. [Checking you didn't break anything](#9-checking-you-didnt-break-anything)
10. [Tweaking a subspace figure in a notebook](#10-tweaking-a-subspace-figure-in-a-notebook)
11. [Every figure made 2026-11-06 to 11-09: where it is and how to rerun it](#11-every-figure-made-2026-11-06-to-11-09-where-it-is-and-how-to-rerun-it)

---

## 1. The loop: edit, redraw, look

Every figure here is drawn by a plotting-only function that reads the run's
saved tables (CSV/JSON). So the loop is always:

1. Edit the plotting function (or the colour constants at the top of its file).
2. Run the redraw command for that figure (§2). It takes seconds.
3. Open the PNG. When happy, use the PDF for Illustrator.

Redraw into a scratch folder while experimenting, so the run's own figures stay
as they were until you are happy:

```bash
cd /hpc/group/coganlab/jz421/GlobalLocal
conda activate ieeg
RUN=dcc_scripts/subspace/results/Stimulus_-1.0to1.5sec_decFactor_8_outliers_10_drop_and_nan_thresh_perc_5.0_70.0-150.0_Hz_padLength_1.5s_filterbank_hilbert_stat_func_ttest_zmax_20/coding_axes/windows_0.0to1.5s_w64s16_all_dlpfc-lpfc_mean_diff_splits200_perm1000x20_seed0_subjects-good
python dcc_scripts/subspace/redraw_figures.py --run-dir $RUN --out-dir ~/fig_tests
```

`--out-dir` defaults to the run folder itself, which **overwrites** the run's
figures. Leave it off only for the final version. The restyled figures of
2026-11-09 are in `$RUN/figures_2026-11-09/`; the run folder itself still has
the old previews.

For changing one figure over and over, a notebook is faster: §10.

## 2. Where each figure is drawn

| Figure (file it writes) | Drawn by | Redraw with |
|---|---|---|
| Fig A: cosine over time (`coding_axis_cosines`) **+ supplement** alignment (`coding_axis_cosines_alignment`) | `plot_coding_axes`, [subspace_figures.py:109](../dcc_scripts/subspace/subspace_figures.py#L109) | `redraw_figures.py` |
| Supplement: subspace test, principal angles, alignment index, dimensions (`subspace_test`) | `plot_subspace_test`, [subspace_figures.py:212](../dcc_scripts/subspace/subspace_figures.py#L212) | `redraw_figures.py` |
| Fig A: trajectory plane + x(t), y(t) strips (`trajectories_<window>[_uncentred][_raw]`) | `plot_trajectories`, [subspace_figures.py:235](../dcc_scripts/subspace/subspace_figures.py#L235) | `redraw_figures.py` |
| Fig B: block separations, split panels (`block_separations_<window>[_unique]`) **+ supplement** changes 25 − 75 % (`..._changes`) | `plot_block_separations`, [subspace_figures.py:281](../dcc_scripts/subspace/subspace_figures.py#L281) | `redraw_figures.py` |
| Fig B: proportion trajectories, 2×2 (`proportion_trajectories_<window>`) | `plot_proportion_trajectories`, [subspace_figures.py:344](../dcc_scripts/subspace/subspace_figures.py#L344) | `redraw_figures.py` |
| Controls overlay: RT-adjusted, matched, random (`coding_axes_controls.png`) | `plot_coding_axes_controls`, [coding_axes_dcc.py:247](../dcc_scripts/subspace/coding_axes_dcc.py#L247) | `plot_coding_axes_controls.py` |
| Figure 5 anatomy, full (`fig5_height.png`) | `plot_figure5_height`, [stability_flexibility_anatomy.py:2486](../src/analysis/stats/stability_flexibility_anatomy.py#L2486) | `n4_section19_followups.py --sections 4` (recomputes the bootstraps, minutes) |
| LWPC–LWPS scatter alone (`fig5_height_scatter.png`) | `plot_figure5_scatter`, [stability_flexibility_anatomy.py:2455](../src/analysis/stats/stability_flexibility_anatomy.py#L2455) | `fig5_scatter.py` (seconds) |
| Window-mean group bars (`group_bars.png`) | `plot_group_accuracy_bars`, [group_bars.py](../src/analysis/decoding/plots/group_bars.py) | snippet in §6 |
| Accuracy by electrode count (`electrode_curve.png`) | `plot_accuracy_by_electrode_count`, [electrode_curve.py](../src/analysis/decoding/plots/electrode_curve.py) | snippet in §6 |

Every subspace figure is written as `.png` and `.pdf` (use the PDF in
Illustrator). A main-text figure with a supplementary companion writes both in
the same call. `redraw_figures.py` always redraws every subspace figure of a
run; there is no flag for just one. It takes seconds.

The coding-axes controls overlay (`plot_coding_axes_controls`) and the Figure 5
and window-mean figures were **not** restyled on 2026-11-09.

## 3. Changes that apply to every figure

### Size

Each function sets its own `figsize` in **inches**. Nature-family widths are
89 mm (single column) and 183 mm (double column), so use `figsize=(183 / 25.4, h)`.

**Draw at the final print size.** The current subspace figures are drawn 9–12
in wide with 8–9 pt text. Scaled down to 183 mm (7.2 in), that text ends up
around 5 pt, which is why it looks tiny. Set `figsize` to the size the panel
will have on the page and the font sizes come out as written. Don't scale
the figure in Illustrator.

The subspace figures are now drawn at print size; their sizes are all in one
dict, `SIZES` (§4). Elsewhere:

| Figure | `figsize` (in) | Where |
|---|---|---|
| all subspace figures | see `SIZES` | [subspace_figures.py:49](../dcc_scripts/subspace/subspace_figures.py#L49) |
| Figure 5 anatomy | (7.2, 5.0) | `plot_figure5_height` |
| Figure 5 scatter | (2.3, 2.3) | `plot_figure5_scatter` |
| window-mean bars | (0.75 × groups + 1.2, 2.6) | `plot_group_accuracy_bars` |
| electrode-count curves | (6.4, 2.6) | `plot_accuracy_by_electrode_count` |

### Font sizes

Nature asks for 5–7 pt text and 8 pt bold lowercase panel letters (check the
target journal's figure guide; they differ slightly). The code sets sizes in
three different ways:

- **Subspace figures** (`subspace_figures.py`): one number, `FONT_SIZE = 7`
  (line 28), through `nature_style`: labels 7 pt, ticks 6, legends 5.5. Every
  function draws inside `plt.rc_context(RC)`, so no call passes `fontsize=`.
- **Figure 5 anatomy**: one dict, `_FIG5_RC`
  ([stability_flexibility_anatomy.py:2405](../src/analysis/stats/stability_flexibility_anatomy.py#L2405)):
  6.5 pt labels, 6 pt ticks. Already Nature-sized.
- **Window-mean figures**: `nature_style(base_fontsize)` from
  [style.py:32](../src/analysis/decoding/plots/style.py#L32). Every size is
  derived from one number (labels = base, ticks = base − 1, legend = base − 1.5).
  The default is 9; pass `base_fontsize=7` for print.

`nature_style` is the shared one to converge on. It also sets a sans-serif
font (Arial, falling back to Nimbus Sans on the cluster), 0.8 pt axes and no
top/right spines.

### Fonts in the PDF

Add `'pdf.fonttype': 42` to the rc (as `_FIG5_RC` does) so text stays editable
in Illustrator instead of being converted to outlines.

### Less text

- Legends: the subspace figures put legends outside the axes
  (`bbox_to_anchor=(1.01, 1)`), which widens the figure. Direct labels at the end
  of each line (as `electrode_curve.py` does with `ax.annotate`) take no extra
  room and remove the need for a legend.
- Titles: delete the `set_title` calls and say it in the caption. Figure 5 and
  the cosine figure already have none.
- Axis labels: drop units that are the same everywhere ("(HG)") into the caption.

## 4. Subspace figures, one by one

Everything is in [dcc_scripts/subspace/subspace_figures.py](../dcc_scripts/subspace/subspace_figures.py)
(the cosine figure moved there from `coding_axes_dcc.py` on 2026-11-09).
Line numbers as of the last 2026-11-09 change (display names).

### The style block (lines 28-68): change these first

Every subspace figure reads these constants, so one edit restyles all of them.

| Constant | Line | What it controls | Now |
|---|---|---|---|
| `FONT_SIZE` | 30 | axis-label size; ticks 1 pt and legends 1.5 pt smaller | 7 |
| `RC` | 32 | the matplotlib settings every figure is drawn with (`nature_style(FONT_SIZE)` + editable PDF fonts). Add any rcParam here, e.g. `'axes.linewidth': 0.6` | |
| `LW` | 33 | width of every data line (pt) | 1.2 |
| `INK`, `GREY`, `MUTED` | 36 | black, mid-grey (both used by the trajectory cells), dark grey (zero lines) | |
| `NULL_FILL`, `PRIMARY_FILL` | 37-38 | shuffle-null band; primary-k band (subspace test) | pale greys |
| `CROSS`, `CEILING` | 41 | cross and ceiling: lines, CI bands, their significance bars (cosine figure), and the subspace test | Wong reddish purple `#CC79A7`, bluish green `#009E73` |
| `LEVEL_LS` | 44 | line style per level, as the power traces | i, s dashed; c, r solid |
| `CELL_STYLE` | 47 | the four trajectory cells: `cell: (colour, line style)` | incongruent black, congruent grey; line style from `LEVEL_LS` |
| `PROP_COLOR` | 52 | the proportion blocks, `proportion: {'low': 25 %, 'high': 75 %}`, built from the paper's shared palette `PROPORTION_COLORS` in `src/analysis/config/plotting_parameters.py`. **Change block colours there**, so every figure family changes together | Wong orange / vermillion (inc. prop.), sky blue / blue (swi. prop.) |
| `SIZES` | 58 | every figure's width and height in inches, at print size | see the dict |
| `NAMES` | 63 | every display name: the variables (congruency, task seq.), their short forms in the subspace test's ticks (C, TS), the proportions in titles and legends (inc. prop., swi. prop.). Levels (switch / repeat, s / r) and block shorthand (25% I / S) are not here | congruency, task seq., C, TS, inc. prop., swi. prop. |
| `SIG_BARS` | 67 | the cosine figure's significance bars: `(table column, colour, label beside the bar)`, bottom to top. Delete a row to drop a bar; edit the text to rename it | "cross > shuffle", "ceiling > cross" |

Rules of thumb:

- To make a figure bigger or smaller on the page, change its entry in `SIZES`,
  not `FONT_SIZE`. The text stays the right size because nothing is scaled
  afterwards.
- To change a colour everywhere it means the same thing, change the constant,
  not the call.

### Cosine over time (`plot_coding_axes`, line 118): Fig A

One panel: the shuffle (pale band = the stricter shuffle's central 90 %,
dotted centre line), the ceiling and the cross, each with its participant-bootstrap
95 % CI as a band, and the two labelled significance bars. The ceiling and its
band are drawn only where both codes are reliable (from 0.5 s); say so in the
caption. "cross > shuffle" is cluster-corrected; "ceiling > cross" is pointwise
(bootstrap CI of the gap per window), also for the caption.

- CI bands: `alpha=0.15` (cross) and `0.2` (ceiling), from line 156. They need
  `cross_lo/_hi` and `ceiling_lo/_hi` in `coding_axis_cosines.csv`: runs made
  before 2026-11-09 get them from `dcc_scripts/subspace/add_cosine_cis.py
  --run-dir <run>` (recomputes from the run's saved inputs with its own seed,
  refuses to write if any existing column changes; about 25 s).
- Bars: height `top * (1.1 + 0.08 * i)` (line 173), 10 % above the top of the
  bands, 8 % between bars; thickness `lw=2` (line 176); label text in `SIG_BARS`.
- y label: line 180. Legend: line 182 (`bbox_to_anchor=(0, 0.6)` puts it in the
  early, ceiling-free windows).
- The **supplementary** figure `coding_axis_cosines_alignment` is the second half
  of the function (to line 193): cross / ceiling with its 95 % CI (say "95 % CI"
  in the caption), dotted line at 1, blank where unreliable.

### Trajectories (`plot_trajectories`, line 271): Fig A

Plane on top, x(t) and y(t) as thin strips beneath; units z (HG z-scored to
the pre-stimulus baseline).

- Relative heights: `height_ratios=[2.6, 2]` (plane : both strips), line 287.
- Cell colours / line styles: `CELL_STYLE` / `LEVEL_LS`. Legend text comes from
  the cell names (`'incongruent, switch'` ...); position `loc='lower right'`
  (line 310).
- Start marker `ms=3` (line 298); end arrow `mutation_scale=7` (line 302).
- Axis names (built from `NAMES`: "task seq. beyond\ncongruency"; `\n` is a line break): line 282.
- CI opacity in the strips: `alpha=0.12` (line 307).

### Block separations (`plot_block_separations`, line 318): Fig B

Four panels: congruency separation in 25 % and 75 % S blocks, then task-seq.
separation in 25 % and 75 % I blocks. Inside each panel the variable's own
proportion is light (25 %) vs dark (75 %); the adaptation is the gap between
the two lines.

- Space between the two pairs: `wspace=0.25` (line 343); within a pair:
  `wspace=0.08` (line 345).
- Panel titles ("25% S blocks"): line 357. Legend: line 360. One shared x-label:
  `fig.supxlabel` (line 361; `y=-0.08` is its distance below the panels).
- The **supplementary** figure `..._changes` is the second half (to line 377):
  25 % − 75 % change with the own proportion (black, solid) and the other
  (grey, dashed), with CIs. Its statistics are `block_contrasts.csv`
  (`estimate`, `lo`, `hi`, `p`, `excludes_0` per window, for `incProp`,
  `switchProp` and `own_minus_other`): the supplementary table.
- `unique=True` (the `_unique` files) is each axis with the other axis's
  direction removed, drawn the same way.

### Proportion trajectories (`plot_proportion_trajectories`, line 381): Fig B

All four planes (matched on the diagonal, crossed off it). Colour = the block
(`PROP_COLOR`), line style = the level (`LEVEL_LS`: i, s dashed; c, r solid),
one legend entry per path ("i, 25% I"), as the four-trace power plots.

- Spacing: `hspace`, `wspace` (line 399). Line and legend: lines 410-419
  (`loc='best'`). Panel titles ("task seq. × swi. prop.", from `NAMES`): line 418.
  Start circle line 412, end arrow line 416.

### Subspace test (`plot_subspace_test`, line 248): supplement

Unchanged logic, at print size; cross and ceiling in `CROSS` / `CEILING`.
Marker size `ms=4` in `_comparison_panel` and `_dims_panel`. What every mark
means is in [`subspace_figure_todos.md`](subspace_figure_todos.md) item 1.9.

### Schematic (`dcc_scripts/subspace/schematic_figure.py`): not in the paper

`python dcc_scripts/subspace/schematic_figure.py --out <stem>`. Uses the style
block's constants.

## 5. Figure 5 anatomy figures

All in [stability_flexibility_anatomy.py](../src/analysis/stats/stability_flexibility_anatomy.py).

- Colours: `_INK`, `_MUTED`, `_RULE` (line 1974); `HEIGHT_COLORS` (line 2198,
  the tertile colours); `HEIGHT_CENTROID_COLORS` (darker versions of them).
- Fonts and line widths: `_FIG5_RC` (line 2405).
- The scatter's axis limits, identity line and labels are in one helper,
  `_overlap_axes` (line 2441), used by **both** the full figure's panel b and the
  scatter-only figure. Removing the identity line there removes it from both.
- Point size/opacity of the scatter-only figure: the `ax.scatter` call in
  `plot_figure5_scatter` (`s=5`, `alpha=0.45`).

Redraw the scatter alone from a finished run:

```bash
python dcc_scripts/stats/fig5_scatter.py \
  --dir dcc_scripts/stats/results/<EPOCHS>/anatomy_a1_lpfc_window_0.0to1.5s_all/continuous/section19_paper_2026-10-30
# --pair main_effects for congruency vs switch
```

## 6. Window-mean decoding: bars and electrode-count curves

Outputs per condition, ROI and comparison:
`dcc_scripts/decoding/figs/<EPOCHS>_subjects-good/window_mean_groups/<condition>_0to1.5s_20bts_<n>perm_seed42[_unmatched]/<comparison>/<roi>/`.
Congruency, switch type, task and big letter are all there (task and letter
added 2026-11-06, jobs 61245177–80).

- **Bars:** [group_bars.py](../src/analysis/decoding/plots/group_bars.py).
  Bar colour `_BAR = '#0173B2'` at the top; the figure size is
  `(0.75 * n_groups + 1.2, 2.6)` in the `plt.subplots` call.
- **Curves:** [electrode_curve.py](../src/analysis/decoding/plots/electrode_curve.py).
  Group colours `_SERIES` (line 10), in the order sig, nonsig, all; figure size
  `(6.4, 2.6)`; the footnote is the `fig.text(...)` call near the end, delete it
  to move it to the caption.

The job writes these figures itself; there is no redraw script. This snippet
redraws both from one output folder (tested 2026-11-07):

```python
import json, os
import pandas as pd
from src.analysis.decoding.plots.electrode_curve import plot_accuracy_by_electrode_count
from src.analysis.decoding.plots.group_bars import plot_group_accuracy_bars

d = '<output folder>/<comparison>/<roi>'      # e.g. .../Task/lpfc
read = lambda name: pd.read_csv(os.path.join(d, name))
n_match = json.load(open(os.path.join(d, 'params.json')))['n_match']

plot_accuracy_by_electrode_count({'summary': read('curve_summary.csv')},
                                 os.path.expanduser('~/fig_tests/curve'), base_fontsize=7)
plot_group_accuracy_bars({'summary': read('summary.csv'), 'tests': read('tests.csv'),
                          'accuracies': read('accuracies.csv'), 'n_match': n_match},
                         os.path.expanduser('~/fig_tests/bars'), base_fontsize=7)
```

Run it from the repo root (`/hpc/group/coganlab/jz421/GlobalLocal`) so the
`src` imports resolve.

## 7. Colours already in use (avoid recycling)

| Colour(s) | Means | Where it's set |
|---|---|---|
| salmon `#FF7E79` / dark red `#A32319` | 25 % / 75 % incongruent blocks (the paradigm colours) | [condition_registry.py](../src/analysis/config/condition_registry.py) (decoding, power traces); `PROP_COLOR` in subspace_figures.py |
| sky blue `#05B0F0` / navy `#0B4F8A` | 25 % / 75 % switch blocks (paradigm). **Also** reused for task decoding (taskG vs taskL contrasts) in the registry | same |
| grey `#949494` | shuffle / chance traces | condition_registry.py |
| blue `#2c7fb8` / orange `#d95f0e` / green `#31a354` | LWPC only / LWPS only / both (A1 groups, top sets) | `GROUP_COLORS`, stability_flexibility_anatomy.py:125 |
| red `#D62728` / teal `#1B9E9E` | subspace figures and schematic: incongruent / congruent cells (black / grey until 2026-11-30) | `INCONGRUENT`, `CONGRUENT`, `CELL_STYLE` in subspace_figures.py |
| dark green `#1B7837` / light green `#7FBF7B` | task-significant / all analyzed lPFC electrodes: coverage brain, electrode-count curves, matched bars (Wong yellow / dark olive until 2026-11-30) | `ELECTRODE_SET_COLORS` in plotting_parameters.py |
| grey `#8c8c8c` | Fig 3 decoding: the second contrast direction (75 % > 25 %) | `REVERSE_COLOR` in paper_panels.py |
| blue `#2a78d6` / orange `#eb6834` | first two series of the electrode-count curve and of the coding-axes controls overlay (the subspace figures no longer use them) | `_SERIES`, `RUN_COLORS` |
| Wong blue `#0072b2` / bluish green `#009e73` / reddish purple `#cc79a7` | ventral / middle / dorsal height tertiles | `HEIGHT_COLORS` |
| green `(0, 158, 115)`, purple `(204, 121, 167)`, red, blue, black, yellow | electrode sets on the brain plots | [condition_plot_specs.py](../dcc_scripts/vis/condition_plot_specs.py) (around lines 200-245) |

The blue/orange in row 6 is close to the LWPC/LWPS blue/orange in row 4; it is
now only in the electrode curve and the controls overlay, so change `_SERIES`
and `RUN_COLORS` if those figures end up near Figure 5. The paradigm colours are
the ones in the registry, not Wong orange/vermilion and Wong sky blue/blue.

Matplotlib in the `ieeg` env is 3.10, so two-colour dashed lines are available
(`ax.plot(..., color=A, gapcolor=B, linestyle=(0, (2.5, 2.5)))`) if you want to try
them again. In the 2026-11-06 mock-up they made the four block lines hard to tell
apart.

## 8. Decisions from 2026-11-06 and where they are in the code

All of these were made in code on 2026-11-09 (§4 says where to tweak each):

| Decision | Where it lives now |
|---|---|
| Two main figures: **Fig A** "the codes are partly shared" (schematic, cosine, trajectories), **Fig B** "the codes adapt to proportion" (LWPC–LWPS scatter, proportion trajectories, block separations); the subspace test to the supplement | Assembled in Illustrator from the PDFs. The scatter is `fig5_height_scatter.pdf` (§5) |
| Fig A **schematic**: method pipeline + the three geometries (separate, partly shared, one code) | To draw by hand / in Illustrator |
| Cosine panel: no Pearson r, one significance bar ("shared"); "not one code" in the text | `plot_coding_axes` |
| Cosine panel **achromatic** | `CROSS`, `CEILING` |
| Cells **black / grey**, solid switch / dashed repeat, legend text unchanged | `CELL_STYLE` |
| **x(t), y(t) kept** as thin strips under the plane | `plot_trajectories` |
| Block separations as **split panels** in the paradigm colours | `plot_block_separations`, `PROP_COLOR` |
| Fig B planes: **all four**, colour = block, letters at the ends | `plot_proportion_trajectories` |
| **Change panels and block-separation stats to the supplement** | `..._changes` figure; `block_contrasts.csv` |
| Alignment panel to the supplement | `coding_axis_cosines_alignment` |
| Everything at **Nature size**, 7 pt | `FONT_SIZE`, `SIZES` |

Not done: the schematic, and the controls overlay (`plot_coding_axes_controls`),
which still uses the old blue/orange series colours and sizes.

## 9. Checking you didn't break anything

```bash
cd /hpc/group/coganlab/jz421/GlobalLocal
python -m pytest -q tests/analysis/stats/test_coding_axes.py          # subspace + cosine figures
python -m pytest -q tests/analysis/stats/test_section19_anatomy.py    # Figure 5 + scatter
python -m pytest -q tests/analysis/decoding/test_window_mean_decoding.py  # bars + curves
```

The tests check that the figures are written and the numbers behind them are
right, not how they look; look at the PNG for that.

`test_coding_axes.py::test_time_axis_label_follows_the_epochs_lock` was already
failing before 2026-11-09: it expects labels like "(s from response)", while
`time_axis_label` returns "Time from response (s)".

## 10. Tweaking a subspace figure in a notebook

Faster than the redraw script when you are changing one figure over and over:
load the run's saved tables once, then edit `subspace_figures.py`, reload it and
redraw just that figure. Nothing is recomputed. (The current
`dcc_scripts/subspace/subspace_notebook.ipynb` steps through the pipeline that
*computes* the axes; you don't need any of that to change a figure.)

Cell 1, once:

```python
import importlib, json, os, sys
import pandas as pd
from IPython.display import Image, display

ROOT = '/hpc/group/coganlab/jz421/GlobalLocal'
sys.path.insert(0, ROOT)
RUN = os.path.join(ROOT, 'dcc_scripts/subspace/results/Stimulus_-1.0to1.5sec_decFactor_8_outliers_10_drop_and_nan_thresh_perc_5.0_70.0-150.0_Hz_padLength_1.5s_filterbank_hilbert_stat_func_ttest_zmax_20/coding_axes/windows_0.0to1.5s_w64s16_all_dlpfc-lpfc_mean_diff_splits200_perm1000x20_seed0_subjects-good')
OUT = os.path.expanduser('~/fig_tests')
os.makedirs(OUT, exist_ok=True)

read = lambda name: pd.read_csv(os.path.join(RUN, name))
cosines = read('coding_axis_cosines.csv')
traj = read('trajectories.csv')
seps, cons = read('block_separations.csv'), read('block_contrasts.csv')
ptraj, pchanges = read('proportion_trajectories.csv'), read('proportion_changes.csv')
config = json.load(open(os.path.join(RUN, 'run_config.json')))
traj_summary = json.load(open(os.path.join(RUN, 'trajectory_summary.json')))

import dcc_scripts.subspace.subspace_figures as sf
```

Cell 2, after every edit to `subspace_figures.py` (change the call to the
figure you are working on):

```python
importlib.reload(sf)          # picks up your edit, including the style block
tl = sf.time_axis_label(config['epochs_root_file'])
paths = sf.plot_block_separations(seps, cons, '0.0-1.5s', f'{OUT}/block_separations', time_label=tl)
for p in paths:
    if p.endswith('.png'):
        display(Image(p))
```

The other calls, with the same tables:

```python
sf.plot_coding_axes(cosines, f'{OUT}/cosines', time_label=tl)
sf.plot_trajectories(traj, None, traj_summary['axes'].get('0.0-1.5s'), '0.0-1.5s',
                     f'{OUT}/trajectories', first=config.get('traj_first'), time_label=tl)
sf.plot_proportion_trajectories(ptraj, pchanges, '0.0-1.5s', f'{OUT}/proportion_trajectories')
```

To try a value without editing the file, set it on the module before calling,
e.g. `sf.SIZES['separations'] = (7.2, 2.2)` or `sf.LW = 1.0`; the next call
uses it, and `importlib.reload(sf)` puts the file's values back. (`RC` is built
from `FONT_SIZE` at import, so to try another font size set
`sf.RC = {**sf.nature_style(8), 'pdf.fonttype': 42}`.)

The figures are drawn with the non-interactive Agg backend (the module sets it
so it works on the cluster), so they don't appear inline by themselves; that is
why the cell displays the saved PNG.

## 11. Every figure made 2026-11-06 to 11-09: where it is and how to rerun it

Paths are relative to the repo root (`/hpc/group/coganlab/jz421/GlobalLocal`),
with `<EPOCHS>` =
`Stimulus_-1.0to1.5sec_decFactor_8_outliers_10_drop_and_nan_thresh_perc_5.0_70.0-150.0_Hz_padLength_1.5s_filterbank_hilbert_stat_func_ttest_zmax_20`.
"Redraw" changes only the look (seconds, from saved tables); "rerun" recomputes
the analysis on the cluster.

### 11.1 Window-mean decoding: group bars and electrode-count curves (supplement)

**Where:** `dcc_scripts/decoding/figs/<EPOCHS>_subjects-good/window_mean_groups/<run>/<comparison>/<roi>/`,
files `group_bars.png/.pdf` and `electrode_curve.png/.pdf`, with the tables
(`summary.csv`, `tests.csv`, `accuracies.csv`, `curve_summary.csv`,
`curve_accuracies.csv`, `params.json`).

| `<run>` | `<comparison>` | What |
|---|---|---|
| `stimulus_congruency_conditions_0to1.5s_20bts_1000perm_seed42` | `congruency` | matched (each group decoded on the smallest group's size), with membership-permutation tests |
| `stimulus_congruency_conditions_0to1.5s_20bts_0perm_seed42_unmatched` | `congruency` | each group on all its electrodes, no tests |
| `stimulus_switch_type_conditions_...` (both) | `switchType` | same, task sequence |
| `stimulus_task_conditions_...` (both) | `Task` | same, task (2026-11-06, jobs 61245177 / 79) |
| `stimulus_big_letter_conditions_...` (both) | `BigLetter` | same, big letter (2026-11-06, jobs 61245178 / 80) |

`<roi>` is `lpfc` or `dlpfc`. Colours: sig Wong yellow, all dark olive, nonsig
grey (`ELECTRODE_SET_COLORS` in `src/analysis/config/plotting_parameters.py`,
shared with Fig 2). For the caption: curve bands = 2.5-97.5 % over bootstraps
x random subsets, grey line = chance 0.5; bar whiskers = 2.5-97.5 % over
bootstraps and repeats, dots = bootstrap means, dashes = shuffled-label chance,
p = membership permutation, Holm.

**Redraw** (every condition, ROI, matched and unmatched; or point `--root` at
one run or one folder):

```bash
python dcc_scripts/decoding/redraw_window_mean_figures.py \
  --root dcc_scripts/decoding/figs/<EPOCHS>_subjects-good/window_mean_groups
```

Look: `plot_group_accuracy_bars` in `src/analysis/decoding/plots/group_bars.py`,
`plot_accuracy_by_electrode_count` in `src/analysis/decoding/plots/electrode_curve.py`.

**Rerun** (from `dcc_scripts/decoding/`; one job per condition):

```bash
export CONDITIONS="stimulus_task_conditions stimulus_big_letter_conditions"   # or congruency / switch_type
WINDOW_MEAN_MATCH_ELECTRODES=true  WINDOW_MEAN_N_PERM=1000 bash submit_window_mean_groups_dcc.sh   # matched
WINDOW_MEAN_MATCH_ELECTRODES=false WINDOW_MEAN_N_PERM=0    bash submit_window_mean_groups_dcc.sh   # unmatched
```

(20 bootstraps, 10 subsets per count, lPFC and DLPFC, seed 42 are the
launcher's defaults; matched jobs take 1-3.5 h, unmatched 0.5-3.5 h.)

**Fig 2 version with the univariate line** (congruency-only + switch-type-only
+ both as one group, `univariate`): add `ANOVA_LABELS_CSV=<labels.csv>` to the
unmatched command; the command and the output folder are in
[`decoding.md`](decoding.md) §3.6.

### 11.2 LWPC–LWPS scatter (Fig B)

**Where:** `dcc_scripts/stats/results/<EPOCHS>/anatomy_a1_lpfc_window_0.0to1.5s_all/continuous/section19_paper_2026-10-30/fig5_height_scatter.png/.pdf`
(all lPFC, 397 electrodes), and the same under
`anatomy_a1_lpfc_window_0.0to1.5s_all_subjects-good/...` (370 electrodes). The
old full `fig5_height.*` is next to it, unchanged.

**Redraw:** `python dcc_scripts/stats/fig5_scatter.py --dir <that folder>`
(add `--pair main_effects` for congruency vs task sequence). Look:
`plot_figure5_scatter` in `src/analysis/stats/stability_flexibility_anatomy.py` (§5).

**Rerun:** comes with the anatomy job's §19 (`n4_section19_followups.py`, which
writes `fig5_height_scatter.*` too).

### 11.3 Subspace / coding-axes figures (Fig A, Fig B, supplement)

**Where:** `dcc_scripts/subspace/results/<EPOCHS>/coding_axes/<run>/figures_2026-11-09/`,
for two runs:

- all lPFC + DLPFC electrodes (main): `windows_0.0to1.5s_w64s16_all_dlpfc-lpfc_mean_diff_splits200_perm1000x20_seed0_subjects-good`
- task-significant electrodes: `windows_0.0to1.5s_w64s16_sig_lpfc-dlpfc_mean_diff_splits200_perm1000x20_seed0_subjects-good`

The PNGs directly in `<run>/` are the old 10-30 / job previews.

| File (PNG + PDF) | Figure |
|---|---|
| `coding_axis_cosines` | Fig A: cross, ceiling, shuffle, labelled bars |
| `trajectories_0.0-1.5s` | Fig A: trajectory plane + x(t), y(t) (other `trajectories_*`: other axis windows, uncentred, raw axes) |
| `proportion_trajectories_0.0-1.5s` | Fig B: the four proportion planes |
| `block_separations_0.0-1.5s` | Fig B: block separations, split panels (`_unique`: unique axes) |
| `coding_axis_cosines_alignment` | supplement: cross / ceiling |
| `block_separations_0.0-1.5s_changes` | supplement: 25 % − 75 % changes; statistics in `<run>/block_contrasts.csv` |
| `subspace_test` | supplement |

**Redraw** (both runs):

```bash
R=dcc_scripts/subspace/results/<EPOCHS>/coding_axes/<run>
python dcc_scripts/subspace/add_cosine_cis.py --run-dir $R      # only for runs made before 2026-11-09 without cross_lo
python dcc_scripts/subspace/redraw_figures.py --run-dir $R --out-dir $R/figures_<date>
```

Look: §4; a notebook loop for one figure: §10.

**Rerun** (from `dcc_scripts/subspace/`; about 40 min each):

```bash
RT_CONTROL=none N_BLOCK_PERM=500 SUBJECT_SET=good ROIS=lpfc,dlpfc bash submit_coding_axes_dcc.sh                  # main
RT_CONTROL=none N_BLOCK_PERM=500 SUBJECT_SET=good ROIS=lpfc,dlpfc ELECTRODES=sig bash submit_coding_axes_dcc.sh   # sig
```

(The launcher's own defaults are `RT_CONTROL=adjust` and `N_BLOCK_PERM=0`, so
these two must be set to reproduce the runs above. The ROI order sets the
folder name: `lpfc,dlpfc` gives `..._lpfc-dlpfc_...`.)

### 11.4 Schematic (not in the paper)

`python dcc_scripts/subspace/schematic_figure.py --out <stem>` writes
`<stem>.svg/.pdf/.png`. The pipeline kind (`--kind pipeline`) also writes each
row alone (`<stem>_main`, `<stem>_adaptation`) and each row's legend alone
(`<stem>_main_legend`, `<stem>_adaptation_legend`: cropped, transparent, text
kept as text), for placing the legends separately in Illustrator. Current
outputs: `dcc_scripts/subspace/figs/schematic/`.

### 11.5 Fig 2 coverage brain

**Where:** `dcc_scripts/vis/figs/brain_all_recon_elecs__all_lpfc_elecs__sig_lpfc_elecs.png/.tif`
(all 24 participants) and the same name in `dcc_scripts/vis/figs_subjects-good/`
(good set), with `electrode_counts_...json` beside each. Re-rendered 2026-11-10
(jobs 61503739 / 61503740): whole-brain contacts grey, analyzed LPFC dark
olive, task-significant LPFC Wong yellow (`ELECTRODE_SET_COLORS`).

**Rerun** (from `dcc_scripts/vis/`). The launcher hard-codes `PLOT_SETS`, so
either edit its `export PLOT_SETS=...` line to
`"all_recon_elecs,all_lpfc_elecs,sig_lpfc_elecs"` and run
`bash submit_plot_sig_electrodes_dcc.sh` (add `SUBJECT_SET=good`), or submit
directly with the launcher's settings, as on 2026-11-10:

```bash
export PLOT_SETS="all_recon_elecs,all_lpfc_elecs,sig_lpfc_elecs" PLOT_SET_LABEL="lpfc_power_trace_sets" \
       ANOVA_UNIT="electrode" POWER_FIGS_BASE="$PWD/../power/figs" \
       ANOVA_EPOCHS_ROOT="<EPOCHS>"
export ANOVA_LABELS_CSV="$PWD/../stats/results/$ANOVA_EPOCHS_ROOT/anova_conjunction_window_0.0to1.5s_sig_lpfc_condition_none/anova_labels.csv"
SUBJECT_SET=good sbatch --job-name=plot_fig2_good --export=ALL sbatch_plot_sig_electrodes_dcc.sh
```

### 11.6 Occipital (control region), 2026-11-09/10

- **Coding axes:** `dcc_scripts/subspace/results/<EPOCHS>/coding_axes/windows_0.0to1.5s_w64s16_{all,sig}_occ_mean_diff_splits200_perm1000x20_seed0_subjects-good/figures_2026-11-10/`
  (jobs 61442719 / 20; all: 95 electrodes / 14 participants, sig: 68 / 12).
  No window has a reliable code, so there is no ceiling, alignment or "shared"
  bar: occipital carries no congruency or task-sequence code. Rerun as §11.3
  with `ROIS=occ` (and `ELECTRODES=sig`).
- **Window-mean bars and curves:** the `occ/` folder of every run in §11.1
  (jobs 61442721-28; 27 electrodes per group matched). Rerun as §11.1 with
  `export ROIS=occ`.

### 11.7 Fig 3 power traces and Fig 4 decoding panels (made in another session)

**Where:** `dcc_scripts/vis/paper_panels/` (`fig3_*`, `fig4_*`, `sfig4_*`;
each full and without x / y labels, PNG, TIFF, PDF), with
`paper_panels_config.json` naming the inputs: the windowed-ANOVA power run
`dcc_scripts/power/figs/<EPOCHS>/anova_within_roi_subjects-good` and the
`..._sig_elecs_...` decoding results files. Both use the **task-significant**
electrodes.

**Subject set:** `--subject-set` picks both inputs. `good` (the default) reads
`anova_within_roi_subjects-good` and the decoding jobs 60508450–53 in
`decoding/figs/<EPOCHS>_subjects-good/`; `all24` reads the unsuffixed power run
and jobs 57902167–70. The job per panel is in `DECODING_JOBS` near the top of
`paper_panels.py`. Until 2026-11-10 the decoding panels were read from the
all24 jobs whatever the flag said; redrawn on the good set that day.

**Power design (2026-11-10):** `--power-design` picks the Fig 3 source.
- `two_way` (the default, `PAPER_DESIGN` in the script, the version in the
  paper) uses one pooled 4-cell run per term and writes to `paper_panels/`.
- `three_way` uses the 8-cell block-balanced runs and writes to
  `paper_panels_three_way/`.
- `four_way` uses the 16-cell `stimulus_experiment_conditions` run and writes
  to `paper_panels_four_way/`.

Only `two_way` is in the paper. In the pooled design, each trace is one cell
holding every trial of that condition at that proportion level. In the other
two, each trace is the equal-weight mean of its cells over the factors
outside the term. Why: [`analysis_plans.md` › Power-trace ANOVA design](analysis_plans.md#power-trace-anova-design-two-way-three-way-or-four-way-2026-11-10).

**Significance rows (2026-11-10):** one scheme in every panel.
- **Black bars** are between-block tests: the power interaction, and each
  decoding contrast direction. Each direction has its own row, labelled
  "25% > 75%" or "75% > 25%".
- **Coloured bars** are a block against chance, in that block's colour.
- **Difference panels** show the black bars without labels; the sign of the
  curve gives the direction.
- **Row layout:**
  - Every panel of a figure is laid out for the same number of rows, sized for
    its fullest panel (`sig_layout` in `paper_panels.py`). Rows therefore sit
    at the same heights across panels, 0.065 of the axes height apart
    (`SIG_ROW_PITCH`).
  - A panel with no significant cluster keeps the strip, so its data area
    still lines up.
  - There are two layouts: the main figure (power and `fig4_*`, 2 rows on
    today's data) and the cross-effect supplement (`sfig4_*`, 4 rows). Both
    are recorded in `paper_panels_config.json` as `sig_layouts`.
- **What this fixed:** the old `sfig4_*` panels had overlapping row labels, a
  contrast label pointing the wrong way, and text running off the canvas. All
  three are fixed.

**Cross-effects** (`fig3_*_cross`, `sfig4_*`) are in the paper, with no
claim of independence ([`paper_draft.md`](paper_draft.md) §1.4).

**Main effects (2026-11-28):** `fig3_congruency_main_effect` and
`fig3_switch_main_effect`. Each line is one condition (c / i, or r / s)
averaged with equal weight over its own proportion's two blocks, from the LWPC
or LWPS run's four cells. The gap between the lines is the run's main-effect
term, and the bar is that term's cluster mask. This matches the anatomy scores
and the electrode selection. Don't use the `stimulus_congruency_conditions` /
`stimulus_switch_type_conditions` runs for the paper. They pool trials by
count, so half the block difference leaks into the effect.
`paper_panels_config.json` records the run behind each panel as
`main_effect_runs`.

**Redraw:** `python dcc_scripts/vis/paper_panels.py --subject-set good` (see
its docstring; `--out DIR` to write elsewhere). Add
`--power-design three_way` or `--power-design four_way` for the other
designs.
