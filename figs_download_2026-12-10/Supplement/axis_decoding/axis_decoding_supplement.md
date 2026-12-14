# Decoding along the coding axes (supplementary figure, Zac's analysis)

*Assembled 2026-12-10 from `paper_draft.md` (Methods §2.6 "Decoding along
the coding axes (supplement)", Results §3.6.1) and the two runs'
`axis_decoding/` outputs. Drafted by Claude, not yet reviewed. The Methods
and all-lPFC Results are copied from the draft; the task-responsive paragraph
is new and read from that run's `axis_decoding_summary.json`. If the draft
changes, update it there and re-copy.*

## Files

| File | Electrode set | Run |
|---|---|---|
| **`*_axis_readouts.{pdf,png}`** | both | **the supplementary figure (2026-12-11, below)**; redrawn from the saved arrays by `dcc_scripts/subspace/plot_axis_readouts.py --run-dir <run>` |
| `all_lpfc_axis_decoding.{pdf,png}` | all lPFC (332 electrodes, 20 participants) | job 63226111 |
| `task_responsive_axis_decoding.{pdf,png}` | task-responsive (129 electrodes, 19 participants) | job 63556927 |
| `*_axis_decoding_summary.json`, `*_axis_decoding.csv`, `*_run_config.json` | per set | numbers, per-window table, parameters and seeds |

## Supplementary figure: the two parts of each axis (2026-12-11)

*Greg's request: the top row only, collapsed to "distinct own, shared,
distinct other", as a supplement backing "ceiling > cross". Redrawn the same
day to the user's definition of shared: each variable's own axis splits
exactly into its projection onto the other variable's axis (shared, so
decoded along that axis) and the rest, at right angles to it (distinct). The
bisector line was dropped. A "distinct other" line cannot be drawn: decoding
congruency from the part of the task-sequence axis orthogonal to the
congruency axis has no training difference to orient by (that direction is
orthogonal to it by construction), so it sits at exactly 0.5.*

> **Supplementary Fig. [X] | Decoding along the two parts of each coding
> axis.** Accuracy of congruency (left) and task sequence (right) decoded
> from held-out pseudo-trials projected onto one direction, in 250-ms
> windows every 62.5 ms. Each variable's coding axis was split into its
> projection onto the other variable's axis (shared; pink, decoded along the
> other variable's axis) and the remainder, orthogonal to the other axis
> (distinct; black). Shaded bands, each readout's label-shuffle null (5th to
> 95th percentile of 1,000 refits with the decoded variable's labels shuffled
> within cells of the other factors), in that readout's colour. Dashed pink
> lines, 5th and 95th percentiles of the shared readout in 100 data sets with
> one shared code and the real trial noise. Thick bars, windows above that
> readout's shuffle null; thin pink bar, windows where the shared readout is
> below the one-code data (both cluster-corrected by run length). Horizontal
> line, 0.5.

*2026-12-14: redrawn with the shuffle distributions as bands, at the user's
request. The one-code reference, at first removed, was put back the same day
as a dashed band on the shared readout only (the readout it tests), with the
thin "below one code" bars; the dotted one-code mean on the distinct readout
was not, since that test is never cluster-significant. The pink band is wider than the black one, and widens
late in the epoch, for the reason given under "Other axis" below: the shared
readout's direction is not refit on shuffled labels, so it still carries the
real signal and only the sign of the decision is random.*

**What each reference shows.** The shuffle bands show that both parts of
each axis decode above chance: the
shared part (window centres, all lPFC: congruency 0.94–1.38 s, task sequence
1.00–1.38 s; task-responsive: 1.00–1.38 s and 0.75–1.38 s) and the distinct
part (all lPFC: 0.50–1.38 s and 0.69–1.38 s; task-responsive: 0.19–1.38 s and
0.62–1.38 s). That alone does not test "ceiling > cross": noise in the
estimated axes makes the distinct part decode above chance even when there is
only one code (in the one-code data it reached 0.63 and 0.58 from 0.5 s on,
all lPFC), so "distinct above shuffle" is expected either way. The test is
the shared readout against the one-code band:

On task-responsive electrodes the shared (other-axis) readout is below the one-code
data in a cluster of windows (congruency 0.44–1.06 s, task sequence
0.44–1.25 s). On all lPFC no single run of windows is long enough, and the
claim rests on the window-averaged test (congruency *p* = 0.040, task sequence
*p* = 0.010). The distinct readout is above the one-code data only when
averaged over windows (task-responsive *p* = 0.040 for both; all lPFC
*p* = 0.10 and 0.18), never in a cluster.

**Why the earlier figure's band looked wrong.** The grey band in
`*_axis_decoding.png` is the highest of the four readouts' null 95th
percentiles in each window. Each line is tested against its own null, and two
of those nulls sit well above 0.5:

- *Other axis*: when congruency labels are shuffled, the task-sequence axis is
  untouched, so the readout still sees the real congruency signal along it;
  only the decision's sign is random. The null is centred on 0.5 but wide:
  in a late window (all lPFC, congruency, 1.12 s) 27 % of shuffles score
  above 0.55 and 21 % below 0.45, so its 95th percentile (0.62) is near the
  real accuracy (0.67). Averaged over windows the random signs partly cancel
  (they differ between windows): the window-averaged null's 95th percentile
  is 0.56 against an observed 0.63, which is why that test is clearly
  significant while single windows barely clear their threshold.
- *Shared*: the bisector is built partly from the shuffled congruency
  difference, which fixes the decision's sign to agree with it, and partly
  from the intact task-sequence axis, which carries real congruency signal.
  The null therefore averages about 0.62, with 98 % of shuffles above 0.55.
- *Own axis and distinct part*: both directions come from the shuffled labels
  alone, so their nulls are narrow around 0.5 (95th percentile about 0.57).

So the pink line could sit inside the band and still be significant. The
2026-12-14 figure draws each readout's own band, so a line and the band it is
tested against always share a colour.

## Figure caption, full four-panel figure (draft)

> **Decoding along the coding axes.** Columns, congruency (left) and task
> sequence (right). **Top**, decoding from a single direction: the variable's
> own coding axis (green), the other variable's axis (pink), their bisector
> (the shared direction; grey) and the part of the variable's own axis
> orthogonal to the other (specific part; black). **Bottom**, PCA → LDA on
> all electrodes (green) and after the bisector was projected out (shared
> removed; black). Dotted lines, the same readout in single-code data with
> the same signal and noise (mean of 100 data sets). Lines are means over
> 20 cross-validation fold assignments, in 250-ms windows every 62.5 ms.
> Grey band, label-shuffle chance up to its 95th percentile (the strictest
> over the readouts in the panel). Bars, in each readout's colour: thick,
> windows above chance; thin, windows above the single-code data; both
> cluster-corrected by run length.

## Methods

> **Decoding along the coding axes (supplement).** To ask whether each code
> could be read out after the part it shares with the other was removed, we
> decoded congruency and task sequence in each 250-ms window from
> pseudo-trials. A pseudo-trial took one trial of a given design cell from
> each participant, with all of that participant's electrodes taken from the
> same trial. Each of the 16 design cells (congruency × task sequence ×
> incongruent proportion × switch proportion) contributed equally (25
> training and 10 test pseudo-trials per cell and fold), so that no
> proportion block could carry a class. Trials were split into five
> cross-validation folds within each participant and cell. In each fold the
> two coding axes, ĉ and ŝ, were estimated from the training trials only
> (each electrode's mean difference with the cells weighted equally, unit
> normalized), and each variable was decoded from the test pseudo-trials in
> three ways:
>
> - by projection onto a single direction, classified at the midpoint of the
>   two training-class means: the variable's own axis, the other variable's
>   axis, their bisector (the shared direction, ĉ + ŝ normalized), and the
>   part of its own axis orthogonal to the other (the specific part);
> - by PCA (90 % of the training variance) followed by linear discriminant
>   analysis with equal priors, on all electrodes;
> - by the same decoder after the bisector was projected out of the training
>   and test data.
>
> We repeated this with 20 fold assignments and averaged. Chance came from
> 1,000 refits per variable, in which that variable's training labels were
> shuffled among trials that shared the other three factors; *p* was the
> share of refits at or above the observed accuracy ((*b* + 1)/(*N* + 1)).
> Because the axes are estimated from noisy trials, their orthogonal parts
> carry some of a single shared code, so decoding above chance from the
> specific part does not by itself show a second code. We therefore compared
> every readout with 100 single-code data sets. Each was built from the real
> trials with their condition means removed and their cells reassigned
> within participant, plus one pattern per window (the bisector of the
> observed axes) scaled to give each variable its observed split-half
> reliability, and was decoded in the same way with four fold assignments.
> The two one-sided *p* values were the shares of single-code data sets at or
> above, and at or below, the observed accuracy ((*b* + 1)/101). Accuracies
> were averaged over the windows of the shared-axis cluster, in which the two
> coding axes were more aligned than under either label shuffle (14 windows,
> 0.56–1.38 s).

Code: `src/analysis/decoding/axis_decoding.py`; figure:
`plot_axis_decoding` in `dcc_scripts/subspace/subspace_figures.py`. Seeds
(decoding 12; chance nulls 13 and 14; single-code data 15) are in each
`run_config.json`.

## Results

### All lPFC (main analysis)

> **Decoding along the coding axes.** To ask whether each code could be read
> out once the part it shares with the other was removed, we decoded
> congruency and task sequence from held-out pseudo-trials along directions
> defined by the two coding axes, and compared each readout with single-code
> data that had the same signal and noise (all lPFC, 332 electrodes,
> 20 participants; Methods §2.6; Supplementary Fig. **[S5]**). Averaged over
> the shared-axis windows (0.56–1.38 s), every readout exceeded its
> label-shuffle null (*p* ≤ 0.003). Along its own axis, each variable was
> decoded as well as in the single-code data (congruency 0.68 against 0.67;
> task sequence 0.62 against 0.62), so the single-code data matched the real
> data's signal-to-noise. Along the other variable's axis, both were decoded
> less well than a single code allows (congruency on the task-sequence axis
> 0.63 against 0.66, *p* = 0.040; task sequence on the congruency axis 0.58
> against 0.63, *p* = 0.010), and the gap between own- and other-axis
> accuracy was larger than in the single-code data (0.06 against 0.02,
> *p* = 0.030; 0.03 against −0.01, *p* = 0.010). Task sequence was also
> decoded less well along the bisector of the two axes than a single code
> allows (0.61 against 0.64, *p* = 0.020; congruency 0.68 against 0.68,
> *p* = 0.42).
>
> The part of each axis orthogonal to the other still decoded its variable
> (0.67 for congruency, 0.60 for task sequence), but not significantly better
> than in the single-code data (0.64 and 0.58; *p* = 0.10 and 0.18): noise in
> the estimated axes leaves part of a single shared code in each orthogonal
> part, so this readout alone cannot separate partly distinct codes from one
> code estimated with noise. With the shared direction projected out, a
> linear decoder on all electrodes decoded task sequence above what a single
> code allows (0.52 against 0.49, *p* = 0.010), and congruency not
> significantly so (0.54 against 0.52, *p* = 0.079). Together with the swap
> test (§3.4), these results indicate that the congruency and task-sequence
> codes share a population direction but are not one code measured twice.

### Task-responsive electrodes (new, 2026-12-10)

> On the task-responsive electrodes alone (129 electrodes, 19 participants;
> shared-axis windows 0.63–1.38 s), the result was the same and, for the
> specific parts, stronger. Every readout exceeded chance (*p* = 0.001).
> Each variable was decoded as well along its own axis as in the single-code
> data (congruency 0.69 against 0.68; task sequence 0.65 against 0.64) and
> less well along the other's (0.63 against 0.68 and 0.59 against 0.65; both
> *p* = 0.010). Here the specific part of each axis decoded its variable
> better than a single code allows (congruency 0.67 against 0.63; task
> sequence 0.63 against 0.58; both *p* = 0.040), and so did the linear
> decoder with the shared direction removed (0.55 against 0.52, *p* = 0.020;
> 0.53 against 0.49, *p* = 0.010).
