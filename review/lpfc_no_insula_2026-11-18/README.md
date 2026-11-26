# lpfc_no_insula rerun, 2026-11-18

Drafted by Claude; not yet reviewed.

`lpfc_no_insula` is `lpfc` without `S_circular_insula_sup` and `S_circular_insula_ant`
(41 electrodes, 22 of them task-responsive). The good subject set (23) is used throughout.
There are two epoch versions:

- **old baseline**: the current epochs. Each trial's baseline is a random 0.5 s window
  inside −1 to 0 s, and z-scoring pools across trials.
- **new baseline**: re-epoched with a fixed −0.5 to 0 s window. The epochs root ends in
  `_base_Stimulus_-0.5to0s_len0.5s`.

The `lpfc` numbers come from `docs/results_log.md`: the 2026-10-29 and 2026-11-10
entries, plus the 2026-11-17 coding-axes paper run.

Jobs: 143 jobs (62055914–62079620), all COMPLETED. One of them, 62058754 (score set
`adaptation_overlap`, LWPS, old baseline), first failed: the BIDS root's
`dataset_description.json` was briefly unreadable. It was resubmitted as 62079705,
which completed. Launch logs are in `dcc_scripts/out/subject_set_{rerun,supplement}_good_lpfc_no_insula_20261118_*.log`.

**Still running** (submitted 2026-11-18 evening; not yet in this folder):
- **F4 block-permutation test.** This is the test the paper reports. Arrays
  62097172 / 62097174 (old) and 62097176 / 62097178 (new); combines 62097173, 62097175,
  62097177 and 62097179.
- **F5 d–e coding axes with the paper settings.** 200 null splits plus the block null
  500 × 200; jobs 62097127 (old) and 62097128 (new). The coding-axes runs below used
  20 null splits and no block null, so they have no F5e block p-values yet.

## Electrode counts

| | lpfc (old) | no_insula, old | no_insula, new |
|---|---|---|---|
| task-responsive (F3, F4, sig runs) | 152 / 19 participants | 130 / 19 | **153** / 19 |
| all (anatomy, coding axes) | 371 / 20 | 332 / 20 | 332 / 20 |

The new baseline changes which electrodes are task-responsive. The sig/nonsig test
compares each trial's activity with its baseline, so moving the baseline window moves
the set.

## F3 power traces (pooled 2 × 2, task-responsive electrodes)

Windowed ANOVA with a cluster test, 500 permutations. Spans are window centres, in s.

| Term | lpfc (old) | no_insula, old | no_insula, new |
|---|---|---|---|
| LWPC: congruency × incongruent proportion | 0.50–1.50 | 0.56–1.50 | 0.56–1.50 |
| LWPS: switch type × switch proportion | 0.62–1.50 | 0.56–1.50 | 0.50–1.50 |
| congruency × switch proportion | none | none | none |
| switch type × incongruent proportion | none | none | none |

Both adaptation effects hold and both cross-effects stay absent in every version.
The sign of each cluster wasn't rechecked numerically; see `*/F3_power_traces/*2way*.png`.

## Electrode-level ANOVA (task-responsive no_insula electrodes)

A windowed ANOVA within each electrode, cluster-corrected, with BH-FDR across the ROI's
electrodes. The counts below are electrodes with a significant post-stimulus cluster.
The tables are in `*/electrode_level_anova/<run>/summary.csv` and `sig_electrodes_*.json`.

| Effect (run) | old (of 130) | new (of 153) | in both |
|---|---|---|---|
| congruency (2-cell run) | 37, 12 participants | 37, 13 | 34 |
| switch type (2-cell run) | 27, 13 | 26, 13 | 23 |
| LWPC interaction | **0** | 1 | 0 |
| LWPS interaction | **0** | 0 | 0 |

No single electrode carries LWPC or LWPS on its own, even though the ROI-level effect is
clear. So the adaptation is spread thinly across many electrodes. This agrees with the
segregation labels below and with the F5 approach of continuous scores rather than labels.

## Segregation labels: per-electrode permutation test on Cohen's d, 0–1.5 s

BH-FDR is taken across the electrodes in each row, and significance is q < .05.
"p < .05" counts electrodes before correction; the chance level is 5 % of n.

| Electrodes, baseline | contrast | n | sig A | sig B | both | p < .05 (A / B) |
|---|---|---|---|---|---|---|
| task-responsive, old | congruency / switch type | 130 | 42 | 32 | 16 | 48 / 43 |
| task-responsive, new | congruency / switch type | 153 | 55 | 36 | 19 | 61 / 45 |
| task-responsive, old | LWPC / LWPS | 130 | 0 | 0 | 0 | 18 / 12 (chance 6.5) |
| task-responsive, new | LWPC / LWPS | 153 | 0 | 0 | 0 | 17 / 11 (chance 7.7) |
| all, old | LWPC / LWPS | 332 | 0 | 0 | 0 | 32 / 20 (chance 16.6) |

The main-effect electrodes from the permutation labels agree with the electrode-level ANOVA:
- **old baseline:** 33 of the ANOVA's 37 congruency electrodes and 25 of its 27 switch
  electrodes are also flagged here.
- **new baseline:** 33 of 37 congruency and 25 of 26 switch electrodes are flagged here.

The permutation test flags somewhat more electrodes. It uses one window mean instead
of a cluster in time.

On task-responsive electrodes, the main-effect continuous overlap is:
- **old baseline:** r = 0.22, p = 0.0009; CMH OR = 2.9, p = 0.014.
- **new baseline:** r = 0.28, p = 0.0001; CMH OR = 2.9, p = 0.011.

The LWPC–LWPS overlap on task-responsive electrodes is r = 0.063 (p = 0.16) on the old
baseline and 0.061 (p = 0.097) on the new one. That matches lpfc's sig-electrode result
of 0.073, p = 0.086.

## F5 a–c anatomy (all electrodes)

| Test | lpfc (old) | no_insula, old | no_insula, new |
|---|---|---|---|
| LWPC–LWPS overlap, separate halves | r = 0.106, p = 0.0001 | 0.096, p = 0.0003 | 0.100, p = 0.0002 |
| congruency–switch overlap | 0.237, p = 0.0001 | 0.231, p = 0.0001 | 0.227, p = 0.0001 |
| matched − crossed (Test 1) | 0.082, p = 0.0022 | 0.074, p = 0.0073 | 0.080, p = 0.0039 |
| z slope of the balance | −0.0087/mm, p = 0.0028 | −0.0092/mm, p = 0.0036 | −0.0084/mm, p = 0.0082 |
| z slope, weighted sign-flip (participants) | p = 0.033 | **p = 0.053** | **p = 0.079** |
| z slope, random-slope mixed model | p = 0.043 | **p = 0.16** | **p = 0.19** |
| z slope, leave one participant out (max p) | 0.055 | 0.079 | 0.13 |
| overlap, participants weighted (n − 3) | r = 0.105, p = 0.029 | 0.097, p = 0.040 | 0.102, p = 0.036 |
| parcel test, adaptation balance | F = 1.69, p = 0.047 | F = 1.70, p = 0.031 | F = 1.72, p = 0.028 |
| parcel test, base-effect balance | F = 1.51, p = 0.037 | **F = 0.88, p = 0.48** | **F = 0.93, p = 0.41** |
| overlap, all controls together | 0.041, p = 0.078 | 0.039, p = 0.12 | 0.043, p = 0.084 |
| top 20 % sets (LWPC only / LWPS only / both) | 51 / 51 / 23 | 46 / 46 / 21 | 46 / 46 / 21 |

- **What holds:** the electrode-level overlap and the height gradient hold in both versions.
- **Participant-level tests:** the gradient's participant-level versions, the sign-flip and
  the random-slope model, drop below significance. The point estimate is unchanged, so
  the gradient now rests on the electrode-level test alone.
- **Base-effect parcel test:** this result came from the insular sulci. Without them,
  congruency and switch dominance no longer differ by parcel.

## F5 d–e coding axes (all electrodes, electrode bootstrap)

The lpfc column is the paper run, `…all_lpfc-dlpfc_…perm1000x200_seed0_blocknull500x200_bootelectrode_subjects-good`.

| | lpfc (paper run) | no_insula, old | no_insula, new |
|---|---|---|---|
| reliable windows | 16 | 15 | 15 |
| alignment over reliable windows | 0.71 [0.62, 0.83] | 0.70 [0.61, 0.80] | 0.69 [0.61, 0.80] |
| shared windows | 14 (windows 7–20, 0.56–1.38 s) | 14 (7–20) | 14 (7–20) |
| "not one code" windows | 12 | 12 | 13 |
| `remove_mean` alignment | | 0.71 | 0.71 |
| `rt_adjust` alignment | | 0.57 | 0.56 |
| `rt_match10` reliable windows, seeds 0–4 | | 2 / 8 / 2 / 6 / 3 | 3 / 8 / 2 / 8 / 3 |
| `rt_random10` reliable windows, seeds 0–4 | | 10 / 15 / 14 / 13 / 14 | 10 / 14 / 13 / 13 / 13 |

The coding axes are essentially unchanged.

The response-locked runs (S-F6) are in `*/SF6_coding_axes_response/`. Their alignment is
0.43 [0.32, 0.54] in both versions, with 21 reliable windows. The lpfc response-locked
runs used the participant bootstrap, so they aren't comparable.

## S-F2 window-mean decoding (0–1.5 s, electrode counts matched)

| | lpfc (old) | no_insula, old | no_insula, new |
|---|---|---|---|
| congruency: sig / nonsig / all | 0.86 / 0.67 / 0.78 | 0.83 / 0.67 / 0.76 | 0.84 / 0.66 / 0.76 |
| switch type: sig / nonsig / all | 0.80 / 0.64 / 0.71 | 0.79 / 0.62 / 0.71 | 0.79 / 0.62 / 0.73 |

In every version, sig > all > nonsig, with all pairs p_holm ≤ 0.016.

## Not summarised here (figures only)

- **F4 decoding and S-F4 decoding:** `F4_decoding_sig/` and `SF4_decoding_all/`. These
  figures use the old A-vs-B test; wait for the block-permutation test.
- **Reviewer score sets:** `reviewer_score_sets/`. Each set is selected on the same
  trials it is then tested on, so its clusters are circular by design. The pre-stimulus
  clusters in the `lwpc`, `lwps` and `lwpc_only` sets show this.
- **Side-by-side reference:** `lpfc_reference_old_baseline/` holds the matching lpfc
  figures.
