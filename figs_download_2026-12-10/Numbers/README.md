# Where each number in the paper comes from

Start with `electrode_set_table/electrode_set_table.md`: one row per claim
(§3.2–3.4), both electrode sets side by side, already formatted (spans,
r and p, estimates with 95 % CIs). The files below are its sources, for exact
values and for anything the table does not show. File-name prefixes give the
electrode set (`task_responsive_` = 129, correct-trial selection;
`all_lpfc_` = 332) or the variable (`congruency_`, `task_seq_`). Times are
window centres in s; coding-axes window *i* is centred at 0.125 + 0.0625 *i*
s (21 windows, 0–1.5 s).

## Fig3_power_decoding (§3.2, §3.3, §3.6)

- `report_task_responsive_numbers.txt` (129 electrodes) and
  `report_all_lpfc_numbers.txt` (332):
  - power: main-effect and interaction cluster spans, each block's mean
    effect over the cluster, how many electrodes are larger in the 25 %
    blocks;
  - decoding: peak accuracy and time per block, above-chance spans, 25 %
    vs 75 % spans and the block-permutation minimum p, main-effect
    above-chance spans and peaks;
  - task-responsive only: the per-electrode label counts and the
    cross-decoding (S5) spans, peaks and "retained".
- `<set>_<condition>_clusters_lpfc_no_insula.csv`: the 25 % vs 75 %
  block-permutation clusters (`start_s`, `end_s`, `min_p`). An empty file
  means no cluster. Conditions: `lwpc`, `lwps`,
  `congruency_by_switch_prop`, `switch_type_by_inc_prop`.
- `<set>_<condition>_test_lpfc_no_insula.csv`: the same test per window
  (`difference`, null band `null_lo`/`null_hi`, `p`, `cluster` = +1 / −1 / 0).
- `<set>_<condition>_summary.json`: the test's settings (1,000 permutations).

## Fig2_electrode_count (Supplementary electrode-count figure, Methods §2.4)

Block-balanced runs; accuracies over 20 pseudo-trial draws.
- `<var>_summary.csv`: each group at its full size (`sig` 129, `nonsig`
  203, `all` 332). Columns: `mean`, `sd` (the ± 1 SD whisker), `lo` / `hi`
  (2.5–97.5 %).
- `<var>_chance_tests.csv`: each group against a label-shuffle null
  (`accuracy`, `null_95`, `p`, `p_holm`; 1,000 shuffles).
- `<var>_added_test.csv`: adding the 203 non-responsive electrodes to the
  129. Columns: `base_accuracy`, `union_accuracy`, `difference`, and the
  scrambled-added-electrodes null (`null_mean`, `null_95`, `p`).
- `<var>_curve_summary.csv`: the curve (mean, SD per electrode count).
- `matched_<var>_summary.csv`, `matched_<var>_tests.csv`: groups matched to
  129 electrodes, with pairwise differences, `p` and `p_holm`.

## Fig4_5_coding_axes_<set> (§3.4, Figs 4–5 and their supplements)

- `summary.json`: `alignment_reliable_mean`, `alignment_reliable_ci`,
  `n_reliable_windows`, `shared_windows` (the shared-axis cluster).
- `coding_axis_cosines.csv`: cross cosine and the two ceilings per window.
- `subspace_summary.json`: `theta_1` (`cross_deg`, `cross`, `ceiling`,
  `normalized` with `_lo` / `_hi`, `p_congruency`, `p_switchType`),
  `primary_k`. `subspace_dimensions.csv`: held-out variance per dimension.
- `trajectory_summary.json`: `plane_fraction_signal` and its CI.
  `trajectories.csv`: the cell coordinates (window 14 = 1.0 s).
- `block_summary.json`: block separations,
  `axes → 0.0-1.5s → <congruency|switchType> → <incProp|switchProp|own_minus_other>`,
  with `estimate`, `ci`, `p`. LWPS = switchType / switchProp; LWPC =
  congruency / incProp. `block_contrasts.csv`: the same in a table.
- `swap_test_summary.json`: the axis-exchange test. `p_mean` is over the
  shared windows, `cluster_windows` gives the cluster, and
  `simulations.cluster_rate` is the single-code false-positive rate.
  `swap_test.csv` holds it per window; `swap_simulations.csv` holds the 500
  simulated data sets.
- `adaptation_direction.csv`: direction ratio `rho` with `rho_lo` /
  `rho_hi`, the three benchmarks, and `classification` (row `0.0-1.5s`,
  `LWPS`).
- `control_<variant>_summary.json`: the controls' alignment and shared
  windows. Variants are `remove_mean` (mean subtracted), `resp_regressed`
  and `rt_adjust` (RT regressed). For RT matching,
  `control_rt_match10_seed<k>_` vs `control_rt_random10_seed<k>_` give
  `n_reliable_windows` for 5 draws each.

## anatomy_<set> (§3.4, §3.5)

- `overlap_controls.csv`: LWPC–LWPS overlap. The `pre-specified` row gives
  r and p. The other rows are the controls (responsiveness, MNI, RT, base
  effects partialled) and the responsiveness tertiles.
  `overlap_controls_main_effects.csv` is the same for congruency–task
  sequence. `overlap_loso.csv` gives each participant left out.
- `delta_tracking.csv`: matched minus crossed (`dm vs delta`, with and
  without MNI), and the four matched and crossed pairs.
- `local_similarity_contrasts.csv`: nearest minus farthest bin per score.
  Use `p_greater_electrode`.
- `score_anatomy.json`: the parcel test (`F`, `p`), the coordinate test
  (`coordinates.all.F` / `.p`), and the split-half reliabilities
  (`ceiling.electrode`).
- `fig5b_bars.csv`, `summary.txt`: everything in the anatomy run, as text.
- `segregation_summary.txt`, `segregation_labels.csv`: the split-half
  overlap test, and the per-electrode p values and FDR q values used for
  the LWPC / LWPS label counts.

Not included: the axis-decoding analysis (not in the paper).
