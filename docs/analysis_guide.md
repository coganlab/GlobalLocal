# GlobalLocal Analysis Guide

**The single guide to the GlobalLocal iEEG analysis codebase.** For each
analysis it puts the three things you need in one place: the **motivation**
(what question it answers and why it is designed this way), the **method** (the
statistics, at the level of the actual code), and the **scripts** (which files,
which launcher, which knobs, which outputs, and how to read them).

Everything downstream starts from **epoched iEEG data**. Each analysis path
consumes epoched data and produces a different kind of result — power traces,
decoding accuracies, time-frequency spectra, connectivity, statistical models.
Part I is the shared plumbing, Part II is one section per analysis path, and
Part III is the stability-vs-flexibility battery (A1–A7), which is large enough
to be its own part.

> Source lives under `src/analysis/`. Cluster entry points (the scripts you
> actually launch) live under `dcc_scripts/`. Tests live under `tests/analysis/`.

Where a design decision hinges on a specific line of code, the reasoning is kept
in a collapsed **▸ Line-by-line** block — click to expand. Everything you need to
*run* an analysis is in the visible text.

### The other docs

This guide covers every analysis path. The other docs each do a job this one
doesn't. **Start with `paper_draft.md` §1**: the current figure plan, with every
figure's file and the code that makes it.

**The paper, the plans and the results**

| Doc | Read it when you want |
|---|---|
| [`paper_draft.md`](paper_draft.md) | **The paper as it stands.** §1 is the current figure plan (2026-11-10: F1 behavior; F2 lPFC coverage, signal and why lPFC; F3 both adaptations in power and decoding; F4 one population with partly shared, adapting codes): each panel's figure file, code, and redraw and rerun commands. §2–§5 hold the Methods, Results, Discussion sentences and captions written so far |
| [`analysis_plans.md`](analysis_plans.md) | **Why each analysis is designed the way it is**, and the history: every analysis plan and every superseded figure plan, newest first |
| [`results_log.md`](results_log.md) | **What each batch of cluster jobs showed**, newest first, with links to the owning runbook |

**Runbooks: how to run each analysis and read its outputs, with its results**

| Doc | Covers |
|---|---|
| [`decoding.md`](decoding.md) | The ordinary decoding job; A4 cross-decoding with the task-transfer controls (§17); N3b block transfer; what to do when a transfer comes back uninformative; RT matching; the overall-activity control; and the 2026-10-13 analyses in long form (channels as features, window-mean decoding with the electrode-count curves, the top-20 % score sets) |
| [`n4_continuous_anatomy.md`](n4_continuous_anatomy.md) | Continuous electrode scores → anatomy (the F4a scatter). §0 leads with the current results; then the runbook, the main-effect reference, and §19: participants as the unit, local similarity, Figure 5 (§19.9) and the electrode-level versions (§19.10) |
| [`coding_axes.md`](coding_axes.md) | The coding axes, subspace test and trajectories (F4b–d): the cosine against a shuffle null and a split-half ceiling, the principal angles and alignment index, the held-out condition and block trajectories, the `remove_mean` / RT / occipital controls, and every run's results |

**Figures**

| Doc | Covers |
|---|---|
| [`figure_editing_guide.md`](figure_editing_guide.md) | How to change a paper figure's look and redraw it without rerunning anything, and every figure made 2026-11-06 onward with its rerun command (§11) |
| [`subspace_figure_todos.md`](subspace_figure_todos.md) | Open items from the figure discussion (started 2026-11-09) |

**Learning: the code and the math, line by line** (`walkthroughs/`)

| Doc | Covers |
|---|---|
| [`walkthroughs/segregation_walkthrough.md`](walkthroughs/segregation_walkthrough.md) | The A1/A2 segregation statistics (§14), step by step; its notebook `src/analysis/stats/stability_flexibility_segregation_tutorial.ipynb` runs each function's body on a planted demo electrode |
| [`walkthroughs/n4_code_walkthrough.md`](walkthroughs/n4_code_walkthrough.md) | The N4 code, mostly §19, with comprehension questions; its notebook `dcc_scripts/stats/n4_code_walkthrough.ipynb` steps through it on the real all-lPFC outputs |
| [`walkthroughs/subspace_math_walkthrough.md`](walkthroughs/subspace_math_walkthrough.md) | The math behind the subspace test and trajectories, from "what is a vector" to the numbers the job writes; §12: the bootstrap, the reliability gate, and every band and bar in the figures. Its notebook `dcc_scripts/subspace/subspace_walkthrough_linear.ipynb` flattens the whole coding-axes job into cells in the order it runs and checks each step against the paper run |
| `dcc_scripts/stats/fig5_scatter_walkthrough_linear.ipynb` | The LWPC–LWPS scatter (Figure 5 / 4a) rebuilt from the trial table as flat code: split-half scores, the separate-half r, pooled scaling, height bands, centroid ellipses; checked against the saved runs |
| [`walkthroughs/stability_flexibility_battery.md`](walkthroughs/stability_flexibility_battery.md) | The shape of the data at every step of A1–A7, one fake dataset followed end to end (backed by `docs/examples/stability_flexibility_data_flow_demo.py`), and what each output file means |
| [`learning_assignments/segregation_bootstrap/README.md`](learning_assignments/segregation_bootstrap/README.md) | A7, a build-a-feature self-check with a pytest grader (§20) |

**Setup:** [`dcc_ai_agents.md`](dcc_ai_agents.md), running Claude Code, other
agents or VS Code against the DCC. **Code maintenance** (how the big modules
were split, and duplicated code that could be consolidated) is Part IV of this
guide.

**Archive** (`archive/`): analyses that are no longer in the paper, kept as the
record. [`a6_brain_behavior.md`](archive/a6_brain_behavior.md) (A6 runbook and
results), [`n2_direction_tests.md`](archive/n2_direction_tests.md) (N2 direction
tests), [`dlpfc_results.md`](archive/dlpfc_results.md) (DLPFC as the reported
region), [`methods.md`](archive/methods.md) (the 2026-10-01 Methods text; the
current Methods are `paper_draft.md` §2).

The repo-root `README.md` covers environment setup, BIDS conversion, cluster
access, and the experiment itself. Runnable assignment stubs are in
`docs/skeletons/`.

---

## Contents

**Part I — Orientation**
1. [The big picture](#1-the-big-picture)
2. [Directory map](#2-directory-map)
3. [Shared building blocks](#3-shared-building-blocks-read-these-first)
4. [Preprocessing — produces the shared input](#4-preprocessing--produces-the-shared-input)

**Part II — The analysis paths**

5. [Spectral / wavelets](#5-spectral--wavelets-spec)
6. [Power traces](#6-power-traces-power)
7. [Decoding](#7-decoding-decoding)
8. [PAC / connectivity](#8-pac--connectivity-pac)
9. [Behavioral / mixed-effects stats](#9-behavioral--mixed-effects-stats-stats)
10. [Visualization](#10-visualization-vis)
11. [Quick reference](#11-quick-reference)

**Part III — Stability vs. Flexibility (A1–A7)**

12. [The question, the figure plan, and the statistical principles](#12-the-question-the-figure-plan-and-the-statistical-principles)
13. [What every job in the battery shares](#13-what-every-job-in-the-battery-shares)
14. [**A1/A2** — electrode definition, conjunction, and the segregation verdict](#14-a1a2--electrode-definition-conjunction-and-the-segregation-verdict)
15. [**A1′/A2** — the same conjunction on `power_traces` electrodes](#15-a1a2--the-same-conjunction-on-power_traces-electrodes)
16. [**A3** — anatomy](#16-a3--anatomy)
17. [**A4** — cross-decoding](#17-a4--cross-decoding)
18. [**A5** — timing](#18-a5--timing)
19. [**A6** — brain–behavior](#19-a6--brainbehavior)
20. [**A7** — reconciling the two layers (self-check)](#20-a7--reconciling-the-two-layers-self-check)
21. [Circularity control — the disjoint trial splits](#21-circularity-control--the-disjoint-trial-splits)
22. [Run order, tutorials, and the function map](#22-run-order-tutorials-and-the-function-map)

**Part IV — Code maintenance**

23. [Refactoring guide](#23-refactoring-guide)
24. [Consolidation candidates](#24-consolidation-candidates)

---

# Part I — Orientation

## 1. The big picture

```mermaid
flowchart TD
    EDF[Raw EDF recording] -->|MATLAB, BIDS_coding repo| BIDS[BIDS dataset]
    BIDS -->|plot_clean.py: line-noise filtering| CLEAN[derivatives/clean<br/>cleaned raw]

    CLEAN -->|make_epoched_data.py<br/>high-gamma extract + baseline rescale| HGEP[derivatives/freqFilt/figs/&lt;sub&gt;<br/>HG epochs .fif + metadata.csv]
    CLEAN -->|save_bipolar_derivatives.py| BIP[bipolar derivatives]

    HGEP -->|create_subjects_mne_objects_dict| POWER[POWER TRACES<br/>src/analysis/power]
    HGEP -->|create_subjects_mne_objects_dict → LabeledArray| DEC[DECODING<br/>src/analysis/decoding]
    HGEP -->|window-mean or time-course<br/>per electrode × trial| LONG[long single-trial table]
    CLEAN -->|get_good_data → get_trials → scaleogram| SPEC[SPECTRAL / WAVELETS<br/>src/analysis/spec]
    BIP -->|load_epochs| PAC[PAC / CONNECTIVITY<br/>src/analysis/pac]

    BEH[behavioral CSVs] --> STATS[BEHAVIORAL STATS<br/>src/analysis/stats]
    LONG --> SF[STABILITY vs FLEXIBILITY<br/>A1–A7 battery, Part III]
    BEH --> SF

    POWER --> VIS[VISUALIZATION<br/>src/analysis/vis]
    DEC --> VIS
```

There are **two flavors of "epoched data"** in this repo, and knowing which one
a path consumes is the single most important thing to keep straight:

| Flavor | Produced by | Stored where | Loaded by | Consumed by |
|--------|-------------|--------------|-----------|-------------|
| **Saved high-gamma epochs** (`.fif`) | `preproc/make_epoched_data.py` | `derivatives/freqFilt/figs/<sub>/` | `general_utils.load_mne_objects` → `create_subjects_mne_objects_dict` | **Power traces**, **Decoding** |
| **On-the-fly re-epoched cleaned raw** | epoched at runtime | `derivatives/clean` (raw) | `general_utils.get_good_data` → `get_trials` | **Wavelets/Spectral**, **PAC** (via bipolar) |

The power and decoding paths share the *exact same* pre-computed high-gamma
epochs. The spectral and PAC paths re-epoch the cleaned raw data themselves
because they need the full-band (not high-gamma-only) signal.

There is also a **third shape**, derived from the first: the stability/flexibility
battery (Part III) flattens the saved HG epochs into a **long single-trial
table**, one row per (electrode, trial), where `hg` is either the window mean or
the window's time course. Every module in that battery consumes only that table —
which is why each one can be run end to end on synthetic ground truth with no
data on disk. See `walkthroughs/stability_flexibility_battery.md` › Data flow walk-through.

---

## 2. Directory map

```
src/analysis/
├── preproc/     # Produces the epoched data everything else consumes
│   ├── plot_clean.py                     # line-noise filtering → derivatives/clean
│   ├── make_epoched_data.py              # high-gamma epochs (main shared input)
│   ├── make_epoched_data_with_phase.py   # variant that keeps complex/phase
│   ├── epoch_helpers.py                  # shared epoching/outlier helpers
│   ├── save_bipolar_derivatives.py       # bipolar-referenced derivatives (feeds PAC)
│   ├── makeRawBehavioralData.py          # accuracy/RT behavioral arrays
│   └── parcellation.py                   # anatomy / atlas labels
│
├── config/      # Shared definitions (conditions, ROIs, plotting)
│   ├── experiment_conditions.py          # condition name → BIDS event mapping
│   ├── condition_registry.py             # CONDITION_REGISTRY + get_comparisons(), etc.
│   ├── rois.py                           # ROI → Destrieux atlas label lists
│   ├── subjects.py                       # named participant sets (all24, good, …) + resolve_subject_set (§3)
│   ├── plotting_parameters.py            # PROPORTION_COLORS (paper-wide block colours) + per-condition styles
│   └── group_data.py
│
├── utils/       # Shared data-loading & array plumbing
│   ├── general_utils.py                  # load_mne_objects, get_good_data, sig chans, ROI maps
│   ├── labeled_array_utils.py            # MNE epochs → LabeledArray, bootstrapping (decoding)
│   ├── epoch_metadata_utils.py           # trial metadata construction
│   ├── panel_layout.py                   # fixed-geometry figure panels + label-less variants (§10)
│   └── image_utils.py                    # trim_whitespace, tighten_panels (brain screenshots)
│
├── spec/        # ANALYSIS PATH: time-frequency / wavelets  (§5)
│   ├── wavelet_functions.py
│   └── subjects_tfr_objects_functions.py
│
├── power/       # ANALYSIS PATH: high-gamma power traces + windowed ANOVA  (§6)
│   ├── power_traces.py                   # FACADE — re-exports the three modules below
│   ├── evoked_builders.py                # per-ROI/condition evoked construction + subtraction
│   ├── windowed_anova.py                 # windowed ANOVA, cluster correction, FDR
│   ├── plots.py                          # power traces + interaction plots
│   └── roi_analysis.py
│
├── decoding/    # ANALYSIS PATH: time-resolved decoding  (§7)
│   ├── decoding.py                       # FACADE — re-exports every public name below
│   ├── decoder.py                        # the Decoder class + cv_cm_* methods
│   ├── data_prep.py                      # balancing, mixup2, flatten_features, sample_fold
│   ├── accuracy_stats.py                 # permutation / bootstrap / cluster stats on accuracies
│   ├── roi_confusion.py                  # per-ROI confusion-matrix orchestration
│   ├── tfr_cluster.py                    # sig-TFR masks + cluster decoding (bridge from spec/)
│   ├── context_comparison.py             # cross-block / context comparisons + overlay
│   ├── plots/                            # accuracies.py, confusion.py, trajectories.py, style.py
│   ├── process_bootstrap.py
│   ├── cross_decoding.py                 # A4: contrasts + circularity table + label-pair glue (§17)
│   ├── trial_splitting.py                # disjoint def/decode split (circularity control, §21)
│   ├── anova_electrode_selection.py      # trial-id-keyed split + power_traces ANOVA electrode sets (§21)
│   ├── run_anova_electrode_selection.py  # selection -> decode orchestration for the above
│   └── run_*.py                          # per-stage orchestration helpers
│
├── pac/         # ANALYSIS PATH: phase-amplitude coupling / connectivity  (§8)
│   ├── theta_connect.py                  # main coherence entry point
│   ├── env_correlation.py
│   └── *_plot.py, sig_test.py, get_channels_detail.py
│
├── stats/       # ANALYSIS PATH: behavioral / mixed-effects models (§9)
│   │            # + the stability/flexibility battery (Part III)
│   ├── erin_linear_mixed_effects_model.py
│   ├── stability_flexibility_segregation.py    # A1 ANOVA defn + A2 conjunction + continuous corr/CMH
│   ├── power_traces_conjunction.py             # A1′: the same conjunction on power_traces electrodes
│   ├── stability_flexibility_anatomy.py        # A3: coverage-conditioned ROI/Destrieux enrichment + brain maps
│   ├── stability_flexibility_timing.py         # A5: relative onset (50%-of-peak + jackknife)
│   ├── stability_flexibility_brain_behavior.py # A6: brain↔behavior correlation
│   ├── coding_axes.py                          # congruency/switch coding axes + cosine vs null and ceiling
│   ├── coding_subspaces.py                     # subspace test: principal angles between the two codes
│   ├── coding_trajectories.py                  # condition trajectories + block-split projections
│   │                                           #   (these three: runbook in coding_axes.md)
│   ├── stability_flexibility_*_tutorial.ipynb  # per-analysis walk-throughs
│   └── stability_flexibility_assignments_sandbox.ipynb  # learn-by-doing A1–A6
│
└── vis/         # Cross-path visualization (brain figures, F-traces)  (§10)
    ├── brain_figure_glasser_separate_svgs_lateral_medial_view_less_bold.py
    ├── jim_mri.py
    └── power_traces_anova_f_traces_vis.py

dcc_scripts/      # Cluster launchers (what you actually run)
├── preproc/      # submit_plot_clean.sh, submit_make_epoched_data.sh
├── spec/         # make_wavelets, plot_wavelets, wavelet_differences,
│                 # get_sig_tfr_differences + sbatch/submit *.sh
├── power/        # run_power_traces_dcc.py, power_traces_dcc.py, sbatch/submit *.sh
├── decoding/     # run_decoding_dcc.py, decoding_dcc.py, sbatch/submit *.sh
│                 # + stability_flexibility_cross_decoding (A4, §17)
│                 # + the two def/decode split launchers (§21)
├── stats/        # A1/A2 (anova_conjunction, segregation) + A1′ (power_traces_conjunction)
│                 # + A3 (anatomy) + A5 (timing) + A6 (brain_behavior) launchers
│                 # + fig5_scatter.py (redraw the Fig 5 overlap scatter, §16)
├── subspace/     # coding axes / subspace test / trajectories: coding_axes_dcc.py + submit *.sh;
│                 # subspace_figures.py (every figure), redraw_figures.py, add_cosine_cis.py
├── vis/          # plot_sig_electrodes_dcc.py + condition_plot_specs.py;
│                 # paper_panels.py (Fig 3/4 panels at one size, §10)
└── submit_subject_set_rerun.sh, submit_subject_set_supplement.sh,
    submit_score_set_power_traces.sh   # rerun the paper on one participant set (§3)

docs/examples/    # Runnable doc companions
└── stability_flexibility_data_flow_demo.py   # every table in the data-flow doc
```

> **Two facades.** `decoding/decoding.py` and `power/power_traces.py` used to be
> ~4.7k- and ~2.4k-line monoliths. They are now thin re-export shims, so every
> existing `from src.analysis.decoding.decoding import ...` still resolves — but
> **new code should import from the specific submodule** (`decoding.decoder`,
> `power.windowed_anova`, …). See [§23 Refactoring guide](#23-refactoring-guide) for the full map
> and for two pre-existing bugs the split surfaced.

---

## 3. Shared building blocks (read these first)

Every path leans on the same small set of shared concepts. Learn these once and
the individual paths become easy to read.

### Conditions (`config/experiment_conditions.py` + `config/condition_registry.py`)

A **condition** is a human-readable name mapped to a list of BIDS event strings.
Example from `experiment_conditions.py`:

```python
stimulus_task_by_congruency_conditions = {
    "Stimulus_i_taskG": {"BIDS_events": ["Stimulus/i25.0/Taskg", "Stimulus/i75.0/Taskg"], ...},
    "Stimulus_c_taskG": {"BIDS_events": ["Stimulus/c25.0/Taskg", "Stimulus/c75.0/Taskg"], ...},
    ...
}
```

`condition_registry.py` wraps these into a registry keyed by a *comparison label*
and exposes accessor functions the paths call:

- `get_comparisons(label)` — the condition pairs to contrast (decoding, power)
- `get_conditions_obj(label)` — the full conditions object
- `get_anova_factors(label)` / `get_anova_interactions(label)` — ANOVA design (power)
- `get_subtraction_pairs(label)` — evoked subtraction pairs (power)
- `get_balance_strata(label)` / `get_pooled_shuffle_settings(label)` — decoding options

> **When you add a new condition or comparison, you edit `condition_registry.py`.**
> This is the single source of truth both the power and decoding paths read from.

### ROIs (`config/rois.py`)

`rois_dict` maps an ROI name (`dlpfc`, `acc`, `lpfc`, `v1`, `occ`, `parietal`, …)
to a list of Destrieux-atlas label substrings. Electrodes are assigned to ROIs
by matching their anatomical labels against these lists.

### Participant sets (`config/subjects.py`)

`SUBJECT_SETS` names the participant lists the cluster entry points use:

| Set | Who | Use |
|---|---|---|
| `all24` | the 24 participants of every paper run up to 2026-10-29 | the default (`DEFAULT_SUBJECT_SET`) |
| `good` | the quality-checked list of 2026-10-29: `all24` plus D0130, minus D0144 (missing block D) and D0117 (accuracy 0.63) | the paper's current runs |
| `good_rawacc70`, `good_acc70` | `good` minus the lowest-accuracy participants | sensitivity checks |

`resolve_subject_set(name=None)` returns `(subjects, suffix)`. With no name it
reads `$SUBJECT_SET`, so a launcher picks the set with
`SUBJECT_SET=good bash submit_….sh` (`sbatch --export=ALL` carries it into the
job). The suffix is `''` for `all24` and `_subjects-<name>` otherwise. Each
run appends it to its output folder, so runs on another set never overwrite the
`all24` results. An unknown name raises an error at submission.

> **Currently pinned:** `dcc_scripts/power/run_power_traces_dcc.py` and
> `dcc_scripts/decoding/run_decoding_dcc.py` call `resolve_subject_set('good')`,
> so for those two entry points `$SUBJECT_SET` is **ignored** and every run uses
> `good`. To pick the set from the environment again, change the call back to
> `resolve_subject_set()`.

To rerun the whole paper on one set, `dcc_scripts/submit_subject_set_rerun.sh`
submits the main-text runs: F3 power traces, F4 decoding, F5 segregation →
anatomy, and the coding axes with their controls. Then
`dcc_scripts/submit_subject_set_supplement.sh` submits the supplement and
reviewer runs: window-mean decoding, DLPFC power traces and segregation →
anatomy, response-locked and occipital coding axes, Figure 5 on the top-20 %
electrodes, and the every-trial score selection. Both scripts log the git
commit and every job id to `dcc_scripts/out/`. This cluster's sbatch ignores
`SBATCH_DEPENDENCY`, so the power traces of the score selection's electrode sets
go in by hand once the selection job has finished:
`SUBJECT_SET=good bash dcc_scripts/submit_score_set_power_traces.sh <score_selection.json>`.

### Data loading & electrode plumbing (`utils/general_utils.py`)

| Function | Role |
|----------|------|
| `get_default_LAB_root()` | Resolve the data root per-OS / per-cluster |
| `load_mne_objects(sub, epochs_root_file, task, ...)` | Load one subject's saved HG epochs (`HG_ev1`, `HG_ev1_rescaled`, `HG_ev1_power_rescaled`, `HG_base`) |
| `create_subjects_mne_objects_dict(subjects, ..., conditions, ...)` | Load **all** subjects and slice each into the requested conditions → `subjects_mne_objects[sub][cond][obj_type]` |
| `get_good_data(sub, layout)` | Load cleaned raw for on-the-fly epoching (spec path) |
| `get_trials(data, events, times, ...)` | Epoch cleaned raw around events (spec path) |
| `make_or_load_subjects_electrodes_to_ROIs_dict(...)` | Build/lookup the electrode→ROI mapping |
| `get_sig_chans_per_subject(...)` | Task-significant electrodes per subject |
| `make_sig_electrodes_per_subject_and_roi_dict(...)` | Cross ROI membership with significance |
| `filter_electrode_lists_against_subjects_mne_objects(...)` | Drop electrodes missing from the loaded epochs |

### LabeledArray plumbing (`utils/labeled_array_utils.py`) — decoding only

Decoding needs dense arrays, not MNE objects. This module converts
`subjects_mne_objects` into `LabeledArray`s (`obs × channel × time`, plus `freq`
for TFR), and provides the **bootstrapping / downsampling** used to equalize
trial counts across electrodes and conditions:

- `put_data_in_labeled_array_per_roi_subject(...)`
- `remove_nans_from_all_roi_labeled_arrays(...)`
- `concatenate_conditions_by_string(...)`
- `make_bootstrapped_roi_labeled_arrays_with_nan_trials_removed_for_each_channel(...)`

---

## 4. Preprocessing — produces the shared input

Not an "analysis path" per se, but everything depends on it, so it comes first.

**`preproc/make_epoched_data.py`** is the workhorse. For each subject it:

1. Loads the cleaned raw: `raw_from_layout(layout.derivatives['derivatives/clean'], ...)`.
2. Epochs around events (`trial_ieeg`), with a baseline epoch too.
3. Extracts high gamma with `ieeg.timefreq.gamma.extract` (or a filter+Hilbert
   fallback), then `crop_pad` + `decimate`.
4. Baseline-rescales with `ieeg.calc.scaling.rescale(..., mode='zscore')`.
5. Saves the epochs to `derivatives/freqFilt/figs/<sub>/` as `.fif` plus
   `metadata.csv`:
   - `<sub>_<name>_HG_ev1-epo.fif` — raw high-gamma epochs
   - `<sub>_<name>_HG_ev1_rescaled-epo.fif` — z-scored high gamma
   - `<sub>_<name>_HG_ev1_power_rescaled-epo.fif` — z-scored power
   - `<sub>_<name>_HG_base-epo.fif` — baseline epochs

**Run it:**
```bash
python src/analysis/preproc/make_epoched_data.py --passband 70 150 --subjects D0057
```

The string `<name>` (e.g. `Stimulus_1sec_preStimulusBase_decFactor_10`) becomes
the **`epochs_root_file`** argument that the power and decoding paths pass to
`create_subjects_mne_objects_dict` to load these files back, and the
`EPOCHS_ROOT_FILE` env var every Part III launcher takes.

**Task-responsive electrodes.** The epoching also writes
`sig_chans_<sub>_<name>.json`: the channels whose high-gamma power over −1 to
1.5 s beats their baseline (`epoch_helpers.task_responsive_mask`: one-sided
cluster permutation test, Welch t, p < 0.05, 1000 permutations), on every
trial. **Correct trials only** (2026-12-07): the same test with signal and
baseline both restricted to correct trials, run on the saved epochs by
`dcc_scripts/preproc/task_responsive_correct_dcc.py` (launcher
`submit_task_responsive_correct.sh`). It adds no epochs. Its files sit in
`dcc_scripts/preproc/results/sig_chans/<sub>/` under `<name>_sigtest_correct`.
`SIG_TRIALS=correct` makes every launcher use that root: the loaders read the
untagged epochs and the tagged sig_chans
(`config/epochs.py: epochs_file_root, sig_chans_dir`), and the results go to
folders named with the tag. Rerun what depends on it with
`SIG_TRIALS=correct SIG_RUNS_ONLY=1 SUBJECT_SET=good bash dcc_scripts/submit_subject_set_rerun.sh`
(and `..._supplement.sh`). The all-lPFC runs (segregation and anatomy on all
electrodes, coding axes) do not read the selection, so they are skipped.

| good set, 2026-12-07 | analyzed | every trial | correct trials | both | lost | gained | every-trial rerun flips |
|---|---|---|---|---|---|---|---|
| all electrodes | 3988 | 1510 | 1466 | 1379 | 131 | 87 | 68 |
| lPFC (lpfc_no_insula) | 332 | 137 | 129 | 123 | 14 | 6 | 6 |

The last column reruns the every-trial test with another permutation seed. In
lPFC, 6 of the 20 changes are what a reseed alone produces. The per-electrode
table is `comparison_<name>_sigtest_correct_good.csv` in that folder. D0117 and
D0144 have no epochs with the fixed baseline, so they were not tested; neither
is in the good set.

**`preproc/save_bipolar_derivatives.py`** builds bipolar-referenced derivatives
(adjacent-contact A−B). These are the input to the **PAC** path (§8).

---

# Part II — The analysis paths

## 5. Spectral / wavelets (`spec/`)

**Produces:** per-trial time-frequency representations (TFRs) — a
`freq × time` spectrogram per channel per trial — and cluster-corrected
**significant TFR differences** between conditions.

**Consumes:** cleaned raw, re-epoched on the fly (`get_good_data` → `get_trials`).
It does *not* use the saved HG epochs, because it needs the full-band signal.

**Key files:**
- `spec/wavelet_functions.py` — the low-level TFR computations (wavelet scaleogram
  and multitaper), plus significance testing between conditions.
- `spec/subjects_tfr_objects_functions.py` — the per-subject / per-ROI orchestration.
- **Runners:** `dcc_scripts/spec/` — `make_wavelets_dcc.py` (compute TFRs),
  `plot_wavelets_dcc.py`, `wavelet_differences_dcc.py`, and
  `get_sig_tfr_differences_dcc.py`, each with a `run_*.py` config and
  `sbatch_*.sh` / `submit_*.sh` pair, in the same shape as the power and decoding
  launchers.

### Function-call structure

```
make_subjects_tfr_objects(subjects, layout, conditions, spec_method, ...)
└── for each subject, condition:
    make_subject_tfr_object(sub, layout, condition_name, condition_dict, spec_method, ...)
    ├── spec_method == 'wavelet':
    │   get_uncorrected_wavelets(sub, layout, events, times, ...)
    │   ├── get_good_data(sub, layout)              # cleaned raw
    │   ├── get_trials(good, events, padded_times)  # epoch it
    │   └── wavelet_scaleogram(...) + crop_pad(...)
    └── spec_method == 'multitaper':
        get_uncorrected_multitaper(...) / get_corrected_multitaper(...)  # baseline-corrected

load_or_make_subjects_tfr_objects(...)   # cached wrapper: load from disk or compute

# Significance between two conditions:
get_sig_tfr_differences_per_subject(...) / get_sig_tfr_differences_per_roi(...)
└── get_sig_tfr_differences(tfr1, tfr2, ...)   # ieeg time_perm_cluster over freq×time
```

TFR objects are saved to `derivatives/spec/<method>/<sub>/`. Convenience loaders
`load_wavelets` / `load_multitaper` / `load_tfrs` read them back;
`make_and_get_sig_wavelet_differences` / `load_and_get_sig_wavelet_differences`
combine compute+significance in one call. `plot_mask_pages` renders the
significant-cluster masks per channel.

### Example-electrode spectrogram (Fig 2c)

`dcc_scripts/spec/plot_example_spectrogram_dcc.py` plots one channel's
baseline-rescaled spectrogram (`plot_channel_spectrogram` in
`wavelet_functions.py`), marking stimulus onset and the 70–150 Hz band. It only
reads two saved TFRs, so run it directly; it needs no sbatch:

```bash
conda activate ieeg
python dcc_scripts/spec/plot_example_spectrogram_dcc.py
```

- **Input:** `derivatives/spec/<SPEC_TYPE>/<SUBJECT_ID>/<condition>_rescaled-tfr.h5`
  from `make_wavelets_dcc.py`. The default is multitaper, `Stimulus_c` +
  `Stimulus_i` (all correct trials, averaged with equal weight). Multitaper is
  used because its linear 2 Hz bins resolve high gamma, whereas the wavelets have
  only ~6 log-spaced bins between 70 and 200 Hz. Wavelet TFRs for these
  conditions exist for all 24 subjects. Multitaper TFRs exist for D0094 (made
  2026-10-29) and D0057 (job 60599091, submitted 2026-10-30). To use another
  subject, make its multitaper TFRs first:

  ```bash
  cd dcc_scripts/spec
  sbatch --export=ALL,SUBJECT_ID=<sub>,CONDITION_LABEL=stimulus_congruency_conditions,SPEC_TYPE=multitaper \
      sbatch_make_wavelets_dcc.sh
  ```

  `SPEC_TYPE` defaults to `wavelet` when it isn't exported. The multitaper settings
  (10–198 Hz in 2 Hz steps, `n_cycles = f/2`, i.e. 0.5 s windows,
  `time_bandwidth = 10`, baseline −0.5–0 s) are set in `run_make_wavelets_dcc.py`.
- **Output:** `dcc_scripts/spec/figs/example_spectrogram_<sub>_<chan>_<conds>_<spec_type>_<tmin>to<tmax>s_vlim<v>dB.{png,pdf}`.
- **Parameters** (top of the script): `SUBJECT_ID`, `CHANNEL`,
  `CONDITION_NAMES`, `SPEC_TYPE`, `TIMES` (display window), `FREQ_RANGE`,
  `HG_BAND`, `VLIM`, `YSCALE`, `FIGSIZE`, `FONT_SIZE`.
- **Default electrode (since 2026-11-19):** D0133 LFAI9 (`ctx_lh_G_front_middle`),
  wavelet, `VLIM` ±2 dB. It was picked from the 130 task-significant
  `lpfc_no_insula` channels of the good set (D0130 has no wavelet TFRs) to match
  the lPFC power trace. Its wavelet 70–150 Hz response peaks at 0.53 s (the
  channels' mean trace peaks at 0.55 s), its baseline is quiet, and it has little
  0.1–0.3 s activity. Earlier choices: D0057 RAI7, the electrode from the original panel
  (`src/analysis/spec/multitaper_spec.ipynb`, cell 7), whose label is
  `Right-Cerebral-White-Matter`, so it isn't in the lPFC ROI; D0094 LFPM12
  (`ctx_lh_S_front_inf`), which had the largest mean 70–150 Hz response
  0.1–0.8 s after onset of the 418 lPFC channels across all subjects, but peaks
  early (~0.3 s), as does D0139A LIA15 (~0.2 s). The original panel's TFR (`multitaper/D0057/Stimulus_fixationCrossBase_0.2sec-tfr.h5`)
  no longer loads in the current MNE, so the panel is remade from the
  `Stimulus_c` / `Stimulus_i` multitaper TFRs.
- **Units:** rescaled TFRs are dB relative to baseline: `20·log10` of the ratio
  for wavelets, whose output is amplitude, and `10·log10` for multitaper, whose
  output is power. Before 2026-10-29 the multitaper branch also used `20·log10`,
  so multitaper `_rescaled` files written before then (D0057's
  `CorrectTrials/ErrorTrials_Response_Locked`) hold doubled dB values.

**Bridge to decoding:** the significant TFR masks produced here feed
`decoding.decode_on_sig_tfr_clusters` (§7).

---

## 6. Power traces (`power/`)

**Produces:** ROI-averaged **high-gamma power time traces** per condition, with
cluster-corrected significance between conditions, plus **within-electrode
windowed ANOVA** F-traces and interaction plots.

**Consumes:** the saved HG epochs, via `create_subjects_mne_objects_dict`.

**Key files:**
- `power/power_traces.py` — **facade only**; re-exports the three modules below so
  old imports keep working. New code should import from the specific module:
  - `power/evoked_builders.py` — per-subject/ROI/condition evoked construction,
    grand averages, subtraction pairs, `time_perm_cluster_between_two_evokeds`.
  - `power/windowed_anova.py` — `process_windowed_data_for_anova`,
    `create_windowed_anova_dataframe`,
    `run_within_electrode_windowed_anova_cluster_correction`, FDR helpers.
  - `power/plots.py` — `plot_power_trace_for_roi`, the 2-way / 16-condition
    interaction plots, `DEFAULT_PLOT_STYLE`.
- `power/roi_analysis.py` — an older per-subject stats entry (`main()` currently
  being refactored; not the primary path).
- **Runner:** `dcc_scripts/power/power_traces_dcc.py` (`main(args)`), configured
  by `run_power_traces_dcc.py`, launched via `submit_specific_conditions_power_traces_dcc.sh`.

### Function-call structure (`power_traces_dcc.py: main`)

```
main(args)
├── subjects_mne_objects = create_subjects_mne_objects_dict(subjects, epochs_root_file, conditions, ...)
├── electrode/ROI setup:
│   make_or_load_subjects_electrodes_to_ROIs_dict(...)
│   get_sig_chans_per_subject(...) + make_sig_electrodes_per_subject_and_roi_dict(...)
│   filter_electrode_lists_against_subjects_mne_objects(...)
│
├── evks_dict_elecs = make_multi_channel_evokeds_for_all_conditions_and_rois(subjects_mne_objects, ...)
│   └── make_evoked_electrode_lists_for_all_conditions_and_rois(...)
│       └── create_list_of_single_channel_evokeds_across_subjects_for_roi_and_condition(...)
│           ├── get_evoked_for_specific_subject_and_condition(...)
│           ├── extract_single_electrode_evokeds(...)
│           └── combine_single_channel_evokeds(...)     # → per-ROI grand-average evoked
│
├── windowed ANOVA (optional):
│   windowed_data = process_windowed_data_for_anova(subjects_mne_objects, conditions, rois, ...)
│   df = create_windowed_anova_dataframe(windowed_data, ...)
│   run_within_electrode_windowed_anova_cluster_correction(df, ...)   # per-electrode F-traces
│       └── _fit_anova_per_window_per_unit(...) + _shuffle_labels_within_electrode(...)
│   # (or perform_windowed_anova / apply_fdr_correction_to_windowed_results for the simpler design)
│
└── plotting:
    plot_power_traces_for_all_rois(evks_dict_elecs, rois, ...)
    └── plot_power_trace_for_roi(...)
        ├── time_perm_cluster_between_two_evokeds(...)   # significance between two conditions
        └── find_clusters(...)                           # contiguous significant spans
    # interaction variants:
    plot_2way_interaction_for_roi(...) / plot_16_conditions_with_interaction_clusters_for_roi(...)
    plot_anova_interaction_results(...)
```

`subtract_evoked_conditions` / `create_subtracted_evokeds_dict` build difference
waves (using `get_subtraction_pairs` from the registry). The saved F-trace `.npz`
files are plotted separately by `vis/power_traces_anova_f_traces_vis.py`.

The **within-electrode windowed ANOVA with cluster correction** run by this path
does double duty: it is also an electrode *definition* consumed by A1′ (§15) and
by the ANOVA-selector split (§21). A run directory is the one holding
`summary.csv` + `run_config.json`:
`dcc_scripts/power/figs/<EPOCHS_ROOT_FILE>/anova_within_electrode/<conditions_save_name>`.

A condition label with **one** condition, such as `stimulus_all_conditions`
(every stimulus trial, styled by the `'Stimulus'` entry of
`plotting_parameters`), has nothing to compare. `power_traces_dcc.main` then
sets `statistical_method = 'none'` and plots the trace with no test.

The paper's **Fig 3 panels** are not the figures this job writes. They are
redrawn from the windowed-ANOVA run's saved `*_evoked.npz` and
`*_interaction_cluster.npz` files by `dcc_scripts/vis/paper_panels.py` (§10).

**Run it:**
```bash
# from dcc_scripts/power on the cluster:
sh submit_specific_conditions_power_traces_dcc.sh
# (edit conditions in submit_*.sh and parameters in run_power_traces_dcc.py)
```

---

## 7. Decoding (`decoding/`)

**Produces:** time-resolved **decoding accuracy traces** (true vs. shuffle) with
cluster-based significance, **confusion matrices** (static and over time), and
context/cross-block comparisons and low-dimensional (PCA/UMAP) trajectories.

**Consumes:** the saved HG epochs → converted to `LabeledArray`, then
**bootstrapped** (each electrode randomly downsampled to the min trial count in
its ROI×condition; then downsampled again to the min across the two conditions
being compared).

> **Each electrode is downsampled *independently***, so a pseudotrial pairs one
> electrode's trial 17 with another's trial 4 — even for electrodes recorded
> simultaneously in one patient. Trial-level cross-electrode covariance is
> therefore not present in the decoder's input, which bounds what these accuracies
> can mean, and the per-condition minimum makes the effective n differ between
> conditions you might want to compare. Both are worked through in
> `analysis_plans.md` › Simplification plan §1.1–1.2, which argues against using this
> battery as the primary test of shared vs. independent mechanisms.

**Key files:** `decoding/decoding.py` used to hold the whole pipeline in one
~4.8k-line file. It is now a **125-line facade** that re-exports everything, so
every old `from src.analysis.decoding.decoding import ...` still works — but the
code now lives in focused modules, and that's where to make changes:

| Module | Holds |
|---|---|
| `decoder.py` | the **`Decoder`** class + its `cv_cm_*` methods |
| `data_prep.py` | balancing, `mixup2`, `flatten_features`, `sample_fold` |
| `accuracy_stats.py` | permutation / bootstrap / cluster stats on accuracies |
| `roi_confusion.py` | `get_confusion_matrices_for_rois_*` orchestration |
| `tfr_cluster.py` | sig-TFR masks + cluster decoding (the bridge from §5) |
| `context_comparison.py` | `run_context_comparison_analysis`, `plot_cross_block_overlay` |
| `plots/accuracies.py`, `plots/confusion.py`, `plots/trajectories.py`, `plots/style.py` | all plotting |
| `process_bootstrap.py` | the per-bootstrap unit of work (run in parallel) |
| `run_*.py` | orchestration helpers for aggregation, context comparisons, debug viz |

- **Runner:** `dcc_scripts/decoding/decoding_dcc.py` (`main(args)`), configured by
  `run_decoding_dcc.py`, launched via `submit_specific_conditions_decoding_dcc.sh`.

### The `Decoder` class (`decoding/decoder.py`)

`Decoder(PcaEstimateDecoder, MinimumNaNSplit)` — a cross-validated decoder that
handles NaN trials and PCA dimensionality reduction. Key methods:

- `cv_cm_jim(x_data, labels, ...)` — cross-validated confusion matrix (whole window).
- `cv_cm_jim_window_shuffle(x_data, labels, ...)` — sliding-window decoding with a
  shuffle distribution → the time-resolved accuracy traces.
- `_window_and_predict_minimal(...)` / `fit_predict(...)` — the per-fold inner loop.

Four optional arguments on `cv_cm_jim_window_shuffle` (all default to the
historical behaviour, so existing runs are unchanged):

| Argument | Effect |
|---|---|
| `labels_test` | score against a **different labelling of the same trials** — this is what makes A4's cross-decoding possible (§17) |
| `stratify_labels` | what the fold split is stratified on. Defaults to the train labels; pass the joint condition cell when cross-decoding so the test fold stays balanced on the label you *score* |
| `frac_train` | set the **train/test proportion** directly (`StratifiedShuffleSplit`) instead of the fixed `(n_splits-1)/n_splits` of `StratifiedKFold`. `n_splits` then counts random resamples per repeat |
| `temporal_generalization` | fit at each train window and predict at **every** test window → a `(n_train_windows, n_test_windows, …)` matrix (Fig 10). `n_windows` fits, `n_windows²` predictions |

### Function-call structure (`decoding_dcc.py: main`)

```
main(args)
├── subjects_mne_objects = create_subjects_mne_objects_dict(...)   # same HG epochs as power
├── electrode/ROI setup (same helpers as the power path)
├── condition_comparisons = get_comparisons(args.condition_label)  # from condition_registry
│
├── Parallel over bootstraps (joblib):
│   process_bootstrap(bootstrap_idx, subjects_mne_objects, args, rois, conditions, electrodes, ...)
│   ├── put_data_in_labeled_array_per_roi_subject(...)                       # → LabeledArray
│   ├── make_bootstrapped_roi_labeled_arrays_with_nan_trials_removed_...(...) # downsample/balance
│   └── get_confusion_matrices_for_rois_time_window_decoding_jim(...)
│       └── Decoder.cv_cm_jim_window_shuffle(...)   # per-window true + shuffle CMs
│
├── aggregate:
│   run_aggregate_and_plot_time_averaged_cms(time_averaged_cms_list, ...)
│   compute_accuracies(cm_true, cm_shuffle)
│   make_pooled_shuffle_distribution(...) + compute_pooled_bootstrap_statistics(...)
│
├── significance:
│   perform_time_perm_cluster_test_for_accuracies(...)
│   do_time_perm_cluster_comparing_two_true_bootstrap_accuracy_distributions(...)
│   cluster_perm_paired_ttest_by_duration(...) / run_two_one_tailed_tests_with_time_perm_cluster(...)
│
└── plot:
    plot_accuracies_nature_style(...) / plot_accuracies_with_multiple_sig_clusters(...)
    extract_pooled_cm_traces(...) → plot_cm_traces_nature_style(...)
    plot_static_pca_projection / plot_pca_over_time / plot_umap_3d_trajectory (optional)
```

**Special sub-paths inside decoding:**
- `run_context_comparison_analysis(...)` / `run_all_context_comparisons(...)` +
  `plot_cross_block_overlay(...)` — compare decoding across task blocks/contexts.
- `decode_on_sig_tfr_clusters(...)` + `compute_sig_tfr_masks_from_*` — decode using
  only the **significant time-frequency clusters** identified by the spec path
  (this is the bridge from §5 into decoding).
- **A4 cross-decoding** (§17) and the **disjoint def/decode splits** (§21) both
  run on this same stack.

**Run it:**
```bash
# from dcc_scripts/decoding on the cluster:
sh submit_specific_conditions_decoding_dcc.sh
# (edit conditions in submit_*.sh and parameters in run_decoding_dcc.py)
```

The run-and-read walkthrough — electrode options, every knob, every output, and
how to read the figures — is [`decoding.md`](decoding.md).

**Redrawing from a results file.** `decoding/plots/replot.py` redraws a finished
run from its `*_MASTER_RESULTS_*.pkl` file without decoding again.
`context_comparison_panel(master, roi)` returns what one context-comparison
panel draws (the two blocks' accuracies, the pooled shuffle, the contrast bar
and each block's bar against chance, plus colours and line styles) as keyword
arguments for `plot_accuracies_with_multiple_sig_clusters`. Both
`replot_master_results` and the paper's Fig 4 panels (§10) are built on it.
Recent changes to the plotting function:

- `ax=` draws into an existing axes and returns it, with no `tight_layout` and
  no saving, so a fixed panel geometry survives.
- `legend_loc='right'` puts the trace legend outside the axes.
- `sig_legend_loc='rows'` writes each significance row's label beside the row
  instead of in a key.

`replot_master_results` draws its context-comparison panels with both legend
options, and its default `ylim` is now `(0.3, 1.0)`.

> **Unit of analysis** matters here (`folds_as_samples` vs `repeats_as_samples`
> vs bootstrap): it determines how accuracies are summed/averaged and how error
> bars and stats are computed. See the "Decoding" section of the repo-root
> `README.md`.

---

## 8. PAC / connectivity (`pac/`)

**Produces:** ROI–ROI **theta-band coherence over time windows** with a
permutation test + Benjamini–Hochberg FDR correction, plus envelope-correlation
analyses and timeline plots.

**Consumes:** bipolar-referenced epochs (built by
`preproc/save_bipolar_derivatives.py`), loaded via `load_epochs`.

**Key files:**
- `pac/theta_connect.py` — the main coherence entry point (`if __name__ == '__main__'`).
- `pac/env_correlation.py` — amplitude-envelope correlations.
- `pac/sig_test.py`, `theta_connect_plot.py`, `env_plot.py`, `plot_timeline.py`,
  `get_channels_detail.py` — significance and plotting.

### Function-call structure (`theta_connect.py: __main__`)

```
__main__(argparse: --bids_root --subjects --roi_json --part --condition --tmin --tmax ...)
├── windows = make_windows(tstart, tend, stepsize)             # contiguous time windows
├── epoch_dicts, df = load_epochs(subjects, bids_root, condition, epoch_suffix='full-epo')
└── for each subject:
    find_roi_names(part, subj, roi_json, epochs_ch_names)      # ROI → bipolar channels
    compute_alltrial_coherence_and_permutation(epochs, chs, freqs, n_cycles, method='coh', ...)
    └── spectral_connectivity_epochs(...) + permutation loop
        └── _bh_fdr(pvals, alpha)                              # FDR correction
```

**Run it:**
```bash
python src/analysis/pac/theta_connect.py \
  --bids_root <BIDS> --subjects D0057 D0059 --roi_json <roi.json> \
  --part dlpfc acc --condition stimulus_c --tmin -1 --tmax 1.5 --stepsize 0.5 \
  --fmin 3 --fmax 8 --method coh --mode cwt
```

---

## 9. Behavioral / mixed-effects stats (`stats/`)

**Produces:** behavioral statistical models — e.g. post-error slowing via a
linear mixed-effects model.

**Consumes:** behavioral CSVs (`combinedData.csv`, produced by
`preproc/makeRawBehavioralData.py`).

**Key files:**
- `stats/erin_linear_mixed_effects_model.py` — `PostErrorRT ~ PreviousErrorType *
  thisTrialCongruency * thisTrialSwitchType + IncongruentProportion +
  SwitchProportion + (1 | Subject)` via `statsmodels` mixed LM.
- `post_error_slowing_analysis.py` (repo root) — related behavioral analysis.

The behavioral model is a standalone script. The rest of `stats/` — the
`stability_flexibility_*` modules — is the battery in Part III, and that is the
one part of `stats/` with a real cluster pipeline behind it.

---

## 10. Visualization (`vis/`)

Cross-path plotting and anatomy figures:

- `vis/brain_figure_glasser_separate_svgs_lateral_medial_view_less_bold.py` —
  renders ROI-highlighted brain surfaces (Glasser/HCP-MMP1 atlas) as SVGs via MNE
  + PyVista.
- `vis/jim_mri.py` — MRI/anatomy figures; `plot_on_average` is the shared
  electrodes-on-fsaverage renderer that both `dcc_scripts/vis/plot_sig_electrodes_dcc.py`
  and A3's brain maps (§16) call.
- `vis/power_traces_anova_f_traces_vis.py` — plots the F-trace `.npz` files saved
  by the power path's windowed ANOVA.

### Paper figures: shared style and redrawing

Each paper figure is redrawn from saved outputs by a plotting-only function, so
changing its look never means rerunning an analysis. How to change each figure,
with the redraw commands, is in [`figure_editing_guide.md`](figure_editing_guide.md).
The pieces the figures share:

- **Block colours.** `config/plotting_parameters.PROPORTION_COLORS` holds one
  colour-blind-safe palette (Wong 2011) for every figure, with light for 25 %
  blocks and dark for 75 % blocks. Incongruent proportion is orange (`#E69F00`)
  and vermillion (`#D55E00`); switch proportion is sky blue (`#56B4E9`) and blue
  (`#0072B2`). `condition_registry.py` (the decoding colours), the A6 scatter
  and the paper panels all read it, so a colour changes in one place.
- **Panel geometry.** `utils/panel_layout.py`:
  `save_panel_variants(draw, stem)` calls `draw(ax)` on an axes placed at fixed
  millimetre margins (`PANEL_MM`, an 89 mm-wide Nature column). It saves the
  whole canvas in four variants: full, `_noxlabel`, `_noylabel` and
  `_nolabels`. Each variant is written as PNG, PDF (text editable) and
  450-dpi LZW TIFF. Every panel's axes therefore land in the same place, and a
  label-less variant stacks exactly on the full one in Illustrator. The
  function also warns when content runs off the canvas.
- **Font.** `decoding/plots/style.py` falls back to Nimbus Sans, the Helvetica
  clone installed on the cluster, because Arial is not installed there.

**`dcc_scripts/vis/paper_panels.py`** draws the Fig 3 power-trace panels and the
Fig 4 decoding panels at one size and style. All panels share the x range
−1 to 1.5 s, and panels within one figure share the y range.

- **Fig 3** comes from the windowed-ANOVA runs' per-electrode cell means. By
  default (the paper's version) each term comes from its own pooled 2 × 2 run.
  The traces are shown as mean ± SEM across electrodes, with the term's
  cluster-corrected interaction bar. `--power-design three_way` or `four_way`
  draws from the block-balanced or 16-cell runs instead, and writes to
  `paper_panels_<design>/`. The three designs compared:
  [`analysis_plans.md` › Power-trace ANOVA design](analysis_plans.md#power-trace-anova-design-two-way-three-way-or-four-way-2026-11-10). Each term also gets a `_difference`
  panel showing i − c or s − r per block.
- **Fig 4** and its cross-effect supplement come from the decoding results files
  via `context_comparison_panel`, plus a 25 % − 75 % accuracy-difference panel.

Which runs it reads is set at the top of the script: the ROI (`ROI`,
`lpfc_no_insula` since 2026-11-20) and the decoding job ids per (baseline,
subject set) (`DECODING_JOBS`, the 2026-11-19 runs). `--baseline` picks the
epochs (default `$BASELINE`, else fixed). Every number it used is written to
`paper_panels_config.json` beside the panels:

```bash
python dcc_scripts/vis/paper_panels.py --baseline fixed    # → dcc_scripts/vis/paper_panels_lpfc_no_insula_fixed/
python dcc_scripts/vis/paper_panels.py --baseline random   # → dcc_scripts/vis/paper_panels_lpfc_no_insula_random/
```

The older `paper_panels/`, `paper_panels_three_way/` and `paper_panels_four_way/`
folders are the all-lPFC panels from the 10-29 runs (random baseline).

**Brain figures (`plot_sig_electrodes_dcc.py`).** `run_plot_sig_electrodes_dcc.py`
now renders `HEMI = "split"` at `BRAIN_PANEL_PX = 1600` pixels per hemisphere.
`save_brain_image` then pulls the two hemispheres together
(`image_utils.tighten_panels`) and writes a 450-dpi TIFF beside every PNG. The
standalone colour legends get a TIFF too. At 1600 px the split figure is about
2200 px wide, or 125 mm at 450 dpi; about 2350 px per panel fills a 183 mm
double column. The Fig 2 electrode-set colours are in `condition_plot_specs.py`.

**Subspace figures.** `dcc_scripts/subspace/subspace_figures.py` holds every
coding-axes figure (`plot_coding_axes` moved there from `coding_axes_dcc.py`),
with one style block at the top. To redraw a finished run with the current
code, run `redraw_figures.py --run-dir <run> [--out-dir DIR]`. Since
2026-11-09, `coding_axes.compare_coding_axes` also saves the bootstrap CIs of
the cross and ceiling cosines (`cross_lo/_hi`, `ceiling_lo/_hi`), which are the
cosine figure's error bands. `add_cosine_cis.py --run-dir <run>` adds them to
an older run. It first checks that every existing column reproduces, and
refuses to write if one does not.

---

## 11. Quick reference

| Path | Source dir | Cluster launcher | Input (epoched data) | Core function(s) | Output |
|------|-----------|------------------|----------------------|------------------|--------|
| **Preproc** (§4) | `preproc/` | `make_epoched_data.py` | cleaned raw (`derivatives/clean`) | `make_epoched_data.main` | saved HG epochs `.fif` |
| **Spectral / Wavelets** (§5) | `spec/` | `dcc_scripts/spec/make_wavelets_dcc.py`, `get_sig_tfr_differences_dcc.py` | cleaned raw, re-epoched | `make_subjects_tfr_objects` → `get_uncorrected_wavelets` | TFRs + sig masks |
| **Power traces** (§6) | `power/` (`evoked_builders`, `windowed_anova`, `plots`) | `power_traces_dcc.py` | saved HG epochs | `make_multi_channel_evokeds_for_all_conditions_and_rois` → `plot_power_traces_for_all_rois` | ROI power traces + ANOVA |
| **Decoding** (§7) | `decoding/` (`decoder`, `data_prep`, `accuracy_stats`, `plots/`) | `decoding_dcc.py` | saved HG epochs → LabeledArray | `process_bootstrap` → `Decoder.cv_cm_jim_window_shuffle` | accuracy traces + CMs |
| **PAC / Connectivity** (§8) | `pac/` | `theta_connect.py` | bipolar derivatives | `compute_alltrial_coherence_and_permutation` | ROI–ROI coherence |
| **Behavioral stats** (§9) | `stats/` | (script) | behavioral CSV | mixed LM | statistical models |
| **Stability/flexibility A1–A6** (Part III) | `stats/`, `decoding/` | `dcc_scripts/stats/*`, `dcc_scripts/decoding/*cross_decoding*` | long-format single-trial HG | `per_electrode_anova_labels`, `cmh_conjunction`, `roi_group_enrichment_test`, `cross_decode`, `jackknife_onset_difference`, brain–behavior | segregation / anatomy / code / timing / behavior verdicts |
| **A7 self-check** (§20) | `docs/learning_assignments/segregation_bootstrap/` | `pytest` | A1 labels + sensitivities | `bootstrap_conjunction_or`, `segregation_verdict` | OR CI + reconciled verdict |
| **Def/decode trial split** (§21) | `decoding/trial_splitting.py` | `submit_decoding_with_electrode_definition_split_dcc.sh` | saved HG epochs | `apply_electrode_definition_split` | non-circular decoding accuracies |
| **ANOVA electrode sets** (§21) | `decoding/anova_electrode_selection.py` | `submit_decoding_with_anova_electrode_selection_dcc.sh` | saved HG epochs | `select_electrodes_by_windowed_anova` → `combine_electrode_sets` | per-set (LWPC-only / LWPS-only / overlap / union) decoding accuracies |

### Where to make common changes

- **Add a condition / comparison** → `config/condition_registry.py` (+ the raw
  events in `config/experiment_conditions.py`).
- **Change ROI definitions** → `config/rois.py`.
- **Change how epochs are built / rescaled** → `preproc/make_epoched_data.py`.
- **Change how epochs are loaded into a path** → `utils/general_utils.py`
  (`load_mne_objects` / `create_subjects_mne_objects_dict` / `get_good_data`).
- **Change decoding balancing/bootstrapping** → `utils/labeled_array_utils.py`.
- **Change the `Decoder` itself** → `decoding/decoder.py` (not `decoding.py`,
  which is now only a re-export facade).
- **Change accuracy stats / cluster tests** → `decoding/accuracy_stats.py`.
- **Change a power-path plot** → `power/plots.py`; the windowed ANOVA →
  `power/windowed_anova.py`.
- **Change how stability/flexibility electrodes are defined** →
  `stats/stability_flexibility_segregation.py` (`per_electrode_anova_labels`).
- **Change which participants a run uses** → `SUBJECT_SET=<name>` at submission,
  or add a set to `config/subjects.py` (but see the pinned entry points in §3).
- **Change the block colours in every figure** →
  `config/plotting_parameters.PROPORTION_COLORS`.
- **Change a paper figure's look** → [`figure_editing_guide.md`](figure_editing_guide.md);
  for the panel size and margins, `utils/panel_layout.PANEL_MM` (§10).

### Tests

Path-level tests live under `tests/analysis/`:

| File | Covers |
|---|---|
| `decoding/test_decoding.py` | the decoding stack |
| `decoding/test_trial_splitting.py` | the disjoint split (§21) — 16 tests |
| `decoding/test_anova_electrode_selection.py` | trial-id split across condition sets, ANOVA-set algebra (§21) — 23 tests |
| `decoding/test_anova_electrode_selection_integration.py` | the real ANOVA selector on planted synthetic effects (marked `slow`) |
| `decoding/test_cross_decoding_circularity.py` | A4's double-dipping guard |
| `decoding/test_cross_decoding_electrode_groups.py` | A4's electrode groups incl. the unselected reference group (§17.1) |
| `decoding/test_cross_decoding_condition_scheme.py` | A4's contrast/block definitions derived from the condition cells, and the real branch end to end (§17.2) |
| `stats/test_stability_flexibility_anova_labels.py` | A1's four-interaction definition |
| `stats/test_cmh_uninformative_strata.py` | the CMH empty-marginal fix (§14.5) |
| `stats/test_stability_flexibility_timing.py` | A5, incl. the amplitude-invariance guard |
| `stats/test_stability_flexibility_brain_behavior.py` | A6 levels 2–3, and the blockType → proportion map pinned against the task code and `combinedData.csv` |
| `stats/test_participant_brain_behavior.py` | A6 level 1: per-participant scores, the RT adjustment, shared-split reliability (§19) |
| `stats/test_assemble_long_df.py` | the long table's `trial` / `rt` / `acc` columns |
| `stats/test_coding_axes.py`, `test_coding_subspaces.py`, `test_coding_trajectories.py` | coding axes (incl. the cross/ceiling CIs bracketing their estimates), the subspace test, the trajectories, and that the job writes every figure |
| `stats/test_section19_anatomy.py` | N4 §19 and the combined Figure 5, incl. `fig5_height_scatter` and `fig5_scatter.py` redrawing from the saved points |
| `decoding/test_decoding_figures.py` | the decoding figures and replotting from results files |
| `config/test_subjects.py` | the participant sets and `resolve_subject_set` |
| `utils/test_image_utils.py` | `trim_whitespace`, `tighten_panels` |
| `utils/test_labeled_array_utils.py`, `utils/test_general_utils.py` | shared plumbing |
| `preproc/test_time_perm_cluster.py` | cluster permutation |

Run with `pytest` (see `pytest.ini`). The A7 grader lives outside this tree, at
`docs/learning_assignments/segregation_bootstrap/test_a7_segregation_verdict.py`.

---

# Part III — Stability vs. Flexibility (A1–A7)

## 12. The question, the figure plan, and the statistical principles

**The question.** Do **stability** (LWPC / proactive control) and **flexibility**
(LWPS / reactive control) rely on **shared** or **distinct** iEEG substrates?
Concretely: are there *distinct subpopulations* supporting one process but not the
other, or only *shared populations* carrying both — and if shared, is it the same
*code*, at the same *sites*, arising at the same *time*?

Two constructs, each a **two-way interaction** on single-trial high-gamma (HG):

- **LWPC (stability)** = `congruency × incongruent_proportion` — the congruency
  effect is *modulated* by incongruent-proportion. **In behavior the congruency
  effect shrinks in high-incongruent-proportion blocks** (the classic proactive-
  control adjustment). In the neural signal the *direction* of this modulation is
  not known a priori and can differ across populations, so the code treats an
  electrode as LWPC-selective whenever it carries the interaction — larger *or*
  smaller congruency effect in high-incongruent blocks — and never assumes a sign.
- **LWPS (flexibility)** = `switchType × switch_proportion` — the switch effect is
  *modulated* by switch-proportion. **In behavior the switch cost shrinks in high-
  switch-proportion blocks.** As with LWPC, the neural modulation direction is not
  assumed: an electrode is LWPS-selective if it carries the interaction in either
  direction.

**Sign convention (one orientation, everywhere).** Both interactions are scored
**LOW-proportion minus HIGH-proportion**:

```
LWPC = (i − c | 25% incongruent) − (i − c | 75% incongruent)
LWPS = (s − r | 25% switch)      − (s − r | 75% switch)
```

so a **positive** value means the condition effect **shrinks** in the
high-proportion block — the direction behavior shows, on both the neural scores
(`stability_flexibility_segregation`, one definition point: which proportion level
is `pos` in `_CONTRAST_PRESETS`) and the behavioral d-o-d
(`stability_flexibility_brain_behavior`, plus the trial-level `w(t)` weights in
§A6). `tests/analysis/stats/test_effect_sign_conventions.py` pins both sides.

This is a naming convention, not a hypothesis. The electrode labels come from an
unsigned *F*, every test on the scores is two-sided, and
`stability_flexibility_timing` orients each waveform by its own dominant
deflection — so nothing assumes the neural effect runs the behavioral way. Two
quantities are deliberately **not** on this convention, and say so where they are
defined: `windowed_anova._signed_contrast_per_window` (alphabetical level order,
which for congruency × incongruentProportion works out to high − low; it is used
for sign-splitting clusters and colouring pos/neg bars, neither of which depends
on the absolute orientation), and the cross-decoding `block_difference` (high −
low on decoding *accuracy*, not a condition effect).

"Shared vs distinct" is **three questions, not one**, and the answer can differ at
each level:

1. **Anatomical / electrode overlap** — are the same *sites* selective for both? → A2 (§14), A3 (§16)
2. **Single-channel tuning** — does the same channel carry both signals? → A2's continuous correlation (§14)
3. **Representational format** — is it the same *code*? → A4 (§17)

**The battery's original figure sequence** (2026-08). It is superseded and
kept because the A1–A7 sections refer to it. The paper's current figures (F1–F4,
2026-11-10) and where each one is made are in [`paper_draft.md`](paper_draft.md)
§1. Of this battery, the paper keeps the continuous scores behind the F4a
scatter (§16 and `n4_continuous_anatomy.md`).

| Fig | Content | Role | Where |
|---|---|---|---|
| 1 | Behavior: LWPC + LWPS effects, **no behavioral cross-effects** | the puzzle | motivation |
| 2 | Time–frequency: congruency (inc−con), switch cost (switch−repeat) | signal validation | §5 |
| 3 | High-gamma rises after stimulus onset | signal validation | §6 |
| 4 | HG power traces: LWPC & LWPS within-trial; **pre-trial cross-effects** | effects + tonic/baseline issue | §6, §17 |
| 5 | 2×2 conjunction (electrode counts) + stats | same sites selective for both? | §14 |
| 6 | Onset latency (jackknife, 50%-of-peak) | does one precede the other? | §18 |
| 7 | Segregation: conjunction **+ continuous effect-size correlation** | core anatomical answer | §14 |
| 8 | Orthogonal power traces (define on LWPC → LWPS trace, vice versa) | cross-contrast confirmation | §14 |
| 9 | Within-block decoding (the 2×2), incl. neural cross-effects | readable info + dissociation | §17 |
| 10 | Cross-decoding (label transfer) + temporal-generalization matrices | shared code vs co-located | §17 |

**The headline dissociation.** Fig 1 shows *no behavioral crossover*, yet Fig 9
shows *neural* cross-effects (congruency decoding differs by switch-proportion
block, and vice versa). This **behavior-independent / neural-interacting**
pattern is a result, not a nuisance — *provided* it survives the decoding
confounds in principle 8 below. Treat the *behavioral* cross-interactions as
specificity controls (they should be null); treat the *neural* cross-effects as a
finding to confound-proof.

> **Two-way, three-way or four-way ANOVA?** *(Revised 2026-11-10.)* The F3a
> power traces use one pooled two-way ANOVA per term. The block-balanced
> three-ways and a full four-way (`stimulus_experiment_conditions`, 16 cells,
> matching the behavioral ANOVA) were also run. LWPC and LWPS hold in all
> three; the cross terms differ. The
> two-way terms of interest are the same in every design. What changes is how
> each one weights the factors it leaves out, and in the three-way, half of
> any congruency × switch-type interaction shows up in both cross terms. The
> reasoning and the math are in
> [`analysis_plans.md` › Power-trace ANOVA design](analysis_plans.md#power-trace-anova-design-two-way-three-way-or-four-way-2026-11-10).
> The earlier reason for avoiding the four-way, that its high-order terms are
> uninterpretable and underpowered, does not hold: those terms need not be
> interpreted. The real cost is smaller cells. The two *cross* interactions
> are still specificity controls in univariate HG and electrode-definition
> groups for the decoding double-dip bookkeeping (§14.1).

> **Frequency scope.** Constructs are defined on HG (proxy for local activity).
> Conflict (theta) and switching (beta) have low-frequency signatures; HG is
> primary, and the conjunction/decoding are re-run in low bands as a robustness
> check.

### 12.1 Cross-cutting statistical principles (read before any result is "real")

These are the difference between a real result and an artifact. Every assignment
below has acceptance criteria that are just these made concrete.

1. **Double-dipping / selection bias.** Defining electrodes on contrast A and then
   reporting A's effect (or A's decoding) in that group is circular. The clean
   direction is **cross-contrast**: define on LWPC, test LWPS (and vice versa).
   Anything reported *on the selection contrast* must come from **held-out
   trials** (disjoint half; `_stratified_half_split`) or be labeled
   descriptive-only. §14.1 turns this principle into the concrete "ignore the
   diagonal decode cell" rule; §21 is the trial-level version.
2. **Disjoint trial halves.** Even the cross-contrast test couples through shared
   trial noise (LWPC and LWPS are estimated from the same trials). Estimate the
   selection and test contrasts on disjoint halves.
3. **Power matching.** LWPC and LWPS almost certainly differ in effect size, so
   the stronger recruits more electrodes at fixed α. Report counts/effects **as a
   function of threshold**, not one α snapshot (§14's sweep).
4. **Multiple comparisons.** FDR (Benjamini–Hochberg) across electrodes for the
   per-electrode selection tests.
5. **Coverage bias.** iEEG coverage is clinically determined. Any anatomical claim
   must be conditioned on coverage (§16), or it reflects *where electrodes are*.
6. **Latency–amplitude confound.** A larger effect crosses any onset threshold
   sooner. Any "X earlier than Y" claim must guard against X simply being bigger
   (§18, 50%-of-peak).
7. **Tonic / pre-trial baseline.** List-wide manipulations induce a *sustained*
   block-level state present **before** stimulus onset. Pre-trial "cross-effects"
   (Fig 4) may be genuine tonic proactive-control signals — but they poison any
   baseline correction spanning them. Use a baseline that predates the block
   context, report the pre-trial effect, and separate tonic (sustained) from
   phasic (evoked). This is a result about proactive control, not a cleanup step.
8. **Decoding confounds.** Blocks differ in difficulty and RT, so a classifier can
   exploit RT-correlated power or a univariate mean offset instead of a control
   code. Before interpreting any decode — especially the neural cross-effects —
   match trial counts, regress/match RT, and confirm survival of per-condition
   mean removal.

---

## 13. What every job in the battery shares

**The map.** Six analyses, each with a production module, a tutorial notebook,
and a DCC launcher, plus one self-check:

| # | What it answers | Module | Tutorial notebook | Section |
|---|---|---|---|---|
| **A1** | Which electrodes are stability-(S) and/or flexibility-(F) selective? | `stats/stability_flexibility_segregation.py` | `stats/stability_flexibility_segregation_tutorial.ipynb` | §14 |
| **A2** | Do S and F co-occur on the same electrodes more/less than chance? | same | same | §14 |
| **A1′** | The same conjunction on **`power_traces`** cluster-corrected electrodes | `stats/power_traces_conjunction.py` | — | §15 |
| **A3** | Are the distinct subpopulations in different **places** (conditioned on coverage)? | `stats/stability_flexibility_anatomy.py` | `stats/stability_flexibility_anatomy_tutorial.ipynb` | §16 |
| **A4** | One **shared code** or two **orthogonal codes** on the `both` electrodes? | `decoding/cross_decoding.py` | `decoding/cross_decoding_tutorial.ipynb` | §17 |
| **A5** | Does stability information arise **earlier** than flexibility? | `stats/stability_flexibility_timing.py` | `stats/stability_flexibility_a5_a6_tutorial.ipynb` | §18 |
| **A6** | Does the neural selectivity predict the **behavioral** control adjustment? | `stats/stability_flexibility_brain_behavior.py` | same as A5 | §19 |
| **A7** | *(self-check)* Do the continuous and categorical layers **agree**? | `docs/learning_assignments/segregation_bootstrap/` | — | §20 |

### 13.1 The one table everything consumes

Every module in the battery consumes a **long single-trial table** assembled from
the saved HG epochs (§4) — nothing else:

```
subject | electrode (= subject-channel) | hg | congruency | switchType | incongruent_proportion | switch_proportion
```

For each subject, `load_epochs_per_subject` returns one
accuracy-filtered `HG_ev1_power_rescaled` Epochs object (high-gamma power; amplitude up to 2026-11-24). The job window-averages HG
over `[WINDOW_TMIN, WINDOW_TMAX]` seconds and reads the per-trial `congruency`
(`c`/`i`) and `task_sequence` (`s`/`r`, first-of-block `n` dropped) from the
epochs metadata, plus the block proportions `incongruent_proportion` and
`switch_proportion`.

With `EFFECT_MEASURE=cluster` the `hg` column instead holds each trial's HG
**time course** over the window (not the window mean), so each contrast can be
scored by a time-resolved statistic rather than a difference of means. A4 and A5
always use this mode.

Because that table is the only input, **every module runs end to end on synthetic
ground truth with no data on disk** — which is what makes the dry runs below
possible. See `walkthroughs/stability_flexibility_battery.md` › Data flow walk-through for the table printed at
every hand-off.

### 13.2 The two knobs shared across the segregation module

| Knob | Values | Effect |
|---|---|---|
| `contrast_mode` | `'condition'` (default) / `'proportion'` | Define stability/flexibility by the **trial condition** (congruency, switchType) or by the **LWPC/LWPS interactions** (congruency×`incongruent_proportion`, switchType×`switch_proportion`). **The battery uses `'proportion'`** — see §14.1 for why. |
| `effect_measure` | `'cohens_d'` (default) / `'cluster'` / `'peak_t'` | Score each contrast as a standardized mean difference on window-mean HG; as a signed supra-threshold *t* mass over the window (time-resolved `hg`); or as the signed per-bin *t* at the instant of maximal \|t\| — amplitude only, invariant to how long the effect lasts. `peak_t` is the robustness complement to `cluster`, which conflates amplitude with duration and is mildly trial-count sensitive. **Prefer `'cluster'`** — see §14.2. |
| `fdr_correction` / `FDR_CORRECTION` | `'fdr_bh'` (default) / `'none'` | Binary electrode labels use Benjamini-Hochberg FDR across electrodes by default. `none` leaves the `q_*` columns equal to raw `p_*` values and flags electrodes at raw `p < alpha`; use this for exploratory threshold-sensitivity runs, not as the primary corrected count. |

They are independent — any combination is valid, and the defaults preserve the
primary corrected analysis. Results are written under contrast/effect/correction
sub-folders where the launcher exposes those knobs, so runs don't collide.

### 13.3 The shape of every DCC job

Each analysis has the same four files in its `dcc_scripts/` directory, named for
the analysis (`<job>` below):

| File | Role |
|---|---|
| `<job>_dcc.py` | Core: assembles the long table, runs the analysis, writes results + figures + `summary.txt`. Exposes `main(args)`. |
| `run_<job>_dcc.py` | Entrypoint: sets parameters (most overridable via env vars) and calls `main`. |
| `sbatch_<job>_dcc.sh` | SLURM wrapper (`conda activate ieeg` → run the entrypoint). |
| `submit_<job>_dcc.sh` | Sets `EPOCHS_ROOT_FILE`/window/etc. and `sbatch`-submits the job. |

Only the exceptions are called out per analysis (A3's sbatch wraps the entrypoint
in `xvfb-run` so the brain render has a display).

**Always dry-run first.** Every launcher takes `DATA_SOURCE=synthetic`, which
validates the whole path in seconds against planted ground truth and loads no
data. Most also have a **falsification** run — plant the opposite ground truth
and check that the reported verdict flips. Run both before pointing
`EPOCHS_ROOT_FILE` at real data. Every module is also directly runnable
(`python src/analysis/stats/<module>.py`) as a synthetic smoke test with no
cluster environment.

You can run any entrypoint directly (login/compute node, no SLURM) for a fast
local check:

```bash
DATA_SOURCE=synthetic N_SPLITS=40 N_PERM_CORR=1000 N_PERM_LABEL=300 \
    python run_stability_flexibility_segregation_dcc.py
```

---

## 14. A1/A2 — electrode definition, conjunction, and the segregation verdict

A1 and A2 share a module (`stats/stability_flexibility_segregation.py`), a
launcher, and an output directory, so they are documented together: **A1 labels
each electrode, A2 asks whether those labels overlap more or less than chance.**

> **To understand the code line by line**, read
> [`walkthroughs/segregation_walkthrough.md`](walkthroughs/segregation_walkthrough.md) next to its notebook
> `src/analysis/stats/stability_flexibility_segregation_tutorial.ipynb`, which
> runs every function's body one statement at a time on a planted demo electrode
> and checks each step against the library. This section is the *why* and the
> *how to run*.

### 14.1 A1 — the four interaction groups

> **Goal.** Label each electrode by which of the **four two-way interactions** it
> is selective for, so both the conjunction (§14.3) and the non-circular decoding
> (§17) can consume co-registered labels.

**Why interactions, not main effects.** An earlier framing selected electrodes on
the **main effects** — congruency (i vs c) and switchType (s vs r), i.e.
`contrast_mode='condition'`. That is the wrong selector for this paper: a
congruency *main effect* means "this electrode responds to conflict," not "this
electrode implements the *list-wide adjustment*." The constructs of interest
**are the interactions** — the congruency effect *changing with
incongruent-proportion* (LWPC) and the switch effect *changing with
switch-proportion* (LWPS). So selection uses `contrast_mode='proportion'`, and the
selected quantity is a balanced 2×2 **difference-of-differences**, not a two-group
mean difference.

**The interaction is two-sided, by design.** Selection asks *"is this electrode's
condition effect modulated by the block proportion?"*, not *"is it modulated in
direction X?"*. Behaviorally the modulation is a *shrinking* one, but no neural
population is required to mirror that sign — a site could plausibly show a larger
congruency effect under high incongruent-proportion and still be implementing
list-wide control. Fixing a direction would silently discard half the candidate
electrodes on an assumption the data have not been asked to support, so the flags
are set on the two-sided q-value alone. The signed direction is still computed and
stored per electrode (`<g>_sign`) so it can be **reported** — e.g. "of N LWPC
electrodes, k showed a larger and N−k a smaller congruency effect in
mostly-incongruent blocks" — which is a result worth describing, not a filter.

**The four groups.** Each is named **`{condition}P{modulator}`**:

| Flag | Interaction | Meaning |
|---|---|---|
| `CPC` | **C**ongruency × **P**roportion-**C**ongruent (incongruent_proportion) | **LWPC** (stability), aliased `S` |
| `SPS` | **S**witch-type × **P**roportion-**S**witch (switch_proportion) | **LWPS** (flexibility), aliased `F` |
| `CPS` | **C**ongruency × **P**roportion-**S**witch | cross (a *flexibility* manipulation moving a *stability* readout) |
| `SPC` | **S**witch-type × **P**roportion-**C**ongruent | cross (a *stability* manipulation moving a *flexibility* readout) |

For each electrode, `per_electrode_anova_labels` fits **all four** two-way
**Type III** (sum-coded) ANOVAs and FDR-corrects each interaction's p-values
across electrodes to set a binary flag. Sum coding keeps the model well posed
over the deliberately unequal (~75/25) proportion cells, and Type III makes the
interaction row orthogonal to both main effects, so a pure congruency or switch
main effect cannot inflate it.

> **Naming.** These replace the earlier `S`/`F`/`CS`/`SI` labels. The code keeps
> `S` = `CPC` and `F` = `SPS` as backward-compatible aliases (plus the old
> `p_cong`/`q_cong`/`F_cong`/`s_sign` and `p_switch`/… columns) so the
> conjunction/anatomy/brain-behavior stack is untouched. "Proportion-congruent"
> is the classic LWPC term; the modulator column in the data is
> `incongruent_proportion`.

**Why the two cross interactions are *defined groups*, not just report-only
p-values.** In univariate HG they are expected to be near-null — that is their
long-standing role as *specificity controls*. But A4 (§17) decodes a **2×2 of
{contrast} × {block modulator}**, and each of those four decode cells is the
multivariate readout analogue of exactly one of these four interactions:

| Decode cell (what × split-by) | Readout analog of |
|---|---|
| congruency × inc-prop | `CPC` (LWPC) |
| switchType × switch-prop | `SPS` (LWPS) |
| congruency × switch-prop | `CPS` |
| switchType × inc-prop | `SPC` |

**The rule (principle 1's "ignore the diagonal").** When a decode cell is
restricted to the electrode set that *the same interaction* defined, its accuracy
is guaranteed to be inflated — the electrodes were chosen for having that very
difference-of-differences. **Ignore that result.** Keep only the **off-diagonal**
cells: define on one interaction, decode a *different* cell. Each defined group
therefore yields **three** usable (non-circular) decode cells and **one** ignored
(circular) one. To keep the diagonal cell instead of skipping it, define the
electrodes on a disjoint set of trials (§21) — cross-validation alone does **not**
fix it, because the selection happened before the CV split, on every trial.

The diagonal map lives in code as a single table, so nothing hand-tracks it
(`src/analysis/decoding/cross_decoding.py`):

```python
DEFINITION_DECODE_DIAGONAL = {
    "CPC": ("congruency", "incongruent_proportion"),   # congruency x proportion-congruent (LWPC)
    "SPS": ("switchType", "switch_proportion"),         # switchType x switch-proportion (LWPS)
    "CPS": ("congruency", "switch_proportion"),         # congruency x switch-proportion (cross)
    "SPC": ("switchType", "incongruent_proportion"),    # switchType x proportion-congruent (cross)
}
```

Pass `include_cross_controls=False` for the two-group version.

<details>
<summary><b>▸ Line-by-line: the diagonal predicates, and why they are written this way</b></summary>

- **What each row of `DEFINITION_DECODE_DIAGONAL` is.** `flag -> (decode_contrast,
  block_modulator)`. The value is the *one* within-block decode cell that would
  double-dip on electrodes selected by that flag's interaction.
- **Why a dict keyed by the flag** rather than hard-coding the skip inside the
  decode loop: the mapping is the *definition* of circularity for this design, so
  it belongs in one named, testable place; the loop just asks it. If a future
  contrast is added, you extend one table, not scattered `if` branches.

The predicates that consume it:

```python
def circular_decode_for_group(definition_group):
    return DEFINITION_DECODE_DIAGONAL.get(definition_group)   # None for 'both'/'all'

def is_circular_decode(definition_group, contrast, block_col):
    diag = circular_decode_for_group(definition_group)
    return diag is not None and diag == (contrast, block_col)
```

- **`.get(...)` returns `None`** for composite groups like `both` or `all`, which
  are not a single interaction — so `is_circular_decode` is `False` for them and
  nothing is skipped. This is deliberate: the "both" group's cross-decodes (train
  LWPC → test LWPS) are *already* cross-contrast and non-circular, so we must not
  accidentally suppress them.
- **`diag == (contrast, block_col)`** is an exact tuple match, not a
  `contrast in diag` membership test, because a cell is only circular when *both*
  the decoded contrast **and** the block modulator match the defining interaction.
  Decoding congruency split by *switch*-prop on `CPC` electrodes is off-diagonal
  (clean) even though the contrast `congruency` appears in `CPC`'s diagonal.

The DCC orchestrator (`stability_flexibility_cross_decoding_dcc.py`) builds the
four groups and runs the per-group 2×2, skipping the diagonal:

```python
for gflag, elset in interaction_groups.items():         # CPC, SPS, CPS, SPC
    ...
    for contrast, block_col in decode_cells:            # the four decode cells
        if cd.is_circular_decode(gflag, contrast, block_col):
            continue                                    # double-dipping: ignore
        sub = cd.filter_conditions(restricted, roi, block_token)
        cells[...] = cd.run_cross_decoding(sub, roi, strings, strings, ...)
```

Every result kept is a decode of one interaction's electrodes on a *different*
interaction's cell — exactly the clean cross-contrast evidence principle 1 asks
for. Pinned by `tests/analysis/decoding/test_cross_decoding_circularity.py`.

</details>

<details>
<summary><b>▸ Line-by-line: <code>per_electrode_anova_labels</code> (the definition itself)</b></summary>

Lives in `src/analysis/stats/stability_flexibility_segregation.py`. Walking the body:

```python
contrasts = finalize_contrasts(df, resolve_contrasts(contrast_mode, contrasts))
work = _canonical_labels(df, contrasts)      # attaches _scond/_smod/_fcond/_fmod
```
- **`resolve_contrasts('proportion', None)`** returns the preset that says
  stability = congruency×inc_prop and flexibility = switchType×switch_prop.
  `finalize_contrasts` resolves any `'high'/'low'` proportion sentinels to the
  df's actual numeric extremes (so `75.0`/`25.0` need not be hard-coded).
- **`_canonical_labels`** attaches four `{0.0, 1.0, NaN}` sub-factor columns —
  `_scond` (congruency), `_smod` (inc-prop), `_fcond` (switchType), `_fmod`
  (switch-prop). *Why pre-attach them once here* rather than re-derive per
  electrode: the sign step (below) and all four interactions reuse them, and the
  same encoding must be identical everywhere or the sign and the F-test could
  disagree on direction.

```python
specs = [('cpc', 'interaction', 'congruency', 'incongruent_proportion', '_scond', '_smod'),
         ('sps', 'interaction', 'switchType', 'switch_proportion',       '_fcond', '_fmod')]
if include_cross_controls:
    specs += [('cps', 'interaction', 'congruency', 'switch_proportion',      '_scond', '_fmod'),
              ('spc', 'interaction', 'switchType', 'incongruent_proportion', '_fcond', '_smod')]
```
- **One spec table drives all four interactions.** Each row is `(flag, kind,
  condition column, modulator column, condition sub-label, modulator sub-label)`.
  `kind` is `'interaction'` here; with `contrast_mode='condition'` the same table
  holds two `'simple'` rows (the congruency and switch main effects, via
  `_anova_simple_stats`), so the downstream CPC/SPS/S/F schema is unchanged. *Why a
  data-driven list rather than four copy-pasted blocks:* the four interactions are
  the *same computation* on different column pairs, so expressing them as data
  removes the risk that a future edit fixes a bug in the `CPC` branch but not the
  `SPS` one. The two cross specs are just the construct sub-labels **recombined**,
  which is exactly why `_canonical_labels` attaches all four sub-labels up front.
  Appending them only under `include_cross_controls` is what makes the pure
  conjunction path byte-for-byte unchanged.

```python
for (subj, elec), g in work.groupby(['subject', 'electrode']):
    hg = _scalar_hg(g['hg'])          # window-mean, even on a time-course table
    rec = dict(subject=subj, electrode=elec)
    for name, kind, cond_col, mod_col, cond_sub, mod_sub in specs:
        stats = (_anova_interaction_stats(g, cond_col, mod_col)   # Type III, sum-coded
                 if kind == 'interaction' else _anova_simple_stats(g, cond_sub))
        rec[f'p_{name}'] = stats['p']
        rec[f'F_{name}'] = stats['F']
        if kind == 'interaction':
            effect = _interaction_effect(                          # signed d-o-d direction
                hg, g[cond_sub].to_numpy(), g[mod_sub].to_numpy(), 'cohens_d', alpha)
        else:
            effect = _contrast_effect(g.assign(hg=hg), cond_sub, 'cohens_d', alpha)
        rec[f'{name}_sign'] = np.sign(effect)
```

(The `anova_model='twoway'` branch, main-effect labels only, is skipped here; see
the function's docstring.)
- **`_scalar_hg` reduces time-course cells to window means** so the sign describes
  the *same statistic* the F/p does. `_anova_interaction_stats` already reduces
  internally, but the sign path calls `_interaction_effect(..., 'cohens_d')`,
  which is only defined on scalar HG — on a `effect_measure='cluster'` table (as
  A4 assembles) the raw `(n, T)` array raised from `_require_scalar_hg`. Reducing
  in one shared place fixes that and keeps F/p and sign consistent.
- One ANOVA **per electrode** (grouped by `(subject, electrode)`; electrode ids are
  subject-scoped `f'{subject}_{elec}'`, so two subjects' "channel 5" never
  collide), looping the spec table so all four interactions get identical treatment.
- **`_anova_interaction_stats`** fits `hg ~ C(a, Sum) * C(b, Sum)` and pulls the
  interaction row's `F` and `PR(>F)` from `anova_lm(model, typ=3)`. It is
  wrapped in try/except → `NaN` for a singular fit (an electrode missing a 2×2
  cell), so one degenerate electrode never crashes the sweep.
- **The ANOVA F is unsigned**, which is exactly what selection wants: the
  difference-of-differences may run either way and both count. The sign is still
  recorded — for description, not selection — from the module's own
  equal-cell-weight estimator `_interaction_effect(..., 'cohens_d')`, *the very
  quantity the §14.3 continuous correlation uses*, so the sign the labels carry
  and the sign the correlation sees can never disagree.

```python
for name, *_ in specs:
    out[f'q_{name}'] = multipletests(out[f'p_{name}'].fillna(1), method='fdr_bh')[1]
    flag = out[f'q_{name}'] < alpha
    out[name.upper()] = flag.astype(int)
```
- **FDR across electrodes, per interaction**, then flag at `alpha` on the q-value.
  `fillna(1)` makes a singular-fit electrode (p = NaN) count as "not significant"
  rather than dropping it, so the FDR denominator stays honest (dropping NaNs would
  inflate every other electrode's significance). *Why a separate FDR per
  interaction* rather than one pooled FDR over all four: each interaction is a
  distinct hypothesis family with its own null rate; pooling would let a strong
  `CPC` effect borrow significance for a weak `CPS` effect.
- **No sign gate.** The flag is the two-sided q-value threshold and nothing else.
  There is deliberately no `require_sign`-style option — offering one would invite
  a directional assumption the neural data do not license (and would make the
  electrode counts depend on a guess about the sign).

```python
out['S'] = out['CPC']; out['F'] = out['SPS']
out['p_cong'] = out['p_cpc']; out['q_cong'] = out['q_cpc']
...
```
- **Backward-compatible aliases.** *Why alias rather than rename everywhere:* `S`
  (stability) and `F` (flexibility) are a meaningful two-construct abstraction the
  whole `cmh_conjunction` machinery is built on; the four-way `CPC/SPS/CPS/SPC`
  names describe the *contrasts*. Keeping both lets the conjunction speak in
  constructs while the electrode-definition/decoding layer speaks in contrasts.

**Output contract.** One row per electrode with the four flags, each with
`p_<g>`, `F_<g>`, `q_<g>`, `<g>_sign`, plus the `S`/`F` and old-effect-column
aliases. Because `subject, S, F` are present and column-compatible with
`per_electrode_labels`, the table drops straight into `cmh_conjunction` unchanged.

</details>

<details>
<summary><b>▸ Line-by-line: <code>_interaction_cohens_d</code> — the balanced difference-of-differences</b></summary>

This function is *why* the interaction is trustworthy under the deliberately
unequal (~75/25) proportion cells.

```python
W_INTERACTION = {(1.0, 1.0): +1.0, (0.0, 1.0): -1.0,      # difference-of-differences
                 (1.0, 0.0): -1.0, (0.0, 0.0): +1.0}

def _interaction_cohens_d(cells, w=None):
    w = W_INTERACTION if w is None else w
    st = _cell_stats(cells)                     # per-cell mean, var, n; None if a cell has < 2 trials
    if st is None:
        return np.nan
    means, _, ns = st
    ssq = sum((ns[k] - 1) * cells[k].var(ddof=1) for k in cells)   # pooled within-cell SS
    sp = np.sqrt(ssq / sum(ns[k] - 1 for k in ns))
    return np.nan if sp == 0 else _combine(means, w) / sp          # _combine = sum(w[k] * means[k])
```
- **`cells`** is the four `(cond, mod)` cells as separate arrays (from
  `_dod_cells`); the key `(1, 1)` is incongruent in the **low** (25 %) block. The
  estimator combines the four cell means with **equal weight**, not trial-count
  weight.
- **`_combine(means, W_INTERACTION)`** is the difference-of-differences:
  (congruency effect in the low-proportion block) − (congruency effect in the
  high-proportion block), the LWPC sign convention of §12. Passing `w=W_MAIN`
  instead gives the congruency main effect averaged equally over the two blocks.
  *Why equal cell weights matter:* the naive
  "+1 diagonal vs −1 diagonal pooled mean difference" is trial-count weighted, and
  in a 75/25 design the +1 super-group is dominated by the frequent cells. Under
  that imbalance a pure congruency **main effect** leaks into the "interaction"
  (~0.8 SD of fake effect in a zero-interaction simulation). The equal-cell d-o-d
  is orthogonal to *both* main effects, so it isolates the interaction — this is
  the nonparametric twin of the Type III + sum-coding trick in the ANOVA.
- **`sp`** is the pooled within-cell SD (standardizes the d-o-d into a Cohen's-d
  scale so effect sizes are comparable across electrodes with different HG
  variance). **`return NaN if sp == 0`** guards a flat electrode.
- **`n < 2 -> NaN`** for any cell: a difference-of-differences needs all four
  cells populated; returning NaN (rather than 0) keeps a degenerate electrode out
  of the FDR count instead of pretending it has a null effect.

The time-resolved sibling `_interaction_cluster(cells, alpha)` computes the same
d-o-d **per time bin**, converts to a per-bin t (`_cell_weighted_t`), thresholds
at the parametric `alpha` critical t, and returns the **signed mass**: the sum of
every supra-threshold bin's t, with no contiguity requirement (see the box in
§14.2). That single function is the bridge to §14.2: a time-resolved interaction
statistic emitting a signed graded scalar.

</details>

### 14.2 Which ANOVA defines an electrode: window-mean vs. per-timepoint cluster

This is the one recurring methodological disagreement in the battery, so it is
answered directly rather than as a restated preference.

**The concession first.** A1 runs a *single* ANOVA on a time-window-**averaged**
HG value, which drops the time dimension and can wash out a strong-but-transient
interaction. The `power_traces` method (§6) instead runs the ANOVA **at each time
point** and **cluster-corrects across time**. On the narrow question *"does this
electrode carry an interaction at all,"* **the window mean is not more correct —
and is often less sensitive.** An interaction present for 100 ms inside a 500 ms
window is diluted ~5× by averaging; a per-bin test with cluster correction over
time recovers it. If detection sensitivity to transient interactions were the only
criterion, the per-timepoint cluster test wins.

**What the objection was actually about.** Not the temporal model — the **output
contract**. `load_significant_electrodes` in `power/windowed_anova.py` returns a
**flat, per-effect, unsigned pass/fail list** (`[(subject, electrode)]` for *one*
effect, ROI-scoped). Three downstream needs it cannot meet:

1. **A signed, graded scalar per electrode.** The Fig-7 continuous correlation
   correlates each electrode's LWPC effect size against its LWPS effect size. You
   cannot correlate two "has a surviving cluster" booleans, nor two unsigned F
   values (wrong sign, wrong scale).
2. **Both processes co-registered on the same row.** The 2×2 conjunction
   (`both / S-only / F-only / neither`) needs S and F — and the two cross
   controls — on the *same electrode record*.
3. **Legible multiple-comparison bookkeeping.** `load_significant_electrodes` FDRs
   across **clusters within `(roi, effect)`**; the definition needs FDR across
   **electrodes**, per process. Different correction families, different questions.

**The resolution.** You do **not** have to drop the time dimension to satisfy
1–3. `effect_measure='cluster'` scores each interaction by its **signed
supra-threshold *t* mass over time** (`_interaction_cluster`) — a per-timepoint
statistic returning a signed graded scalar per electrode (need 1), co-registered
for all four groups on the same row (need 2), FDR'd across electrodes (need 3).
"Keep electrodes with any surviving cluster" is then simply thresholding that mass.

So: **run A1 with `effect_measure='cluster'` as the primary electrode
definition**, and use `effect_measure='cohens_d'` on the window mean as the
simpler robustness cross-check — not the other way around. That is the opposite of
"drop the time dimension".

> **`effect_measure='cluster'` is not cluster correction.** `_interaction_cluster`
> imposes **no contiguity requirement** — every bin clearing the per-bin threshold
> contributes, adjacent or not — and applies no cluster-level control. It is a
> thresholded signed integral over the window, not a Maris–Oostenveld cluster
> statistic. The per-bin α is *statistic-forming*; all inference happens one level
> up (per-electrode permutation, then FDR across electrodes). For genuine
> cluster-extent correction across time, that is what `power_traces`'
> `run_within_electrode_windowed_anova_cluster_correction` does — and §15 routes
> it into the conjunction.

<details>
<summary><b>▸ The remaining details: the permutation null, the coding note, and which plots consume which definition</b></summary>

**`USE_TIME_PERM_CLUSTER=True`** swaps in the real `ieeg.calc.stats.time_perm_cluster`
permutation mask — but **only on the two-group (`contrast_mode='condition'`) path**,
via `_cluster_effect`. `_interaction_cluster` never reads the flag, correctly:
`time_perm_cluster` is a two-condition test and a 2×2 interaction has four cells.
Setting the flag under `contrast_mode='proportion'` is a no-op.

**Why `ieeg`'s cluster test doesn't apply directly to an interaction.** A 2×2
interaction is a **difference-of-differences (four cells)**, not a two-sample
contrast, so `time_perm_cluster` would be permuting the wrong thing. The
segregation module's permutation path (`per_electrode_labels`, scoring with
`_interaction_cluster` or the d-o-d) instead permutes the **modulator within
each condition level**. That holds the cell counts and the condition main effect
fixed and nulls the interaction. It does not hold the modulator (block) main
effect fixed, which widens the null slightly (conservative), and block
proportion is a block-level variable, so trials within a block are not strictly
exchangeable in it (anticonservative); the comment in `perm_p_interaction`
spells out both. `power_traces`' generic per-window ANOVA + extent-cluster correction
is fine for selecting on *a factor's own* significance, but its interaction
handling and its flat `load_significant_electrodes` output are not the
interaction-co-registered signed scalar this design needs.

**Coding note (why Type III + sum coding, and why it's *not* "power_traces is
biased").** For the *top-order interaction* term, Type II (treatment) and Type III
(sum) coding yield the **same** SS — coding only changes the lower-order
main-effect SS. `power_traces` already computes an equal-cell-weight signed
contrast (`_signed_contrast_per_window`) for its sign trace. A1 adopts sum/Type III
as a documented convention so its interaction estimate is orthogonal to the main
effects *by construction* and matches the equal-cell difference-of-differences the
permutation route uses. The ~0.8 SD imbalance leak is a property of a *pooled
super-group* effect-size estimator, which both routes now avoid.

**Which plotting consumes which (the remaining inconsistency to fix).** Today the
brain-map / ROI-histogram / F-trace visualizers read **power_traces**
(`dcc_scripts/vis/plot_sig_electrodes_dcc.py` imports `load_significant_electrodes`;
`power_traces_anova_f_traces_vis.py` reads the F-trace `.npz`). A1's labels
currently feed only the segregation statistics. Re-pointing the anatomical brain
plots at A1's CPC/SPS/CPS/SPC groups is part of A3 (§16) and is not fully wired.
Once done, `power_traces` stops being a *competing electrode definition* and
becomes the **temporal-profile figure** ("when does the effect emerge") — a
different question, so it raises no reviewer conflict about which definition is
primary.

</details>

### 14.3 A2 — conjunction: overlap vs. chance

**Goal.** The core "distinct vs shared populations" test. Given A1's `S`/`F`
labels:

- Build the per-subject 2×2 (`both / S-only / F-only / neither`) and pool with
  **Cochran–Mantel–Haenszel** (subject-stratified). MH OR **<1** → segregation;
  **>1** → shared core; **≈1** → independent. (`cmh_conjunction`.)
- **Permutation null** (`conjunction_permutation_null`): shuffle F **within each
  subject** so every subject's S- and F-marginals stay fixed and only the *pairing*
  is randomized — the exact null CMH assumes; a global shuffle would break the
  nesting and manufacture significance.
- **Threshold sweep** (`conjunction_threshold_sweep`): recompute OR across cutoffs;
  a real claim is stable across α (principle 3). Read `n_informative_strata` with
  every row — see §14.5.
- **Continuous, threshold-free (Fig 7 headline):** correlate each electrode's LWPC
  effect size against its LWPS effect size across all electrodes
  (`split_resolved_corr`), with the two estimated on **disjoint trial halves** and
  the correlation taken within each split before averaging, so shared trial noise
  cannot inflate it; null by within-subject permutation; read next to the
  split-half reliabilities. Positive → shared tuning; ≈0 with reliable maps, or
  negative → segregation. (`subject_clustered_corr` on split-averaged scores is
  the older estimator, kept as a diagnostic.)

**Why the conjunction matters most:** it is the only test in the battery that can
give **positive evidence for distinctness** (OR < 1). Decoding (A4) can only
*fail* to find a shared code, which is weaker.

**Limitation → why A4 exists.** Co-localization ≠ shared code. A "both" electrode
can be a genuinely shared representation *or* mixed selectivity with orthogonal
codes. Counting cannot tell them apart.

<details>
<summary><b>▸ How the continuous route aggregates across subjects</b></summary>

Worth being precise about, because "correlate across electrodes" and "subjects
are nested" sound like they need a two-stage estimator, and this is **not** one.
There is no per-subject correlation anywhere in the code.

Each electrode is reduced to **one point** `(x, y)` per split — its LWPC
sensitivity and its LWPS sensitivity, each a signed scalar estimated on a
disjoint trial half (`compute_sensitivities_per_split`). Then, **within each
split**, once over the whole dataset:

1. `x` and `y` are regressed on responsiveness (one pooled OLS) and **each
   subject's own mean** is subtracted from both.
2. A **single Spearman correlation over every electrode at once** is taken,
   pooled across subjects.
3. The correlations are averaged over splits; the null shuffles `y` **within
   each subject**, so each subject's own distribution is preserved and only the
   within-subject pairing is randomized, with the same permutation reused across
   splits.

Steps 1–2 are what `prepare_continuous` + `subject_clustered_corr` do for a
single set of `(x, y)`; `split_resolved_corr` does them per split and averages,
which is the part that actually preserves the disjoint-half correction. Doing it
the other way round — averaging `x` and `y` over splits and correlating once —
reinstates essentially all of the same-trial bias, which is what the code did
originally (`analysis_plans.md` › Simplification plan §2.2).

So the aggregation is *pooling after within-subject centering* — a fixed-effects
/ "within" estimator. Between-subject differences in mean sensitivity cannot
drive it (step 1 removes them), and the null matches the estimand (step 3). Two
consequences to state when reporting it: subjects contribute **in proportion to
their electrode count**, so a subject with 60 electrodes weighs 10× one with 6;
and the estimate is a within-subject association only — it is silent on whether
subjects with stronger LWPC also have stronger LWPS. `mixedlm_check` (`y1 ~ x1`
with a subject random intercept) is the alternative aggregation if you want a
subject-weighted slope as a cross-check.

</details>

### 14.4 Counts are the result, the correlation is the control

When the labels come from the cluster-corrected windowed ANOVA (§15), the **2×2
counts are the primary result** and the continuous correlation is **the confound
control for them** — not a second headline. The count test has two confounds it
cannot correct, and *both bias it toward "shared"*, which is usually the
hypothesis under test:

1. **Per-electrode detection power.** An electrode with high SNR or more trials is
   likelier to clear α on *both* interactions from power alone, inflating the
   "both" cell. Subject stratification does not help — the variation is across
   electrodes *within* a subject.
2. **Shared trial noise.** S and F labels are estimated from the same trials, so
   coupled noise inflates co-occurrence. (The continuous route uses disjoint
   halves; the categorical route does not.)

The continuous route carries the correction for exactly those two —
responsiveness residualisation (`prepare_continuous`) and disjoint trial halves
(`compute_sensitivities_per_split` + `split_resolved_corr`, which correlate
within a split so the halves stay disjoint through the aggregation).

It also reports a **noise ceiling** the count test has no analogue for: the
split-half reliability of each sensitivity, `reliability_x` / `reliability_y` in
`correlation.json`. Read those before the correlation itself — a correlation near
zero means "spatially distinct populations" only if both effects were reliably
measured to begin with.

**Two consequences for how it is run and reported.**

*It must cover the same stretch of the epoch.* A control that looks at different
data than the thing it controls is not a control. The windowed-ANOVA run writes
`run_config.json` with the extent its windows tiled; point the segregation
launcher at it:

```bash
ALIGN_TO_POWER_TRACES_RUN=/path/to/within_elec_anova/<run_label> \
    bash submit_stability_flexibility_segregation_dcc.sh
```

This overrides `WINDOW_TMIN`/`WINDOW_TMAX` and prints the alignment it applied.
The alignment is of *extent only* — the ANOVA fits per sliding window and
cluster-corrects across them, while the segregation estimator integrates over the
whole extent. The two do not become equivalent, and should not be described as such.

*Run every effect measure, not one.* Reducing a per-trial time course to one
scalar is under-determined — mass grows with duration and is mildly trial-count
sensitive, Cohen's *d* on the window mean attenuates transient effects, peak *t*
is amplitude-only. As a **headline** that arbitrariness is a real weakness; as a
**control** it is not, *provided the verdict does not depend on the choice* — so
`continuous_confound_control` runs all three and reports the range. Disagreement
in sign across measures is itself the finding and must be reported, not resolved
by picking the convenient one.

> **Reporting template.** "The 2×2 conjunction gives MH OR = […]. Because a count
> test cannot correct for per-electrode detection power or shared trial noise,
> both of which inflate co-occurrence, we repeated the analysis continuously over
> the same analysis window, residualising each electrode's sensitivity on its
> overall responsiveness and estimating the two sensitivities on disjoint trial
> halves, with the correlation taken within each half-split and averaged.
> ρ = […] to […] across the three effect measures, against split-half
> reliabilities of […] (stability) and […] (flexibility)."

One asymmetry used to be flatly true and is now conditional: on its own a **null
correlation is not evidence for distinctness**, because it cannot be told apart
from an effect too noisily measured to correlate with anything. The split-half
**noise ceiling** (`reliability_x` / `reliability_y`) is what resolves the
ambiguity: reliabilities clearly above zero for *both* effects, alongside
ρ ≈ 0, is positive evidence that the two are reliably measured and unrelated.
Without the ceiling — or with a low one — the control can still only *undermine*
a shared-core claim, not *establish* a segregated one, and the count test's
OR < 1 remains the only route.

### 14.5 Uninformative subject strata in the CMH (fixed)

`cmh_conjunction` pools per-subject 2×2 tables with `StratifiedTable(...,
shift_zeros=True)`, which adds 0.5 to **all four cells** of any stratum containing
a zero. On a sparse-but-real table (`[[2,0],[1,30]]`) that is the standard
continuity correction. On a stratum with a zero **marginal** it invents evidence
from a subject that has none:

- A subject with no S electrodes has the table `[[0,0],[c,e]]`, which cannot speak
  to whether S predicts F. Shifted, it becomes `[[.5,.5],[c+.5,e+.5]]` and starts
  contributing a positive association to the pool.
- Measured: adding four such subjects to four genuinely informative strata moved
  the pooled OR from **4.00 → 4.10** and the CMH p from **6.9e-4 → 1.6e-4**.
- At a threshold where *nothing* is selected, every stratum is `[[0,0],[0,n]]` and
  the pooled result was **OR = 51 at p = 4e-12** — a threshold sweep reporting its
  strongest shared-core evidence exactly where it had none.

Both the A1/A2 and the A1′/A2 job consumed this. Strata with a zero marginal are
now **dropped before pooling** (a no-op on an unshifted analysis — such a table
contributes nothing to either side of the MH ratio), and when none are informative
the odds ratio is **NaN**, not a number. `cmh_conjunction` gained `n_strata` /
`n_informative_strata` / `n_dropped_strata`, `per_subject` gained an `informative`
column, and the sweep gained `n_informative_strata`. Pass
`drop_uninformative_strata=False` to reproduce the old numbers. Pinned by
`tests/analysis/stats/test_cmh_uninformative_strata.py`.

**If you have already recorded CMH numbers, re-run them** — any run where some
subject had no S electrodes or no F electrodes was biased toward "shared".

### 14.6 Scripts

Two launchers in `dcc_scripts/stats`, both on the four-file pattern of §13.3:

| Launcher | Runs |
|---|---|
| `submit_stability_flexibility_anova_conjunction_dcc.sh` | **A1 + A2 together** — the ANOVA definition, then the conjunction battery |
| `submit_stability_flexibility_segregation_dcc.sh` | the **continuous correlation + CMH on their own** (the `stability_flexibility_segregation_dcc.py` core) |

```bash
cd dcc_scripts/stats

# 1) validate the pipeline + paths in seconds on synthetic data (no data load):
DATA_SOURCE=synthetic bash submit_stability_flexibility_anova_conjunction_dcc.sh
DATA_SOURCE=synthetic bash submit_stability_flexibility_segregation_dcc.sh

# 2) real run — set EPOCHS_ROOT_FILE in the submit script first:
bash submit_stability_flexibility_anova_conjunction_dcc.sh
```

**Key knobs (env vars, read by the entrypoint):**

| Variable | Default | Meaning |
|---|---|---|
| `EPOCHS_ROOT_FILE` | — (required for real runs) | Which epoched HG file to load. |
| `DATA_SOURCE` | `real` | `real` = epoched data; `synthetic` = ground-truth dry run. |
| `WINDOW_TMIN` / `WINDOW_TMAX` | `0.0` / `0.5` | Analysis window (s from stimulus onset). |
| `ELECTRODES` | `all` | `all` or `sig` (significant channels). |
| `CONTRAST_MODE` | `condition` | **Use `proportion`** (§14.1). `condition` = stability from congruency (i vs c), flexibility from switchType (s vs r); `proportion` = the LWPC / LWPS interactions. |
| `EFFECT_MEASURE` | `cohens_d` | **Use `cluster`** (§14.2). `cohens_d` = standardized mean difference on window-mean HG; `cluster` = signed supra-threshold *t* mass on the windowed HG time course. |
| `FDR_CORRECTION` | `fdr_bh` | `fdr_bh` = BH-FDR across electrodes for binary labels; `none` = raw `p < ALPHA` labels with `q_* = p_*` for exploratory threshold checks. |
| `ROIS` | `lpfc` | Comma-separated ROI names from `src/analysis/config/rois.py`, or `all` to keep every channel. **`export`ed rather than passed through `--export=`** — an `sbatch --export` list is comma-separated, so a comma-containing value would be truncated at its first comma. |
| `N_SPLITS` | `200` | Disjoint trial-half resamples for sensitivity estimation. |
| `N_PERM_CORR` | `10000` | Permutations for the continuous test. |
| `N_PERM_LABEL` | `2000` | Permutations per electrode for S/F labeling. |
| `ALPHA` | `0.05` | Threshold for the binary S/F labels and for the supra-threshold *t* mask under `EFFECT_MEASURE=cluster`. |
| `MIN_ELEC` | `3` | Minimum electrodes a subject must contribute to enter the continuous test. |
| `SCATTER_ONLY` | `0` | `1` → write only the joint scatter (§14.7) and stop: no splits, no permutations, no categorical arm. This is step 1 of the simplification plan's order of operations. |
| `SCATTER_N_SPLITS` | `0` | Under `SCATTER_ONLY`, `0` scores the sensitivities on *all* trials (fast, shares trial noise); `>0` uses that many disjoint half-splits instead. |
| `ALIGN_TO_POWER_TRACES_RUN` | — | Take the window from a finished windowed-ANOVA run instead of `WINDOW_TMIN/TMAX` (§14.4). |

Set `USE_TIME_PERM_CLUSTER = True` in
`src/analysis/stats/stability_flexibility_segregation.py` to use the real
`ieeg.calc.stats.time_perm_cluster` mask (much slower — it permutes on every
call). For better gain control, set `RESPONSIVENESS` in the entrypoint to a
`{electrode: baseline-vs-signal cluster stat}` dict (defaults to the `mean|HG|`
fallback).

**Outputs.** Written to
`dcc_scripts/stats/results/<epochs_or_synthetic_tag>/segregation_results/window_<tmin>to<tmax>s_<electrodes>_<rois>_<contrast_mode>_<effect_measure>_<fdr_correction>/`
(a `SCATTER_ONLY` run appends `_scatter_only_splits<N>`, so its scatter never
overwrites a full run's):

- `long_df.csv` — the assembled single-trial table.
- `anova_labels.csv` / `labels.csv` — per-electrode interaction F, p, FDR q, signed
  direction, and the four flags (+ `S`/`F` aliases).
- `electrodes.csv`, `continuous.csv` — per-electrode `x`/`y`, responsiveness, and
  residualized values.
- `correlation.json` — continuous test: `corr`, `p`, `n_electrodes`,
  `n_subjects`, plus the noise ceiling (`reliability_x`, `reliability_y`,
  `corr_noise_corrected`) and `n_electrodes_dropped` (electrodes whose effect was
  undefined on at least one split, and so excluded). Cell-weighted scoring needs
  ≥ 2 trials in each 2×2 cell of each half — ≥ 4 per cell before splitting — so a
  large `n_electrodes_dropped` means sparse cells, not a bug; the module warns
  above 10%.
- `correlation_split_averaged.json` — the superseded estimator (average the
  sensitivities over splits, then correlate once), kept **as a diagnostic only**.
  It forfeits the disjoint-half correction; do not report it.
- `conjunction.json`, `conjunction_per_subject.csv` — CMH odds ratio, p-values,
  pooled 2×2, per-subject tables.
- `segregation_joint_scatter.png` + `_diagnostics.json` + `_per_subject.csv` —
  the joint scatter and its leverage diagnostics (§14.7).
- `segregation_summary.png` — 6-panel figure (joint scatter, residualized scatter,
  within-subject null, selectivity classes, pooled 2×2, per-subject).
- `summary.txt` — printed verdicts.

**Reading the output.**

- A `both` electrode (`CPC`=1 & `SPS`=1) is selective for *both* processes. The
  **cross-interaction groups (`CPS`, `SPC`) should be near-empty** — if they
  aren't, the orthogonalization didn't take and the CPC/SPS flags are suspect.
- **CMH `OR < 1`** (fewer "both" than chance) **or continuous `corr ≤ 0`** →
  **segregation**: distinct populations carry the two processes. **`OR > 1` /
  `corr > 0`** → a **shared core**. Check `reliability_x` / `reliability_y`
  first: if either is near zero, `corr ≈ 0` says only that the effects were not
  measured well enough to correlate with anything, and licenses no verdict.
- The **threshold sweep** should not flip the sign of the conclusion across
  reasonable cutoffs; if it does, that's a finding to report, not hide. Ignore
  rows with an undefined OR or fewer than three informative strata (§14.5).
- On synthetic data with independent effects the null p is n.s. and `OR ≈ 1`
  across the whole sweep — the built-in check that the test isn't manufacturing a
  result.

See `walkthroughs/stability_flexibility_battery.md` › Data flow walk-through §2–§3 for a worked example on planted
ground truth, including the near-miss electrode that raw *p* selects and FDR
correctly rejects.

### 14.7 The joint scatter — look at this before running anything

> **Goal.** See the joint distribution the segregation question is *about*,
> before committing to a pipeline that will summarise it into one number.

`src/analysis/stats/segregation_scatter.py`, written by every run as
`segregation_joint_scatter.png`, and runnable on its own:

```bash
cd dcc_scripts/stats
SCATTER_ONLY=1 bash submit_stability_flexibility_segregation_dcc.sh
```

Each electrode's stability sensitivity against its own flexibility sensitivity,
**coloured by subject**, with a marginal histogram on each axis (stacked by
subject, so a spread carried by one patient shows up as one colour filling a
tail) and a per-subject correlation panel. Read it as:

| shape | reading |
|---|---|
| positive diagonal | shared / domain-general core |
| spread on both axes, no correspondence | independent mechanisms |
| spread on one axis only | one mechanism — the other isn't measured |
| negative diagonal | opponent / segregated subpopulations |
| all the structure in one colour, or a few points | **artifact** |

The last row is checked rather than eyeballed. The figure prints, and
`_diagnostics.json` stores: each subject's own correlation, the
leave-one-subject-out range and which subject moves it most, the correlation
without the most influential ~2% of electrodes, the correlation after
within-subject centring (structure that survives it is electrode-level;
structure that doesn't is a subject-level offset), and the largest subject's
share of the electrodes. Any of those crossing a threshold prints as a `!`
flag — gated on |r| ≥ 0.1, since a flat cloud has no apparent structure to
attribute to anything and is a *result*, not a suspect figure.

**It is descriptive, not inferential.** No responsiveness residualisation, no
within-subject centring, no permutation, and on the default path x and y are
scored on all of the electrode's trials, so they share trial noise. It will
therefore usually sit *above* `correlation.json`'s `corr`; treat it as an upper
bound, and note that the figure annotates the pipeline's corrected estimate
beside it when a full run produced one. `SCATTER_N_SPLITS=200` scores the
sensitivities on disjoint halves instead, at the full estimator's cost.

Rationale and the full reading key: `analysis_plans.md` › Simplification plan §2.5.

---

## 15. A1′/A2 — the same conjunction on `power_traces` electrodes

**Motivation.** Same conjunction as §14, with the **electrode definition
swapped**. Instead of one ANOVA on window-mean HG, the S/F flags are read back
from a finished **within-electrode windowed ANOVA + cluster-correction** run
(§6) — which fits the ANOVA at every window and cluster-corrects across time, the
more sensitive detector for transient interactions (§14.2). Bridge code:
`src/analysis/stats/power_traces_conjunction.py`.

Nothing here re-fits an ANOVA. The count test is a **pure read** of a finished
run, so it costs seconds, needs no epoched data, and can be re-run at several
alphas / corrections for free.

**Method.**

1. **Labels.** `ptc.electrode_labels` reads the run's `summary.csv`, pivots the
   four interactions (CPC/SPS/CPS/SPC) onto one row per electrode, and corrects
   **across electrodes** — the family a test that *counts electrodes* needs.
   `summary.csv` carries every electrode that was **tested**, not just the
   winners, which is what makes the 2×2 denominator honest.
2. **Counts.** `ptc.run_power_traces_conjunction`: CMH (subject-stratified),
   within-subject permutation null on the joint count, shared-vs-distinct, the
   two cross-interaction specificity controls, and a threshold sweep.
3. **Confound control** (optional, `RUN_CONTINUOUS=1` — the only step that loads
   epochs). Re-estimates each electrode's two sensitivities on **disjoint trial
   halves**, residualised on responsiveness, over the **same window the run
   tiled** (read from `run_config.json`, *not* from `WINDOW_TMIN/TMAX`), and under
   **all three** effect measures. It is the control on the counts, not a second
   headline (§14.4).

**Scripts** (`dcc_scripts/stats`, four-file pattern of §13.3, prefix
`power_traces_conjunction`):

```bash
cd dcc_scripts/stats

# validate the whole path in seconds against a KNOWN planted overlap:
DATA_SOURCE=synthetic bash submit_power_traces_conjunction_dcc.sh
# the NULL version (overlap == base rate — MH OR must come back ≈ 1):
DATA_SOURCE=synthetic SYNTHETIC_OVERLAP=0.25 bash submit_power_traces_conjunction_dcc.sh

# real: point PT_RUN at a finished within-electrode ANOVA run, then
PT_RUN=/path/to/anova_within_electrode/<conditions_save_name> \
    bash submit_power_traces_conjunction_dcc.sh
RUN_CONTINUOUS=1 bash submit_power_traces_conjunction_dcc.sh   # + confound control
```

| Variable | Default | Meaning |
|---|---|---|
| `PT_RUN` | — | One run whose ANOVA held all four factors (`stimulus_experiment_conditions`). Preferred: all four interactions then come from the same electrodes and trials. |
| `PT_RUN_CPC` / `_SPS` / `_CPS` / `_SPC` | — | Or four separate two-factor runs. Only CPC and SPS are required. |
| `ROIS` | `lpfc` | Comma-separated ROI names, or `all` for one analysis pooled over ROIs. Each ROI gets its own output subdirectory. |
| `CORRECTION` | `fdr_bh` | `fdr_bh` = BH across electrodes within (roi, effect); `cluster` = raw cluster p < α, no across-electrode correction (the like-for-like port of what `load_significant_electrodes` does today); `none` = any surviving cluster. |
| `ALPHA` | `0.05` | Selection cutoff. |
| `REQUIRE_ALL` | `1` | Keep only electrodes present in every requested run — different runs can end up with different electrode sets (`min_trials_per_cell`), and a 2×2 over inconsistent denominators is not interpretable. |
| `USE_NPZ` | `1` | Legacy runs only (no `best_cluster_p` column): recompute a graded cluster p per electrode from the saved `.npz` null. |
| `N_PERM_NULL` / `THRESHOLDS` | `10000` / `0.01,0.025,0.05,0.10` | Permutation count and sweep cutoffs. |
| `RUN_CONTINUOUS` | `0` | `1` also runs the continuous confound control (needs `EPOCHS_ROOT_FILE`). |
| `EFFECT_MEASURES` | `peak_t,cluster,cohens_d` | Which scalarisations the control runs. Run all three: divergence in sign is itself the finding. |
| `N_SPLITS` / `N_PERM_CORR` / `MIN_ELEC` / `ELECTRODES` | `200` / `10000` / `3` / `all` | Control-only knobs (as in §14.6). |

**Outputs** →
`power_traces_conjunction_results/<run_tag>/<correction>_alpha<α>/<roi>/`:

- `labels.csv` — one row per electrode: `p_/q_/<g>_sign/<g>_extent` per group, the
  binary CPC/SPS/CPS/SPC flags, and the `S`/`F` aliases.
- `conjunction.json`, `conjunction_per_subject.csv` — MH OR, CMH p, homogeneity p,
  pooled 2×2, per-subject tables.
- `counts.json` — the four cells plus both permutation tests.
- `joint_count_null.npy`, `shared_minus_distinct_null.npy` — the raw nulls.
- `cross_controls.csv`, `threshold_sweep.csv`.
- `power_traces_conjunction_summary.png` (6 panels) and
  `power_traces_conjunction_evidence.png` (q-values + cluster extents).
- `continuous_confound_control.json` — ρ and p per effect measure, when run.
- `summary.txt` — printed verdicts.

**Reading:** MH `OR < 1` / overlap below null → **segregation**; `OR > 1` /
overlap above null → **shared core**; ≈1 → independent. Two things the summary
flags, because both read as findings if you skip them:

- **`shared − distinct` is the same test as the joint count.** With the marginals
  fixed by the within-subject shuffle, `D = 3·both − n_S − n_F`, so it is a
  monotone function of the `both` count and returns an identical p. Both are
  printed so the equivalence is visible — never report them as two lines of
  evidence.
- **Thin sweep rows.** Rows with an undefined OR, fewer than three informative
  subjects, or `n_both = 0` are named in `summary.txt` and drawn hollow (outside
  the trend line) in the sweep panel — a row resting on one or two informative
  subjects says nothing about threshold stability (§14.5).

---

## 16. A3 — anatomy

**Motivation.** Are the distinct subpopulations in *different places*? — with the
catch that **iEEG coverage is clinical**, so a raw ROI difference can just reflect
where electrodes happen to be (principle 5). Every claim is conditioned on
coverage.

**Method.** Join the per-electrode S/F labels to each electrode's anatomy, derive
the 4-way selectivity group (`both` / `S_only` / `F_only` / `neither`), then ask
whether group membership is associated with **location**, conditioned on coverage:

- **`build_coverage_matrix`** — a subject × ROI boolean (does subject *s* have any
  electrode in ROI *r*?).
- **`roi_group_enrichment_test`** — Pearson χ² on the group × ROI table with a
  **within-subject permutation null** (shuffle the group label inside each
  subject, so the null respects nesting *and* coverage), restricted to ROIs
  sampled in ≥ `MIN_SUBJECTS` subjects. Per-ROI coverage is reported alongside, so
  no claim rests on where the grid happens to be.
- The selective electrodes are also drawn on the fsaverage brain, one colour per
  group, through the same `vis/jim_mri.plot_on_average` renderer
  `plot_sig_electrodes_dcc.py` uses (§10) — so the two figures are directly
  comparable.

**Two electrode definitions.** `LABEL_SOURCE=a1` (default) fits the window-mean
interaction ANOVA on the epoched data. `LABEL_SOURCE=power_traces` instead reads
finished within-electrode windowed ANOVA runs via
`power_traces_conjunction.electrode_labels` — the more sensitive detector for
transient interactions (§14.2), and it needs no epoched data (point it at the run
dirs).

**Two analysis arms.** `ARM=categorical` (default) runs the S/F-label enrichment
described above. `ARM=continuous` instead carries the threshold-free LWPC/LWPS
scores into the ROI and coordinate analyses; `ARM=both` runs both paths and puts
the latter's products in `continuous/`. The continuous arm can either read
`electrodes.csv` and `per_split.csv` from a completed segregation run or compute
them from `EPOCHS_ROOT_FILE`. Reusing the CSVs avoids repeating the expensive
split-half scoring. `PER_SPLIT_CSV` is optional, but without it the noise-ceiling
and minimum-electrode sweep cannot be calculated.

**Two anatomical levels.** `ANAT_LEVEL=group` counts/tests the coarse ROI groups
of `config/rois.py`; `ANAT_LEVEL=destrieux` uses the **raw Destrieux labels**.
`auto` (default) picks Destrieux whenever the analysis is restricted to one ROI
group — inside an lpfc-only run every electrode's ROI *is* `lpfc`, so a
group-level histogram is one bar and the group × ROI test has one column.
`ROI_FILTER=lpfc` is the restriction knob; it subsets `rois_dict` *before*
building the map, because the groups overlap (`dlpfc` is listed first and would
otherwise claim `G_front_middle`, `S_front_inf`, … out from under `lpfc`).

<details>
<summary><b>▸ Line-by-line: <code>attach_roi</code> — the labels → anatomy join</b></summary>

Full body from `src/analysis/stats/stability_flexibility_anatomy.py`:

```python
def attach_roi(labels, electrodes_to_rois):
    out = labels.copy()
    e2r = dict(electrodes_to_rois)
    out['roi'] = out['electrode'].map(e2r)
    out['group'] = out.apply(_derive_group, axis=1)
    return out
```

- **`out = labels.copy()`** — work on a copy so the caller's A1 labels table is
  never mutated in place. *Why this matters here specifically:* the anatomy job
  reuses `labels` for the histogram and the coverage matrix; a silent in-place add
  of `roi`/`group` would make those later steps depend on call order. A copy makes
  `attach_roi` a pure function (same input → same output, no side effects).
- **`e2r = dict(electrodes_to_rois)`** — normalize the mapping to a plain dict. The
  argument may arrive as the flat map from `build_electrode_roi_map`, a pandas
  `Series`, or a dict. Wrapping in `dict(...)` gives one type with one lookup
  semantics. *Alternative rejected:* calling `.map` directly on a `Series` works
  too, but then a `Series` with a non-unique or differently-ordered index could
  align by index instead of by value and silently mis-map.
- **`out['roi'] = out['electrode'].map(e2r)`** — the actual join, done as a
  **vectorized `.map`** (electrode id → ROI) rather than a Python loop or a
  `merge`. `.map` is O(n) with a dict lookup per row and, crucially, yields
  **`NaN` for any electrode not in `e2r`** instead of raising. That NaN is
  load-bearing: an electrode with no atlas ROI is *kept* (with `roi=NaN`) so the
  caller can report how many selective electrodes fall outside the atlas; the
  coverage-conditioned test drops them later, on purpose, rather than here. *A
  `merge(how='inner')` would silently delete those electrodes — losing exactly the
  count you want to report.*
- **`out['group'] = out.apply(_derive_group, axis=1)`** — derive the 4-way
  selectivity group from each row's `(S, F)`. `axis=1` applies `_derive_group`
  **per row** (it needs both S and F together), so a column-wise vectorized
  expression won't do; `_derive_group` is a small readable function
  (`S and F → 'both'`, `S and not F → 'S_only'`, …) rather than a nested
  `np.where`, because the four-way branch reads more clearly as explicit cases and
  this runs once per electrode, not per trial — so the `.apply` overhead is
  negligible and clarity wins.
- **`return out`** — the labels table plus `roi` and `group`, ready for
  `build_coverage_matrix` and `roi_group_enrichment_test`.

*One-sentence mental model:* `attach_roi` is a **pure, NaN-preserving left join**
of the ROI atlas onto the A1 labels, plus a per-row S/F → group derivation —
NaN-preserving because "this selective electrode has no atlas ROI" is information
the coverage step needs, not an error.

</details>

**Scripts** (`dcc_scripts/stats`, prefix `stability_flexibility_anatomy`; its
`sbatch_*.sh` uses `xvfb-run python` so the brain render has a display):

```bash
cd dcc_scripts/stats
# validate the whole path in seconds with a PLANTED group×ROI association:
DATA_SOURCE=synthetic bash submit_stability_flexibility_anatomy_dcc.sh
# the NULL version (no association — the test must come back n.s.):
DATA_SOURCE=synthetic SYNTHETIC_ENRICHMENT=0.0 bash submit_stability_flexibility_anatomy_dcc.sh
# real run on the A1 electrodes — set EPOCHS_ROOT_FILE in the submit script:
bash submit_stability_flexibility_anatomy_dcc.sh

# threshold-free continuous anatomy, reusing a completed segregation run:
STATS=/hpc/home/$USER/coganlab/$USER/GlobalLocal/dcc_scripts/stats
SEG_RUN="$STATS/results/<epochs_root>/segregation_results/window_0.0to1.5s_all_lpfc_proportion_cohens_d_fdr_bh"
ARM=continuous \
  SCORES_CSV="$SEG_RUN/electrodes.csv" \
  PER_SPLIT_CSV="$SEG_RUN/per_split.csv" \
  bash submit_stability_flexibility_anatomy_dcc.sh

# Or leave both CSV variables unset to score the epochs in this job. N_SPLITS
# controls that calculation; USE_COORDS=0 avoids recon-dependent spatial panels:
ARM=continuous N_SPLITS=200 USE_COORDS=0 \
  bash submit_stability_flexibility_anatomy_dcc.sh

# real run on the POWER_TRACES electrodes (cluster-corrected), lpfc only,
# counted by raw Destrieux label. Loads no epoched data — just the finished run:
POWER_FIGS=/hpc/home/$USER/coganlab/$USER/GlobalLocal/dcc_scripts/power/figs
EPOCHS_ROOT=Stimulus_-1.0to1.5sec_..._nan_policy_omit   # the ANOVA's dir name
LABEL_SOURCE=power_traces ROI_FILTER=lpfc PT_ROI=lpfc \
  PT_RUN_DIR="$POWER_FIGS/$EPOCHS_ROOT/anova_within_electrode/stimulus_experiment_conditions_24_subjects" \
  bash submit_stability_flexibility_anatomy_dcc.sh
```

| Variable | Default | Meaning |
|---|---|---|
| `DATA_SOURCE` | `real` | `real` = real electrodes + ROI atlas; `synthetic` = ground-truth dry run. |
| `SYNTHETIC_ENRICHMENT` | `0.6` | synthetic only: strength of the planted group×ROI association (`0.0` = null). |
| `ARM` | `categorical` | `categorical` = S/F-label enrichment; `continuous` = threshold-free score anatomy; `both` = both analyses. |
| `SCORES_CSV` | — | continuous only: a completed segregation run's `electrodes.csv`; when unset, recompute from epochs. |
| `PER_SPLIT_CSV` | — | continuous only: the matching `per_split.csv`, required for the noise ceiling and `min_elec` sweep. |
| `N_SPLITS` | `200` | number of disjoint half-splits when the continuous scores are computed in this job. |
| `USE_COORDS` | `1` | set to `0` to skip reconstruction-dependent coordinate and centroid panels. |
| `LABEL_SOURCE` | `a1` | `a1` = fit the window-mean ANOVA here; `power_traces` = read finished cluster-corrected runs. |
| `PT_RUN_DIR` | — | `power_traces` only: one 4-factor run dir (containing `summary.csv`). |
| `PT_RUN_CPC` / `PT_RUN_SPS` / `PT_RUN_CPS` / `PT_RUN_SPC` | — | …or one run dir per interaction (CPC + SPS required). |
| `PT_CORRECTION` | `fdr_bh` | `fdr_bh` (BH across electrodes — the right family for a count test), `cluster` (raw cluster p, the existing lab convention), `none`. |
| `PT_ALPHA` | = `ALPHA` | selection cutoff for the `power_traces` labels. |
| `PT_ROI` | — | restrict to one ROI **of the ANOVA run** (e.g. `lpfc`). |
| `ROI_FILTER` | — | restrict the **anatomy** to one/several ROI groups of `config/rois.py`. Empty = whole brain. |
| `ANAT_LEVEL` | `auto` | `auto` \| `group` \| `destrieux` — level for the histogram + enrichment test. |
| `HIST_TOP_N` | — | cap the Destrieux histogram at the N most-populated labels. |
| `MAKE_BRAIN` / `BRAIN_HEMI` | `1` / `both` | render the brain figure; hemisphere(s) to draw (`both` \| `lh` \| `rh` \| `split`). |
| `BRAIN_ZOOM` | — | per-panel camera zoom; `<1` zooms out. Blank keeps the renderer default (which already separates the two `split` panels); lower it to push them further apart. |
| `WINDOW_TMIN` / `WINDOW_TMAX` | `0.0` / `1.5` | analysis window configured by the submit script. |
| `ELECTRODES` | `sig` | `all` or `sig`, configured by the submit script. |
| `ALPHA` | `0.05` | A1 FDR threshold for the S/F flags. |
| `MIN_SUBJECTS` | `3` | keep only ROIs sampled in ≥ this many subjects (the coverage condition). |
| `N_PERM` | `10000` | within-subject permutations for the enrichment null. |
| `SEED` | `0` | random seed for scoring and permutation procedures. |
| `ROI_DICT_DIR` | — | optional directory containing a cached electrodes-to-ROI atlas JSON. |

**Outputs** →
`results/<epochs_or_pt_or_synthetic_tag>/anatomy_<label_source>_<roi_or_wholebrain>_window_<tmin>to<tmax>s_<electrodes>/`:

- `electrode_labels.csv` — the raw upstream labels (per-effect p/q + S/F), before anatomy.
- `anatomy_labels_roi.csv` — per-electrode S/F, ROI group, Destrieux label, group.
- `coverage_matrix.csv` — subject × ROI coverage, at the level being tested.
- `group_roi_contingency.csv` — the table the χ² is computed on.
- `roi_group_histogram.csv` / `.png` — counts per **ROI group**.
- `destrieux_group_histogram.csv` / `.png` — counts per **raw Destrieux label** (the one to read for an lpfc-only run).
- `roi_enrichment.json` (+ `roi_enrichment_null.npy`) — level tested, ROIs tested, χ², permutation p, per-ROI coverage.
- `anatomy_coverage_enrichment.png` — coverage heatmap + the permutation null with the observed χ².
- `selectivity_groups_on_brain.png` (+ `..._both.png` / `..._S_only.png` / `..._F_only.png`), or `..._roi_hist.png` when the surface stack is unavailable.
- `summary.txt` — printed verdict.

**Figure 5 (continuous arm).** `figure5_height` writes `fig5_height.png`/`.pdf`
and its CSVs; the run, results and caption are in
[`n4_continuous_anatomy.md`](n4_continuous_anatomy.md). The figure has no
panel letters, titles or statistics. Its numbers are in the run's summary files
and go in the caption. Since 2026-11-09 the run also writes
`fig5_height_scatter.png`/`.pdf`: the LWPC–LWPS scatter alone, without the
height colouring, the centroids or the zoom (`plot_figure5_scatter`), sized to
sit as a panel of another figure. For a run made before then, draw it from the
saved points without recomputing anything:

```bash
python dcc_scripts/stats/fig5_scatter.py --dir <anatomy run>/continuous[/section19...] [--pair main_effects]
```

**Reading:** a **significant** permutation p means selectivity-group membership is
associated with ROI (or Destrieux label) *beyond* what electrode placement forces.
Read the χ² p **together with `per_roi_coverage`** — every anatomical claim is only
as strong as the number of subjects wired in that ROI. ROIs below `MIN_SUBJECTS`
are excluded by design, and the histograms are raw counts, not the test.

### 16.1 A3 vs `dcc_scripts/vis/plot_sig_electrodes_dcc.py`

They overlap in *output* (both draw significant electrodes on fsaverage and
histogram their Destrieux labels) but answer different questions, and A3 now
**calls** the vis stack rather than duplicating it (`plot_on_average` +
`build_global_index_map` / `electrodes_to_global_indices`).

| | `plot_sig_electrodes_dcc.py` | A3 anatomy |
|---|---|---|
| Unit | one colour per **condition/effect** (any `sig_chans` contrast or any ANOVA effect, from the registry in `condition_plot_specs.py`) | one colour per **selectivity group** (`both` / `S_only` / `F_only`), i.e. the S×F conjunction |
| Output | figures + `sig_electrodes_<condition>.json` | figures **+ the coverage-conditioned enrichment statistic** (χ², permutation p, coverage matrix, contingency) |
| Overlap handling | electrodes significant in >1 condition drawn in `overlap_color` | overlap *is* the `both` group — mutually exclusive by construction |

Use `plot_sig_electrodes` when you want a picture of "where are the electrodes
significant for effect X (and Y)"; use A3 when the claim is "the S and F
subpopulations sit in different places, and that isn't just coverage".

---

## 17. A4 — cross-decoding

**Motivation.** Co-localization (§14, §16) shows the *same electrodes* are
selective for both processes, but not whether they carry **one shared code** or
**two orthogonal codes**. Counting cannot tell them apart; cross-decoding can —
train a classifier on one contrast and test whether its decision axis
**transfers** to the other.

**It runs on the ordinary decoding pipeline** (§7), which already supplies
everything the transfer needs:

| Requirement | Where it already comes from |
|---|---|
| cross-subject **pseudopopulation** | the ROI LabeledArray — `put_data_in_labeled_array_per_roi_subject` NaN-pads each subject to the per-condition max and concatenates subjects along the **channel** axis; pure-padding rows are removed, incomplete training rows are subsampled, and incomplete test features are filled with independent noise |
| **disjoint train/test** (circularity guard) | the CV split inside `cv_cm_jim_window_shuffle` |
| **null centred at chance** | `shuffle=True` permutes the TRAIN labels and **refits**, so the null carries the variance of the whole pipeline (PCA → LDA, fold-wise training subsampling, folds) |
| **multiple comparisons** | `time_perm_cluster` over the time-resolved accuracy trace |
| classifier | the project `Decoder` (PCA → LDA, with equal class priors for cross-decoding) |

All A4 adds is a **second label vector**:

```python
decoder.cv_cm_jim_window_shuffle(data, labels_train,
                                 labels_test=labels_test,   # score the OTHER contrast
                                 stratify_labels=strata)    # the condition cell
```

`cross_decoding.build_cross_decoding_arrays` produces those three arrays from an
ROI LabeledArray. A condition enters only if **both** contrasts can label it,
since a transfer is not identifiable unless the two factors cross. Stratifying on
the condition cell (not on the train labels) is what keeps each fold balanced on
the contrast you *score*.

**The designs:**

- **(0) Within-block decoding baseline (Fig 9) — the 2×2.** Decode
  `{congruency, switchType}` × split-by `{inc-prop, switch-prop}`. Diagonal =
  matched LWPC/LWPS; off-diagonal = the two neural cross-effects. An ordinary
  decode over a restricted condition set (`cd.filter_conditions(...)`), same
  contrast for train and test.
- **(0b) The per-group within-block 2×2**, restricted to each interaction-defined
  electrode group (CPC/SPS/CPS/SPC), **skipping the diagonal** cell that would
  double-dip (§14.1, `cd.is_circular_decode`). Only off-diagonal cells are kept.
- **(a) Label transfer.** Train on stability, test on flexibility (and vice
  versa), on the *same* electrodes, separately per `both`/`S_only`/`F_only`
  group, **plus the unselected reference group** (`REFERENCE_GROUP`, default
  `all` — see §17.1). Prediction: only the `both` group cross-decodes. This is
  the **all-vs-all** decode: its classes span every condition cell, so it is
  already pooled across both block proportions (§17.2) — only (0)/(0b) split by
  block. Every group also decodes each contrast **within** itself
  (`stab_to_stab`, `flex_to_flex`) on the same trials and folds, and each
  transfer is reported against the within decode of the labelling it is scored
  on: how many windows it falls below that ceiling, and the share of the
  ceiling's above-chance accuracy it keeps ([`decoding.md` › Cross-decoding controls](decoding.md#cross-decoding-controls) §2).
- **(c) Temporal generalization (Fig 10).** Train at *t*, test at *t′* →
  off-diagonal generalization = sustained/stable code, narrow diagonal =
  moving/phasic code. `cv_cm_jim_window_shuffle(..., temporal_generalization=True)`.

Design **(b) "set transfer"** — the same label decoded within each electrode set —
is just an ordinary decode with `electrodes` restricted, which (0b) already
covers per group, so it has no separate code path.

**The payoff 2×2** (reading §14 and §17 together):

| | Cross-decodes | Doesn't cross-decode |
|---|---|---|
| **Co-localized (OR>1)** | shared substrate / shared code | mixed selectivity, orthogonal codes |
| **Not co-localized (OR<1)** | (rare) shared low-D code across sites | **distinct substrates** |

> **Observed status / caveat.** The two **matched** decodes behave as expected:
> baseline at chance, rising ~0.4–0.5 s post-stimulus, matched-block ordering
> correct. The two **cross** decodes currently show significant clusters extending
> *into and before* the pre-stimulus baseline. For current-trial *congruency* that
> is diagnostically impossible (you cannot know this trial's congruency before the
> stimulus), so treat the cross panels as **baseline-leakage artifacts pending the
> principle-8 confound controls**. Use the congruency `t<0` baseline as an artifact
> meter: whatever drives it back to chance is the right fix. Leading suspects: (i)
> `StratifiedKFold(shuffle=True)` random folds ignoring trial time/run order, so
> slow drift correlated with a temporally-clustered rare label leaks across folds;
> (ii) tiny min-balanced samples on the rare cross cell; (iii) sequence carryover
> (legitimate for switch type, a confound for congruency). Fixes, in order:
> time-/run-aware folds (leave-one-run-out / `GroupKFold`), baseline-correct the
> accuracy trace before cluster-forming, match trial counts. `FRAC_TRAIN` is a
> quick probe: if the pre-stimulus cluster shrinks as the training set does, it is
> a fold-leakage artifact rather than signal. The full diagnostic protocol —
> failure signatures, the mandatory within-condition ceiling, the positive-control
> ladder, and the report block to print with every transfer — is in
> [`decoding.md` › Cross-decoding controls](decoding.md#cross-decoding-controls). The implemented
> N3b *block-transfer* analysis trains congruency or switch type in one block
> level and tests it in the other. It uses pooled design-specific 2×2 condition
> sets and the decoder's `test_only` path; see
> [`decoding.md` › N3b block transfer](decoding.md#n3b-block-transfer) for the designs, run command,
> outputs, and interpretation.

> **Status, 2026-09-30.** On the 171 task-significant lPFC electrodes with no
> selection (`ELECTRODE_DEFINITION=none`, pooled 2×2), both label transfers are
> above chance from ~0.5 s after the stimulus (congruency → switch keeps 64% of its
> ceiling, switch → congruency 39%), with no pre-stimulus windows; before ~0.5 s
> both contrasts are decodable but do not transfer. The pre-stimulus clusters
> described above now appear only in the main-effect-*selected* groups and in the
> all-electrode (398) reference, which points at block leakage through the
> selection ([`decoding.md` › Cross-decoding controls](decoding.md#cross-decoding-controls) §6).
> The transfer sits where incongruent and switch trials both differ in RT, so it is
> not reportable as a shared code until the confound controls are run: RT matching
> (with its random-subset control), the response-locked run, and the
> overall-activity control. The runbook, the comparison script and the reading
> rules for all of them are in
> [`decoding.md` › A4 cross-decoding](decoding.md#a4-cross-decoding) §13.

> **Status, 2026-10-01.** The NaN-trial change raised both ceilings (peaks 0.76),
> so the 2026-09-30 shares above are superseded. On the same 171 electrodes the
> transfers keep 47% (congruency → switch) and 26% (switch → congruency) from
> ~0.5 s, still with no pre-stimulus windows. They survive removing each
> subject's mean activity, and shrink under RT matching to 0.5–1.1 s, though the
> half-trial runs are at the noise floor. Occipital cortex keeps similar shares.
> The main-effect groups do not behave as a shared code predicts and are
> dropped. Results and reading:
> [`decoding.md` › A4 §13.8](decoding.md#138-results-2026-10-01); placement
> (supplement S5): [`analysis_plans.md` › Closing figure plan](analysis_plans.md#closing-figure-plan).

### 17.1 Which electrodes are decoded

Three independent choices, easy to conflate:

1. **Which region** — `ROI`, a key of `src/analysis/config/rois.py`
   (`lpfc`, `acc`, `dlpfc`, `parietal`, `occ`, `v1`). Default `lpfc`.
2. **Which of that region's electrodes are loaded at all** — `ELECTRODES`.
   `sig` (default) keeps the baseline task-significant ones, `all` keeps every
   electrode in the ROI.
3. **How those loaded electrodes are split for the decodes** — the groups.
   `both`/`S_only`/`F_only` come from the interaction labels, and
   `REFERENCE_GROUP` (default `all`) adds the **unselected** set: every channel
   in the decoded ROI array. Main-effect labels (`CONTRAST_MODE=condition`) name
   the same three groups `both`/`congruency_only`/`switch_type_only`.

So "the `all` group" means *all the electrodes this run loaded* — with
`ELECTRODES=sig` that is all baseline-significant electrodes in the ROI, with
`ELECTRODES=all` it is every electrode in the ROI.

To decode **only** that set, with no selected groups, use
`ELECTRODE_DEFINITION=none` (§17.3): no ANOVA or table is read, the reference
group is the only group, and temporal generalization runs on it by default.
`ELECTRODE_DEFINITION=none bash submit_stability_flexibility_cross_decoding_dcc.sh`
is the transfer on every baseline-significant electrode of the ROI.

The reference group matters because `both`, `S_only` and `F_only` were each
*chosen* for carrying an interaction, so none of them is a baseline for "does
this ROI cross-decode at all" — the selection is exactly what inflates
within-contrast decodability. The reference group is defined by nothing the
decode is about. Set `REFERENCE_GROUP=''` to drop it.

Temporal generalization costs `n_windows²` decodes per matrix, so it runs only on
`TEMPGEN_GROUPS` (default `both`); use `TEMPGEN_GROUPS=both,all` to get the
unselected comparison matrix too.

**The csv route loads every electrode of the ROI.** With
`ELECTRODE_DEFINITION=csv` the saved table *is* the electrode definition, so the
array is not intersected with the baseline-significant list and `all` is every
ROI electrode, whatever `ELECTRODES` says (and the output folder still says
`sig`). Pair a csv run with controls run on `ELECTRODES=all`.

### 17.2 Conditions and contrasts — why the classes are derived, not written

**The transfer is already pooled over the proportions.** Design (a)'s classes are
*every* `i` cell vs *every* `c` cell and *every* `s` cell vs *every* `r` cell, so
it is the ALL-congruency vs ALL-switchType decode over all trials. Using the
16-cell condition set does **not** run the transfer inside a block — only designs
(0)/(0b) split by block, and comparing their two block levels' accuracies is what
makes them the decoding analogue of LWPC / LWPS.

A condition set must satisfy two things, because a transfer needs both labellings
of the *same trial* and needs them to be separable:

1. every condition declares `congruency` **and** `switchType`;
2. the two factors **cross** — all four combinations present
   (`cd.factors_are_crossed`).

Condition (2) is not implied by (1), and this is the trap:
`stimulus_iS_cR_err_conditions` (and its `iR_cS` / `response_*` siblings) declare
both factors but only on the cells `iS` and `cR`, where congruency and switchType
split the trials **identically**. Training on one and scoring the other then
measures the contrast that was trained on, and reports the within-contrast
accuracy as perfect transfer — a high number, not an error. `main` refuses such a
set up front, and `build_cross_decoding_arrays` refuses the same confound when it
arises from *filtering* instead of from the config.

Two sets are useful (`CONDITIONS=<name>`):

| `CONDITIONS` | Cells | Designs that run | Why pick it |
|---|---|---|---|
| `stimulus_experiment_conditions` (default) | 16 — the full 2×2×2×2 | all of (0), (0b), (a), (c) | the only set that supports the within-block designs; also stratifies the CV folds on **all four** factors, so no fold can be lopsided on a proportion |
| `stimulus_main_effect_conditions` | 4 — `Stimulus_i{r,s}` / `Stimulus_c{r,s}`, both proportions collapsed | (a) and (c); (0)/(0b) skipped | same pooled transfer with **~4× the trials per cell**, hence fewer incomplete rows before fold-wise training subsampling. Folds are then stratified on congruency × switchType only |

`response_experiment_conditions` is the response-locked 16-cell equivalent of the
default and works identically (pair it with a response-locked `EPOCHS_ROOT_FILE`).
No other dict in `experiment_conditions.py` passes both requirements.

`cd.has_block_factor` is what decides: it returns False for a proportion the
condition set pools over, and the block-split designs are **skipped with a
message** rather than run on a constant.

Condition sets that carry only *one* of the two factors —
`stimulus_congruency_conditions` (`Stimulus_i`/`Stimulus_c`) and
`stimulus_switch_type_conditions` (`Stimulus_s`/`Stimulus_r`) — **cannot** be
used, and `cd.condition_cells` raises on them. They are separate epoch sets over
the *same* trials, so training on one and scoring on the other would put the same
trial in train and test: the transfer would be measured on trials the classifier
was fit on. `stimulus_main_effect_conditions` is the crossed version of exactly
that pooling, and it keeps the CV split honest.

The class definitions are **derived from each condition's declared factor
levels** (`cd.condition_cells`), not hand-written as substrings of the condition
names. That is not fussiness: the Decoder matches classes by substring (§7), and
the real and synthetic naming conventions collide —

```
real       Stimulus_{c|i}{25|75}{s|r}{25|75}            Stimulus_i75s25
synthetic  Stimulus_{c|i}_{r|s}_{25|75}inc_{25|75}sw    Stimulus_i_s_75inc_25sw
```

`75s` means "switch trial in the 75%-incongruent block" in the first and
"75%-switch block" in the second. Tokens that are right for one **silently decode
the wrong contrast** on the other — no exception, just an answer to a different
question (half the synthetic conditions get the wrong class from the real
tokens; pinned by `test_cross_decoding_condition_scheme.py`). Since each
condition already declares its levels, `cd.condition_cells` reads those and emits
the class groups as full condition names, which no naming change can
misinterpret. Swapping in a different condition dict works as long as its entries
carry `congruency` and `switchType` (plus `incongruentProportion` and
`switchProportion` if you want the block-split designs).

For the same reason `cd.filter_conditions` takes a *collection* of substrings,
not just one: with the real naming, "the 25%-incongruent block" is the conditions
matching `i25` **or** `c25`, which no single substring picks out.

### 17.3 Electrode definition: `anova` vs `power_traces`

`ELECTRODE_DEFINITION` picks how the S/F labels are derived. Both routes emit the
same table (`CPC`/`SPS`/`CPS`/`SPC` + `S`/`F` aliases), so everything downstream
is unchanged. This is the same trade-off §14.2 settles for A1, applied per job:

| Route | What it fits | Trade-off |
|---|---|---|
| `anova` (default) | one two-way ANOVA per electrode on the **window-mean** HG over `[WINDOW_TMIN, WINDOW_TMAX]`, BH-FDR'd across electrodes | self-contained — it only needs the epochs this job already loads, which is why it is the default. A strong but **transient** interaction is diluted by the window mean. |
| `power_traces` | reads the finished **within-electrode windowed ANOVA** runs and their permutation cluster correction (`power_traces_conjunction.electrode_labels`, §15) | strictly more sensitive to transient interactions, and the decoded sets become literally the electrodes the power-trace figures call significant. Needs finished run directories (§6). |

For the `power_traces` route, point at either one run whose ANOVA carried all
four interactions:

```bash
ELECTRODE_DEFINITION=power_traces POWER_TRACES_RUN_DIR=/path/to/run \
  bash submit_stability_flexibility_cross_decoding_dcc.sh
```

or one directory per interaction (`POWER_TRACES_CPC`, `POWER_TRACES_SPS`,
`POWER_TRACES_CPS`, `POWER_TRACES_SPC`). `POWER_TRACES_CORRECTION` chooses
`fdr_bh` (BH across electrodes — the family a test that *counts* electrodes
needs), `cluster` (raw cluster p, matching the existing lab convention), or
`none`.

`ELECTRODE_DEFINITION=none` is the fourth route: it defines no groups at all.
Only the reference group is decoded (every electrode `ELECTRODES` loads), so the
per-group within-block 2×2 has nothing to run on, and the definition window,
`CONTRAST_MODE`, `FDR_CORRECTION`/`ALPHA` and the table settings are unused and
left out of the output folder name. `REFERENCE_GROUP` must be non-empty.

### 17.4 Scripts — how to run it

> **Current defaults.** The submit script's defaults changed on 2026-09-28: it now
> runs the in-job `anova` route on `stimulus_main_effect_conditions`, with
> main-effect (`condition`) groups, raw p, a 0–1.5 s definition window and
> 64/16-sample decoding windows. A saved table is read only with
> `ELECTRODE_DEFINITION=csv`. Where this section disagrees,
> [`decoding.md` › A4 cross-decoding](decoding.md#a4-cross-decoding) — the run-and-read walkthrough —
> describes the scripts as they are.

`dcc_scripts/decoding`, prefix `stability_flexibility_cross_decoding`. Every knob
below is settable from the environment, so no run needs a file edited; each is
also commented where it is defined in
`run_stability_flexibility_cross_decoding_dcc.py`, which is the file to read if
you want to know what one does.

**1. Sanity-check the pipeline first (~1 minute, no data needed).** The synthetic
path plants a code with *known* ground truth, so it tells you the analysis can
tell the two answers apart before you spend cluster time:

```bash
cd dcc_scripts/decoding

# a SHARED code — label transfer SHOULD come out above chance
DATA_SOURCE=synthetic SYNTHETIC_CODE=shared \
    WINDOW_SIZE=16 STEP_SIZE=16 N_SPLITS=3 N_REPEATS=2 N_PERM=50 \
    python run_stability_flexibility_cross_decoding_dcc.py

# an ORTHOGONAL code — each contrast decodable, transfer should be AT chance
DATA_SOURCE=synthetic SYNTHETIC_CODE=orthogonal \
    WINDOW_SIZE=16 STEP_SIZE=16 N_SPLITS=3 N_REPEATS=2 N_PERM=50 \
    python run_stability_flexibility_cross_decoding_dcc.py
```

If `shared` transfers and `orthogonal` doesn't, the machinery works and a null
result on real data means something.

**2. The real run.**

```bash
EPOCHS_ROOT_FILE=Stimulus_-1.0to1.5sec_..._nan_policy_omit \
    bash submit_stability_flexibility_cross_decoding_dcc.sh
```

Everything else has a working default: `ROI=lpfc`, `ELECTRODES=sig`,
`CONDITIONS=stimulus_experiment_conditions`, window `[0.0, 0.5]s`, and
`ELECTRODE_DEFINITION=csv` over the saved A1 tables listed in the script (one
`union` job per table, §17.5). The `anova` definition needs the long single-trial
table (`effect_measure='cluster'`), so a real run assembles both; the
`power_traces` route skips the long-table assembly entirely.

**3. What you'd usually tweak, in order of how often.**

| Want to… | Set |
|---|---|
| decode a different region | `ROI=acc` (keys of `src/analysis/config/rois.py`) |
| run the pooled transfer with 4× the trials per cell (drops the within-block designs) | `CONDITIONS=stimulus_main_effect_conditions` (§17.2) |
| use every electrode, not just baseline-significant ones | `ELECTRODES=all` |
| decode only the loaded electrodes as one set, with no selected groups | `ELECTRODE_DEFINITION=none` (§17.3) |
| move the definition window | `WINDOW_TMIN=0.2 WINDOW_TMAX=0.7` |
| define electrodes from the power-trace runs instead | `ELECTRODE_DEFINITION=power_traces POWER_TRACES_RUN_DIR=...` (§17.3) |
| get the unselected temporal-generalization matrix too | `TEMPGEN_GROUPS=both,all` |
| make it finish faster (at the cost of precision) | `N_REPEATS=5 N_PERM=200 STEP_SIZE=20` |
| sweep the train/test proportion | `FRAC_TRAIN=0.5` (StratifiedShuffleSplit instead of StratifiedKFold) |

**4. Reading the output.** Start with `summary.txt`. The one number that answers
the question is `n_sig_windows` for **label transfer on the `both` group** — not
any single window's accuracy, since the verdict is cluster-corrected across time.
Compare against the `all` (reference) group in the same table: it is every
electrode in the ROI, selected by nothing, so it says what the region does before
any interaction-based selection (§17.1).

**All knobs.** Grouped by what each group controls.

*What data goes in*

| Variable | Default | Meaning |
|---|---|---|
| `EPOCHS_ROOT_FILE` | *required for real runs* | which epoched dataset to load. |
| `DATA_SOURCE` | `real` | `real` = epoched data; `synthetic` = ground-truth dry run. |
| `SYNTHETIC_CODE` | `shared` | synthetic only: `shared` (should cross-decode) or `orthogonal` (should not). |
| `CONDITIONS` | `stimulus_experiment_conditions` | name of a dict in `config/experiment_conditions.py`. Every condition must declare `congruency` **and** `switchType`; declaring the two proportions as well is what enables the within-block designs. `stimulus_main_effect_conditions` is the pooled 2×2 alternative (§17.2). |

*Which electrodes* (§17.1)

| Variable | Default | Meaning |
|---|---|---|
| `ROI` | `lpfc` | which region to decode — a key of `config/rois.py`. |
| `ELECTRODES` | `sig` | `sig` (baseline task-significant) or `all` — which of the ROI's electrodes are **loaded**. |
| `REFERENCE_GROUP` | `all` | name of the unselected all-electrode group; `''` drops it. |
| `MIN_GROUP_SIZE` | `5` | skip electrode groups too small to decode. |

*How the S/F electrode groups are defined* (§17.3)

| Variable | Default | Meaning |
|---|---|---|
| `ELECTRODE_DEFINITION` | `anova` (`csv` in the submit script) | `anova` (in-job window-mean ANOVA), `power_traces` (finished cluster-corrected runs), `csv` (a saved A1 `anova_labels.csv`) or `none` (no groups; only the reference group is decoded). |
| `ANOVA_LABELS_CSV` | the submit script's list | `csv` only: the A1 table, or its result folder. |
| `ANOVA_LABEL_EFFECT` / `ANOVA_LABEL_EFFECTS` | `union` | `csv` only: which population of the table each job starts from; the job then decodes the disjoint groups left in it. `union` (either effect) keeps all of them in one job. The names must match the table's mode (`lwpc`… for proportion, `congruency`… for condition); the submit script skips, and the runner refuses, the other mode's names. |
| `WINDOW_TMIN` / `WINDOW_TMAX` | `0.0` / `0.5` | `anova` only: definition window, in seconds from stimulus onset. |
| `CONTRAST_MODE` | `proportion` (`condition` in the submit script) | `proportion` uses LWPC/LWPS interaction-defined groups; `condition` uses congruency/switchType main-effect-defined groups. For a `csv` table it is read off the A1 folder name (`..._<roi>_<mode>_<correction>`), and a contradicting value is an error. |
| `ALPHA` | `0.05` | FDR threshold for the electrode groups. |
| `FDR_CORRECTION` | `fdr_bh` (submit script: `flags` for csv, `none` otherwise) | `fdr_bh` for primary corrected ANOVA labels, or `none` for raw-p exploratory ANOVA labels. `flags` (csv only) keeps the saved table's own flags. |
| `ANOVA_MODEL` | `oneway` | `anova` + `condition` only: `oneway` tests congruency and switch type in separate ANOVAs; `twoway` fits one Type III `congruency * switchType` ANOVA (main effects balanced over the other factor) and counts the interaction (`CXS`) electrodes per group. Own `_twoway` folder. |
| `ELECTRODE_SELECTION_SPLIT` | `false` | `anova` only: fit the ANOVA on `ELECTRODE_SELECTION_FRAC` (0.3) of the trials and decode the rest, so no decode is circular. |
| `POWER_TRACES_RUN_DIR` | unset | `power_traces` only: one run carrying all four interactions. |
| `POWER_TRACES_CPC` / `_SPS` / `_CPS` / `_SPC` | unset | `power_traces` only: one run directory per interaction (overrides the single-run form). |
| `POWER_TRACES_CORRECTION` | `fdr_bh` | `fdr_bh`, `cluster`, or `none`. |
| `POWER_TRACES_ROI` | unset | `power_traces` only: restrict the labels to one ROI. |

*Decoding hyperparameters* — the **ordinary decoding ones** (§7)

| Variable | Default | Meaning |
|---|---|---|
| `WINDOW_SIZE` / `STEP_SIZE` | `20` / `10` | decoding window and stride, in samples. Bigger stride = fewer windows = faster. |
| `N_SPLITS` | `5` | CV folds — or random resamples per repeat when `FRAC_TRAIN` is set. |
| `N_REPEATS` | `10` | CV repeats. The main runtime lever. |
| `FRAC_TRAIN` | unset | **proportion of trials used for training.** Unset keeps `StratifiedKFold` at `(N_SPLITS-1)/N_SPLITS`; setting it switches to `StratifiedShuffleSplit` at exactly this fraction. |
| `EXPLAINED_VARIANCE` | `0.8` | PCA variance retained. |
| `N_PERM` | `500` | permutations for the cluster test over windows. |
| `TEMPGEN_GROUPS` | `both` (`REFERENCE_GROUP` under `ELECTRODE_DEFINITION=none`) | comma-separated groups to run temporal generalization on; `''` skips it. Each matrix costs `n_windows²` decodes. The submit script exports it rather than passing it through `sbatch --export`, which would cut it at the comma. |
| `TRAIN_LABEL` / `TEST_LABEL` | unset | one requested decode instead of the battery (`stability`/`congruency`, `flexibility`/`switchType`); written to its own `train_<x>_test_<y>/` subfolder. |
| `SEED` | `0` | random seed. |
| `SAVE_DIR` | derived | override the output directory. |

**Outputs** →
`results/<epochs_or_synthetic_tag>/cross_decoding_<roi>_window_<tmin>to<tmax>s_<electrodes>_<definition>/`
— the ROI, electrode set and definition route are all in the path, so runs that
differ in any of them don't overwrite each other. `ELECTRODE_DEFINITION=none`
uses no window, so its runs go to `cross_decoding_<roi>_<electrodes>_none/<conditions>/`
instead:

- `cross_decoding.json` — per design/group: mean and peak accuracy, shuffle mean,
  number of cluster-significant windows (bulky arrays stripped).
- `accuracy_traces.npz` — the true and shuffle accuracy traces, for re-plotting.
- `tempgen_*.npy` — the temporal-generalization matrices.
- `anova_labels.csv` — the per-electrode definition table (real runs; written by
  whichever `ELECTRODE_DEFINITION` route ran).
- `within_block_by_group` (in the JSON) — the per-group 2×2 with the diagonal
  (define == decode) cell omitted (§14.1).
- `cross_decoding_summary.png` — within-block bars, label-transfer traces by
  group, temporal-generalization matrices.
- `summary.txt` — printed verdicts.

**Reading:**

- Cross-decoding **above chance on the `both` group** → a **shared** code (the
  classifier's axis is reused across processes).
- **Chance on `both`** while each process is *individually* decodable →
  **orthogonal** codes = representational-level segregation.
- Read **`n_sig_windows`**, not any single window's accuracy — the verdict is
  cluster-corrected across time, and chance is the refit shuffle null rather than
  an assumed 0.5.
- **Temporal generalization matrix:** broad off-diagonal generalization → a
  sustained/stable code; a narrow diagonal → a moving/phasic code.

### 17.5 Runbook: main-effect populations and the task positive controls

Every job behind two items of [`analysis_plans.md` › Closing figure plan](analysis_plans.md#closing-figure-plan),
in the order to submit them: "Cross-decoding within main-effect groups" (with
main-effect decoding and power traces in the same groups) and "Congruency ↔ switch
cross-decoding with task positive controls". Run the commands on a DCC login node;
each one submits Slurm jobs.

| Step | What | Script | Jobs |
|---|---|---|---|
| 0 | set up the shell | – | – |
| 1 | the main-effect electrode table, if it does not exist | `stats/submit_stability_flexibility_anova_conjunction_dcc.sh` | 1 |
| 2 | dry runs on synthetic data (optional) | A4 + task-transfer submit scripts | 2 |
| 3 | cross-decoding in each main-effect population | `decoding/submit_stability_flexibility_cross_decoding_dcc.sh` | 1 (+1 clean version) |
| 4 | main-effect decoding and power traces in the same populations | `decoding/submit_specific_conditions_decoding_dcc.sh`, `power/submit_specific_conditions_power_traces_dcc.sh` | 10 + 10 |
| 5 | the task positive controls | `decoding/submit_task_transfer_dcc.sh` | 1 |
| 6 | the confound controls: RT matching (+ random control), response-locked, overall activity, seeds | `decoding/submit_stability_flexibility_cross_decoding_dcc.sh` | 5–9 |

Steps 3–5 read the table from step 1, so wait for it; after that they are
independent and can be submitted together.

#### Step 0: set up the shell

```bash
REPO=/hpc/home/$USER/coganlab/$USER/GlobalLocal
cd $REPO                       # the checkout must include submit_task_transfer_dcc.sh
export EPOCHS_ROOT_FILE=Stimulus_-1.0to1.5sec_decFactor_8_outliers_10_drop_and_nan_thresh_perc_5.0_70.0-150.0_Hz_padLength_1.5s_filterbank_hilbert_stat_func_ttest_zmax_20
COND_CSV=$REPO/dcc_scripts/stats/results/$EPOCHS_ROOT_FILE/anova_conjunction_window_0.0to1.5s_sig_lpfc_condition_none
```

**One epochs file for every job.** All the submit scripts below take
`EPOCHS_ROOT_FILE` from the environment, and the electrode table must come from the
same file, which the `COND_CSV` path guarantees. Without the `export`, each script
falls back to its own default, and those disagree: the A4 script's default (no
`_filterbank_hilbert`) is not the file its listed tables were computed from. The
file above is the one the
anatomy, N3b and the A1 script use. To reuse the older condition-mode table listed
in the A4 script instead, export the epochs file it sits under
(`Stimulus_-1.0to1.5sec_0.5sec_within-1.0-0.0sec_base_decFactor_8_outliers_10_drop_thresh_perc_5.0_70.0-150.0_Hz_padLength_1.5s_filterbank_hilbert_stat_func_ttest_ind_equal_var_False_nan_policy_omit`)
and `COND_CSV` follows.

#### Step 1: the main-effect electrode table (skip if it exists)

```bash
ls $COND_CSV/anova_labels.csv || \
    (cd $REPO/dcc_scripts/stats && bash submit_stability_flexibility_anova_conjunction_dcc.sh)
```

The A1 script's defaults are what this runbook assumes: condition mode (one ANOVA
per electrode for the congruency and switch-type main effects), raw p < 0.05
(`FDR_CORRECTION=none`), window 0–1.5 s, task-significant lPFC electrodes. The
table's folder name records the mode (`..._condition_none`), and the jobs below read
it from there.

#### Step 2: dry runs (optional, no data)

```bash
cd $REPO/dcc_scripts/decoding
DATA_SOURCE=synthetic WINDOW_SIZE=16 STEP_SIZE=16 bash submit_stability_flexibility_cross_decoding_dcc.sh
DATA_SOURCE=synthetic SYNTHETIC_CODE=congruency_specific N_REPEATS=5 WINDOW_SIZE=16 STEP_SIZE=8 \
    bash submit_task_transfer_dcc.sh
```

Planted answers: in the first, label transfer comes out above chance (a shared code
is planted) with both within decodes above it; in the second, T1 sits at chance
while T2 transfers. Synthetic epochs are 32 samples long, hence the smaller
windows. Results go under `results/synthetic_<code>/`.

#### Step 3: cross-decoding in each main-effect population

```bash
cd $REPO/dcc_scripts/decoding
ELECTRODE_DEFINITION=csv ANOVA_LABELS_CSV=$COND_CSV bash submit_stability_flexibility_cross_decoding_dcc.sh
```

`ELECTRODE_DEFINITION=csv` is required: the submit script's default route is now
`anova`, which drops the table silently
([`decoding.md` › A4 cross-decoding](decoding.md#a4-cross-decoding) §4.2).

One job. It decodes `both` (congruency ∩ switch), `congruency_only`,
`switch_type_only` and the reference `all` (every lPFC electrode, §17.1). Each gets
the two transfers and the two within decodes, and `summary.txt` compares every
transfer with its ceiling. Output:

```
results/$EPOCHS_ROOT_FILE/cross_decoding_lpfc_window_0.0to1.5s_sig_csv_condition_flags/
    stimulus_main_effect_conditions/anova_label_selections/
    anova_conjunction_window_0.0to1.5s_sig_lpfc_condition_none__effect-union__.../
```

(the `window_0.0to1.5s` and `sig` in that path are unused on the csv route).

**Clean-ceiling version (one more job).** The table was fit on the trials step 3
decodes, so each group's within decode of its *own* effect is inflated
(`stab_to_stab` on `congruency_only`, `flex_to_flex` on `switch_type_only`, both on
`both`); the transfers and the other contrast's ceiling are not. This version
defines the groups in the job on 30% of the trials and decodes the other 70%:

```bash
ELECTRODE_DEFINITION=anova CONTRAST_MODE=condition ELECTRODE_SELECTION_SPLIT=true WINDOW_TMAX=1.5 \
    bash submit_stability_flexibility_cross_decoding_dcc.sh
```

Output: `results/$EPOCHS_ROOT_FILE/cross_decoding_lpfc_window_0.0to1.5s_sig_anova_condition_none/stimulus_main_effect_conditions/`.
It uses the task-significant electrodes (`ELECTRODES=sig`) and raw p. Since
2026-09-30 the split names the folder (`..._anova_condition_none_split0.3s0/`), so
it no longer overwrites an unsplit run with the same settings; a split run from
before that date shares the unsplit folder (the slurm log's `[trial-split]` lines
tell them apart).

Options for either version: the submit script defaults to
`CONDITIONS=stimulus_main_effect_conditions`, which pools the proportions into a
2×2 (~4× the trials per cell for the transfer; the block designs are skipped).
`CONDITIONS=stimulus_experiment_conditions` adds them. With the 16-cell set, the per-group block 2×2 names
the groups `congruency` and `switch_type` and, without the trial split, skips every
decode of a group's own contrast. `TEMPGEN_GROUPS=both,all` adds the temporal
generalization matrix for the unselected group.

#### Step 4: main-effect decoding and power traces in the same populations

```bash
cd $REPO/dcc_scripts/decoding
CONDITIONS="stimulus_congruency_conditions stimulus_switch_type_conditions" \
    ANOVA_LABELS_CSV=$COND_CSV bash submit_specific_conditions_decoding_dcc.sh
cd $REPO/dcc_scripts/power
mkdir -p out/aligned_svm_ncv          # where the power-trace jobs write their logs
ANOVA_LABELS_CSV=$COND_CSV bash submit_specific_conditions_power_traces_dcc.sh
```

Ten power-trace jobs: five populations (`both`, `congruency`, `switch_type`,
`congruency_only`, `switch_type_only`) × the two condition sets. Six decoding jobs:
the decoding script lists only `both`, `congruency_only` and `switch_type_only`
(edit its `ANOVA_LABEL_EFFECTS` array for more; see [`decoding.md`](decoding.md)
§3.2). Unlike A4, these jobs use each population whole. Outputs:

```
dcc_scripts/decoding/figs/$EPOCHS_ROOT_FILE/anova_label_selections/<table>__effect-<population>__.../<condition set>/
dcc_scripts/power/figs/$EPOCHS_ROOT_FILE/anova_within_roi/anova_label_selections/<table>__effect-<population>__.../<condition set>/
```

- Each population was selected on the effect these jobs show, so they are
  descriptive (supplement S2/S2b). The step-3 within decodes are the same contrasts
  matched to the transfers: same trials, same folds.
- These two condition sets pool over the proportion blocks, and ~77% of
  incongruent trials come from 75%-incongruent blocks, so a tonic block difference
  contributes to the congruency contrast. Pre-stimulus accuracy is the artifact
  meter.
- Adaptation inside the groups (S2c): the same two commands with
  `CONDITIONS="stimulus_lwpc_block_balanced_conditions stimulus_lwps_block_balanced_conditions"`.
  Compare groups by the group × effect-type interaction (is LWPC − LWPS larger in
  congruency electrodes than in switch electrodes?), never by significance here
  and not there.

#### Step 5: the task positive controls

```bash
cd $REPO/dcc_scripts/decoding
ELECTRODES=all bash submit_task_transfer_dcc.sh
```

One job: the N3b 2×2 (train in one level, test in the other, uncentered and
centered) with a trial-level factor in place of the block
([`decoding.md` › Cross-decoding controls](decoding.md#cross-decoding-controls) §3.5).

| Design | Decoded | Train → test | Condition set |
|---|---|---|---|
| T1 | task (global vs local) | congruent → incongruent trials | `stimulus_task_by_congruency_conditions` |
| T2 | task | repeat → switch trials | `stimulus_task_by_switch_type_conditions` |
| T3 | congruency | global-task → local-task trials | `stimulus_task_by_congruency_conditions` |
| T4 | switch type | global-task → local-task trials | `stimulus_task_by_switch_type_conditions` |

`ELECTRODES=all` because the csv route of step 3 decodes every lPFC electrode: a
control has to run on the electrodes of the transfer it controls (for the
clean-ceiling version, submit it again with `ELECTRODES=sig`). Output:
`results/$EPOCHS_ROOT_FILE/task_transfer_lpfc_all_w64s16/pooled_design_conditions/`
(`summary.txt`, `task_transfer.json`, `task_transfer_traces.npz`, one figure per
transfer).

#### Step 6: the confound controls

A transfer above chance (step 3, or the `ELECTRODE_DEFINITION=none` run) is not
yet a shared code: incongruent and switch trials are both slower, and both may
simply raise overall activity. The runs that test this, in order, with their
folders, the script that compares them side by side, the reading rules and the
report block, are in
[`decoding.md` › A4 cross-decoding](decoding.md#a4-cross-decoding) §13. In short:

```bash
cd $REPO/dcc_scripts/decoding
A4=submit_stability_flexibility_cross_decoding_dcc.sh
ELECTRODE_DEFINITION=none RT_MATCH=rt     TEMPGEN_GROUPS= bash $A4   # RT-matched trials
ELECTRODE_DEFINITION=none RT_MATCH=random TEMPGEN_GROUPS= bash $A4   # same counts, not RT-matched
ELECTRODE_DEFINITION=none CONDITIONS=response_main_effect_conditions \
    EPOCHS_ROOT_FILE=Response_${EPOCHS_ROOT_FILE#Stimulus_} bash $A4 # response-locked
ELECTRODE_DEFINITION=none ACTIVITY_CONTROL=remove_mean TEMPGEN_GROUPS= bash $A4   # pattern only
ELECTRODE_DEFINITION=none ACTIVITY_CONTROL=mean_only   TEMPGEN_GROUPS= bash $A4   # overall activity only
```

Set these knobs per command, never with `export`: every launcher submits with
`--export=ALL`, so an exported one would carry into later jobs.

#### Checking on the jobs

- `squeue -u $USER` lists them. Logs go to `out/` in the directory you submitted
  from (`out/aligned_svm_ncv/` for power traces), and the top of each `.out` file
  prints the job's settings and its save directory.
- The time limits are the `#SBATCH --time` lines of the `sbatch_*.sh` scripts
  (A1 12 h, decoding 48 h, power traces 10 h, A4 and task transfer 16 h). Slurm
  reads `SBATCH_TIMELIMIT` and it overrides those lines, so a job that runs out
  of time can be resubmitted as `SBATCH_TIMELIMIT=36:00:00 bash submit_...`.
  `N_REPEATS=5` halves the decoding work instead.
- The step-3 job is the heaviest: four groups × four decodes on up to every lPFC
  electrode, plus the block designs and the temporal generalization on `both`.

#### Reading the results, in this order

1. **The prerequisite (step 3).** `stab_to_stab` and `flex_to_flex` on `all` must
   beat shuffle. If either does not, a failed transfer means nothing.
2. **T1.** Task learned on congruent trials should transfer to incongruent ones at
   close to its within accuracy. If it does, the pipeline can carry a code from one
   trial population to another, and a null congruency ↔ switch transfer is not a
   pipeline failure.
3. **The effect-size line.** The task cue (frame colour) is drawn with the stimulus,
   so a task decoder is large and partly visual. `summary.txt` prints within-level
   task accuracy (T1) next to within-level congruency accuracy (T3); the further
   apart they are, the less T1 says about a congruency-sized code.
4. **T3.** Congruency across task is the control at congruency's own effect size.
   Set its "keeps X% of it" beside the step-3 transfer's: congruency transferring
   across task while failing to transfer to switch type is the "separable codes"
   result.
5. **T2 / T4.** On a switch trial the previous task was the other one, so leftover
   previous-task activity reverses between the two levels. A drop here is expected
   even with one task code; report T2 but lean on T1 (the plan's own call).
6. **The groups (step 3).** Compare each group's transfers and ceilings with
   `all`'s. `both` is where a shared code is predicted; read its within decodes
   from the clean-ceiling version, and discard any group with significant
   pre-stimulus windows.
7. **The confound controls (step 6).** Whether the transfer survives RT matching
   (against its random control) and the overall-activity control decides what it
   can be called: a shared code, a shared gain, or an RT difference
   ([`decoding.md` › A4 cross-decoding](decoding.md#a4-cross-decoding) §13.4–13.5).

---

## 18. A5 — timing

**Motivation.** Does the **LWPC** (stability) interaction arise *earlier* in the
trial than the **LWPS** (flexibility) interaction, or later? A *sequence* question
neither the conjunction (§14) nor the cross-decoding (§17) speaks to.

**Method.** The job runs, in order:

0. `_assert_amplitude_invariance` **first** — the latency–amplitude guard as a
   live assertion (scaling a waveform by `k` must not move its 50%-of-peak onset).
   A failure there would invalidate every onset the job goes on to report.
1. Assembles the long table with `effect_measure='cluster'`, so `hg` holds each
   trial's **time course** over the window, plus the window time axis
   (`window_times`, which also verifies every subject shares one axis — bin-by-bin
   grand-averaging is meaningless otherwise).
2. `interaction_time_course` per process: the **equal-cell-weight
   difference-of-differences** of the four `(cond, mod)` cell means per time bin,
   combined across electrodes. Equal cell weighting keeps the estimate orthogonal
   to both main effects, so the ~75/25 proportion imbalance can't leak a main
   effect in as a fake interaction (§14.1's `_interaction_cohens_d` block).
3. `onset_50pct_peak` (onset) and `peak_latency` (shape cross-check) on each
   trace. Normalizing to each effect's **own** peak is what defeats the
   latency–amplitude confound (principle 6): a bigger effect crosses any
   *absolute* threshold sooner, so without it "earlier" would just rename
   "larger". Baked into a unit test: `stab(t) = k·flex(t)` ⇒ equal onsets.
4. `jackknife_onset_difference`: onsets read off **smooth leave-one-electrode-out
   grand averages**, jackknife SE, and the Ulrich–Miller `(N−1)`-corrected paired
   *t* on the LWPC − LWPS difference.

**Direction is not assumed here either.** `onset_50pct_peak` / `peak_latency` take
`expected_sign='auto'` by default: each interaction time course is oriented by its
*own* dominant deflection, so an interaction that shrinks the condition effect
(a negative-going d-o-d) yields a real onset instead of `NaN`. Otherwise a
population whose modulation runs opposite to a hard-coded `+1` would silently drop
out of the jackknife and bias the onset comparison toward whichever process
happened to match the assumed sign. Pass an explicit `+1`/`-1` only when you
genuinely want to test a pre-specified direction.

**Scripts** (`dcc_scripts/stats`, prefix `stability_flexibility_timing`):

```bash
cd dcc_scripts/stats
# validate against a PLANTED onset ordering (stability 0.20 s, flexibility 0.40 s):
DATA_SOURCE=synthetic bash submit_stability_flexibility_timing_dcc.sh
# the falsification: plant the REVERSE ordering; the reported sign must flip:
DATA_SOURCE=synthetic SYNTHETIC_STAB_ONSET=0.40 SYNTHETIC_FLEX_ONSET=0.20 \
    bash submit_stability_flexibility_timing_dcc.sh
# real run — set EPOCHS_ROOT_FILE in the submit script, then:
bash submit_stability_flexibility_timing_dcc.sh
```

| Variable | Default | Meaning |
|---|---|---|
| `DATA_SOURCE` | `real` | `real` = epoched HG time courses; `synthetic` = planted-onset dry run. |
| `SYNTHETIC_STAB_ONSET` / `SYNTHETIC_FLEX_ONSET` | `0.20` / `0.40` | synthetic only: the planted onsets (s). Swap them for the falsification run. |
| `SYNTHETIC_N_SUBJ` | `12` | synthetic only: number of subjects. |
| `WINDOW_TMIN` / `WINDOW_TMAX` | `-0.2` / `0.8` | analysis window — **wider than the A1/A2 default on purpose**: A5 reads a rising flank, so the window must include the baseline and enough post-stimulus time for both effects to turn over. A 50%-of-peak threshold is meaningless while an effect is still climbing at `WINDOW_TMAX` (the job warns when that happens). |
| `ELECTRODES` | `all` | `all` or `sig`. |
| `STATISTIC` | `mean` | `mean` = grand-average the per-electrode d-o-d(t); `t` = t across electrodes (noise-normalized, often a cleaner flank). |
| `ALPHA` | `0.05` | significance threshold for the reported verdict. |

**Outputs** →
`results/<epochs_or_synthetic_tag>/timing_window_<tmin>to<tmax>s_<electrodes>_<statistic>/`:

- `interaction_time_courses.csv` — `time`, `lwpc`, `lwps`: the per-bin
  difference-of-differences behind every onset (the reusable artifact; the
  time-course long table itself is far too large to serialize).
- `jackknife_leave_one_out.csv` — the `N` leave-one-out onset pairs and differences.
- `onset_difference.json` — full-sample onsets/peaks, the jackknife SE, `t_raw`,
  `t_corrected`, `p`, and the 95% CI.
- `timing_summary.png` — 3 panels: the two traces with onset/peak markers, the
  leave-one-out onsets, and the distribution of leave-one-out differences.
- `summary.txt` — printed verdict.

**Reading:** the **sign** of the onset difference says which process's information
arises first (negative = stability leads); the CI / `(N−1)`-corrected *t* say
whether that ordering is reliable. Claim an ordering only when **onset and peak
latency agree** — `summary.txt` checks that for you, and warns instead when an
effect is still at its ceiling at `WINDOW_TMAX` (its "peak" is then just the last
bin and carries no latency information — widen the window).

---

## 19. A6 — brain–behavior

> **Runbook and reading guide: [`archive/a6_brain_behavior.md`](archive/a6_brain_behavior.md).**
> It covers the 2026-09-27 fixes (the behavioral block map, behavior from the same
> trials, the ROI filter), the per-participant scores, the RT confound, every
> output file and how to read it. This section is the summary.

**Motivation.** Tie the neural adaptation to the **actual behavioral control
adjustment**, so the substrates are shown to be *functional*. Three levels:

1. **Across participants, continuous scores** (the version to report) — each
   participant's mean signed per-electrode LWPC / LWPS d against its behavioral
   LWPC / LWPS, both from the same trials, raw and with the RT-linked part of HG
   removed, with split-half reliabilities and the ceiling they put on the
   correlation.
2. **Across subjects, label-based** (comparison only) — does a subject with
   more/stronger LWPC electrodes show a larger behavioral LWPC (congruency ×
   incongruent-proportion) RT effect, and likewise LWPS?
3. **Within subject, single-trial** — does trial-by-trial HG in the LWPC electrode
   group predict the trial-by-trial congruency-sequence RT adjustment (LWPS group ↔
   switch adjustment), via a mixed model with a subject random effect?

**Method.**

1. Assembles the same window-mean long table as A1/A2/A3 (now with `trial`, `rt`
   and `acc` from the epochs metadata), restricted to `ROIS` × `ELECTRODES`, and
   runs the A1 electrode definition (`per_electrode_anova_labels`,
   `contrast_mode='proportion'`) → per-electrode `S`/`F` flags.
2. **Behavior**: per-participant LWPC/LWPS RT magnitudes read from
   `src/config/ieeg_behavioral_subject_level_effects.csv`
   (`load_subject_level_behavior`: `LWPC_effect` / `LWPS_effect` of the
   `key_RT_mean` rows, LOW minus HIGH), matched to the epochs' IDs on their stem.
   The same contrast scored on the long table's own trials
   (`behavioral_lwpc_lwps_magnitudes`) is only a cross-check and the estimate of
   the behavioral reliability behind the level-1 ceiling.
3. **Per-participant scores** (`participant_scores`, `participant_brain_behavior`,
   `rt_adjust_hg`): the mean of each participant's per-electrode d (raw and
   RT-adjusted), reliabilities from one trial split per participant shared by all
   its electrodes, matched and cross correlations, a joint regression of each
   behavioral score on both neural scores, and a disjoint-half check.
4. **Across subjects, label-based** (`subject_level_brain_behavior`) for all three
   summaries — `count` (`n_S`/`n_F`), `frac`, and `effect` (mean interaction F) —
   each with its **cross-pairing** control.
5. **Within subject, single trial** (`trialwise_brain_behavior`).
   `assemble_trial_table` builds a per-(subject, trial) table with RT and the
   window-mean HG averaged over the LWPC and LWPS electrode groups; the mixed model
   `adjustment ~ group HG` with a subject random intercept is then fit for the
   **matched** and the **cross** adjustment.

**The RT confound.** If single-trial HG tracks RT within a cell, every electrode's
d-o-d contains that slope × the participant's behavioral d-o-d. That builds a
matched brain–behavior correlation, and a cross one in proportion to the
behavioral LWPC–LWPS correlation (0.44), so "matched beats cross" and the joint
regression both pass on RT coupling alone. `rt_adjust_hg` removes the RT-linked
part of HG with the pooled within-cell slope (the ANCOVA slope over the 16 design
cells); level (1) reports both variants. Details and a synthetic demonstration:
[`archive/a6_brain_behavior.md`](archive/a6_brain_behavior.md) §4.1.

**How the trial-level adjustment columns are defined.** `trialwise_brain_behavior`
deliberately takes the adjustment columns as *input* — the operationalization is a
design choice, so the launcher makes it explicit (`add_adjustment_columns`). Each
adjustment is the trial's **signed contribution to the very
difference-of-differences the rest of the battery is built on**:

```
adj_congruency(t) = w(t) * (RT_t − mean RT of that subject)
w(t) = +1 for (i, LOW-incongruent) and (c, high-incongruent)
       −1 for (c, LOW-incongruent) and (i, high-incongruent)
```

those being exactly the four cell weights of the LWPC d-o-d — so a subject's mean
`adj_congruency` *is* their (trial-count-weighted) behavioral LWPC / 4, and a
positive slope means "trials with more HG in this electrode group push the
behavioral interaction harder". `adj_switch` is the same construction on
switchType × switch_proportion. **RT and the group HG are both centered within
subject**, so the slope is a purely within-subject quantity — with an uncentered
predictor, between-subject differences in mean HG would leak into the common
slope, which is exactly what the "within subject" framing is meant to exclude.
Because `w` averages about −0.5 over a subject's trials, a plain HG–RT correlation
still leaks into both the matched and the cross slope; read level 3 with that in
mind ([`archive/a6_brain_behavior.md`](archive/a6_brain_behavior.md) §11).

**Scripts** (`dcc_scripts/stats`, prefix `stability_flexibility_brain_behavior`):

```bash
cd dcc_scripts/stats
# a planted link with RT coupling on top, and a matched coupling that beats its
# cross control at levels 2 and 3:
DATA_SOURCE=synthetic bash submit_stability_flexibility_brain_behavior_dcc.sh
# the RT confound alone: level-1 raw r positive, RT-adjusted r ~0
DATA_SOURCE=synthetic SYNTHETIC_LINK=0 SYNTHETIC_RT_COUPLING=0.4 SYNTHETIC_N_SUBJ=24 \
    bash submit_stability_flexibility_brain_behavior_dcc.sh
# the falsification: each neural group drives BOTH adjustments equally;
# `specificity_ok` must stop holding:
DATA_SOURCE=synthetic SYNTHETIC_CROSS_FRAC=1.0 \
    bash submit_stability_flexibility_brain_behavior_dcc.sh
# real run — task-significant lPFC, 0-1.5 s, the N4 epochs file:
bash submit_stability_flexibility_brain_behavior_dcc.sh
```

| Variable | Submitter default | Meaning |
|---|---|---|
| `DATA_SOURCE` | `real` | `real` = epoched data; `synthetic` = ground-truth dry run. |
| `ELECTRODES` / `ROIS` | `sig` / `lpfc` | the electrode set. `ELECTRODES` only filters when `ROIS` names a region (`ROIS=all` keeps every channel). |
| `WINDOW_TMIN` / `WINDOW_TMAX` | `0.0` / `1.5` | analysis window. |
| `MIN_ELEC` | `3` | participants with fewer usable electrodes get no level-1 neural score. |
| `PARTICIPANT_N_SPLITS` | `200` | shared trial splits behind the level-1 reliabilities. |
| `BEHAVIOR_CSV` | `src/config/ieeg_behavioral_subject_level_effects.csv` | the subject-level table the behavioral LWPC / LWPS come from. |
| `SYNTHETIC_LINK` / `SYNTHETIC_RT_COUPLING` | `0.6` / `0.3` | synthetic only, level 1: the planted brain–behavior r, and HG noise SDs per RT SD. |
| `SYNTHETIC_CROSS_FRAC` | `0.25` | synthetic only, levels 2–3: how much of each link leaks into the WRONG pairing. `1.0` destroys specificity (the falsification run). |
| `SYNTHETIC_ACROSS_BETA` / `SYNTHETIC_WITHIN_BETA` | `1.2` / `0.6` | synthetic only, levels 2–3: planted coupling strengths. |
| `ALPHA` / `FDR_CORRECTION` | `0.05` / `none` | A1 threshold for the level-2 S/F flags. |
| `NEURAL_SUMMARY` | `count` | which label-based summary level 2 stars (`count`/`frac`/`effect`); all three are computed. |
| `RUN_TRIALWISE` | `1` | set `0` to skip level 3. |

**Outputs** →
`results/<epochs_or_synthetic_tag>/brain_behavior_window_<tmin>to<tmax>s_<electrodes>_<rois>_<neural_summary>/`:

- `summary.txt` — the three levels in words; level 1 first.
- `participant_scores.csv`, `participant_electrode_scores.csv`,
  `participant_reliability.csv`, `participant_brain_behavior.json` / `.png` —
  level 1 (columns in [`archive/a6_brain_behavior.md`](archive/a6_brain_behavior.md) §9).
- `long_df.csv` (real runs) — the single-trial long table, including `trial`,
  `rt`, `acc`; level 1 can be rerun from it offline.
- `behavioral_magnitudes.csv` — per-participant `lwpc`/`lwps` RT d-o-d (signed,
  ms), from the long table.
- `electrode_labels.csv` — the A1 per-electrode S/F labels level 2 sits on.
- `subject_table_<mode>.csv`, `across_subject.json` — level 2.
- `trial_df.csv` (real runs), `trialwise.json` — level 3.
- `brain_behavior_summary.png` — levels 2 and 3: both matched scatters, the
  across-subject specificity bars, and the within-subject slopes with 95% CIs.

**Reading:** level 1 is the across-participant result. Read the RT-adjusted r
against its reliability ceiling and the |r| needed at this n — a null is
uninformative, and a raw r that shrinks after adjustment was carried by RT.
Specificity is the joint-regression β, not matched |r| > cross |r|. At level 3,
with thousands of trials every slope is "significant", so read the gap between
the matched and cross slopes. See [`archive/a6_brain_behavior.md`](archive/a6_brain_behavior.md)
§10 for the step-by-step reading and the sentence to write for each outcome.

---

## 20. A7 — reconciling the two layers (self-check)

**What it is.** Not a production analysis and not one of the official A1–A6 items
— a **build-a-feature assignment** that checks you understand how the battery's
two inference layers relate. It lives outside `src/` on purpose:
`docs/learning_assignments/segregation_bootstrap/`.

**Why it exists.** A2's two layers can disagree, and they disagree in a specific,
diagnosable way: the continuous correlation is far better powered than the
categorical CMH on the same electrodes (on the worked example in the data-flow
doc, `corr = −0.71, p = 0.0005` next to `OR = 0.75, p = 0.67`). A7 makes you build
the machinery that turns that into one honest verdict.

| # | Function to implement | What it tests that you understand |
|---|---|---|
| 1 | `bootstrap_conjunction_or` | inference resamples **subjects, not electrodes** — and a subject drawn twice must become two separate CMH strata |
| 2 | `classify_segregation` | what `OR < 1` / `corr < 0` vs `OR > 1` / `corr > 0` *mean*, and that a genuine disagreement is its own outcome |
| 3 | `segregation_verdict` | the pipeline order — sensitivities → responsiveness → residualise → correlate, in parallel with labels → CMH → null → bootstrap |

**Run the grader** (from the repo root):
```bash
python -m pytest docs/learning_assignments/segregation_bootstrap/test_a7_segregation_verdict.py -q
```

It is **red until you implement the stubs**, and there is no solution file. The
acceptance criteria are the point: the bootstrap point estimate must equal
`cmh_conjunction(labels)['mh_odds_ratio']` exactly; on the synthetic data (where
`bx`/`by` are drawn independently) the OR CI must **cover 1** and the verdict must
be `inconclusive`; and the subject-resampled CI must be **no tighter** than one
that wrongly treats each electrode as its own stratum — the nesting principle
turned into a test.

Full brief, reading list, and reflect-back questions:
`docs/learning_assignments/segregation_bootstrap/README.md`.

---

## 21. Circularity control — the disjoint trial splits

**The problem.** When decoding is restricted to a *selected* electrode set chosen
on the **same trials** the decoder then scores, selection biases accuracy upward —
double-dipping (principle 1). Two independent guards, for two different leaks:

- **§14.1's ignore-the-diagonal rule** removes the *contrast-level* leak: never
  report a cell decoded on the electrodes its own interaction defined.
- **A disjoint trial split** removes the *trial-level* leak even for off-diagonal
  cells: define electrodes on `P_def`, decode on the disjoint `P_dec`.

**Which guard when.** Selecting on an *orthogonal* contrast (task-responsiveness,
`electrodes='sig'`) is the standard Kriegeskorte defense and only modestly
inflates. Selecting on the *decode contrast itself* (the diagonal) is full
double-dipping and must use the disjoint split **or** be dropped by §14.1.
`electrodes='all'` has no selection and no circularity — the currently-safe
default for the decoding figures.

### 21.1 Two selectors on the same split

The two splits differ **only in the selector**, and the choice is not cosmetic:

| | `electrode_definition_split` (§21.2) | `anova_electrode_selection` (§21.3) |
|---|---|---|
| Module | `decoding/trial_splitting.py` | `decoding/anova_electrode_selection.py` + `run_anova_electrode_selection.py` |
| Selector | responsiveness *t*-test, window vs. baseline, FDR over channels (`select_responsive_channels`) | within-electrode windowed ANOVA + permutation cluster correction — **the power-traces selector** (§6) |
| What it asks | "does this electrode respond to the task at all?" | "does this electrode carry the LWPC / LWPS interaction?" |
| Relation to the decode | approximately orthogonal | *the same construct*, which is why the trial split is mandatory, not optional |
| Electrode sets produced | one | one per selection condition set, **plus** unique / overlap / union |
| Split keyed on | trial position within a condition object | the stable `metadata['trial_count']` trial id, so the split holds **across** condition sets |
| Cost | seconds | permutations × windows × electrodes — the expensive part of the job |

The responsiveness selector answers "am I decoding from live tissue"; it cannot
answer "do different neuronal subpopulations encode stability vs. flexibility
adaptation", because every set it produces is the same set. That question needs
electrodes defined *by process*, which is what §21.3 does.

**How both are wired in.** The split is **off by default** so existing runs
reproduce exactly, and it threads through the ordinary decoding stack (§7):

```
submit_*.sh  --(env vars)-->  run_decoding_dcc.py  --(args)-->  decoding_dcc.py: main()
                                                                    └── if args.electrode_definition_split:
                                                                        apply_electrode_definition_split(...)
                                                                        # electrodes reselected on P_def,
                                                                        # decoder runs on disjoint P_dec only
```

`run_decoding_dcc.py` reads every split parameter from the environment (falling
back to its hardcoded defaults), so a launcher can turn the split on **without
editing code**. Output filenames get a `_defsplit` tag so split and non-split runs
don't collide.

### 21.2 The responsiveness selector

Primitives (unit-tested in `tests/analysis/decoding/test_trial_splitting.py` — 16
tests: disjointness, stratum-proportion preservation, determinism, singleton
handling, the FDR selector, zero-variance rejection):

| Function | Role |
|---|---|
| `stratified_trial_split(strata, frac_def, seed)` | Split trial indices into disjoint definition/decode sets, **stratified** within each stratum so both stay balanced on condition/block; deterministic under `seed`. |
| `strata_key_from_metadata(metadata, strata_cols)` | Build one stratum key per trial from metadata columns (missing columns skipped **with a warning**). |
| `select_responsive_channels(window_means, baseline_means, alpha)` | Held-out selector: per-channel responsiveness t-test with **FDR across channels**; drops dead/zero-variance channels. Run on the *definition* partition only. |
| `apply_electrode_definition_split(subjects_mne_objects, electrodes, rois, ...)` | Orchestration glue: splits every `(subject, condition)` epochs object, selects responsive channels on the pooled definition trials, restricts `electrodes` to them, and returns the **decode partition** so the decoder never sees the definition trials. |

The primitives carry the correctness guarantees; the orchestration is I/O glue —
**smoke-test it on one subject** (trial counts drop ~`frac_def`, a plausible
electrode set survives, the decode still runs) before a full re-run.

**Tutorial:** `src/analysis/decoding/trial_splitting_tutorial.ipynb` — a synthetic,
runs-anywhere walk-through of every primitive, including the double-dipping demo
(selecting on the scored trials inflates accuracy on pure-noise data; the disjoint
split returns it to chance).

**Scripts.** `submit_decoding_with_electrode_definition_split_dcc.sh` runs the
whole non-circular flow in one job (define electrodes on `P_def` → decode on the
disjoint `P_dec`), reusing the ordinary `sbatch_decoding_dcc.sh`:

```bash
cd dcc_scripts/decoding
bash submit_decoding_with_electrode_definition_split_dcc.sh
FRAC_DEF=0.6 SEED=1 ALPHA=0.05 STRATA=congruency,task_sequence,block_type \
    CONDITIONS="stimulus_congruency_by_switch_prop_block_balanced_conditions" \
    bash submit_decoding_with_electrode_definition_split_dcc.sh
```

| Env var | Default | Meaning |
|---|---|---|
| `FRAC_DEF` | `0.5` | fraction of each subject's trials used to **define** electrodes |
| `STRATA` | `congruency,switchType,blockType` | metadata columns to stratify the split on |
| `SEED` | `0` | RNG seed for the split (reproducible) |
| `ALPHA` | `0.05` | FDR q-value for the held-out responsiveness selector |
| `CONDITIONS` | two block-balanced conditions | space-separated condition labels to decode |

> **`STRATA` gotcha.** `STRATA` must name **real metadata columns** — the ones
> `parse_event_name` writes: `congruency`, `task_sequence`, `block_type`,
> `incongruent_proportion`, `switch_proportion`. The default's `switchType` and
> `blockType` are *not* among them, and `strata_key_from_metadata` warns and skips
> names it cannot find, so the default silently stratifies on `congruency` alone.
> Pass `STRATA=congruency,task_sequence,block_type` for the intended
> stratification. (§21.3's launcher already defaults to the correct names.)

**Reading:** read the `_defsplit` accuracy traces exactly like the ordinary
decoding output (§7) — the only difference is that the electrode set was chosen on
trials the decoder never scored, so the accuracy is **not** inflated by selection.
Expect it to be **lower than the non-split run**; that gap is roughly the
double-dipping bias the control removes. The job log prints how many electrodes
survived the held-out selector per ROI.

### 21.3 The ANOVA selector: LWPC vs LWPS, unique and overlapping

Same disjoint-trial idea, **different selector and several output sets**. §21.2
asks "does this electrode respond to the task?" and yields one electrode set;
§21.3 asks "does this electrode carry the LWPC / LWPS interaction?" using the
power-traces within-electrode windowed ANOVA — so the sets it decodes from are
exactly the sets the power-trace figures call significant, and there is more than
one of them. One job:

1. **Split trials once, on a stable trial id.** `collect_subject_trial_strata`
   pools every structure's trials per subject keyed on `metadata['trial_count']`,
   and `assign_trial_partitions` cuts each subject's trials `frac_select` /
   `1 − frac_select`, stratified. Keying on the id rather than the position is what
   makes the split hold **across condition sets** — selection runs over the LWPC
   2×2 and the LWPS 2×2 while the decode runs over its own condition set, three
   different slicings of the same physical trials. A positional split would put
   trial 7 in the selection half of one condition object and the decode half of
   another; §21.2's `apply_electrode_definition_split` documents exactly this as a
   residual leak.
2. **Select on the selection side, per condition set.**
   `select_electrodes_by_windowed_anova` runs the power-traces ANOVA and keeps the
   electrodes with a surviving cluster on the requested effect — by default the
   **highest-order interaction** (`C(congruency):C(incongruentProportion)` for
   LWPC, `C(switchType):C(switchProportion)` for LWPS), because the construct is
   the interaction, not the main effect (§14.1). It writes an ordinary
   within-electrode-ANOVA run directory (`summary.csv`, per-electrode `.npz`,
   `run_config.json`), so a selection run is inspectable with the same tooling as a
   power-traces run.
3. **Set algebra.** `combine_electrode_sets` builds `lwpc`, `lwps`, `lwpc_only`,
   `lwps_only`, `overlap`, `union`. `<label>_only` is the electrode-level analogue
   of the conjunction's `S_only`/`F_only` cells (§14.3).
4. **Decode each set** on the disjoint remainder, into `elecset_<name>/`, with the
   decoded condition **and** the electrode set in every figure title and file name.

Orchestration: `build_anova_selected_electrode_sets` in
`run_anova_electrode_selection.py`. Unit tests:
`tests/analysis/decoding/test_anova_electrode_selection.py` (split disjointness
across condition sets, summary filter, set algebra, naming);
`..._integration.py` runs the real ANOVA on synthetic data with a planted
interaction and asserts a main-effect-only electrode does **not** leak into the
interaction set.

```bash
cd dcc_scripts/decoding
# 30% of trials define electrodes, 70% decode; all six sets
bash submit_decoding_with_anova_electrode_selection_dcc.sh
FRAC_SELECT=0.3 N_PERM=500 SETS=lwpc_only,lwps_only,overlap \
    SEL_LABELS=stimulus_lwpc_conditions,stimulus_lwps_conditions \
    bash submit_decoding_with_anova_electrode_selection_dcc.sh
```

| Env var | Default | Meaning |
|---|---|---|
| `FRAC_SELECT` | `0.3` | fraction of each subject's trials spent **defining** electrodes (rest decodes) |
| `SEL_LABELS` | `stimulus_lwpc_conditions,stimulus_lwps_conditions` | registry keys whose ANOVA defines the sets (each needs `anova_factors`) |
| `SETS` | all | subset of `lwpc, lwps, lwpc_only, lwps_only, overlap, union` |
| `EFFECT` | `interaction` | ANOVA effect to select on; also `any`, a factor name, or an explicit `C(a):C(b)` |
| `N_PERM` | `200` | permutations per electrode — **the cost driver** |
| `ALPHA` / `USE_FDR` | `0.05` / `true` | electrode threshold (BH-FDR across electrodes by default) |
| `STRATA` | `congruency,task_sequence,block_type` | real metadata columns to stratify on (already correct here) |

**Output layout.** One subdirectory per set:

```
figs/<epochs_root_file>/
├── electrode_selection/
│   ├── electrode_selection_report.json          # counts + the electrode lists per set
│   ├── lwpc_congruency_x_incongruentProportion/ # a normal within-elec ANOVA run dir
│   └── lwps_switchType_x_switchProportion/
├── elecset_lwpc_only/<comparison>/<roi>/...     # titled "… — lpfc / LWPC-only electrodes (n = …)"
├── elecset_lwps_only/...
├── elecset_overlap/...
└── elecset_union/...
```

**Reading — what the result means, and what it does not.** The intended read is
the *pattern across sets*: if LWPC-only electrodes decode congruency-by-block but
not switch-by-block, and LWPS-only electrodes do the reverse, that is a double
dissociation over disjoint electrode populations — the multivariate counterpart of
the conjunction's OR < 1. Four caveats decide whether it is worth believing:

- **The comparison is between sets, not against chance.** Set sizes differ (the
  stronger effect recruits more electrodes at fixed α — principle 3), and decoding
  accuracy grows with electrode count. A raw "LWPC-only decodes better than
  LWPS-only" is confounded by n. Compare each set on *its own* two decode cells
  (matched vs. cross), which is within-set and so n-invariant, and sweep
  `ALPHA` before believing any of it.
- **`overlap` is where mixed selectivity hides.** An electrode significant for both
  can carry one shared code or two orthogonal ones; only cross-decoding (§17)
  separates those. `overlap` decoding both contrasts is *not* evidence of a shared
  code.
- **The split costs power twice.** The ANOVA sees `FRAC_SELECT` of the trials, so
  fewer electrodes clear the threshold (and more are skipped by
  `min_trials_per_cell` — the run prints the count); the decoder sees the rest, so
  its accuracy is noisier. 0.3/0.7 is a starting point, not a derived optimum; a
  null at 0.3 is weak evidence of absence.
- **A temporally flat effect is the extent test's blind spot.** The permutation
  null shuffles trial labels within an electrode and reuses that one shuffle at
  every window, so whatever structure a shuffle accidentally retains appears at
  *every* window at once. When the true effect is large and constant across the
  analysis window, the null's cluster-extent distribution piles up at full extent,
  `extent_threshold` rises to meet it, and the strict `extent > threshold`
  comparison can reject a real effect. Reproduced on synthetic data while writing
  `test_anova_electrode_selection_integration.py` (a 3 σ planted interaction was
  missed; 0.8 σ was found). If a selection run returns implausibly few electrodes,
  check the per-electrode F traces before concluding the effect is not there.

---

## 22. Run order, tutorials, and the function map

### 22.1 Order of the analysis (and why this order)

The dependency chain is **A0 → A1 → {A2, A3, A6} → A4 → A5**:

1. **A0 — get the pipeline running and read the segregation module.** Everything
   either calls into or mirrors `stability_flexibility_segregation.py`.
2. **A1 — electrode definition** (§14.1). Produces the CPC/SPS/CPS/SPC labels every
   later step consumes. Nothing downstream is trustworthy until A1 is.
3. **A2 — conjunction** (§14.3). Needs A1's labels. Natural next step: it and A1
   share most scaffolding.
4. **A3 — anatomy** (§16) and **A6 — brain–behavior** (§19) are **independent** of
   each other and can slot in any time after A1.
5. **A4 — cross-decoding** (§17) and **A5 — timing** (§18) are the larger,
   mostly-greenfield pieces; do them once A1/A2 give a trustworthy definition.

### 22.2 Order to walk the tutorial notebooks

Walk them in the same dependency order; each is synthetic and runs anywhere:

| # | Tutorial notebook | Covers | Read alongside |
|---|---|---|---|
| 1 | `src/analysis/stats/stability_flexibility_assignments_sandbox.ipynb` | A1→A6 end to end, fill-in-the-blank, with `reveal("aN_solution")` | all of Part III |
| 2 | `src/analysis/stats/stability_flexibility_segregation_tutorial.ipynb` | A1 definition + A2 conjunction/correlation, line by line: every function of the segregation module unrolled on one planted demo electrode, each step checked against the library | §14, [`walkthroughs/segregation_walkthrough.md`](walkthroughs/segregation_walkthrough.md) |
| 3 | `src/analysis/stats/stability_flexibility_anatomy_tutorial.ipynb` | A3 coverage-conditioned ROI enrichment (incl. `attach_roi` line-by-line) | §16 |
| 3b | `dcc_scripts/stats/stability_flexibility_anatomy_dcc_tutorial.ipynb` | the A3 DCC job line by line, both arms: anatomy maps and the overlapping-ROI trap, coverage, the χ² enrichment test and its within-subject null, `attach_scores`, the `delta` ROI and coordinate tests with the swap null, the noise ceiling; each step checked against the library | §16 |
| 4 | `src/analysis/decoding/trial_splitting_tutorial.ipynb` | the disjoint def/decode split + double-dip demo | §21 |
| 5 | `src/analysis/decoding/cross_decoding_tutorial.ipynb` | A4 pseudo-trials + label/set/temporal transfer | §17, §14.1 |
| 6 | `src/analysis/stats/stability_flexibility_a5_a6_tutorial.ipynb` | A5 timing + A6 brain–behavior | §18, §19 |

Start with the **sandbox** for the whole arc, then take the per-analysis tutorials
in order for depth. Runnable stubs for each assignment are in `docs/skeletons/`.

### 22.3 Function / file map (grep targets)

| Concept | Symbol | File |
|---|---|---|
| Four-interaction electrode definition | `per_electrode_anova_labels` | `src/analysis/stats/stability_flexibility_segregation.py` |
| Nonparametric definition (cross-check) | `per_electrode_labels` | same |
| Balanced d-o-d effect (window mean) | `_interaction_cohens_d` | same |
| Balanced d-o-d effect (time-resolved) | `_interaction_cluster` | same |
| Signed interaction estimator (sign source) | `_interaction_effect` | same |
| Cell weights (d-o-d vs. balanced main effect) | `W_INTERACTION`, `W_MAIN`, `BALANCE_MAIN_EFFECTS` | same |
| Conjunction (CMH) | `cmh_conjunction` | same |
| Permutation null / threshold sweep | `conjunction_permutation_null`, `conjunction_threshold_sweep` | same |
| Continuous correlation (primary) | `compute_sensitivities_per_split`, `split_resolved_corr` | same |
| Continuous correlation (split-averaged diagnostic) | `compute_sensitivities`, `prepare_continuous`, `subject_clustered_corr` | same |
| Noise ceiling (split-half reliability) | `split_resolved_corr` → `reliability_x`/`reliability_y` | same |
| power_traces electrode labels + count battery | `electrode_labels`, `run_power_traces_conjunction` | `src/analysis/stats/power_traces_conjunction.py` |
| Double-dip diagonal map + predicates | `DEFINITION_DECODE_DIAGONAL`, `is_circular_decode`, `circular_decode_for_group` | `src/analysis/decoding/cross_decoding.py` |
| Within-block condition restriction | `filter_conditions` | same |
| Cross-decode label pair + strata | `build_cross_decoding_arrays`, `run_cross_decoding` | same |
| Cross-decode / train-test proportion / temporal generalization | `Decoder.cv_cm_jim_window_shuffle(labels_test=, frac_train=, temporal_generalization=)` | `src/analysis/decoding/decoder.py` |
| Four-group derivation (DCC) | `_interaction_groups`, `_electrode_groups` | `dcc_scripts/decoding/stability_flexibility_cross_decoding_dcc.py` |
| Anatomy join | `attach_roi`, `_derive_group` | `src/analysis/stats/stability_flexibility_anatomy.py` |
| Coverage + enrichment | `build_coverage_matrix`, `roi_group_enrichment_test` | same |
| Disjoint trial split | `stratified_trial_split`, `apply_electrode_definition_split` | `src/analysis/decoding/trial_splitting.py` |
| Trial-id-keyed split (holds across condition sets) | `collect_subject_trial_strata`, `assign_trial_partitions`, `apply_trial_partition` | `src/analysis/decoding/anova_electrode_selection.py` |
| ANOVA-defined electrode sets + set algebra | `select_electrodes_by_windowed_anova`, `combine_electrode_sets` | same |
| Electrode-set figure titles / file slugs | `decoding_figure_title`, `describe_electrode_set`, `electrode_set_slug` | same |
| Selection → decode orchestration (DCC) | `build_anova_selected_electrode_sets` | `src/analysis/decoding/run_anova_electrode_selection.py` |
| power_traces windowed ANOVA (temporal-profile figure) | `run_within_electrode_windowed_anova_cluster_correction`, `load_significant_electrodes` | `src/analysis/power/windowed_anova.py` |
| Timing | `interaction_time_course`, `onset_50pct_peak`, `jackknife_onset_difference` | `src/analysis/stats/stability_flexibility_timing.py` |
| Brain–behavior | `participant_scores`, `participant_brain_behavior`, `rt_adjust_hg`, `subject_level_brain_behavior`, `trialwise_brain_behavior`, `behavioral_lwpc_lwps_magnitudes` | `src/analysis/stats/stability_flexibility_brain_behavior.py` |
| Figure 5 and its scatter-only panel | `figure5_height`, `plot_figure5_height`, `plot_figure5_scatter` | `src/analysis/stats/stability_flexibility_anatomy.py` |
| Coding-axes cosine, ceiling and their CIs | `compare_coding_axes` | `src/analysis/stats/coding_axes.py` |
| Participant sets | `SUBJECT_SETS`, `resolve_subject_set` | `src/analysis/config/subjects.py` |
| Paper-wide block colours | `PROPORTION_COLORS` | `src/analysis/config/plotting_parameters.py` |
| Fixed-geometry panels + label-less variants | `PANEL_MM`, `save_panel_variants` | `src/analysis/utils/panel_layout.py` |
| Split-hemisphere screenshot tightening | `tighten_panels`, `trim_whitespace` | `src/analysis/utils/image_utils.py` |
| One context-comparison panel from a results file | `context_comparison_panel` | `src/analysis/decoding/plots/replot.py` |
| Fig 3 / Fig 4 paper panels | `power_panel`, `draw_power`, `draw_decoding` | `dcc_scripts/vis/paper_panels.py` |

---

# Part IV — Code maintenance

*Moved here on 2026-11-10 from `code_maintenance.md`: notes on the shape of the codebase rather than on any analysis. Each of §23 and §24 keeps its own numbering, so a bare § inside one refers to its own subsections.*

## 23. Refactoring guide


*Refactoring Guide — Making the Codebase Deeper, Not Wider*

This document is for anyone (you, a labmate, or an AI assistant) who needs to
break up the large `.py` files in `src/analysis/` so that implementing a new
feature means reading **one small file**, not scrolling through a 4,700-line
monolith.

It is a companion to Parts I–III of this guide (which tell you *where each
analysis lives*). This part tells you *how to reshape a file once it has grown
too big to hold in your head*.

---

### 0. Status — what has already been done

**`decoding/decoding.py` has been split** (the §4 plan below, executed). The
4,752-line monolith is now a 125-line **facade** that re-exports from focused
submodules:

| Module | Lines | Holds |
|--------|------:|-------|
| `decoding.py` | 125 | facade — re-exports every public name (nothing else) |
| `data_prep.py` | 284 | balancing, `mixup2`, `flatten_features`, `sample_fold` |
| `decoder.py` | 471 | the `Decoder` class + `cv_cm_*` methods |
| `accuracy_stats.py` | 970 | permutation / bootstrap / cluster stats on accuracies |
| `tfr_cluster.py` | 550 | sig-TFR masks + cluster decoding |
| `roi_confusion.py` | 262 | per-ROI confusion-matrix orchestration |
| `context_comparison.py` | 293 | `run_context_comparison_analysis` + overlay |
| `plots/accuracies.py` | 866 | nature-style accuracy plots |
| `plots/confusion.py` | 377 | confusion-matrix + cm-trace plots |
| `plots/trajectories.py` | 673 | PCA / UMAP projections + trajectories |
| `plots/style.py` | 28 | shared `NATURE_STYLE` constant |

Every one of the 46 original functions/classes was moved **verbatim** into
exactly one module, and every existing `from src.analysis.decoding.decoding
import ...` still resolves through the facade — no caller was touched. The two
"cheap wins" (§7) were also applied to this package: the `general_utils`
star-import and the hardcoded `C:/Users/...` path are gone from `decoding.py`.

**Two pre-existing bugs surfaced during the split** (both were already latent in
the old monolith; neither was introduced here, and neither was silently
"fixed" so the refactor stays a pure move):

1. `plot_and_save_tfr_masks` (now in `plots/confusion.py`) calls
   `plot_mask_pages`, which is **never imported** — it lives in
   `spec/wavelet_functions.py`. That code path raises `NameError` if reached.
   Fix: add `from src.analysis.spec.wavelet_functions import plot_mask_pages`
   (verify it doesn't create an import cycle first).
2. `dcc_scripts/spec/get_sig_tfr_differences_dcc.py` and
   `dcc_scripts/decoding/james_sun_cluster_decoding_dcc.py` both
   `import plot_accuracies` from `decoding.decoding`, but **no such function
   exists** (likely a stale rename of `plot_accuracies_nature_style`). Those
   imports were already broken.

**`power/power_traces.py` has been split** (the §5 plan below, executed). The
~2,420-line monolith is now an 81-line **facade** that re-exports from three
focused submodules:

| Module | Lines | Holds |
|--------|------:|-------|
| `power_traces.py` | 81 | facade — re-exports every public name (nothing else) |
| `evoked_builders.py` | 405 | per-electrode / multi-channel evokeds, ROI grand averages, condition subtraction, `time_perm_cluster_between_two_evokeds` |
| `windowed_anova.py` | 1,170 | long-form windowed dataframe, per-window OLS/ANOVA fits, within-/across-electrode permutation cluster correction, FDR, `load_significant_electrodes` |
| `plots.py` | 826 | `plot_power_trace(s)_for_roi(s)`, 2-way / 16-condition interaction plots, `DEFAULT_PLOT_STYLE`, style + color helpers, `anova_results_to_interaction_results_for_plotting` |

All 43 original functions were moved **verbatim** into exactly one module, and
every existing `from src.analysis.power.power_traces import ...` still resolves
through the facade — no caller was touched. The two cheap wins (§7) were applied
here too: the `general_utils` explicit-import list had no star-import to remove,
but the six unused `general_utils` names and the `find_significant_clusters_...`
import were dead and are gone, and the `sys.path`/`__file__` juggling at the top
of the file was deleted (relies on `pip install -e .`).

**One pre-existing bug surfaced during the split and was fixed** (latent in the
old monolith, not introduced by the move): `apply_fdr_correction_to_windowed_results`
(now in `windowed_anova.py`) calls `multipletests`, which the monolith only ever
imported **locally inside** `run_within_electrode_windowed_anova_cluster_correction`
— so it was never in module scope, and that code path raised `NameError` if
reached. Fixed by hoisting `from statsmodels.stats.multitest import multipletests`
to module level (and dropping the now-redundant local import).

**Still monolithic** (not yet split): `utils/general_utils.py` (§6).

#### Installation (needed now that the path hacks are gone)

The decoding modules no longer patch `sys.path`, so `src` and `ieeg` must be
importable the normal way — i.e. **`pip install -e .` from the repo root is now
a prerequisite, not a convenience**. The instructions are in the repo-root
[`README.md`](../README.md) ("Python environment setup"); run it once per
environment, not once per session.

The other analysis files (preproc, spec, dcc_scripts) still carry the old
`sys.path.append("C:/Users/jz421/...")` line; sweeping those is the natural
next cheap win now that `pip install -e .` provides `ieeg` on the path.

---

### 1. The goal, stated precisely

The problem with the big files is **not** that they do too much work — it's
that they mix unrelated concerns behind **no interface**. To change any one
thing you must load all of them.

We are borrowing one idea from John Ousterhout's *A Philosophy of Software
Design*: prefer **deep modules** — a *small, obvious interface* hiding a *large
implementation*. A file you import three well-named functions from, and never
otherwise open, is deep. A file where you must read all 4,700 lines to find the
three you need is **wide**, and wide is the thing we are killing.

#### The trap to avoid

"Make it deeper" does **not** mean "add layers." A `manager` that calls a
`handler` that calls a `service` is *more* shallow modules stacked up — now you
chase one feature through six files. That is worse than the monolith.

> **The rule:** split by **concern**, not by adding call-tree depth.
> After a split, adding a feature should mean: open *one* file whose name tells
> you it's the right one, import 2–3 named helpers, and never scroll past code
> unrelated to your task.

"Deeper" here = **narrower files behind clear names**, not longer call chains.

---

### 2. Priority order (highest leverage first)

| File | Lines | Why it hurts | Target |
|------|------:|--------------|--------|
| `decoding/decoding.py` | ~4,750 | 8 concerns in one file; imported by 8+ modules | §4 below |
| `power/power_traces.py` | ~2,420 | evoked-building + ANOVA + plotting mixed | §5 below |
| `utils/general_utils.py` | ~2,300 | a domain-agnostic **grab-bag**, star-imported everywhere | §6 below |
| `config/experiment_conditions.py` | ~1,180 | mostly *data*, lower urgency | leave until it blocks you |

**Do not do all of this at once.** The pattern that actually works:
**refactor the file you are about to work in, right before you add the
feature.** Splitting `decoding.py` pays for itself the moment you start
assignment **A4 (cross-decoding)**, which drops a new file into that package.

---

### 3. The safe mechanical recipe (use this for every split)

Eight-plus files import from `decoding.py` alone
(`process_bootstrap.py`, `power_traces.py`, three `dcc_scripts/*`, the
`docs/skeletons/`, etc.). You **cannot** move functions and break every caller.
Do this instead, **one concern at a time**:

1. **Pin behavior first.** Run the existing tests and confirm green *before
   touching anything* (`tests/analysis/decoding/test_decoding.py` is 1,361
   lines of safety net). If a target has no test, that is a signal — add a thin
   smoke test before refactoring it.

2. **Extract one concern.** Start with the **leaf-most, lowest-risk** group —
   the functions nothing else depends on (e.g. the PCA/UMAP trajectory plots).
   Move them **verbatim** into a new module; fix only their imports.

3. **Keep the old file as a facade.** At the bottom of the old file, re-export
   what you moved:

   ```python
   # decoding.py — kept as a thin facade during migration
   from .plots.trajectories import (
       plot_static_pca_projection,
       plot_pca_over_time,
       plot_pca_3d_trajectory,
       plot_high_dim_decision_slice,
       plot_static_umap_projection,
       plot_umap_3d_trajectory,
   )
   ```

   Every existing `from src.analysis.decoding.decoding import ...` keeps working
   **untouched**. This is the key move: it decouples *where code lives* from
   *what callers type*, so you refactor without a big-bang rename.

4. **Run the tests again.** Green → **commit**. One concern = one small,
   reviewable, reversible commit.

5. **Repeat** for the next concern. Migrate callers to the real module paths
   *opportunistically, later*, once things have settled. Delete a re-export only
   after `grep` shows no one imports it from the old location.

> **Prefer explicit re-exports over `from x import *` in the facade.** Star
> re-exports hide what's public and reintroduce the very problem in §7.

---

### 4. Worked plan: `decoding/decoding.py`

The file already clusters into eight concerns. Target layout:

```
src/analysis/decoding/
  decoder.py            # Decoder class + cv_cm_* methods
  data_prep.py          # balancing / mixup / fold sampling / flatten
  roi_confusion.py      # get_confusion_matrices_for_rois_* orchestration
  tfr_cluster.py        # sig-TFR masks + cluster decoding
  accuracy_stats.py     # permutation / bootstrap / cluster stats on accuracies
  plots/
    __init__.py
    accuracies.py       # nature-style accuracy + multi-cluster plots
    confusion.py        # confusion-matrix + cm-trace plots
    trajectories.py     # PCA / UMAP projections + 3D trajectories
  context_comparison.py # run_context_comparison_analysis orchestration
  decoding.py           # thin facade re-exporting the public names
```

Extraction order (leaf-most → most-depended-on), with the functions to move:

| Step | New module | Functions to move (from `decoding.py`) |
|-----:|-----------|----------------------------------------|
| 1 | `plots/trajectories.py` | `plot_static_pca_projection`, `plot_pca_over_time`, `plot_pca_3d_trajectory`, `plot_high_dim_decision_slice`, `plot_static_umap_projection`, `plot_umap_3d_trajectory` |
| 2 | `plots/accuracies.py` | `plot_accuracies_nature_style`, `create_multipanel_nature_figure`, `plot_true_vs_shuffle_accuracies`, `plot_accuracies_with_multiple_sig_clusters`, `find_contiguous_clusters` |
| 3 | `plots/confusion.py` | `get_display_labels_from_cats`, `plot_and_save_confusion_matrix`, `plot_and_save_tfr_masks`, `extract_pooled_cm_traces`, `plot_cm_traces_nature_style` |
| 4 | `data_prep.py` | `concatenate_and_balance_data_for_decoding`, `mixup2`, `flatten_features`, `sample_fold` |
| 5 | `accuracy_stats.py` | `compute_accuracies`, `perform_time_perm_cluster_test_for_accuracies`, `make_pooled_shuffle_distribution`, `find_significant_clusters_of_series_vs_distribution_based_on_percentile`, `find_cluster_lengths`, `get_max_perm_cluster_lengths_based_on_percentile`, `compute_pooled_bootstrap_statistics`, `do_time_perm_cluster_comparing_*` (×2), `do_mne_paired_cluster_test`, `get_time_averaged_confusion_matrix`, `_run_single_permutation`, `cluster_perm_paired_ttest_by_duration`, `run_two_one_tailed_tests_with_time_perm_cluster`, `get_pooled_accuracy_distributions_for_comparison` |
| 6 | `tfr_cluster.py` | `decode_on_sig_tfr_clusters`, `compute_sig_tfr_masks_from_roi_labeled_array`, `compute_sig_tfr_masks_for_specified_channels`, `compute_sig_tfr_masks_from_concatenated_data`, `apply_tfr_masks_and_flatten_to_make_decoding_matrix`, `get_confusion_matrix_for_rois_tfr_cluster` |
| 7 | `roi_confusion.py` | `get_and_plot_confusion_matrix_for_rois_jim`, `get_confusion_matrices_for_rois_time_window_decoding_jim` |
| 8 | `decoder.py` | `Decoder` class (and its `_window_and_predict_minimal`, `cv_cm_*`, `fit_predict`, `calculate_scores` methods) |
| 9 | `context_comparison.py` | `run_context_comparison_analysis`, `plot_cross_block_overlay` |

Do steps 1–3 (the plotting concerns — safest, most self-contained) first and
you've already carved ~1,300 lines of pure plotting out of the hot path.

---

### 5. Worked plan: `power/power_traces.py`

Three concerns, already visible from the `_private` helper clusters:

```
src/analysis/power/
  evoked_builders.py    # combine/extract/make_*_evokeds, ROI grand averages
  windowed_anova.py     # process_windowed_data_for_anova, create/perform_*_anova,
                        #   run_within_electrode_windowed_anova_cluster_correction,
                        #   FDR correction, load_significant_electrodes
  plots.py              # plot_power_trace(s)_for_roi(s), 2way/16-condition
                        #   interaction plots, apply_plot_style, color helpers
  power_traces.py       # facade re-exporting the public names
```

Same recipe as §3. `plots.py` is the safe first extraction.

---

### 6. Worked plan: `utils/general_utils.py`

This one is a **grab-bag**, not a domain module, and it is star-imported
across the codebase — so the facade step (§3.3) matters most here. Split by
domain:

```
src/analysis/utils/
  io.py          # load/save subjects↔ROI dicts, mne objects, sig-chans, acc arrays
  epochs.py      # get_trials(+outlier variants), handle_outliers, NaN imputation,
                 #   filter_and_average_epochs, windower
  rois.py        # make_/filter_/sig_electrodes_per_subject_roi machinery
  stats.py       # permutation_test, within/across-electrode permutation tests,
                 #   ANOVA helpers, extract_significant_effects
  lab_paths.py   # get_default_LAB_root, resolve_lab_root, _subdir
  general_utils.py  # facade re-exporting everything above (keeps `import *` callers alive)
```

Because callers do `from ...general_utils import *`, keep `general_utils.py`
re-exporting **all** public names until you've migrated those callers to
explicit imports (see §7).

---

### 7. Two cheap wins to fold in

These are independent of the splits and each directly reduces how much context
you must load:

1. **Kill `from ...general_utils import *`** (e.g. `decoding.py` line ~82, which
   even carries a `# TODO: fix these` next to it). Star-imports are why you
   can't tell where a name comes from — they force you to mentally load a
   2,300-line file to read any file that stars it. Replace with explicit
   imports; jump-to-definition then works.

2. **Delete the hardcoded `sys.path.append("C:/Users/jz421/Desktop/...")`** and
   the `__file__` path juggling at the top of the analysis files. Run
   `pip install -e .` (there is already a `setup.py`) once, and `src.analysis...`
   is importable everywhere — no per-file path hacks.

---

### 8. Definition of done (per split)

A split is finished when:

- [ ] Each new module is a single concern, roughly 200–600 lines.
- [ ] The old filename still imports and re-exports every previously-public name
      (nothing downstream broke).
- [ ] `tests/analysis/...` is green — same tests, same results as before.
- [ ] No new `import *`; the facade uses **explicit** re-exports.
- [ ] The change is one commit per concern, each independently revertible.

You'll know it worked when the next feature (e.g. `decoding/cross_decoding.py`
for assignment A4) is a new peer file that imports `data_prep` and
`accuracy_stats` — and you never have to open the old monolith to write it.

## 24. Consolidation candidates


*Consolidation candidates — duplicated and near-duplicated code*

A survey of code that exists in more than one place in this repo. Nothing here
has been changed; this is a decision list.

Each entry gives **what is duplicated**, **how identical it is** (measured by
comparing normalized ASTs, so formatting and comments don't count), **why it
probably happened**, and **what merging it would cost**. They are ordered by
*value ÷ risk*: tier 1 is close to free, tier 4 is a real project.

The measurement pass covered every `.py` file in `src/`, `dcc_scripts/`,
`aaron_code/`, `docs/` and the repo root. Notebooks were not compared to each
other (see §5).

---

### Tier 1 — Safe deletions and one-line imports

These are exact or near-exact copies with an obvious single owner. Each is a
delete-and-import, no behavior change.

#### 1.1 `makeRawBehavioralData.py` is byte-identical in two places

| | |
|---|---|
| **Files** | `makeRawBehavioralData.py` (repo root) and `src/analysis/preproc/makeRawBehavioralData.py` |
| **Identical?** | `diff` reports **zero differences**. All five functions (`load_dataframes`, `combine_dataframes`, `format_subject_ids`, `format_subject_id`, `save_accuracy_arrays`, `main`) match exactly |
| **Why** | The root copy predates the `src/` package; the package copy was added without removing it |
| **Fix** | Delete the root copy. The README's "Post-BIDS Preprocessing" step 3 references a *notebook* (`makeRawBehavioralData.ipynb`) that no longer exists, so no documented workflow points at the root file |
| **Risk** | None found — nothing in the repo imports either by module path |

#### 1.2 `_json_safe` is defined three times, identically

| | |
|---|---|
| **Files** | `dcc_scripts/stats/power_traces_conjunction_dcc.py`, `stability_flexibility_anova_conjunction_dcc.py`, `stability_flexibility_segregation_dcc.py` |
| **Identical?** | Yes — 10 lines, identical AST in all three |
| **Fix** | Move to `src/analysis/utils/general_utils.py` (or a small `dcc_scripts/_common.py`) and import. The other three stats cores (`anatomy`, `timing`, `brain_behavior`) also each define a `_json_safe`, slightly diverged — fold them into the same one |
| **Risk** | Very low. Serialization helper with no state |

#### 1.3 `_is_epochs_like` is defined twice, identically

| | |
|---|---|
| **Files** | `src/analysis/decoding/anova_electrode_selection.py`, `src/analysis/decoding/trial_splitting.py` |
| **Identical?** | Yes — 3 lines |
| **Why** | `anova_electrode_selection.py` was written as "`trial_splitting.py` but with a different selector", and copied the helper along with the split logic |
| **Fix** | Keep the one in `trial_splitting.py` (the older module) and import it |
| **Risk** | None |

#### 1.4 `find_clusters` — the same nested helper in a decoding plot and a power plot

| | |
|---|---|
| **Files** | `src/analysis/decoding/plots/accuracies.py:411`, `src/analysis/power/plots.py:354` |
| **Identical?** | Yes — 16 lines, identical AST. Both are *nested* inside their respective plotting functions, which is why it wasn't obvious |
| **Note** | `accuracies.py` **also** has a module-level `_cluster_spans` and `plots.py` a `_find_cluster_spans` that do the same job again — so contiguous-cluster-span extraction exists in ~4 forms across the two plotting modules |
| **Fix** | One `contiguous_spans(mask) -> list[(start, end)]` in a shared plotting util, used by all four sites |
| **Risk** | Low, but do check each caller's boundary convention (inclusive vs exclusive end index) before merging — that's the one place a silent off-by-one could hide |

#### 1.5 `read_trial_outlier_counts`

| | |
|---|---|
| **Files** | `plot_epoched_data.py` (root), `src/analysis/utils/general_utils.py` |
| **Identical?** | 98% — 5 lines, differ only in a default argument |
| **Fix** | Root script imports from `general_utils` |
| **Risk** | None (root script is legacy anyway — see §4.1) |

---

### Tier 2 — Same file, two copies: `src` vs `dcc_scripts`

The pattern here is "I needed this on the cluster, so I copied it and changed
the paths." Each is a real fork that has since drifted, so merging means picking
which drift was intentional.

#### 2.1 `wavelet_functions.py` vs `wavelet_functions_dcc.py` — the biggest one

| | |
|---|---|
| **Files** | `src/analysis/spec/wavelet_functions.py` (962 lines), `dcc_scripts/spec/wavelet_functions_dcc.py` (638 lines) |
| **Overlap** | **7 functions are byte-identical**: `get_wavelet_baseline` (39L), `load_tfrs` (40L), `plot_mask_pages` (105L), `load_and_get_sig_wavelet_differences` (53L), `load_and_get_sig_wavelet_ratio_differences` (21L), plus `make_and_get_sig_wavelet_differences` (99% match) and `load_wavelets` (93% match). That is **~360 lines duplicated verbatim** |
| **Divergence** | `get_uncorrected_wavelets` is 83% similar (the DCC version drops some kwargs). The `src` version has the multitaper functions the DCC version lacks; the DCC version has `get_trials_for_wavelets` and `get_sig_wavelet_differences` the `src` version doesn't. `load_wavelets` differs in its signature (`layout` vs `bids_root`) |
| **Why** | Classic path-fork. But note: **`wavelet_functions_dcc.py` already imports from `src`** — so the `sys.path` reason for forking is gone |
| **Fix** | Make `wavelet_functions_dcc.py` a thin facade over `src/analysis/spec/wavelet_functions.py`, exactly like `decoding.py` and `power_traces.py` already are. Port the two DCC-only functions into `src` first; reconcile the `layout`/`bids_root` signature by accepting either |
| **Risk** | **Medium.** This is the one with real drift. Worth doing, but read both `get_uncorrected_wavelets` implementations side by side before choosing — if the DCC version's dropped kwargs were a deliberate fix, keeping the `src` version silently changes cluster output |
| **Payoff** | ~360 lines gone, and TFR fixes stop needing to be applied twice |

#### 2.2 `plot_clean.py` vs `plot_clean_dcc.py`

| | |
|---|---|
| **Files** | `src/analysis/preproc/plot_clean.py` (214L), `dcc_scripts/preproc/plot_clean_dcc.py` (217L) |
| **Overlap** | `fix_events_file` (27L) **identical**; `main` **94% identical** |
| **Real differences** | Only four, and all four are configuration, not logic: (a) `LAB_root` — `get_default_LAB_root()` vs a hardcoded `/cwork/$USER`; (b) the `src` version drops a list of EEG channels, the DCC version has that commented out; (c) the DCC version calls `channel_outlier_marker(raw, 3, 2, save=True)`, the `src` version has it commented out with a note that "`get_good_data()` reruns it anyway"; (d) the `src` version still has a `sys.path.append("C:/Users/jz421/...")` line |
| **Fix** | One module, with `--lab-root` and `--drop-eeg-channels` / `--mark-channel-outliers` flags. `plot_clean_dcc.py` becomes a 5-line wrapper that sets the cluster defaults |
| **Risk** | **Low-medium.** Difference (c) is a genuine behavioral divergence — the two copies currently do *different preprocessing*. Merging forces a decision about which is correct, which is itself worth surfacing |

#### 2.3 Block-effect diagnostics exist twice

| | |
|---|---|
| **Files** | `src/analysis/power/block_diagnostics.py` (253L, library), `dcc_scripts/power/diagnose_block_effects.py` (263L, script) |
| **Overlap** | Not textual duplication — the DCC script *does* import the library. But both docstrings describe the same analysis in near-identical prose, and the script re-implements window/label handling the library already has |
| **Fix** | Low priority. Mostly worth a look to confirm the script isn't re-deriving `block_labels_from_metadata` |
| **Risk** | Low |

---

### Tier 3 — Within-package duplication

#### 3.1 `src/analysis/pac/` — five files sharing six helpers

This subpackage has no shared-utilities module, so each script carries its own
copy of the same helpers.

| Helper | Copies | Identical? |
|---|---|---|
| `make_windows` | 4 (`env_correlation`, `theta_connect`, `env_plot`, `plot_timeline`) | Two variants: the correlation pair matches at 91%, the plotting pair at 83%, and the two variants take **different arguments** (`start,end,win_len` vs `time_start,time_end,window_width,time_step`) |
| `read_sig_pairs_for_subjects` | 2 (`env_plot`, `plot_timeline`) | **Identical**, 26L |
| `extract_clusters` | 2 (`env_plot`, `plot_timeline`) | **Identical**, 21L |
| `find_roi_names` | 2 (`env_correlation`, `theta_connect`) | 87% — and **both embed their own copy of `rois_dict`**, which already lives in `src/analysis/config/rois.py` |
| `load_epochs` | 2 (`env_correlation`, `theta_connect`) | 97% |
| `_bh_fdr` | 2 (`env_correlation`, `theta_connect`) | 93% |
| `build_paired_matrices` | 2 (`env_plot`, `plot_timeline`) | 20% — same name, genuinely different code. **Rename one**; a shared name that means two things is worse than a duplicate |
| `plot_pair_result` | 2 (`env_plot`, `plot_timeline`) | 60% |
| `sanitize_filename` | 3 (`env_correlation`, `env_plot`, and `preproc/make_epoched_data_saved.py`) | ~75–98%, all 2 lines |

| | |
|---|---|
| **Fix** | Add `src/analysis/pac/_common.py` with the six shared helpers; have `find_roi_names` import `rois_dict` from `src.analysis.config.rois` instead of embedding it. Rename the diverged `build_paired_matrices` pair |
| **Risk** | **Low mechanically, medium socially.** This code was written by a different contributor and does not currently import from the rest of `src/`. Worth checking with them before restructuring, and worth doing in one commit so their in-flight work rebases cleanly |
| **Payoff** | ~120 lines, and the embedded `rois_dict` copies stop being able to drift from the real one — that one is a correctness risk, not just tidiness |

#### 3.2 `make_epoched_data.py` × 3

| | |
|---|---|
| **Files** | `make_epoched_data.py` (498L), `make_epoched_data_saved.py` (317L), `make_epoched_data_with_phase.py` (319L) |
| **Status** | **Partly done already.** `epoch_helpers.py` was created to hold the three helpers all three shared. But their `main()`s are still 95% identical (`saved` vs `with_phase`), and the bodies still overlap heavily in load → clean → epoch → rescale |
| **Real differences** | `saved` writes epochs to disk and applies a bipolar re-reference; `with_phase` returns amplitude *and* phase; the base version computes stats and significant electrodes |
| **Fix** | One script with `--save-epochs`, `--return-phase`, `--bipolar` flags, sharing one pipeline body. Or, less invasively, extract the common load-clean-epoch-rescale block into `epoch_helpers.py` and leave three thin scripts |
| **Risk** | **Medium-high.** This is the code every downstream result depends on. If you do it, do it with a regression check: run the current and merged versions on one subject and assert the epochs arrays match bit for bit |

#### 3.3 `dcc_scripts/*/run_*_dcc.py` — 15 entry points, ~3250 lines of the same shape

| | |
|---|---|
| **Pattern** | Every entry point reads defaults from environment variables: `os.environ.get` appears **36×** in `run_decoding_dcc.py`, 40× in `run_stability_flexibility_cross_decoding_dcc.py`, 26× in `run_power_traces_conjunction_dcc.py`, and 13–25× in five more. Each hand-writes `int(os.environ.get('X', '12'))` / `float(...)` / a bespoke bool parse |
| **Evidence of the itch** | `run_decoding_dcc.py` already defines a private `_env_bool()` — but only for itself |
| **Similarity** | `run_analysis()` bodies pair up at 74–78% (e.g. `run_make_wavelets_dcc` vs `run_plot_wavelets_dcc`; the two stats entry points) |
| **Fix** | A `dcc_scripts/_env.py` with `env_str / env_int / env_float / env_bool / env_list(name, default)`. Each entry point keeps its own knob list (that's the point of the layer) but stops re-implementing parsing and coercion |
| **Risk** | **Low, and it fixes a real bug class.** Hand-rolled bool parsing is where `FLAG=false` silently becomes `True`. Worth doing for correctness, not just line count |
| **Payoff** | Perhaps 200–300 lines, plus consistent behavior on malformed environment values |

#### 3.4 `src/task/practiceGlobal.m` and `practiceLocal.m` are 98% the same file

| | |
|---|---|
| **Files** | `src/task/practiceGlobal.m` (529L), `src/task/practiceLocal.m` (528L) |
| **Identical?** | 98% by character. `diff` reports **27 changed lines out of ~529** |
| **What actually differs** | The function name; `createTaskArr(nTrials, 'g')` vs `'l'`; the output filename (`GL_Global_Practice_Data_#…` vs `GL_Local_…`); one `TextSize` (24 vs 32); and a swap of the two response-key legend colors/labels (red/"Big" vs blue/"Small"). **Nothing else.** The entire trial loop, timing, saving, pause handling and accuracy logic is byte-identical |
| **Fix** | One `practiceSingleTask(taskType, …)` taking `'g'`/`'l'` and a small style struct. `practiceGlobal`/`practiceLocal` become two-line wrappers, so `Master_Script.m` doesn't change |
| **Risk** | **Low mechanically, but this is participant-facing timing code.** Psychtoolbox timing is the whole point of the task, and a merge must not add a branch inside the trial loop. Test on a real display with a real participant run before it touches data collection |
| **Also** | `practiceGlobalLocal.m` is 93–95% similar to both, and `mainTask.m` is 66–73% similar to all three — the same trial loop, four times. Merging *those* is a bigger job than the pair above, and lower value: start with the 98% pair and see how it feels |

#### 3.5 `save_results` / `make_plots` / `write_summary` across the six stats cores

| | |
|---|---|
| **Files** | The six `dcc_scripts/stats/*_dcc.py` cores |
| **Similarity** | 15–51% pairwise — **too low to merge the functions**, but the *sequence* is identical in all six: build results dict → `_json_safe` → dump JSON → write CSVs → make figures → write a text summary |
| **Fix** | Don't merge the bodies. Extract only the shared scaffolding: `write_json(obj, path)`, `write_summary_header(meta)`, the save-directory convention. Leave each analysis's actual content alone |
| **Risk** | Low if scoped to scaffolding; high if someone tries to unify the bodies. Recommend the narrow version only |

---

### Tier 4 — Dead, superseded, or deliberately duplicated (mostly: leave alone)

#### 4.1 `aaron_code/` — a whole vendored decoding pipeline

`aaron_code/` contains a second `Decoder` class (twice, in fact:
`aaron_decoding_init.py` and `aaron_plot_decoding_ieeg_example.py`), a second
`GroupData`, and duplicates of `flatten_features` (**identical** to
`src/analysis/decoding/data_prep.py`'s), `fit_predict` (**identical** to
`decoder.py`'s), `sample_fold` (32% — diverged), `windower` (19% — diverged) and
`classes_from_labels`.

**Recommendation: leave it, but label it.** Nothing in `src/` or `dcc_scripts/`
imports it — it's reference material, and the value of reference material is
that it is frozen. The README now says so explicitly. The alternative, if the
directory has outlived its usefulness, is deleting it wholesale rather than
merging it — partial merging would give you the worst of both.

#### 4.2 `docs/skeletons/a1…a6_*.py` vs the implemented modules

`docs/skeletons/a1_anova_labels.py` contains `per_electrode_anova_labels` and
`_anova_interaction_stats`, which now also exist (implemented) in
`src/analysis/stats/stability_flexibility_segregation.py`. Same for a2–a6.

**This duplication is the point** — they are assignment stubs whose docstrings
name the drop-in target. Leave them. The only maintenance question is whether a
finished skeleton should be marked "implemented, see `<module>`" so nobody
implements it twice.

#### 4.3 Legacy root scripts and notebooks

`roi_analysis.ipynb`, `whole_brain_analysis.ipynb`, `plot_HG_and_stats.ipynb`,
`plot_clean.ipynb`, `plot_epoched_data.py` overlap heavily with the maintained
`src/analysis/` code, and `src/analysis/power/roi_analysis.py` is an
explicitly-labelled "ongoing refactoring of roi_analysis.ipynb" that still
carries a hardcoded `C:/Users/jz421/...` path.

**Recommendation: don't merge, decide.** Either finish the port and delete the
notebook, or move the notebook to a `legacy/` directory so nobody mistakes it
for current. The in-between state — a half-finished refactor next to the
original — is what makes the tree confusing. `src/analysis/power/roi_analysis.py`
is either the successor to `roi_analysis.ipynb` or it isn't; right now it's
neither.

#### 4.4 `src/analysis/config/group_data.py`

A 32-line `GroupData` class whose own docstring says: *"In progress, dunno if
this will ever be used tbh."* Nothing imports it. `aaron_code/aaron_grouping.py`
has a 228-line `GroupData` that is 1% similar.

**Recommendation: delete**, or move it next to the notebooks as an explicit
sketch. It currently reads as API.

#### 4.5 `make_subjects_electrodes_to_ROIs_dict` in two places

`src/analysis/pac/get_channels_detail.py` (54L) and
`src/analysis/utils/general_utils.py` (86L) share a name but are only 12%
similar — the PAC one builds a simpler dict for its own use.

**Recommendation:** rename the PAC one (e.g. `make_pac_channel_roi_map`) rather
than merging. Same-name-different-behavior is the more dangerous problem here,
and it's a one-line fix.

---

### 5. What this survey did *not* cover

- **Notebook-to-notebook duplication.** 58 notebooks totalling ~50 MB were not
  compared against each other. Judging by filenames, `make_wavelets.ipynb` /
  `make_wavelets_dcc.ipynb`, `plot_wavelets*.ipynb`, `wavelet_differences*.ipynb`,
  `power_traces*.ipynb` and `roi_analysis.ipynb` (root vs `src/analysis/power/`)
  are near-certain pairs. Worth a pass with `nbdime` if you want that number.
- **Copy-pasted blocks inside a single file.** The survey compared whole
  functions across files, so a 40-line block pasted three times inside
  `general_utils.py` (2416L) or `windowed_anova.py` (1391L) would not show up.
  Given that `general_utils.py` is 2416 lines and has no internal structure
  beyond function order, this is the most likely place for undiscovered
  duplication.
- **MATLAB was compared only at whole-file level** (see §3.4 for what that
  found). Function-level comparison inside `src/task/*.m` was not done.

---

### Suggested order, if you want one

1. **Tier 1 in a single commit** (§1.1–1.5) — pure deletions and imports, no
   behavior change, ~60 lines and five confusions gone.
2. **§3.3, the env-var helper** — small, and it fixes a real bug class rather
   than just tidying.
3. **§4.4 delete `group_data.py`, §4.5 rename the PAC function** — two minutes,
   removes two misleading names.
4. **§2.2 `plot_clean`** — because merging it forces the question of which
   preprocessing is actually correct, and that question should be answered
   whether or not you merge.
5. **§2.1 `wavelet_functions`** — the biggest single win (~360 lines), but read
   both versions first.
6. **§3.1 the PAC helpers** — coordinate with whoever owns that code.
7. **§3.4 `practiceGlobal`/`practiceLocal`** — a clean 500-line win, but it is
   participant-facing timing code, so schedule it between data-collection
   sessions, not during one.
8. **§3.2 `make_epoched_data` × 3** — highest risk, do last, with a
   bit-for-bit regression check.

§4 items are decisions, not refactors, and can happen at any time.
