#!/usr/bin/env python
"""
Submit script for plotting significant electrodes per condition on the brain.
This sets up the input args for and calls ``plot_sig_electrodes_dcc.main``.
Should be wrapped in an sbatch script for cluster submission
(see ``sbatch_plot_sig_electrodes_dcc.sh`` / ``submit_plot_sig_electrodes_dcc.sh``).

=============================================================================
HOW TO USE
=============================================================================
*What* to compare is defined once, by label, in ``condition_plot_specs.py``
(the ``PLOT_CONDITION_SETS`` registry). You pick which comparison to render by
setting the ``PLOT_SET_LABEL`` environment variable in the submit script --
exactly like ``CONDITION_LABEL`` in the power / decoding pipelines. So swapping
in a different set of conditions is a one-line change in the submit script (or a
new registry entry); nothing in this file is specific to any comparison.

This file only holds things that are the same across comparisons: subjects,
brain style, output location, and histogram options.

Figures are written to SAVE_DIR, which defaults to the ``figs`` folder inside
``src/analysis/vis``.
"""
import os
import sys
from datetime import datetime
from types import SimpleNamespace

# ============================================================================
# PATH SETUP  (mirrors the other run_*_dcc.py scripts)
# ============================================================================
if os.path.exists("/hpc/home"):
    # On the cluster
    USER = os.environ.get("USER")
    sys.path.append(f"/hpc/home/{USER}/coganlab/{USER}/GlobalLocal/IEEG_Pipelines/")
    current_script_dir = os.path.dirname(os.path.abspath(__file__))
else:
    # Local machine (Windows)
    sys.path.append("C:/Users/jz421/Desktop/GlobalLocal/IEEG_Pipelines/")
    try:
        current_file_path = os.path.abspath(__file__)
        current_script_dir = os.path.dirname(current_file_path)
    except NameError:
        current_script_dir = os.getcwd()

project_root = os.path.abspath(os.path.join(current_script_dir, "..", ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from dcc_scripts.vis.plot_sig_electrodes_dcc import main
from dcc_scripts.vis.condition_plot_specs import resolve_plot_set, PLOT_CONDITION_SETS
from src.analysis.config.subjects import resolve_subject_set

# ============================================================================
# WHICH COMPARISON  (choose the named set to plot)
# ============================================================================
# Set via the submit script: --export=ALL,PLOT_SET_LABEL=<label>.
# Falls back to a default so the script is still runnable by hand.
PLOT_SET_LABEL = os.environ.get("PLOT_SET_LABEL", "lpfc_power_trace_sets")
plot_set = resolve_plot_set(PLOT_SET_LABEL)

# ============================================================================
# CONFIG  (shared across comparisons)
# ============================================================================
LAB_ROOT = None      # auto-detected in the helpers
TASK = "GlobalLocal"

# SUBJECT_SET in the environment picks a set from src/analysis/config/subjects.py
# (default all24), the same set the analyses ran on. For ANOVA-sourced
# comparisons it should be a superset of the subjects the ANOVA ran on (the
# "_N_subjects" run dir), so every significant electrode can be located on the
# average brain.
SUBJECTS, SUBJECT_SET_SUFFIX = resolve_subject_set()

# Where subjects_electrodestoROIs_dict.json lives (built if absent).
CONFIG_DIR = os.path.join(project_root, "src", "analysis", "config")

# Recon directory holding <subject>/elec_recon/ (the electrode coordinates).
# None = jim_mri.get_sub_dir's default (/cwork/$USER/ECoG_Recon on the cluster);
# override with ECOG_RECON_DIR if the recons live somewhere else.
SUBJECTS_DIR = os.environ.get("ECOG_RECON_DIR") or None

# Save figures to dcc_scripts/vis/figs, or figs_subjects-<set> for a set other
# than the default, so the sets never overwrite each other.
# BRAIN_SAVE_DIR in the environment writes elsewhere (e.g. a dated folder, so
# a re-render does not replace the figures already in use).
SAVE_DIR = (os.environ.get("BRAIN_SAVE_DIR")
            or os.path.join(project_root, "dcc_scripts", "vis", "figs" + SUBJECT_SET_SUFFIX))

# ---- Brain plotting style --------------------------------------------------
HEMI = "split"             # both | lh | rh | split
ZOOM = None               # per-panel camera zoom; <1 zooms out, None = default
# Render size, pixels per panel (square). The saved split figure is then cropped
# to the two hemispheres, so 1600 gives about 2200 px across: ~4.9 in (125 mm)
# at the 450 dpi TIFF. ~2350 fills a 183 mm double column.
BRAIN_PANEL_PX = 1600
MARKER_SIZE = 0.45   # 0.15, then 0.25, then 0.45 (2026-12-03): large enough to read when the panel is shrunk; a set's own 'size' (condition_plot_specs) overrides it
TRANSPARENCY = 0.2
RM_WM = False               # drop white-matter electrodes when plotting

# ---- Histograms ------------------------------------------------------------
MAKE_HISTOGRAMS = True
HIST_DROP_WHITE_MATTER = True
HIST_TOP_N = None           # None = all ROIs, or an int to keep the top-N


def run_analysis():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    conditions = plot_set["conditions"]
    # Name the combined figure after what's drawn on it, so runs with different
    # PLOT_SETS don't overwrite each other.
    combined_name = "__".join(conditions)

    args = SimpleNamespace(
        timestamp=timestamp,
        subjects=SUBJECTS,
        conditions=conditions,
        task=TASK,
        LAB_root=LAB_ROOT,
        rois_dict=plot_set["rois_dict"],
        config_dir=CONFIG_DIR,
        subjects_dir=SUBJECTS_DIR,
        save_dir=SAVE_DIR,
        hemi=HEMI,
        zoom=ZOOM,
        panel_px=BRAIN_PANEL_PX,
        size=MARKER_SIZE,
        transparency=TRANSPARENCY,
        rm_wm=RM_WM,
        mutually_exclusive=plot_set["mutually_exclusive"],
        overlap_color=plot_set["overlap_color"],
        make_histograms=MAKE_HISTOGRAMS,
        hist_drop_white_matter=HIST_DROP_WHITE_MATTER,
        hist_top_n=HIST_TOP_N,
        combined_name=combined_name,
    )

    print("=" * 70)
    print("PLOT SIGNIFICANT ELECTRODES PER CONDITION")
    print("=" * 70)
    print(f"Plot set:     {PLOT_SET_LABEL}")
    print(f"Available:    {sorted(PLOT_CONDITION_SETS)}")
    print(f"Subjects:     {SUBJECTS}")
    print(f"Conditions:   {[(n, c['color']) for n, c in conditions.items()]}")
    print(f"ROIs:         {list(args.rois_dict.keys()) if args.rois_dict else 'whole brain'}")
    print(f"Mutually exclusive colors: {args.mutually_exclusive}")
    print(f"Recon dir:    {SUBJECTS_DIR or 'jim_mri default (/cwork/$USER/ECoG_Recon)'}")
    print(f"Save dir:     {SAVE_DIR}")
    print("=" * 70)

    try:
        main(args)
        print("\n✓ Plotting completed successfully!")
    except Exception as e:
        print(f"\n✗ Plotting failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    run_analysis()
