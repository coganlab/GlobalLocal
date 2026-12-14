#!/usr/bin/env python
"""
Plot significant electrodes for one or more conditions on the fsaverage brain,
each condition in its own color, and make histograms of the anatomical ROIs
that those electrodes fall in.

This is the cleaned-up, submittable version of ``src/analysis/vis/plot_subjects.ipynb``.
It is driven by an ``args`` namespace (see ``run_plot_sig_electrodes_dcc.py``) so it
can be launched on the cluster via sbatch, or imported and called interactively.

For each condition the caller supplies:
  - an ``epochs_root_file`` that identifies the ``sig_chans_{subject}_{epochs_root_file}.json``
    files written by the stats pipeline, and
  - a ``color`` (matplotlib RGB tuple) to draw that condition's electrodes in.

Outputs (written to ``args.save_dir``):
  - ``brain_<combined_name>.png``            : all conditions overlaid on one brain.
  - ``brain_<condition>.png``                : one brain per condition.
  - ``roi_hist_<condition>.png``             : ROI histogram for each condition.
  - ``sig_electrodes_<condition>.json``      : the electrodes plotted, for reproducibility.
  - ``electrode_counts_<combined_name>.json``: electrode/subject counts per condition.
  - ``legend_<combined_name>.{svg,pdf,png}``: color legend for the combined brain.

The heavy lifting (loading sig chans, mapping electrodes to ROIs) reuses the
shared helpers in ``src.analysis.utils.general_utils`` so this stays in sync with
the rest of the pipeline.
"""

import os
import re
import json
from collections import Counter, OrderedDict

import matplotlib
matplotlib.use("Agg")  # headless: never open a window on the cluster
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ---------------------------------------------------------------------------
# Headless 3D rendering. Compute nodes have no physical display, so there are
# two ways to render the brain, and they have to be decided before the brain
# backend is imported:
#
#   1. ``xvfb-run`` gave us a virtual DISPLAY (what the sbatch script does).
#      Let MNE build its Qt window on it as usual: the window is realized, so
#      its OpenGL context is current and screenshots work everywhere.
#   2. No DISPLAY at all. Fall back to PyVista's off-screen mode; the window is
#      never realized, so ``save_brain_image`` below has to make the render
#      window current by hand before screenshotting it.
# ---------------------------------------------------------------------------
HAVE_DISPLAY = bool(os.environ.get("DISPLAY"))
if not HAVE_DISPLAY:
    os.environ.setdefault("PYVISTA_OFF_SCREEN", "true")
try:
    import pyvista as pv
    pv.OFF_SCREEN = not HAVE_DISPLAY
    pv.global_theme.allow_empty_mesh = True
except Exception as e:  # pragma: no cover - only matters at runtime on cluster
    print(f"Warning: could not configure pyvista for off-screen rendering: {e}")
print(f"3D rendering: {'virtual display ' + os.environ['DISPLAY'] if HAVE_DISPLAY else 'pyvista off-screen (no DISPLAY)'}")

# Use the project's copy of these helpers, not ieeg's: ieeg's version resolves
# the recon directory to ``~/Box/ECoG_Recon``, which doesn't exist on the
# cluster. ``jim_mri.get_sub_dir`` points at the DCC recon directory instead, so
# ``subject_to_info`` and ``plot_on_average`` must come from the same module or
# they'd read electrode locations from two different places.
from src.analysis.vis.jim_mri import plot_on_average, subject_to_info, _brain_window_size
from src.analysis.utils.general_utils import (
    get_analyzed_chans_per_subject,
    get_sig_chans_per_subject,
    make_or_load_subjects_electrodes_to_ROIs_dict,
    make_sig_electrodes_per_subject_and_roi_dict,
)
from src.analysis.power.power_traces import load_significant_electrodes
from src.analysis.utils.anova_label_selection import load_anova_label_electrodes
from src.analysis.utils.panel_layout import save_legend

# Regex that strips leading zeros from a subject id: 'D0057' -> 'D57', 'D0107A' -> 'D107A'.
_SUBJECT_PATTERN = re.compile(r"^D(0*)(\d+)([A-Za-z]*)$")


# ===========================================================================
# Helpers
# ===========================================================================
def strip_leading_zeros(subject_id):
    """'D0057' -> 'D57', 'D0107A' -> 'D107A'. Unrecognized ids are returned as-is."""
    match = _SUBJECT_PATTERN.match(subject_id)
    if not match:
        return subject_id
    _, numbers, letters = match.groups()
    return f"D{int(numbers)}{letters}"


# Resolution of the TIFF and PDF written beside every brain PNG and legend,
# for the journal. A brain screenshot keeps its pixels, so its print size at this dpi
# is set by the render size (args.panel_px per panel; 1600 gives a tightened
# split figure about 2200 px wide, ~4.9 in / 125 mm at 450 dpi).
TIFF_DPI = 450


def save_print_copies(png_path, dpi=TIFF_DPI):
    """Write ``png_path`` again, next to it, as an LZW-compressed ``.tif`` and
    a ``.pdf``, both at ``dpi`` (same pixels, white background). A brain
    screenshot is raster, so the PDF holds the image, not vectors; it is there
    for layout tools that place PDFs. Returns the two paths."""
    from PIL import Image
    stem = os.path.splitext(png_path)[0]
    with Image.open(png_path) as im:
        if im.mode in ("RGBA", "LA", "P"):
            rgba = im.convert("RGBA")
            im = Image.new("RGB", rgba.size, (255, 255, 255))
            im.paste(rgba, mask=rgba.split()[-1])
        rgb = im.convert("RGB")
        rgb.save(f"{stem}.tif", dpi=(dpi, dpi), compression="tiff_lzw")
        rgb.save(f"{stem}.pdf", resolution=dpi)
    return f"{stem}.tif", f"{stem}.pdf"


def tighten_brain_png(path, n_panels):
    """Rewrite the screenshot at ``path`` with each of its ``n_panels``
    side-by-side panels (2 for hemi='split') cropped to its content and the
    panels a small gap apart (`image_utils.tighten_panels`); the renderer
    leaves a wide white gap between hemispheres."""
    import numpy as np
    from PIL import Image
    from src.analysis.utils.image_utils import tighten_panels
    with Image.open(path) as im:
        img = np.asarray(im)
    Image.fromarray(tighten_panels(img, n_panels=n_panels)).save(path)


def save_brain_image(fig, path, n_panels=1):
    """Screenshot a :class:`mne.viz.Brain` to ``path`` and TIFF and PDF copies beside
    it (`save_print_copies`), headless-safe. With ``n_panels`` > 1 (hemi='split')
    the panels are first pulled together (`tighten_brain_png`).

    ``Brain.save_image`` grabs the plotter's framebuffer. On a headless node the
    window is never realized, and pyvista < 0.48 doesn't make the render window
    current before reading it, so the grab dies with
    ``RenderWindowUnavailable: Render window is not current``. The first
    ``save_image`` call still performs the initial render, so on that failure we
    make the window current ourselves -- what newer pyvista does internally --
    and grab again.
    """
    try:
        fig.save_image(path)
    except Exception as first_error:
        render_window = getattr(getattr(fig, "plotter", None), "render_window", None)
        if render_window is None:
            print(f"  Could not save {path}: {first_error}")
            return False
        print(f"  Screenshot failed ({first_error}); making the render window "
              f"current and retrying.")
        try:
            render_window.MakeCurrent()
            fig.save_image(path)
        except Exception as retry_error:
            print(f"  Could not save {path}: {retry_error}")
            return False
    if n_panels > 1:
        tighten_brain_png(path, n_panels)
    print(f"  Saved TIFF and PDF ({TIFF_DPI} dpi) -> {', '.join(save_print_copies(path))}")
    return True


def collapse_rois_to_subject_dict(sig_electrodes_per_subject_roi):
    """Collapse a {roi: {subject: [electrodes]}} dict into {subject: [electrodes]}.

    Duplicate electrodes (an electrode that lands in more than one ROI) are kept
    only once.
    """
    collapsed = {}
    for _roi, subject_dict in sig_electrodes_per_subject_roi.items():
        for subject, electrodes in subject_dict.items():
            bucket = collapsed.setdefault(subject, [])
            bucket.extend(e for e in electrodes if e not in bucket)
    return collapsed


def tuples_to_subject_dict(sub_elec_tuples):
    """Group ``[(subject, electrode), ...]`` into ``{subject: [electrodes]}``."""
    grouped = {}
    for subject, electrode in sub_elec_tuples:
        bucket = grouped.setdefault(subject, [])
        if electrode not in bucket:
            bucket.append(electrode)
    return grouped


def get_condition_electrodes(subjects, cfg, task, LAB_root,
                             rois_dict=None, subjects_electrodes_to_ROIs_dict=None,
                             config_dir=None, subjects_dir=None):
    """Electrodes for one condition, as {subject_with_zeros: [names]}.

    A condition is described by a config dict ``cfg`` and draws its electrodes
    from one of these sources:

    1. **Channels from an epochs root** (``cfg['epochs_root_file']``): the
       significant channels in ``sig_chans_{subject}_{epochs_root_file}.json``,
       or, with ``cfg['all_chans']``, every channel analyzed for that root
       (white matter included). Optionally restricted to an ROI (see
       ``rois_dict``).

    2. **A within-electrode ANOVA run, filtered by effect**
       (``cfg['anova_run_dir']`` + ``cfg['effect']``): reads the run's
       ``significant_effects_structure.json`` / ``summary.csv`` via
       :func:`load_significant_electrodes`. This is how interaction effects such
       as LWPC (``C(congruency):C(incongruentProportion)``) and LWPS
       (``C(switchType):C(switchProportion)``) are identified. Optional keys:
       ``use_fdr`` (default True), ``p_thresh`` (default 0.05), ``anova_roi``
       (restrict to one ANOVA ROI, default all).

    3. **Saved A1/window-mean ANOVA labels** (``cfg['anova_labels_csv']``).

    Parameters
    ----------
    subjects : list of str
        Subject ids with leading zeros, e.g. ``['D0057', 'D0059']``.
    cfg : dict
        Condition config. Must contain either ``'epochs_root_file'`` or
        ``'anova_run_dir'`` (with ``'effect'``), plus a ``'color'`` used later.
    task, LAB_root :
        Passed through to :func:`get_sig_chans_per_subject`.
    rois_dict : dict, optional
        For the epochs-root source only: restrict to these anatomical ROIs.
        A ``'rois_dict'`` key in ``cfg`` overrides it for this condition, and
        ``None`` there means whole brain. Ignored for the ANOVA sources, which
        are already ROI-scoped by the run.
    subjects_electrodes_to_ROIs_dict : dict, optional
        Prebuilt electrode->ROI mapping (loaded from ``config_dir`` if needed).
    config_dir : str, optional
        Where the ``subjects_electrodestoROIs_dict.json`` lives.

    Returns
    -------
    dict
        ``{subject_with_zeros: [electrode_names]}``.
    """
    # A condition's own ROI wins over the figure's, so one figure can mix
    # whole-brain and LPFC sets. .get keeps an explicit None (whole brain).
    rois_dict = cfg.get("rois_dict", rois_dict)

    # ---- Source 0: every localized contact in the recon, bad ones included --
    # This is the same channel list the plotting index map is built from.
    if cfg.get("all_recon"):
        return {subject: subject_to_info(strip_leading_zeros(subject),
                                         subjects_dir=subjects_dir)["ch_names"]
                for subject in subjects}

    # ---- Source 3: saved A1/window-mean ANOVA labels ------------------------
    if "anova_labels_csv" in cfg:
        if not cfg["anova_labels_csv"]:
            raise ValueError(
                "This *_labels plot set needs ANOVA_LABELS_CSV to point to the "
                "source anova_labels.csv (not an anova_label_selections figures directory).")
        selected = load_anova_label_electrodes(
            cfg["anova_labels_csv"], effect=cfg["anova_label_effect"],
            correction=cfg.get("anova_label_correction", "flags"),
            alpha=cfg.get("anova_label_alpha", 0.05),
            roi=cfg.get("anova_label_roi"))
        return collapse_rois_to_subject_dict(selected)

    # ---- Source 2a: set algebra over power-trace ANOVA effects --------------
    if cfg.get("anova_run_dir") and (
            cfg.get("include_effects") or cfg.get("exclude_effects")):
        run_dir = cfg["anova_run_dir"]
        def effect_set(effect):
            return set(load_significant_electrodes(
                run_dir, roi=cfg.get("anova_roi"), effect=effect,
                use_fdr=cfg.get("use_fdr", True),
                p_thresh=cfg.get("p_thresh", 0.05)))

        included = [effect_set(effect)
                    for effect in cfg.get("include_effects", ())]
        selected = set.intersection(*included) if included else set()
        for effect in cfg.get("exclude_effects", ()):
            selected -= effect_set(effect)
        return tuples_to_subject_dict(sorted(selected))

    # ---- Source 2b: within-electrode ANOVA run, filtered by effect ----------
    if cfg.get("anova_run_dir"):
        sub_elec = load_significant_electrodes(
            cfg["anova_run_dir"],
            roi=cfg.get("anova_roi"),
            effect=cfg.get("effect"),
            use_fdr=cfg.get("use_fdr", True),
            p_thresh=cfg.get("p_thresh", 0.05),
        )
        return tuples_to_subject_dict(sub_elec)

    # ---- Source 1: channels from an epochs root (significant or all) -------
    load_chans_per_subject = (get_analyzed_chans_per_subject if cfg.get("all_chans")
                              else get_sig_chans_per_subject)
    chans_per_subject = load_chans_per_subject(
        subjects, cfg["epochs_root_file"], task=task, LAB_root=LAB_root)

    if not rois_dict:
        # Whole brain: keep every channel, white matter included.
        return {subj: list(chans) for subj, chans in chans_per_subject.items()}

    if subjects_electrodes_to_ROIs_dict is None:
        subjects_electrodes_to_ROIs_dict = make_or_load_subjects_electrodes_to_ROIs_dict(
            subjects, task=task, LAB_root=LAB_root, save_dir=config_dir,
            filename="subjects_electrodestoROIs_dict.json")

    # The ROI dict also lists channels that were never analyzed, so intersect
    # with this root's channels rather than taking its ROI members directly.
    _all, electrodes_per_subject_roi = make_sig_electrodes_per_subject_and_roi_dict(
        rois_dict, subjects_electrodes_to_ROIs_dict, chans_per_subject)
    return collapse_rois_to_subject_dict(electrodes_per_subject_roi)


def build_global_index_map(subjects_no_zeros, subjects_dir=None):
    """Map each subject to its offset in the concatenated fsaverage channel space.

    ``plot_on_average`` addresses electrodes by a single flat index that runs
    across all subjects (in the order they are passed). Using one shared map for
    every condition keeps the indices comparable, which is what lets us detect
    electrodes shared by multiple conditions.

    Parameters
    ----------
    subjects_no_zeros : list of str
        Subject recon codes, e.g. ``['D57', 'D59']``.
    subjects_dir : PathLike, optional
        Recon directory holding ``<subject>/elec_recon/``. Defaults to
        :func:`jim_mri.get_sub_dir` (the DCC recon directory).

    Returns
    -------
    offsets : OrderedDict
        ``{subject_no_zeros: (offset, ch_names)}``.
    """
    offsets = OrderedDict()
    running = 0
    for subject in subjects_no_zeros:
        info = subject_to_info(subject, subjects_dir=subjects_dir)
        offsets[subject] = (running, info["ch_names"])
        running += len(info["ch_names"])
    return offsets


def electrodes_to_global_indices(condition_electrodes, offsets):
    """Convert {subject_with_zeros: [names]} into a sorted list of global indices.

    Electrodes that are not present in a subject's fsaverage info (e.g. dropped
    during preprocessing) are skipped with a warning.
    """
    indices = []
    for subject_with_zeros, electrodes in condition_electrodes.items():
        subject = strip_leading_zeros(subject_with_zeros)
        if subject not in offsets:
            print(f"  Warning: {subject_with_zeros} not in the plotting subject list; skipping.")
            continue
        offset, ch_names = offsets[subject]
        for electrode in electrodes:
            if electrode in ch_names:
                indices.append(offset + ch_names.index(electrode))
            else:
                print(f"  Warning: electrode '{electrode}' not found in {subject}; skipping.")
    return sorted(set(indices))


def split_unique_and_overlap(condition_indices):
    """Split condition index sets into per-condition-unique and shared-overlap.

    Parameters
    ----------
    condition_indices : OrderedDict
        ``{condition_name: set_of_global_indices}``.

    Returns
    -------
    unique : OrderedDict
        ``{condition_name: [indices in this condition and no other]}``.
    overlap : list
        Indices that appear in two or more conditions.
    """
    counts = Counter()
    for idx_set in condition_indices.values():
        counts.update(idx_set)
    overlap = sorted(idx for idx, n in counts.items() if n > 1)
    overlap_set = set(overlap)
    unique = OrderedDict(
        (name, sorted(i for i in idx_set if i not in overlap_set))
        for name, idx_set in condition_indices.items()
    )
    return unique, overlap


def assign_to_last_group(condition_indices):
    """Give each electrode only to the last condition that contains it.

    Conditions are drawn in order, so a later condition already covers an
    earlier one on the figure. Drawing the shared electrode only once avoids two
    markers at the same spot flickering between colors.

    Parameters
    ----------
    condition_indices : OrderedDict
        ``{condition_name: set_of_global_indices}``, in draw order.

    Returns
    -------
    OrderedDict
        ``{condition_name: [sorted indices]}``, same order. The groups are
        disjoint, and their union equals the union of the inputs.
    """
    claimed = set()
    groups = {}
    for name in reversed(condition_indices):
        groups[name] = sorted(condition_indices[name] - claimed)
        claimed |= condition_indices[name]
    return OrderedDict((name, groups[name]) for name in condition_indices)


# ===========================================================================
# ROI histogram
# ===========================================================================
def electrode_roi_counts(condition_electrodes, subjects_electrodes_to_ROIs_dict,
                         drop_white_matter=True):
    """Count the anatomical ROI of every electrode in a condition group.

    Uses the per-subject ``default_dict`` (electrode -> anatomical label).
    """
    counts = Counter()
    for subject_with_zeros, electrodes in condition_electrodes.items():
        subj_entry = subjects_electrodes_to_ROIs_dict.get(subject_with_zeros, {})
        default_dict = subj_entry.get("default_dict", {})
        for electrode in electrodes:
            roi = default_dict.get(electrode, "Unknown")
            if drop_white_matter and ("White-Matter" in roi or roi in ("Unknown", "unknown")):
                continue
            counts[roi] += 1
    return counts


def plot_roi_histogram(counts, title, save_path, color=(0.2, 0.4, 0.8), top_n=None):
    """Horizontal bar chart of ROI counts, sorted most-common first."""
    if not counts:
        print(f"  No ROIs to plot for '{title}'; skipping histogram.")
        return
    items = counts.most_common(top_n)
    labels = [label for label, _ in items][::-1]   # reverse so largest is on top
    values = [value for _, value in items][::-1]

    height = max(3.0, 0.35 * len(labels) + 1.5)
    fig, ax = plt.subplots(figsize=(10, height))
    ax.barh(labels, values, color=color, edgecolor="black", linewidth=0.5)
    ax.set_xlabel("Number of significant electrodes")
    ax.set_title(title)
    for y, value in enumerate(values):
        ax.text(value, y, f" {value}", va="center", fontsize=9)
    ax.margins(x=0.08)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    fig.savefig(os.path.splitext(save_path)[0] + ".pdf", bbox_inches="tight")   # vector
    plt.close(fig)
    print(f"  Saved ROI histogram -> {save_path} (+ .pdf)")


LEGEND_MARKER_PT = 8   # legend dot diameter (points) for a set at the default brain marker size


def plot_color_legend(entries, save_stem, formats=("svg", "pdf", "png", "tif")):
    """Save a standalone color legend for a brain figure, one row per entry.

    ``entries`` is a list of ``(label, (r, g, b), scale)`` in draw order, where
    ``scale`` is the set's marker size on the brain relative to the default
    (1 for most sets), so a set drawn small on the brain is small in its key
    too. The brain is
    a screenshot, so its legend is a separate file: vector formats keep text as
    text (editable and scalable in Illustrator), the PNG is a preview and the
    TIFF the journal raster, both at ``TIFF_DPI``. Written to
    ``<save_stem>.<format>`` on a transparent background.
    """
    if not entries:
        return
    # Floor at half size: a strictly scaled dot (0.2 / 0.45 of 8 pt) is lost
    # beside the text, and half size still reads as clearly smaller.
    handles = [Line2D([], [], linestyle="none", marker="o",
                      markersize=LEGEND_MARKER_PT * max(scale, 0.5),
                      markerfacecolor=color, markeredgecolor="none", label=label)
               for label, color, scale in entries]
    save_legend(handles, save_stem, formats=formats, dpi=TIFF_DPI)
    print(f"  Saved legend -> {save_stem}.{{{','.join(formats)}}}")


# ===========================================================================
# Main
# ===========================================================================
def main(args):
    """Run the plotting pipeline.

    Expected attributes on ``args`` (see ``run_plot_sig_electrodes_dcc.py``):
        subjects                : list[str]        subject ids with leading zeros
        conditions              : OrderedDict      {name: cfg}. Each cfg has a
                                  'color' (r,g,b), an optional legend 'label'
                                  (default: name), plus ONE electrode source:
                                    - {'epochs_root_file': str}                 sig_chans files
                                    - {'anova_run_dir': str, 'effect': str, ...} within-elec ANOVA
        task                    : str
        LAB_root                : str | None
        rois_dict               : dict | None      restrict to these ROIs, or None for whole brain
        config_dir              : str              where subjects_electrodestoROIs_dict.json lives
        subjects_dir            : str | None       recon dir (<subject>/elec_recon/); None = jim_mri default
        save_dir                : str              output directory (created if missing)
        hemi                    : str              'both' | 'lh' | 'rh' | 'split'
        zoom                    : float | None     per-panel camera zoom (<1 zooms out);
                                                   None = renderer default, which keeps
                                                   the two 'split' panels apart
        size                    : float            electrode marker size; a condition's
                                                   own 'size' overrides it for that set
        transparency            : float            brain transparency
        rm_wm                   : bool             drop white-matter electrodes when plotting
        mutually_exclusive      : bool             True: plot shared electrodes in overlap_color.
                                                   False: plot each electrode once, in the
                                                   last condition that contains it
        overlap_color           : (r,g,b)          color for electrodes shared by >1 condition
        make_histograms         : bool
        combined_name           : str              filename stem for the combined brain figure
    """
    os.makedirs(args.save_dir, exist_ok=True)
    print(f"Saving figures to: {args.save_dir}")

    subjects = list(args.subjects)
    subjects_no_zeros = [strip_leading_zeros(s) for s in subjects]

    rois_dict = getattr(args, "rois_dict", None)
    make_histograms = getattr(args, "make_histograms", True)
    subjects_dir = getattr(args, "subjects_dir", None)

    # Electrode -> ROI mapping is needed for ROI filtering and for histograms.
    subjects_electrodes_to_ROIs_dict = None
    if rois_dict or make_histograms:
        subjects_electrodes_to_ROIs_dict = make_or_load_subjects_electrodes_to_ROIs_dict(
            subjects, task=args.task, LAB_root=args.LAB_root, save_dir=args.config_dir,
            filename="subjects_electrodestoROIs_dict.json")

    # ---- 1. Load each condition's significant electrodes -------------------
    condition_electrodes = OrderedDict()   # {name: {subj_with_zeros: [names]}}
    for name, cfg in args.conditions.items():
        print(f"\n=== Loading significant electrodes for condition: {name} ===")
        electrodes = get_condition_electrodes(
            subjects, cfg, task=args.task, LAB_root=args.LAB_root,
            rois_dict=rois_dict,
            subjects_electrodes_to_ROIs_dict=subjects_electrodes_to_ROIs_dict,
            config_dir=args.config_dir, subjects_dir=subjects_dir)
        condition_electrodes[name] = electrodes
        n = sum(len(v) for v in electrodes.values())
        print(f"  {n} electrodes across {len(electrodes)} subjects.")

        # Save the plotted electrodes for reproducibility.
        out_json = os.path.join(args.save_dir, f"sig_electrodes_{name}.json")
        with open(out_json, "w") as fh:
            json.dump(electrodes, fh, indent=2)

    # ---- 2. Convert to a shared global index space -------------------------
    offsets = build_global_index_map(subjects_no_zeros, subjects_dir=subjects_dir)
    condition_indices = OrderedDict(
        (name, set(electrodes_to_global_indices(elecs, offsets)))
        for name, elecs in condition_electrodes.items()
    )

    mutually_exclusive = getattr(args, "mutually_exclusive", True)
    overlap_color = getattr(args, "overlap_color", (0, 0, 0))

    if mutually_exclusive:
        plot_groups, overlap = split_unique_and_overlap(condition_indices)
    else:
        plot_groups, overlap = assign_to_last_group(condition_indices), []

    # ---- 2b. Electrode counts, for the paper -------------------------------
    # n_electrodes is each condition's full set (as in its own brain figure),
    # counting only electrodes found in the recon. Conditions can be nested, so
    # these don't add up. n_drawn_in_combined is what's left of each condition
    # on the combined figure; those (plus the overlap) do add up to its total.
    combined_name = getattr(args, "combined_name", "combined")
    counts = OrderedDict(
        (name, {
            "n_electrodes": len(condition_indices[name]),
            "n_subjects": sum(1 for subject, elecs in electrodes.items()
                              if elecs and strip_leading_zeros(subject) in offsets),
            "n_drawn_in_combined": len(plot_groups[name]),
        })
        for name, electrodes in condition_electrodes.items())
    counts_path = os.path.join(args.save_dir, f"electrode_counts_{combined_name}.json")
    with open(counts_path, "w") as fh:
        json.dump({"subjects": subjects, "conditions": args.conditions,
                   "counts": counts, "n_overlap_in_combined": len(overlap)},
                  fh, indent=2)
    print(f"  Saved electrode counts -> {counts_path}")

    # Showing the window is what realizes its OpenGL context, so do it whenever
    # there's a display (xvfb's counts); without one we're in off-screen mode
    # and there is nothing to show.
    show_brain = HAVE_DISPLAY
    failed_figures = []
    brain_zoom = getattr(args, "zoom", None)
    n_panels = 2 if args.hemi == "split" else 1      # side-by-side panels per screenshot
    # pixels per panel (None = jim_mri.BRAIN_PANEL_SIZE); the window is one square per panel
    panel_px = getattr(args, "panel_px", None)
    brain_size = _brain_window_size(args.hemi, panel_px) if panel_px else None

    # ---- 3. Combined brain: every condition overlaid on one figure ---------
    print("\n=== Plotting combined brain figure ===")
    fig = None
    for name, indices in plot_groups.items():
        if not indices:
            print(f"  {name}: no electrodes to plot.")
            continue
        color = args.conditions[name]["color"]
        fig = plot_on_average(
            subjects_no_zeros, subj_dir=subjects_dir, picks=sorted(indices),
            rm_wm=args.rm_wm, hemi=args.hemi, color=color,
            size=args.conditions[name].get("size", args.size),
            transparency=args.transparency, fig=fig, show=show_brain,
            zoom=brain_zoom, fig_size=brain_size,
            elec_alpha=args.conditions[name].get("alpha", 1.0))
    if mutually_exclusive and overlap:
        print(f"  overlap: {len(overlap)} electrodes shared by >1 condition.")
        fig = plot_on_average(
            subjects_no_zeros, subj_dir=subjects_dir, picks=overlap,
            rm_wm=args.rm_wm, hemi=args.hemi, color=overlap_color,
            size=args.size, transparency=args.transparency, fig=fig,
            show=show_brain, zoom=brain_zoom)

    if fig is not None:
        combined_path = os.path.join(args.save_dir, f"brain_{combined_name}.png")
        if save_brain_image(fig, combined_path, n_panels):
            print(f"  Saved combined brain -> {combined_path}")
        else:
            failed_figures.append(combined_path)
        fig.close()

    # Legend for the combined figure, in draw order. Each label carries the
    # condition's full electrode count (n_electrodes above), not what's drawn,
    # and a dot scaled like the set's markers on the brain (since 2026-12-10).
    legend_entries = [
        (f"{args.conditions[name].get('label', name)} (n = {counts[name]['n_electrodes']})",
         args.conditions[name]["color"],
         args.conditions[name].get("size", args.size) / args.size)
        for name, indices in plot_groups.items() if indices]
    if overlap:
        legend_entries.append((f"Shared by >1 set (n = {len(overlap)})", overlap_color, 1.0))
    plot_color_legend(legend_entries,
                      os.path.join(args.save_dir, f"legend_{combined_name}"))

    # ---- 4. One brain per condition (in that condition's color) ------------
    for name, indices in condition_indices.items():
        if not indices:
            continue
        color = args.conditions[name]["color"]
        cfig = plot_on_average(
            subjects_no_zeros, subj_dir=subjects_dir, picks=sorted(indices),
            rm_wm=args.rm_wm, hemi=args.hemi, color=color,
            size=args.conditions[name].get("size", args.size),
            transparency=args.transparency, show=show_brain, zoom=brain_zoom,
            fig_size=brain_size, elec_alpha=args.conditions[name].get("alpha", 1.0))
        cpath = os.path.join(args.save_dir, f"brain_{name}.png")
        if save_brain_image(cfig, cpath, n_panels):
            print(f"  Saved brain for {name} -> {cpath}")
        else:
            failed_figures.append(cpath)
        cfig.close()

    # ---- 5. ROI histograms -------------------------------------------------
    if make_histograms:
        print("\n=== Plotting ROI histograms ===")
        for name, electrodes in condition_electrodes.items():
            counts = electrode_roi_counts(
                electrodes, subjects_electrodes_to_ROIs_dict,
                drop_white_matter=getattr(args, "hist_drop_white_matter", True))
            color = args.conditions[name]["color"]
            hist_path = os.path.join(args.save_dir, f"roi_hist_{name}.png")
            plot_roi_histogram(
                counts, title=f"ROIs of significant electrodes: {name}",
                save_path=hist_path, color=color,
                top_n=getattr(args, "hist_top_n", None))

    # The histograms above don't depend on the 3D renderer, so they're worth
    # producing even if the brain screenshots failed -- but don't call the run a
    # success in that case.
    if failed_figures:
        raise RuntimeError(
            "Could not screenshot the brain figure(s): "
            + ", ".join(failed_figures)
            + ". The electrodes were resolved fine, so this is a rendering "
              "problem: run under 'xvfb-run -a' (see sbatch_plot_sig_electrodes_dcc.sh).")

    print("\nDone.")
