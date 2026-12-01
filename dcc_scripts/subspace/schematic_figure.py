#!/usr/bin/env python
"""
Schematics of the coding-axes analyses. Illustrative numbers, not data; styled
with the constants of subspace_figures.py.

- ``pipeline`` (drafted 2026-11-19, the Figure 4 candidate). Main effects:
  HG per channel -> congruency and task-seq. scores per channel -> the scores
  as vectors (the two axes) in a toy three-channel space -> the four cells'
  trajectories on each axis (oblique coordinates, straight rays from onset).
  Adaptation effects (congruency x inc. prop.): HG and scores by proportion
  -> i - c at each proportion as vectors on the same axes -> i - c along each
  axis over time.
  ``--no-bars`` leaves out the score bars.
- ``svd`` (drafted 2026-11-19, for the supplement's subspace test): score
  matrices -> top-2 SVD subspaces -> dimensions kept by held-out variance ->
  principal angles -> alignment index.
- ``cosine`` (drafted 2026-11-09, not used in the paper): how the cross cosine
  and its ceiling are computed from split halves, and the three geometries the
  cross can show (separate codes, partly shared, one code).

    python dcc_scripts/subspace/schematic_figure.py --out <stem> [--kind pipeline|svd|cosine]
        [--no-bars]

writes ``<stem>.svg`` (text kept as text, for Illustrator), ``.pdf`` and ``.png``.
The pipeline
also writes each row alone, ``<stem>_main`` and ``<stem>_adaptation``, and each
row's legend alone, ``<stem>_main_legend`` and ``<stem>_adaptation_legend``.
"""
import argparse
import os
import sys

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from dcc_scripts.subspace.subspace_figures import (RC, INK, GREY, MUTED, NULL_FILL, FONT_SIZE, NAMES,
                                                   CELL_STYLE, LEVEL_LS, PROP_COLOR, SHUFFLE)
from src.analysis.utils.panel_layout import save_figure, save_legend

N_ELECTRODES = 9           # bars drawn per effect vector (cosine schematic)
# SVG text stays text (Illustrator edits it); PDF fonts Type 42 (RC).
# mathtext in the regular font, so θ$_1$ keeps the figure's font.
SVG_RC = {**RC, 'svg.fonttype': 'none', 'mathtext.default': 'regular'}


def _effect_column(ax, x0, values, color, label):
    """One effect vector as a column of horizontal bars, one per electrode."""
    n = len(values)
    for i, v in enumerate(values):
        ax.plot([x0, x0 + 0.18 * v], [n - i] * 2, color=color, lw=3.2, solid_capstyle='butt')
    ax.plot([x0, x0], [0.4, n + 0.6], color=MUTED, lw=0.5)
    ax.text(x0, n + 1.4, label, ha='center', va='bottom')


def _arrow(ax, start, end, **kw):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle='-|>', mutation_scale=7,
                                 shrinkA=0, shrinkB=0, **kw))


def plot_schematic(out_stem, seed=3):
    """Draw the schematic and write ``<out_stem>.png``/``.pdf``; returns the paths.
    ``seed`` only picks the illustrative bar lengths."""
    rng = np.random.default_rng(seed)
    n = N_ELECTRODES
    c = rng.normal(0, 1, n)
    s = 0.6 * c + 0.8 * rng.normal(0, 1, n)            # partly shared
    small = FONT_SIZE - 1
    with plt.rc_context(RC):
        fig = plt.figure(figsize=(7.2, 2.3))

        # left: split halves -> per-electrode effects -> cross and ceiling
        left = fig.add_axes([0.0, 0.0, 0.52, 1.0])
        left.set_xlim(0, 10)
        left.set_ylim(-2.2, n + 3.2)
        left.set_axis_off()
        left.text(0.55, n + 2.4, "trials of each\nparticipant", ha='center', va='center')
        for y, label in ((n - 1.5, 'half A'), (2.5, 'half B')):
            left.add_patch(plt.Rectangle((0.05, y - 1.3), 1.0, 2.6, fc=NULL_FILL, ec=MUTED, lw=0.6))
            left.text(0.55, y, label, ha='center', va='center')
        noisy = lambda v: v + 0.3 * rng.normal(0, 1, n)   # each half's estimate is noisy
        cn, sn = NAMES['congruency'], NAMES['switch']
        _effect_column(left, 2.6, noisy(c), INK, f'{cn}\neffect, A')
        _effect_column(left, 3.9, noisy(s), GREY, f'{sn}\neffect, A')
        _effect_column(left, 5.4, noisy(c), INK, f'{cn}\neffect, B')
        _effect_column(left, 6.7, noisy(s), GREY, f'{sn}\neffect, B')
        left.text(2.0, n / 2 + 0.5, 'electrodes', rotation=90, ha='center', va='center',
                  color=MUTED, fontsize=small)
        _arrow(left, (1.1, n - 1.5), (2.15, n - 1.5), color=MUTED, lw=0.6)
        _arrow(left, (1.1, 2.5), (4.95, 2.5), color=MUTED, lw=0.6)
        left.text(8.55, n - 0.3, 'cross', ha='center', fontweight='bold')
        left.text(8.55, n - 1.4, f'cos({cn} A, {sn} B)\nand B with A', ha='center',
                  va='top', fontsize=small)
        left.text(8.55, n - 4.9, 'ceiling', ha='center', fontweight='bold', color=GREY)
        left.text(8.55, n - 6.0, f'cos({cn} A, {cn} B)\n× cos({sn} A, {sn} B),\n'
                  'square root', ha='center', va='top', fontsize=small, color=GREY)
        left.text(4.6, -1.6, 'one split; repeated over 200 splits and every time window',
                  ha='center', fontsize=small, color=MUTED)

        # right: the three geometries, each half's axis wobbling faintly
        for j, (title, angle, note) in enumerate((('separate codes', 90, 'cross ≈ 0'),
                                                 ('partly shared', 55, '0 < cross < ceiling'),
                                                 ('one code', 0, 'cross ≈ ceiling'))):
            ax = fig.add_axes([0.56 + j * 0.148, 0.12, 0.13, 0.7])
            ax.set_xlim(-0.25, 1.15)
            ax.set_ylim(-0.25, 1.15)
            ax.set_aspect('equal')
            ax.set_axis_off()
            th = np.deg2rad(angle)
            for wobble in np.deg2rad((-12, 12)):
                for base, color in ((0.0, INK), (th, GREY)):
                    ax.plot([0, np.cos(base + wobble)], [0, np.sin(base + wobble)], color=color,
                            lw=0.5, alpha=0.35)
            _arrow(ax, (0, 0), (1.0, 0.0), color=INK, lw=1.2)
            _arrow(ax, (0, 0), (np.cos(th), np.sin(th)), color=GREY, lw=1.2,
                   ls='--' if angle == 0 else '-')       # dashed so it shows on top of c
            ax.set_title(title, pad=2)
            ax.text(0.45, -0.22, note, ha='center', va='top', fontsize=small)
        fig.text(0.56, 0.93, f'{cn} axis', color=INK, fontsize=small)
        fig.text(0.70, 0.93, f'{sn} axis', color=GREY, fontsize=small)
        fig.text(0.80, 0.93, 'faint: one half of the trials', color=MUTED, fontsize=small)
        paths = [f'{out_stem}.{ext}' for ext in ('png', 'pdf')]
        for p in paths:
            fig.savefig(p, dpi=300, facecolor='white')
        plt.close(fig)
    return paths


# ---- pipeline and SVD schematics ---------------------------------------------
# The toy population: three channels, so the channel space can be drawn. The
# congruency (I - C) and task-seq. (S - R) scores of the three channels. Their
# cosine is 0.16, nearer perpendicular than the data's 0.4 so the drawing
# reads easily; the congruency axis runs mostly along channel 2, which points
# left in VIEW, so arrows along it are compared by their length.
TOY_C = np.array([-0.1, 0.9, 0.2])
TOY_S = np.array([0.75, 0.1, 0.65])
TOY_T = np.linspace(0, 1.5, 61)                       # s after stimulus onset
# Each cell's sign on the congruency and on the task-seq. effect, and its label.
CELL_SIGNS = {'incongruent-switch': (1, 1), 'incongruent-repeat': (1, -1),
              'congruent-switch': (-1, 1), 'congruent-repeat': (-1, -1)}
CELL_LABELS = {'incongruent-switch': 'i-s', 'incongruent-repeat': 'i-r',
               'congruent-switch': 'c-s', 'congruent-repeat': 'c-r'}
# Adaptation (congruency x inc. prop.): i - c at its peak along the congruency
# axis in the 25 % and 75 % I blocks (larger in 25 % I, as LWPC).
TOY_ALONG_C = {'25': 1.2, '75': 0.5}
# Camera of the 3-D panels: the axes' plane seen at a slant, so the angle
# between them shows.
VIEW = dict(elev=30, azim=-140)
SVD_VIEW = dict(elev=10, azim=-100)   # the SVD panels: both planes face the camera enough to cross
CHANNEL_NAMES = ('ch. 1', 'ch. 2', 'ch. 3')
CHANNEL_INK = '#b3b3b3'      # the channel axes, behind everything
AXIS_NAMES = {'congruency': f"{NAMES['congruency']} axis", 'switch': f"{NAMES['switch']} axis"}
HEADING_SIZE = FONT_SIZE - 0.5
SMALL = FONT_SIZE - 2.5
TRACE_GAIN = 0.8             # condition differences on the HG traces, relative to the evoked response


def _bump(t, peak):
    """A smooth response, 0 at t = 0, rising to 1 at ``peak`` (s), then decaying."""
    u = t / peak
    return u ** 2 * np.exp(2 * (1 - u))


def _unit(v):
    return v / np.linalg.norm(v)


def _toy_model():
    """Everything the pipeline panels draw, from TOY_C, TOY_S and TOY_T: the
    unit axes and the plane's normal n; the four cells' HG traces and where
    each cell ends up (its trajectory drawn as a straight ray from stimulus
    onset); and for the adaptation, i - c at its peak in each block (along
    the congruency axis), i - c over time, and the block conditions' HG
    traces."""
    c, s, t = TOY_C, TOY_S, TOY_T
    gc, gs = _bump(t, 0.7), _bump(t, 0.45)          # congruency codes later
    c_hat, s_hat = _unit(c), _unit(s)
    n = _unit(np.cross(c, s))                        # off the plane of the axes
    evoked = _bump(t, 0.5)[:, None] * np.array([1.0, 0.8, 0.9])   # shared by all conditions
    cells = {name: 0.5 * sig * gc[:, None] * c + 0.5 * tau * gs[:, None] * s
             for name, (sig, tau) in CELL_SIGNS.items()}
    cell_ends = {name: 0.5 * sig * c + 0.5 * tau * s for name, (sig, tau) in CELL_SIGNS.items()}
    sep = {pct: TOY_ALONG_C[pct] * c_hat for pct in ('25', '75')}
    sep_t = {pct: gc[:, None] * d for pct, d in sep.items()}
    block = 0.15 * _bump(t, 0.4)[:, None] * n                   # 25 % vs 75 % offset
    conditions = {f'{level}{pct}': sign * block + half * sep_t[pct]
                  for pct, sign in (('25', 1), ('75', -1)) for level, half in (('i', 0.5), ('c', -0.5))}
    return dict(c=c, s=s, c_hat=c_hat, s_hat=s_hat, n=n, gc=gc, cell_ends=cell_ends,
                traces={k: evoked + TRACE_GAIN * v for k, v in cells.items()}, sep=sep, sep_t=sep_t,
                block_traces={k: evoked + TRACE_GAIN * v for k, v in conditions.items()})


def _oblique(p, m):
    """Oblique coordinates (a, b) of p (..., 3): its part in the plane of the
    axes written as a c_hat + b s_hat, as the trajectory figures plot it
    (coding_trajectories._oblique). A change along one axis moves only its
    own coordinate."""
    k = m['c_hat'] @ m['s_hat']
    pc, ps = p @ m['c_hat'], p @ m['s_hat']
    return (pc - k * ps) / (1 - k ** 2), (ps - k * pc) / (1 - k ** 2)


def _row_rects(widths, y0, h, gap, left=0.035, right=0.99):
    """[left, bottom, width, height] of panels side by side, widths relative."""
    scale = (right - left - gap * (len(widths) - 1)) / sum(widths)
    rects, x0 = [], left
    for w in widths:
        rects.append([x0, y0, w * scale, h])
        x0 += w * scale + gap
    return rects


def _split(rect, n=2, fill=0.78):
    """``rect`` cut into ``n`` stacked rects, top first, each ``fill`` of its slot."""
    h = rect[3] / n
    return [[rect[0], rect[1] + (n - 1 - k) * h, rect[2], h * fill] for k in range(n)]


def _headings(fig, rects, titles, y):
    """Each panel's heading centred above it at height ``y``, with an arrow
    from each heading to the next, in the gap between the panels."""
    for r, title in zip(rects, titles):
        fig.text(r[0] + r[2] / 2, y, title, ha='center', va='center', fontsize=HEADING_SIZE,
                 linespacing=1.1)
    for r1, r2 in zip(rects, rects[1:]):
        fig.add_artist(FancyArrowPatch((r1[0] + r1[2] + 0.004, y), (r2[0] - 0.004, y),
                                       transform=fig.transFigure, arrowstyle='-|>',
                                       mutation_scale=9, color=MUTED, lw=0.9))


def _note(fig, rect, text):
    """A small grey note just below ``rect``."""
    fig.text(rect[0] + rect[2] / 2, rect[1] - 0.01, text, ha='center', va='top', fontsize=SMALL,
             color=MUTED, linespacing=1.1)


# The row legends' style, in the figure and saved alone (`save_legend`)
LEGEND_KW = dict(frameon=False, fontsize=FONT_SIZE - 1.5, handlelength=2.4, columnspacing=1.6)


def _row_legend(fig, entries, y, rect):
    """One legend for a row, in two columns, centred under ``rect`` (the HG
    traces' panel, whose line styles it explains; 2026-11-30: was one line
    centred under the whole row); ``entries`` is a list of (label, colour,
    line style). Returns its handles, to save it alone too."""
    handles = [plt.Line2D([], [], color=color, ls=ls, lw=1.2, label=label)
               for label, color, ls in entries]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(rect[0] + rect[2] / 2, y),
               ncol=2, **LEGEND_KW)
    return handles


def _clean(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)


def _traces(fig, rect, traces, styles):
    """Three stacked HG traces, one per toy channel; ``styles`` maps each
    trace's key to (colour, line style)."""
    for e, r in enumerate(_split(rect, 3, 0.7)):
        ax = fig.add_axes(r)
        for key, (color, ls) in styles.items():
            ax.plot(TOY_T, traces[key][:, e], color=color, ls=ls, lw=1.0)
        _clean(ax)
        ax.set_title(f'channel {e + 1}', fontsize=SMALL, pad=1, loc='left')
        if e == 2:
            ax.set_xlabel('time →', fontsize=SMALL, labelpad=2)
    fig.text(rect[0] - 0.008, rect[1] + rect[3] / 2, 'HG (z)', rotation=90, ha='right',
             va='center', fontsize=FONT_SIZE - 1.5)


def _score_bars(fig, rect, columns):
    """Score vectors as bar columns, one bar per channel; ``columns`` is a
    list of (column heading, values (3,), colour)."""
    ax = fig.add_axes(rect)
    ax.set_axis_off()
    ax.set_xlim(-1.0, 1.6 * len(columns) - 0.2)
    ax.set_ylim(-0.2, 3.9)
    for j, (head, v, color) in enumerate(columns):
        x0 = 0.4 + 1.6 * j
        for e in range(3):
            ax.plot([x0, x0 + 0.8 * v[e]], [2.6 - e] * 2, color=color, lw=6, solid_capstyle='butt')
        ax.plot([x0, x0], [0.6, 3.0], color=MUTED, lw=0.5)
        ax.text(x0 + 0.3, 3.25, head, ha='center', va='bottom', fontsize=FONT_SIZE - 1.5,
                color=color)                          # each heading in its bars' colour
    for e in range(3):
        ax.text(-0.1, 2.6 - e, CHANNEL_NAMES[e], ha='right', va='center', color=MUTED, fontsize=SMALL)


def _space(fig, rect, lim=1.15, view=None, labels=True):
    """A 3-D panel with three light channel axes (named unless ``labels`` is
    False) and nothing else of matplotlib's; ``view`` (elev, azim dict)
    defaults to VIEW."""
    ax = fig.add_axes(rect, projection='3d', computed_zorder=False)
    ax.set_axis_off()
    ax.view_init(**(view or VIEW))
    for i, name in enumerate(CHANNEL_NAMES):
        end = np.zeros(3)
        end[i] = lim
        ax.plot(*np.stack([-0.35 * end, end]).T, color=CHANNEL_INK, lw=0.6, zorder=1)
        if labels:
            ax.text(*(1.3 * end), name, color=MUTED, fontsize=SMALL, ha='center', va='center')
    for setlim in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
        setlim(-0.6, lim)
    ax.set_box_aspect((1, 1, 1), zoom=1.2)
    return ax


class _Arrow3D(FancyArrowPatch):
    """A 2-D arrow (filled, pointed head) between two 3-D points, re-projected
    whenever the 3-D view is drawn; matplotlib's 3-D quiver draws its head as
    two thick strokes that do not meet in a point."""

    def __init__(self, start, end, **kw):
        super().__init__((0, 0), (0, 0), **kw)
        self._ends = np.array([start, end], float)

    def do_3d_projection(self, renderer=None):
        xs, ys, zs = proj3d.proj_transform(*self._ends.T, self.axes.M)
        self.set_positions((xs[0], ys[0]), (xs[1], ys[1]))
        return np.min(zs)


def _arrow3d(ax, v, color, lw=1.6, zorder=5, start=np.zeros(3), head=9):
    """An arrow from ``start`` to ``start + v`` in a 3-D panel."""
    ax.add_artist(_Arrow3D(start, np.asarray(start) + v, arrowstyle='-|>', mutation_scale=head,
                           shrinkA=0, shrinkB=0, color=color, lw=lw, joinstyle='miter',
                           capstyle='butt', zorder=zorder))


def _arrow2d(ax, start, end, color, lw=1.2, zorder=4, style='-|>'):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=8, shrinkA=0,
                                 shrinkB=0, color=color, lw=lw, joinstyle='miter',
                                 capstyle='butt', zorder=zorder))


def _ray2d(ax, end, color, ls='-', lw=1.3, start=(0, 0), zorder=6):
    """A straight trajectory from ``start`` to ``end``: the line in its own
    style, a solid arrowhead at the end."""
    start, end = np.asarray(start, float), np.asarray(end, float)
    ax.plot(*np.stack([start, end]).T, color=color, ls=ls, lw=lw, zorder=zorder)
    ax.add_patch(FancyArrowPatch(tuple(start + 0.85 * (end - start)), tuple(end), arrowstyle='-|>',
                                 mutation_scale=8, shrinkA=0, shrinkB=0, color=color, lw=0,
                                 zorder=zorder + 1))


def _label_along(ax, start, end, text, color, above=True, pad=0.0):
    """``text`` at the middle of the 3-D segment start-end, turned to run
    along it as drawn, on its upper side (``above``) or lower side; ``pad``
    (data units, 3-D) moves it further off the segment."""
    ends = np.array([start, end], float)
    xs, ys, _ = proj3d.proj_transform(*ends.T, ax.get_proj())
    (x0, _), (x1, _) = ax.transData.transform(np.column_stack([xs, ys]))
    # 3-D text runs along its zdir (it ignores rotation); point zdir rightward
    # on screen so the text is never upside down
    direction = (ends[1] - ends[0]) * (1 if x1 >= x0 else -1)
    ax.text(*(ends.mean(0) + pad), text, zdir=tuple(direction), color=color, fontsize=SMALL,
            ha='center', va='bottom' if above else 'top')


def _angle_arc3d(ax, u, v, r, color=MUTED, label='θ', label_pad=0.12):
    """The arc from u's to v's direction at radius r, labelled beside it."""
    u, v = _unit(u), _unit(v)
    w = _unit(v - (v @ u) * u)
    th = np.arccos(np.clip(u @ v, -1, 1))
    pts = np.array([r * (np.cos(a) * u + np.sin(a) * w) for a in np.linspace(0, th, 24)])
    ax.plot(*pts.T, color=color, lw=0.8, zorder=6)
    mid = (r + label_pad) * (np.cos(th / 2) * u + np.sin(th / 2) * w)
    ax.text(*mid, label, color=color, fontsize=FONT_SIZE - 2, ha='center', va='center')


def _axis_labels3d(ax, m, c_tip, s_tip):
    """The two axes named beside their tips (the congruency axis points left)."""
    ax.text(*(c_tip + np.array([0, 0, -0.3])), AXIS_NAMES['congruency'].replace(' ', '\n'),
            fontsize=SMALL, ha='right', va='top')        # below the tip, clear of ch. 2's label
    ax.text(*s_tip, AXIS_NAMES['switch'].replace(' axis', '\naxis'), fontsize=SMALL, ha='left',
            va='bottom', color=GREY)


def _t0_label(ax):
    """'t = t0' (math text: the font has no subscript 0) in the corner of a 3-D 'scores as vectors' panel: the vectors
    are the scores in one time window, not over time."""
    ax.text2D(0.02, 0.98, r'$t = t_0$', transform=ax.transAxes, ha='left', va='top',
              fontsize=SMALL, color=MUTED, style='italic')


def _readout_axes(fig, rect, lim):
    """2-D panel: x = the congruency coordinate, y = the task-seq. coordinate
    (oblique), from -lim to lim, with the start marker at 0. The axes are
    two-headed: the coordinates run both ways."""
    ax = fig.add_axes(rect)
    ax.set_xlim(-1.15 * lim, 1.15 * lim)
    ax.set_ylim(-1.15 * lim, 1.15 * lim)
    ax.set_aspect('equal')
    ax.set_axis_off()
    _arrow2d(ax, (-lim, 0), (lim, 0), INK, lw=0.9, style='<|-|>')
    _arrow2d(ax, (0, -lim), (0, lim), GREY, lw=0.9, style='<|-|>')
    ax.text(0, -1.1 * lim, AXIS_NAMES['congruency'], ha='center', va='top',
            fontsize=FONT_SIZE - 2)
    ax.text(-1.1 * lim, 0, AXIS_NAMES['switch'], ha='right', va='center',
            fontsize=FONT_SIZE - 2, color=GREY, rotation=90)
    ax.plot(0, 0, 'o', ms=3.5, mfc='white', mec=INK, mew=0.8, zorder=9)
    return ax


ROW_HEIGHT = 3.2             # inches per row; the rows are the same size alone and together
# Row width (in) and the gap between panels (share of the width). 2026-11-30:
# squished from 10.3 in / 0.06, so the schematic's columns no longer look as
# if they line up with the data panels beneath it in Figures 4 and 5.
ROW_WIDTH, GAP = 8.0, 0.05
AXIS_LW, AXIS_HEAD = 2.4, 11   # the congruency and task-seq. axes in the 3-D panels (pt, head size)


def _main_row(fig, m, bars, y):
    """The main-effects row; ``y`` maps a height within the row (0 bottom, 1
    top) to figure coordinates."""
    widths = [1.0, 0.8, 1.15, 1.2] if bars else [1.0, 1.15, 1.2]
    j = 1 if bars else 0                                  # index of the 3-D panel - 1
    cell_styles = {k: CELL_STYLE[k] for k in CELL_SIGNS}
    fig.text(0.005, y(0.98), 'Main effects', fontweight='bold', va='top')
    rects = _row_rects(widths, y(0.22), y(0.76) - y(0.22), gap=GAP)
    titles = ['HG per channel'] + (['Congruency and\ntask seq. scores\nper channel'] if bars else []) + [
        'Scores as vectors,\nat one time point ($t_0$)', 'Condition trajectories\nover time,\non each axis']
    _headings(fig, rects, titles, y(0.87))
    _traces(fig, rects[0], m['traces'], cell_styles)
    if bars:
        _score_bars(fig, rects[1], [('I − C', m['c'], INK), ('S − R', m['s'], GREY)])

    ax = _space(fig, rects[j + 1])
    _arrow3d(ax, m['c'], INK, lw=AXIS_LW, head=AXIS_HEAD)
    _arrow3d(ax, m['s'], GREY, lw=AXIS_LW, head=AXIS_HEAD)
    _angle_arc3d(ax, m['c_hat'], m['s_hat'], 0.35)
    _axis_labels3d(ax, m, 1.1 * m['c'], 1.1 * m['s'])
    _t0_label(ax)

    ax = _readout_axes(fig, rects[j + 2], lim=0.85)
    for name, end in m['cell_ends'].items():
        _ray2d(ax, _oblique(end, m), *CELL_STYLE[name])
    # the open circle at 0 (stimulus onset) is explained in the caption
    return _row_legend(fig, [(CELL_LABELS[k], *CELL_STYLE[k]) for k in CELL_SIGNS], y(0.135), rects[0])


def _adaptation_row(fig, m, bars, y):
    """The adaptation-effects row (congruency x inc. prop.); ``y`` as `_main_row`."""
    widths = [1.0, 0.8, 1.15, 1.2] if bars else [1.0, 1.15, 1.2]
    j = 1 if bars else 0
    lo, hi = PROP_COLOR['incProp']['low'], PROP_COLOR['incProp']['high']
    pct_color = {'25': lo, '75': hi}
    block_styles = {f'{lev}{pct}': (pct_color[pct], LEVEL_LS[lev]) for pct in ('25', '75')
                    for lev in ('i', 'c')}
    sep, peak = m['sep'], np.argmax(m['gc'])
    fig.text(0.005, y(0.98), 'Adaptation effects', fontweight='bold', va='top')
    rects = _row_rects(widths, y(0.22), y(0.76) - y(0.22), gap=GAP)
    titles = ['HG per channel,\nby proportion'] + (
        ['Congruency scores\nper channel,\nby proportion'] if bars else []) + [
        'Scores as vectors,\non the same axes,\nat one time point ($t_0$)',
        'Congruency effect\nover time,\non each axis']
    _headings(fig, rects, titles, y(0.87))
    _traces(fig, rects[0], m['block_traces'], block_styles)
    if bars:
        _score_bars(fig, rects[1], [(f'I − C\n{pct}% I', m['sep_t'][pct][peak], pct_color[pct])
                                    for pct in ('25', '75')])

    # the axes as in the main row's 'Scores as vectors'; the two i - c vectors
    # along the congruency axis, thinner, nudged apart in the plane so both show
    # (channel and axis names left to the main row; each vector named along itself)
    ax = _space(fig, rects[j + 1], labels=False)
    _t0_label(ax)
    _arrow3d(ax, m['c'], INK, lw=AXIS_LW, head=AXIS_HEAD, zorder=6)
    _arrow3d(ax, m['s'], GREY, lw=AXIS_LW, head=AXIS_HEAD)
    across = _unit(m['s_hat'] - (m['s_hat'] @ m['c_hat']) * m['c_hat'])   # in the plane, across c
    for pct, nudge in (('25', 0.13), ('75', -0.13)):
        start = nudge * across
        _arrow3d(ax, sep[pct], pct_color[pct], lw=1.2, head=7, start=start)
        _label_along(ax, start, start + sep[pct], f'{pct}% I', pct_color[pct],
                     above=pct == '25', pad=0.5 * nudge * across)

    # i - c along each axis over time (oblique coordinates), 25 % vs 75 % I,
    # on one scale, each line named at its end (room left for the names)
    coords = {pct: _oblique(m['sep_t'][pct], m) for pct in ('25', '75')}
    top = max(a.max() for a, _ in coords.values()) * 1.1
    for k, (r, name) in enumerate(zip(_split(rects[j + 2], 2, 0.7), ('congruency', 'switch'))):
        ax = fig.add_axes([r[0], r[1], 0.82 * r[2], r[3]])
        for pct in ('25', '75'):
            line = coords[pct][k]
            # 25 % wider where the two lines coincide (task seq.), so both show
            ax.plot(TOY_T, line, color=pct_color[pct], lw=2.6 if (k == 1 and pct == '25') else 1.3)
            if k == 0:
                ax.text(TOY_T[-1] + 0.03, line[-1], f'{pct}% I', color=pct_color[pct],
                        fontsize=SMALL, va='center')
        ax.set_ylim(-0.1 * top, top)
        _clean(ax)
        ax.set_title(f'along {AXIS_NAMES[name]}', fontsize=SMALL, pad=1, loc='left')
        ax.set_ylabel('i − c (z)', fontsize=SMALL, labelpad=2)
        if k == 1:
            ax.set_xlabel('time →', fontsize=SMALL, labelpad=2)
    return _row_legend(fig, [(f'{lev}, {pct}% I', *block_styles[f'{lev}{pct}']) for pct in ('25', '75')
                             for lev in ('i', 'c')], y(0.135), rects[0])


def plot_pipeline_schematic(out_stem, bars=True):
    """Draw the pipeline schematic (module docstring) and write it whole to
    ``<out_stem>``, each row alone to ``<out_stem>_main`` and
    ``<out_stem>_adaptation``, and each row's legend alone to
    ``<out_stem>_main_legend`` and ``<out_stem>_adaptation_legend`` (``.svg``,
    ``.pdf``, ``.png`` each, every row the same size alone as together; the
    legends cropped, transparent, the same style as in the rows); returns the
    paths. ``bars``: draw the scores as bar columns before the channel space."""
    m = _toy_model()
    rows = (_main_row, _adaptation_row)
    layouts = [(out_stem, rows)] + [(f'{out_stem}_{name}', (row,))
                                    for name, row in zip(('main', 'adaptation'), rows)]
    paths = []
    with plt.rc_context(SVG_RC):
        for stem, drawn in layouts:
            n = len(drawn)
            fig = plt.figure(figsize=(ROW_WIDTH, ROW_HEIGHT * n))
            legends = [row(fig, m, bars, lambda f, lo=(n - 1 - i) / n: lo + f / n)
                       for i, row in enumerate(drawn)]          # top row first
            paths += save_figure(fig, stem, formats=('svg', 'pdf', 'png'), dpi=300,
                                 facecolor='white')
            plt.close(fig)
            if n == 1:                               # each row's legend, once
                paths += save_legend(legends[0], f'{stem}_legend', ncol=len(legends[0]),
                                     formats=('svg', 'pdf', 'png'), dpi=300, **LEGEND_KW)
    return paths


def _plane3d(ax, u1, u2, color, half=0.95, alpha=0.14):
    """The plane spanned by orthonormal u1, u2, as a shaded square through 0."""
    corners = [half * (a * u1 + b * u2) for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
    ax.add_collection3d(Poly3DCollection([corners], facecolor=color, alpha=alpha, edgecolor=color,
                                         lw=0.6, zorder=0))


def _svd_toy(n_windows=14, seed=0):
    """Toy channels x windows score matrices for the SVD schematic, each with
    two dimensions (two time courses on two channel patterns) plus a little
    noise, and their top-2 left singular vectors."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.05, 1.45, n_windows)
    patterns = {'congruency': (TOY_C, np.array([0.35, -0.55, 0.15])),
                'switch': (TOY_S, np.array([0.55, 0.05, -0.45]))}
    courses = {'congruency': (_bump(t, 0.7), 0.5 * np.sin(2 * np.pi * t / 1.5)),
               'switch': (_bump(t, 0.45), 0.5 * np.sin(2 * np.pi * t / 1.5 + 1.2))}
    out = {}
    for var, (a1, a2) in patterns.items():
        g1, g2 = courses[var]
        M = np.outer(a1, g1) + np.outer(a2, g2) + 0.03 * rng.normal(size=(3, n_windows))
        u, sig, _ = np.linalg.svd(M, full_matrices=False)
        out[var] = dict(M=M, U=u[:, :2], sig=sig)
    return out


def plot_svd_schematic(out_stem):
    """The supplement's subspace test as a schematic: score matrices (channels
    x windows) -> each variable's top-2 SVD subspace -> keep the dimensions
    that replicate in held-out trials -> principal angles between the two
    subspaces -> the alignment index. Writes ``<out_stem>.svg``/``.pdf``/
    ``.png``; returns the paths. Illustrative numbers, not data. With three
    channels two planes always share a line, so theta_1 is 0 here; in ~400
    channels it need not be."""
    toy = _svd_toy()
    cU, sU = toy['congruency']['U'], toy['switch']['U']
    # principal vectors: the best-matched pairs of directions, signs aligned
    y, cosines, zt = np.linalg.svd(cU.T @ sU)
    P, Q = cU @ y, sU @ zt.T
    with plt.rc_context(SVG_RC):
        fig = plt.figure(figsize=(10.3, 3.0))
        rects = _row_rects([0.9, 1.15, 0.7, 1.15, 1.15], 0.2, 0.6, gap=0.045)
        _headings(fig, rects, ['Scores over time\n(channels × windows)', 'SVD: top 2\ndimensions each',
                               'Keep dimensions\nthat replicate', 'Principal angles',
                               'Alignment index'], 0.92)

        # score matrices
        vmax = max(np.abs(t['M']).max() for t in toy.values())
        for k, (r, (var, color)) in enumerate(zip(_split(rects[0], 2, 0.62),
                                                  (('congruency', INK), ('switch', GREY)))):
            ax = fig.add_axes([r[0], r[1], 0.8 * r[2], r[3]])      # room for the colour bar
            im = ax.imshow(toy[var]['M'], cmap='RdBu_r', vmin=-vmax, vmax=vmax, aspect='auto')
            ax.set_xticks([])
            ax.set_yticks(range(3), CHANNEL_NAMES, fontsize=SMALL)
            ax.tick_params(length=0)
            ax.set_title(NAMES[var], fontsize=SMALL + 0.5, pad=2, loc='left', color=color)
            if k == 1:
                ax.set_xlabel('windows →', fontsize=SMALL, labelpad=2)
        r = rects[0]
        cb = fig.colorbar(im, cax=fig.add_axes([r[0] + 0.84 * r[2], r[1] + 0.12 * r[3], 0.007,
                                                0.7 * r[3]]), ticks=[-vmax, 0, vmax])
        cb.ax.set_yticklabels(['−', '0', '+'], fontsize=SMALL)
        cb.ax.tick_params(length=2, width=0.5)
        cb.outline.set_linewidth(0.5)
        cb.set_label('score (I − C or S − R, z)', fontsize=SMALL, labelpad=6)

        # both subspaces, with each variable's per-window score vectors
        ax = _space(fig, rects[1], view=SVD_VIEW)
        for var, color in (('congruency', INK), ('switch', GREY)):
            M, U = toy[var]['M'], toy[var]['U']
            _plane3d(ax, U[:, 0], U[:, 1], color)
            ax.scatter(*M, color=color, s=7, zorder=6, depthshade=False)
        _note(fig, rects[1], 'dots: one window each; planes: top 2 dimensions')

        # held-out variance per dimension against its shuffle
        ax = fig.add_axes(rects[2])
        held, null = [0.23, 0.08, 0.012], 0.025              # illustrative
        ax.bar([1, 2, 3], held, color=[INK, INK, CHANNEL_INK], width=0.6)
        ax.axhline(null, color=SHUFFLE, ls='--', lw=0.9)
        ax.text(3.45, null, 'shuffle', fontsize=SMALL, color=SHUFFLE, va='bottom', ha='right')
        _clean(ax)
        ax.set_xticks([1, 2, 3], ['1', '2', '3'], fontsize=SMALL)
        ax.set_xlabel('dimension', fontsize=SMALL, labelpad=2)
        ax.set_ylabel('held-out variance', fontsize=SMALL, labelpad=2)
        ax.text(0.98, 0.98, 'k = 2', transform=ax.transAxes, ha='right', va='top', fontsize=SMALL)

        # principal angles: the shared line (θ₁) and the next pair (θ₂)
        ax = _space(fig, rects[3], view=SVD_VIEW)
        _plane3d(ax, cU[:, 0], cU[:, 1], INK)
        _plane3d(ax, sU[:, 0], sU[:, 1], GREY, alpha=0.22)
        line = P[:, 0]
        ax.plot(*np.stack([-1.1 * line, 1.1 * line]).T, color=MUTED, lw=1.6, zorder=6)
        ax.text(*(1.2 * line), 'θ$_1$', fontsize=FONT_SIZE - 2, color=MUTED, ha='center')
        _arrow3d(ax, 0.9 * P[:, 1], INK, lw=1.2)
        _arrow3d(ax, 0.9 * Q[:, 1], GREY, lw=1.2)
        _angle_arc3d(ax, P[:, 1], Q[:, 1], 0.45, label='θ$_2$')
        _note(fig, rects[3], 'θ$_1$: best-matched pair of directions\nθ$_2$: next pair, perpendicular to it')

        # alignment index: congruency's scores dropped onto task seq.'s plane
        ax = _space(fig, rects[4], view=SVD_VIEW)
        _plane3d(ax, sU[:, 0], sU[:, 1], GREY, alpha=0.22)
        M = toy['congruency']['M']
        on_s = sU @ (sU.T @ M)
        for p, q in zip(M.T, on_s.T):
            ax.plot(*np.stack([p, q]).T, color=MUTED, lw=0.5, ls='--', zorder=5)
        ax.scatter(*M, color=INK, s=7, zorder=7, depthshade=False)
        ax.scatter(*on_s, facecolors='white', edgecolors=INK, s=9, linewidths=0.6, zorder=6,
                   depthshade=False)
        _note(fig, rects[4], f"{NAMES['congruency']} scores kept by {NAMES['switch']}'s plane,\n"
                             f"÷ the most any plane could keep (its own)")

        paths = save_figure(fig, out_stem, formats=('svg', 'pdf', 'png'), dpi=300, facecolor='white')
        plt.close(fig)
    return paths


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', required=True, help='output path without extension')
    p.add_argument('--kind', choices=('pipeline', 'svd', 'cosine'), default='pipeline')
    p.add_argument('--no-bars', action='store_true',
                   help='pipeline: leave out the bar columns of the score vectors')
    args = p.parse_args()
    if args.kind == 'pipeline':
        paths = plot_pipeline_schematic(args.out, bars=not args.no_bars)
    elif args.kind == 'svd':
        paths = plot_svd_schematic(args.out)
    else:
        paths = plot_schematic(args.out)
    print('\n'.join(paths))


if __name__ == '__main__':
    main()
