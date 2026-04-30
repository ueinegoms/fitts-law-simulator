#!/usr/bin/env python3
"""
demo.py
=======
Interactive visual demonstration of fitts_mouse.py
---------------------------------------------------

Renders a dark-themed matplotlib figure with two panels:

  Left  — 2-D cursor path, coloured by instantaneous speed (plasma gradient).
           Target circle, start marker, phase-transition dots, and landing
           error annotation are all drawn.

  Right — Velocity vs. time chart with shaded phase regions:
           blue = primary, orange = correction, green = landing.
           A dashed red line marks the peak speed.

Usage
-----
    # Single trial (default)
    python demo.py

    # Reproducible output
    python demo.py --seed 42

    # Overlay 12 trials to visualise path variability
    python demo.py --trials 12

    # Target parameters
    python demo.py --target-x 800 --target-y 350 --target-size 40

    # Faster/slower user profiles
    python demo.py --profile fast
    python demo.py --profile cautious

    # Export to PNG instead of opening an interactive window
    python demo.py --save path/to/output.png

Dependencies
------------
    pip install matplotlib numpy
"""

from __future__ import annotations

import argparse
import math
import sys
from typing import List, Tuple

try:
    import matplotlib
    import matplotlib.cm          as cm
    import matplotlib.colors      as mcolors
    import matplotlib.patches     as mpatches
    import matplotlib.pyplot      as plt
    from matplotlib.collections  import LineCollection
    import numpy as np
except ImportError:
    sys.exit(
        "matplotlib and numpy are required.\n"
        "Install them with:  pip install matplotlib numpy"
    )

# Allow running demo.py from outside the package directory.
try:
    from fitts_mouse import (
        FittsMouseSimulator,
        FittsConfig,
        MousePoint,
        CONFIG_FAST,
        CONFIG_AVERAGE,
        CONFIG_CAUTIOUS,
    )
except ImportError:
    sys.exit(
        "fitts_mouse.py not found.  "
        "Run this script from the same directory as fitts_mouse.py."
    )


# ---------------------------------------------------------------------------
# Appearance constants
# ---------------------------------------------------------------------------

_BG_FIGURE  = "#0d0d1a"   # outermost figure background
_BG_AXES    = "#131326"   # axes background
_GRID_COLOR = "#1e1e3a"   # subtle grid lines
_TICK_COLOR = "#9090b0"   # tick labels & spines

# Phase colour map (used in velocity chart regions and path phase dots).
_PHASE_COLORS = {
    "primary":    "#4fc3f7",   # light blue
    "correction": "#ffb74d",   # amber
    "landing":    "#66bb6a",   # green
}

# Velocity heatmap colour scale (applied to the path line).
_PATH_CMAP = cm.plasma


# ---------------------------------------------------------------------------
# Helper — build data arrays from a path
# ---------------------------------------------------------------------------

def _path_arrays(
    path: List[MousePoint],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Unpack a list of MousePoint into (xs, ys, velocities, times) numpy arrays.
    """
    xs = np.array([p.x        for p in path], dtype=float)
    ys = np.array([p.y        for p in path], dtype=float)
    vs = np.array([p.velocity for p in path], dtype=float)
    ts = np.array([p.t        for p in path], dtype=float)
    return xs, ys, vs, ts


def _make_line_collection(
    xs: np.ndarray,
    ys: np.ndarray,
    values: np.ndarray,
    cmap,
    norm: mcolors.Normalize,
) -> LineCollection:
    """
    Build a LineCollection from (xs, ys) coloured segment-by-segment
    according to *values* using *cmap*/*norm*.

    Each segment connects sample[i] to sample[i+1], coloured by values[i].
    This allows smooth velocity-based colour gradients along the path.
    """
    pts  = np.column_stack([xs, ys])           # shape (N, 2)
    segs = np.stack([pts[:-1], pts[1:]], axis=1)  # shape (N-1, 2, 2)
    lc   = LineCollection(segs, cmap=cmap, norm=norm, linewidth=2.0, zorder=4)
    lc.set_array(values[:-1])
    return lc


# ---------------------------------------------------------------------------
# Phase boundary detection
# ---------------------------------------------------------------------------

def _find_phase_transitions(path: List[MousePoint]) -> List[Tuple[float, float, str]]:
    """
    Return a list of ``(x, y, phase)`` tuples at every phase-change boundary.

    These are rendered as dots on the 2-D path to highlight where the
    primary sub-movement ends and corrections / landing begin.
    """
    transitions = []
    for i in range(1, len(path)):
        if path[i].phase != path[i - 1].phase:
            transitions.append((path[i].x, path[i].y, path[i].phase))
    return transitions


# ---------------------------------------------------------------------------
# Core drawing routine
# ---------------------------------------------------------------------------

def draw(
    start:         Tuple[float, float],
    target_center: Tuple[float, float],
    target_size:   float,
    n_trials:      int        = 1,
    seed:          int | None = None,
    config:        FittsConfig | None = None,
    save_path:     str | None = None,
) -> None:
    """
    Generate *n_trials* mouse paths and render them to a matplotlib figure.

    Parameters
    ----------
    start, target_center : (float, float)
        Pixel coordinates.
    target_size : float
        Effective target width in pixels.
    n_trials : int
        Number of independent runs to overlay on the same axes.
    seed : int, optional
        First RNG seed; subsequent trials use ``seed + i``.
    config : FittsConfig, optional
        Behavioural profile.  Defaults to CONFIG_AVERAGE.
    save_path : str, optional
        If given, save the figure to this file path instead of showing it.
    """
    cfg = config or CONFIG_AVERAGE

    # ── Layout ──────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(15, 6.5), facecolor=_BG_FIGURE)
    gs  = fig.add_gridspec(
        1, 2,
        width_ratios=[2.2, 1.0],
        left=0.06, right=0.94,
        top=0.91,  bottom=0.11,
        wspace=0.30,
    )
    ax_path = fig.add_subplot(gs[0])
    ax_vel  = fig.add_subplot(gs[1])

    _style_ax(ax_path)
    _style_ax(ax_vel)

    # ── Run trials ──────────────────────────────────────────────────────────
    all_trials = []
    global_vmax = 0.0
    for i in range(n_trials):
        trial_seed = (seed + i) if seed is not None else None
        sim        = FittsMouseSimulator(config=cfg, seed=trial_seed)
        path       = sim.move_to(start, target_center, target_size)
        xs, ys, vs, ts = _path_arrays(path)
        global_vmax    = max(global_vmax, float(vs.max()))
        all_trials.append((xs, ys, vs, ts, path))

    norm = mcolors.Normalize(vmin=0.0, vmax=max(global_vmax, 1.0))

    # ── Draw each trial ──────────────────────────────────────────────────────
    alpha_vel = max(0.25, 0.85 / n_trials)
    peak_v_last, peak_t_last = 0.0, 0.0

    for xs, ys, vs, ts, path in all_trials:
        # 2-D path as velocity-coloured line.
        lc = _make_line_collection(xs, ys, vs, _PATH_CMAP, norm)
        ax_path.add_collection(lc)

        # Phase-transition dots on the 2-D path.
        if n_trials == 1:
            for tx_, ty_, ph in _find_phase_transitions(path):
                ax_path.plot(
                    tx_, ty_, "o",
                    color=_PHASE_COLORS.get(ph, "#ffffff"),
                    markersize=6, zorder=6,
                )

        # Velocity curve.
        for phase_name, phase_color in _PHASE_COLORS.items():
            mask = np.array([p.phase == phase_name for p in path])
            if mask.any():
                ax_vel.plot(
                    ts[mask], vs[mask],
                    color=phase_color,
                    alpha=alpha_vel,
                    linewidth=1.4,
                )

        # Track peak of the last trial for annotation.
        peak_idx     = int(np.argmax(vs))
        peak_v_last  = float(vs[peak_idx])
        peak_t_last  = float(ts[peak_idx])

    # ── Target circle ────────────────────────────────────────────────────────
    tx, ty = target_center
    target_ring = mpatches.Circle(
        target_center, target_size / 2.0,
        fill=False, edgecolor="#00e676",
        linewidth=2.0, linestyle="--", zorder=7,
    )
    ax_path.add_patch(target_ring)
    ax_path.plot(tx, ty, "+", color="#00e676", markersize=10, markeredgewidth=1.5, zorder=8)

    # ── Start marker ─────────────────────────────────────────────────────────
    sx, sy = start
    ax_path.plot(sx, sy, "o", color="#ff5252", markersize=9, zorder=8)
    ax_path.annotate(
        "start",
        xy=(sx, sy), xytext=(sx + 12, sy - 18),
        fontsize=8.5, color="#ff5252",
        arrowprops=dict(arrowstyle="-", color="#ff5252", lw=0.8),
    )
    ax_path.annotate(
        f"target Ø{target_size}px",
        xy=(tx, ty), xytext=(tx + target_size / 2 + 8, ty),
        fontsize=8.5, color="#00e676",
        arrowprops=dict(arrowstyle="-", color="#00e676", lw=0.8),
    )

    # ── Last-trial landing error annotation ──────────────────────────────────
    if all_trials:
        last_path = all_trials[-1][-1]
        lx_,  ly_  = last_path[-1].x, last_path[-1].y
        err        = math.hypot(lx_ - tx, ly_ - ty)
        ax_path.plot(lx_, ly_, "x", color="#ff9800", markersize=8,
                     markeredgewidth=2, zorder=9)
        ax_path.annotate(
            f"land Δ{err:.1f}px",
            xy=(lx_, ly_), xytext=(lx_ + 14, ly_ + 14),
            fontsize=7.5, color="#ff9800",
        )

    # ── Colourbar ────────────────────────────────────────────────────────────
    sm   = cm.ScalarMappable(cmap=_PATH_CMAP, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax_path, fraction=0.025, pad=0.015)
    cbar.set_label("Speed  (px / s)", color=_TICK_COLOR, fontsize=9)
    cbar.ax.yaxis.set_tick_params(color=_TICK_COLOR)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=_TICK_COLOR, fontsize=8)
    cbar.outline.set_edgecolor("#333355")

    # ── Axes labels & formatting (path) ──────────────────────────────────────
    ax_path.autoscale()
    ax_path.set_aspect("equal", adjustable="datalim")
    ax_path.set_title(
        f"Mouse Path  ·  {n_trials} trial{'s' if n_trials > 1 else ''}  "
        f"·  D = {math.hypot(tx-sx, ty-sy):.0f} px  ·  W = {target_size} px",
        fontsize=11, color="#d0d0f0", pad=9,
    )
    ax_path.set_xlabel("x  (pixels)", color=_TICK_COLOR, fontsize=9)
    ax_path.set_ylabel("y  (pixels, ↓ down)", color=_TICK_COLOR, fontsize=9)
    ax_path.grid(color=_GRID_COLOR, linewidth=0.6)

    # ── Axes labels & formatting (velocity) ──────────────────────────────────
    ax_vel.axhline(0, color="#2a2a4a", linewidth=0.8)
    ax_vel.axhline(
        peak_v_last,
        color="#ff5252", linewidth=0.8, linestyle="--", zorder=2, alpha=0.7,
    )
    ax_vel.annotate(
        f"peak {peak_v_last:.0f} px/s",
        xy=(peak_t_last, peak_v_last),
        xytext=(peak_t_last * 0.1, peak_v_last * 1.05),
        fontsize=7.5, color="#ff5252",
    )

    ax_vel.set_title("Velocity  vs.  Time", fontsize=11, color="#d0d0f0", pad=9)
    ax_vel.set_xlabel("Time  (s)", color=_TICK_COLOR, fontsize=9)
    ax_vel.set_ylabel("Speed  (px / s)", color=_TICK_COLOR, fontsize=9)
    ax_vel.grid(color=_GRID_COLOR, linewidth=0.6)
    ax_vel.set_xlim(left=0)
    ax_vel.set_ylim(bottom=0)

    # Phase legend for velocity chart.
    legend_handles = [
        mpatches.Patch(color=c, label=ph.capitalize())
        for ph, c in _PHASE_COLORS.items()
    ]
    ax_vel.legend(
        handles=legend_handles,
        fontsize=8, framealpha=0.25,
        facecolor="#1a1a3a", edgecolor="#333355",
        labelcolor=_TICK_COLOR,
    )

    # ── Figure title ─────────────────────────────────────────────────────────
    fig.suptitle(
        "Fitts' Law Human-like Mouse Movement Simulator",
        fontsize=13, color="#e0e0ff", y=0.97,
    )

    # ── Console summary (last trial) ─────────────────────────────────────────
    if all_trials:
        _print_summary(all_trials[-1][-1], target_center, n_trials)

    # ── Output ───────────────────────────────────────────────────────────────
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=_BG_FIGURE)
        print(f"\nFigure saved → {save_path}")
    else:
        plt.show()


# ---------------------------------------------------------------------------
# Style helper
# ---------------------------------------------------------------------------

def _style_ax(ax: plt.Axes) -> None:
    """Apply dark-theme styling to an Axes."""
    ax.set_facecolor(_BG_AXES)
    ax.tick_params(colors=_TICK_COLOR, labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor("#333355")


# ---------------------------------------------------------------------------
# Console summary
# ---------------------------------------------------------------------------

def _print_summary(
    path: List[MousePoint],
    target_center: Tuple[float, float],
    n_trials: int,
) -> None:
    """Print key statistics for the last simulated trial."""
    last   = path[-1]
    peak_v = max(p.velocity for p in path)
    phases = sorted({p.phase for p in path})
    tx, ty = target_center
    err    = math.hypot(last.x - tx, last.y - ty)

    print("\n── Last trial summary ───────────────────────────────────────")
    print(f"  Trials         : {n_trials}")
    print(f"  Samples        : {len(path)}  @ up to 120 Hz")
    print(f"  Total time     : {last.t:.3f} s")
    print(f"  Peak speed     : {peak_v:.0f} px/s")
    print(f"  Movement phases: {', '.join(phases)}")
    print(f"  Landing error  : {err:.1f} px from target centre")
    print(f"  Final position : ({last.x:.1f}, {last.y:.1f})")
    print("─────────────────────────────────────────────────────────────\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Fitts' Law Mouse Simulator — matplotlib demo",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--start-x",     type=float, default=100,  metavar="X")
    p.add_argument("--start-y",     type=float, default=500,  metavar="Y")
    p.add_argument("--target-x",    type=float, default=880,  metavar="X")
    p.add_argument("--target-y",    type=float, default=310,  metavar="Y")
    p.add_argument("--target-size", type=float, default=60,   metavar="PX",
                   help="Effective target width in pixels")
    p.add_argument("--trials",      type=int,   default=1,
                   help="Number of overlapping trials to render")
    p.add_argument("--seed",        type=int,   default=None,
                   help="RNG seed for reproducible output")
    p.add_argument("--profile",     choices=["fast", "average", "cautious"],
                   default="average",
                   help="Behavioural profile: fast/average/cautious")
    p.add_argument("--save",        type=str,   default=None, metavar="FILE",
                   help="Save figure to FILE instead of opening a window")
    return p.parse_args()


_PROFILES = {
    "fast":     CONFIG_FAST,
    "average":  CONFIG_AVERAGE,
    "cautious": CONFIG_CAUTIOUS,
}

if __name__ == "__main__":
    args = _parse_args()
    draw(
        start         = (args.start_x,  args.start_y),
        target_center = (args.target_x, args.target_y),
        target_size   = args.target_size,
        n_trials      = args.trials,
        seed          = args.seed,
        config        = _PROFILES[args.profile],
        save_path     = args.save,
    )
