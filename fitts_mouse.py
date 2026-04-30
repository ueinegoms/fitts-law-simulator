#!/usr/bin/env python3
"""
fitts_mouse.py
==============
Human-like Mouse Movement Simulator — Fitts' Law
-------------------------------------------------

Abstract
--------
Generates pixel-accurate, temporally-realistic mouse trajectories that mimic
human aimed movements.  The model draws from four decades of motor-control
research:

1. **Fitts' Law timing** (Fitts 1954)
   Movement time scales logarithmically with distance / target size:
     MT = a + b · log₂(1 + 2D/W)
   This ensures large/distant targets take appropriately longer to acquire.

2. **Woodworth's sub-movement model** (Woodworth 1899)
   Aimed movements consist of a fast primary "ballistic" swing followed by
   one or more shorter corrective sub-movements that home in on the target.

3. **Raised-cosine velocity profile**
   Each sub-movement has a bell-shaped speed curve (slow → fast → slow),
   matching the symmetric velocity histograms observed in human elbow-wrist
   movements (Flash & Hogan 1985, minimum-jerk trajectory).

4. **Cubic Bézier splines**
   Paths are never straight lines.  Two interior control points are offset
   perpendicularly from the chord, creating a smooth single-arc curve for
   each sub-movement segment.

5. **Sinusoidal micro-tremor**
   Overlaid lateral tremor (oscillating ~8-10 Hz, amplitude ~1-4 px) models
   physiological motor noise.  Amplitude decays to zero as the cursor nears
   the target endpoint.

6. **Overshoot / undershoot**
   ~60 % of primary sub-movements overshoot the target; the rest undershoot.
   Both are drawn from a half-normal distribution and corrected by subsequent
   sub-movements.

7. **Landing dispersion**
   The final resting position is sampled from a 2-D isotropic Gaussian
   centred on the target — the cursor does not always land exactly on centre.

-----------------------------------------------------------------------
Quick-start (standalone)
-----------------------------------------------------------------------

    from fitts_mouse import FittsMouseSimulator

    sim = FittsMouseSimulator()
    path = sim.move_to(
        start=(100, 500),          # current cursor position in pixels
        target_center=(860, 320),  # centre of the UI element
        target_size=48,            # effective target width (px) — use
                                   # min(box.width, box.height) for UI elements
    )

    for pt in path:
        # pt.x, pt.y  — pixel coordinates
        # pt.t        — elapsed seconds since start of movement
        # pt.velocity — instantaneous speed in px/s
        # pt.phase    — 'primary' | 'correction' | 'landing'
        print(f"({pt.x:6.1f}, {pt.y:6.1f})  t={pt.t:.4f}s  v={pt.velocity:5.0f}px/s  [{pt.phase}]")

-----------------------------------------------------------------------
Playwright / Stealth-RPA recipe
-----------------------------------------------------------------------

    from playwright.sync_api import sync_playwright
    from fitts_mouse import FittsMouseSimulator
    import time

    sim = FittsMouseSimulator()
    cursor_x, cursor_y = 0.0, 0.0       # track position across moves

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=False)
        page    = browser.new_page(viewport={"width": 1280, "height": 720})
        page.goto("https://example.com")

        # --- resolve element bounding box ---
        btn = page.locator("button#submit")
        box = btn.bounding_box()
        cx  = box["x"] + box["width"]  / 2
        cy  = box["y"] + box["height"] / 2
        w   = min(box["width"], box["height"])   # effective target width

        # --- replay the simulated path ---
        path   = sim.move_to((cursor_x, cursor_y), (cx, cy), w)
        prev_t = 0.0
        for pt in path:
            page.mouse.move(pt.x, pt.y)
            delta = pt.t - prev_t
            if delta > 0.001:
                time.sleep(delta)       # honour real-time pacing
            prev_t = pt.t

        # --- click at the actual landing position (not necessarily centre) ---
        page.mouse.click(path[-1].x, path[-1].y)
        cursor_x, cursor_y = path[-1].x, path[-1].y

-----------------------------------------------------------------------
Abstraction guide
-----------------------------------------------------------------------
To adapt this module for a different project:

  • **Change defaults only** — pass a custom FittsConfig with altered
    ``fitts_a``, ``fitts_b``, ``overshoot_probability``, etc.

  • **User profiles** — create one FittsConfig per persona
    (e.g. FastGamer, CasualUser, ElderlyUser) and pass the appropriate
    config to FittsMouseSimulator.

  • **Coordinate systems** — all coordinates are plain floats; the
    simulator has no concept of screen size.  Clip or wrap coordinates
    externally if the target environment requires it.

  • **Output granularity** — lower ``steps_per_second`` (e.g. 60) for
    faster replay or higher (e.g. 240) for smoother animation.

  • **Reproducibility** — pass ``seed=N`` to FittsMouseSimulator for
    deterministic output (useful for automated tests / screenshots).

Dependencies
------------
Pure Python 3.8+.  No third-party libraries required.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import List, NamedTuple, Optional, Tuple


# ---------------------------------------------------------------------------
# Public data types
# ---------------------------------------------------------------------------

class MousePoint(NamedTuple):
    """
    A single sampled point on the simulated mouse path.

    Attributes
    ----------
    x : float
        Horizontal screen coordinate in pixels.
        Fractional values are intentional — the caller may round as needed.
    y : float
        Vertical screen coordinate in pixels (y increases downward in most
        screen coordinate systems).
    t : float
        Elapsed time from the start of the movement in **seconds**.
        ``t[0] == 0.0`` and values increase monotonically.
    velocity : float
        Instantaneous cursor speed at this sample in **pixels per second**.
        Computed as Euclidean distance divided by the inter-sample interval.
        The very first sample always has ``velocity == 0.0``.
    phase : str
        Human-readable label for the current movement phase:

        ``'primary'``     — fast ballistic swing toward the target.
        ``'correction'``  — slower corrective sub-movement after overshoot
                            or undershoot.
        ``'landing'``     — final micro-adjustment to the resting position.
    """
    x: float
    y: float
    t: float
    velocity: float
    phase: str


@dataclass
class FittsConfig:
    """
    Behavioural tuning parameters for :class:`FittsMouseSimulator`.

    All distances are in **pixels**; all times are in **seconds**.

    The defaults represent an average desktop user on a 1920×1080 display
    at approximately 800 CPI with moderate mouse acceleration disabled.

    Parameter groups
    ----------------

    **Fitts' Law timing** (``fitts_a``, ``fitts_b``)
        MT = fitts_a + fitts_b · log₂(1 + 2·D/W)
        Increase ``fitts_a`` to model higher reaction time (e.g., distracted
        user).  Increase ``fitts_b`` to model lower motor precision (e.g.,
        impaired dexterity).

    **Velocity noise** (``velocity_noise_amplitude``, ``velocity_noise_frequency``)
        Sinusoidal lateral micro-tremor applied on top of the smooth path.
        Amplitude decays to zero as the cursor reaches the endpoint.
        ``velocity_noise_amplitude=0`` produces a perfectly smooth curve.

    **Path curvature** (``curvature_std``, ``max_curvature_ratio``)
        Controls how much the Bézier path bows away from a straight line.
        ``curvature_std`` is the standard deviation of the perpendicular
        offset expressed as a fraction of the segment length.
        ``max_curvature_ratio`` is a hard clip.

    **Overshoot / undershoot**
        ``overshoot_probability`` — P(overshoot > 0) in the primary swing.
        ``overshoot_mean``        — expected |overshoot| / target_size.
        ``overshoot_std``         — standard deviation of the same ratio.

    **Sub-movements**
        ``num_corrections_min / max`` — number of corrective pulses after
        the primary swing.
        ``correction_decay`` — fraction of remaining positional error
        eliminated per correction (0 = no progress, 1 = correct instantly).

    **Landing dispersion** (``landing_sigma_ratio``)
        sigma = target_size / 2 · landing_sigma_ratio.
        Increase to simulate a less accurate user.

    **Sampling** (``steps_per_second``, ``timing_jitter``)
        ``steps_per_second`` — output resolution in Hz.  Match to the target
        platform's mouse-event rate (60–120 Hz is typical).
        ``timing_jitter`` — ± fractional variation on total movement time.
    """

    # --- Fitts' Law timing (seconds) ---
    fitts_a: float = 0.25    # baseline initiation / reaction time
    fitts_b: float = 0.10    # per-bit motor-control overhead

    # --- Sinusoidal lateral micro-tremor ---
    velocity_noise_amplitude: float = 0.20  # scale factor; 0 → perfectly smooth
    velocity_noise_frequency: float = 9.0   # oscillation rate in Hz

    # --- Bézier path curvature ---
    curvature_std: float       = 0.07   # σ of perpendicular offset / segment_len
    max_curvature_ratio: float = 0.22   # hard clip as fraction of segment_len

    # --- Overshoot / undershoot ---
    overshoot_probability: float = 0.62  # P(overshoot) vs P(undershoot)
    overshoot_mean: float        = 0.18  # expected |overshoot| / target_size
    overshoot_std: float         = 0.22  # σ of the same ratio

    # --- Corrective sub-movements ---
    num_corrections_min: int  = 1    # lower bound on corrective pulses
    num_corrections_max: int  = 3    # upper bound on corrective pulses
    correction_decay: float   = 0.50 # fraction of error closed per correction

    # --- Landing dispersion ---
    landing_sigma_ratio: float = 0.18  # sigma / (target_size / 2)

    # --- Sampling ---
    steps_per_second: float = 120.0  # output sample rate in Hz
    timing_jitter: float    = 0.08   # ± fraction of total movement time


# Convenience presets — pass one of these to FittsMouseSimulator

#: Fast, precise typist / power user.
CONFIG_FAST = FittsConfig(
    fitts_a=0.15, fitts_b=0.07,
    overshoot_probability=0.45,
    velocity_noise_amplitude=0.12,
    num_corrections_max=2,
    landing_sigma_ratio=0.10,
)

#: Average casual desktop user (default).
CONFIG_AVERAGE = FittsConfig()

#: Slower, less precise user (elderly, tremor, or low-DPI mouse).
CONFIG_CAUTIOUS = FittsConfig(
    fitts_a=0.42, fitts_b=0.15,
    overshoot_probability=0.72,
    velocity_noise_amplitude=0.35,
    num_corrections_min=2,
    num_corrections_max=4,
    correction_decay=0.42,
    landing_sigma_ratio=0.28,
)


# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------

class FittsMouseSimulator:
    """
    Generates a human-like mouse trajectory from a source point to a target.

    Usage
    -----
    Instantiate once, then call :meth:`move_to` for each desired movement.
    The simulator is stateless between calls (no internal cursor tracking);
    the caller is responsible for passing the current cursor position.

    Parameters
    ----------
    config : FittsConfig, optional
        Behavioural profile.  Defaults to :data:`CONFIG_AVERAGE`.
    seed : int, optional
        Random seed.  Pass an integer for reproducible output.

    Example
    -------
    ::

        sim  = FittsMouseSimulator(seed=7)
        path = sim.move_to((50, 300), (900, 450), target_size=60)
        print(path[-1])   # final resting position
    """

    def __init__(
        self,
        config: Optional[FittsConfig] = None,
        seed: Optional[int] = None,
    ) -> None:
        self.config = config or FittsConfig()
        self._rng   = random.Random(seed)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def move_to(
        self,
        start: Tuple[float, float],
        target_center: Tuple[float, float],
        target_size: float,
    ) -> List[MousePoint]:
        """
        Simulate a single aimed mouse movement from *start* to *target_center*.

        Parameters
        ----------
        start : (float, float)
            Current cursor position (x, y) in pixels.
        target_center : (float, float)
            Centre of the target element (x, y) in pixels.
        target_size : float
            Effective target width *W* in pixels.  For rectangular UI
            elements use ``min(box.width, box.height)``.  For circular
            targets use the diameter.

        Returns
        -------
        list of MousePoint
            Chronologically ordered cursor samples.

            * ``path[0]`` — first sample, co-located with *start*, t=0.
            * ``path[-1]`` — final resting position (within the target).
            * ``pt.t`` — seconds elapsed since the movement began.

        Notes
        -----
        The returned timestamps are *relative* to the movement start.
        To replay in real time, sleep ``pt.t - prev_pt.t`` seconds between
        consecutive mouse-move events (see module docstring for recipe).
        """
        cfg = self.config
        rng = self._rng

        sx, sy = float(start[0]), float(start[1])
        tx, ty = float(target_center[0]), float(target_center[1])

        # Straight-line distance between start and target centre.
        distance = math.hypot(tx - sx, ty - sy)

        # Edge case — already at target; return a single stationary point.
        if distance < 1.0:
            return [MousePoint(sx, sy, 0.0, 0.0, "landing")]

        # 1. Fitts' Law movement time ± random jitter.
        mt = self._fitts_time(distance, target_size)
        mt *= 1.0 + rng.uniform(-cfg.timing_jitter, cfg.timing_jitter)
        mt  = max(mt, 0.06)   # floor at 60 ms to keep sampling tractable

        # 2. Final resting position (Gaussian-dispersed within target).
        landing = self._sample_landing(tx, ty, target_size)

        # 3. Plan waypoints: start → primary_end → corrections → landing.
        waypoints = self._plan_waypoints(sx, sy, landing, target_size)

        # 4. Allocate time across segments (primary gets the lion's share).
        n_segs        = len(waypoints) - 1
        segment_times = self._distribute_time(mt, n_segs)

        # 5. Assign phase labels.
        #    Single-segment degenerate case → everything is 'landing'.
        if n_segs == 1:
            phase_labels = ["landing"]
        else:
            phase_labels = (
                ["primary"]
                + ["correction"] * max(0, n_segs - 2)
                + ["landing"]
            )

        # 6. Generate Bézier-sampled, velocity-shaped, tremor-annotated points.
        points: List[MousePoint] = []
        time_cursor = 0.0
        prev_x, prev_y = sx, sy

        for seg_idx in range(n_segs):
            p_start   = waypoints[seg_idx]
            p_end     = waypoints[seg_idx + 1]
            seg_t     = segment_times[seg_idx]
            phase     = phase_labels[seg_idx]

            seg_pts = self._generate_segment(
                p_start, p_end, seg_t, time_cursor, phase, prev_x, prev_y
            )
            points.extend(seg_pts)

            if seg_pts:
                last    = seg_pts[-1]
                prev_x, prev_y = last.x, last.y
                # Advance time cursor past this segment's last sample.
                time_cursor = last.t + (1.0 / cfg.steps_per_second)

        # 7. Guarantee the final point lands exactly at the landing position.
        if points:
            last = points[-1]
            err  = math.hypot(last.x - landing[0], last.y - landing[1])
            if err > 1.0:
                dt   = 1.0 / cfg.steps_per_second
                vel  = err / dt
                points.append(
                    MousePoint(landing[0], landing[1], last.t + dt, vel, "landing")
                )
        else:
            points = [MousePoint(landing[0], landing[1], 0.0, 0.0, "landing")]

        return points

    # ------------------------------------------------------------------
    # Private — timing
    # ------------------------------------------------------------------

    def _fitts_time(self, distance: float, target_size: float) -> float:
        """
        Compute predicted movement time via Fitts' Law (ISO 9241-411 form).

        The index of difficulty is defined as::

            ID = log₂(1 + 2·D / W)

        which avoids negative IDs for very short movements (unlike the
        original ``log₂(2D/W)`` form).

        Parameters
        ----------
        distance : float
            Straight-line Euclidean distance *D* in pixels.
        target_size : float
            Effective target width *W* in pixels.

        Returns
        -------
        float
            Estimated movement time in seconds.
        """
        cfg = self.config
        w   = max(target_size, 1.0)          # guard against zero-sized targets
        id_bits = math.log2(1.0 + 2.0 * distance / w)
        return cfg.fitts_a + cfg.fitts_b * id_bits

    # ------------------------------------------------------------------
    # Private — landing dispersion
    # ------------------------------------------------------------------

    def _sample_landing(
        self, cx: float, cy: float, target_size: float
    ) -> Tuple[float, float]:
        """
        Draw a final resting position from a 2-D isotropic Gaussian.

        Human aimed movements do not terminate exactly at the target centre.
        The spatial scatter follows a Gaussian whose standard deviation is
        proportional to the target's effective width (Fitts 1954, Eq. 4).

        Parameters
        ----------
        cx, cy : float
            Target centre coordinates in pixels.
        target_size : float
            Effective target width *W* in pixels.

        Returns
        -------
        (float, float)
            Landing (x, y) position.  May lie slightly outside the target
            boundary — callers may clamp if required.
        """
        cfg   = self.config
        sigma = (target_size / 2.0) * cfg.landing_sigma_ratio
        lx    = self._rng.gauss(cx, sigma)
        ly    = self._rng.gauss(cy, sigma)
        return (lx, ly)

    # ------------------------------------------------------------------
    # Private — waypoint planning
    # ------------------------------------------------------------------

    def _plan_waypoints(
        self,
        sx: float,
        sy: float,
        landing: Tuple[float, float],
        target_size: float,
    ) -> List[Tuple[float, float]]:
        """
        Plan the full sequence of intermediate waypoints for the movement.

        Structure
        ---------
        ``[start, primary_end, correction_1, ..., correction_n, landing]``

        Primary sub-movement
        ~~~~~~~~~~~~~~~~~~~~
        The primary endpoint lies along the direction ``(landing − start)``
        at a distance that may *overshoot* (fraction > 1.0) or *undershoot*
        (fraction < 1.0) the landing position.  Magnitude is drawn from a
        half-normal distribution scaled by ``target_size``.  A perpendicular
        (lateral) offset is also applied to ensure the primary sweep is not
        co-linear with the correction sweeps that follow.

        Corrective sub-movements
        ~~~~~~~~~~~~~~~~~~~~~~~~
        Each correction starts where the previous one ended and advances
        ``correction_decay`` of the remaining positional error toward the
        landing position, with a small diminishing lateral noise component.

        Parameters
        ----------
        sx, sy : float
            Movement start position.
        landing : (float, float)
            Final target resting position (output of :meth:`_sample_landing`).
        target_size : float
            Effective target width in pixels (controls overshoot scale).

        Returns
        -------
        list of (float, float)
            Ordered waypoints including *start* and *landing* as first / last
            elements.
        """
        cfg = self.config
        rng = self._rng

        lx, ly = landing
        dx, dy = lx - sx, ly - sy
        dist   = math.hypot(dx, dy)

        # ── Unit vectors along and perpendicular to the primary direction ──
        ux,  uy  =  dx / dist,  dy / dist   # unit vector toward target
        px,  py  = -uy,  ux                  # 90° counter-clockwise perpendicular

        # ── Primary endpoint ──────────────────────────────────────────────
        # Overshoot magnitude (pixels) drawn from a half-normal.
        overshoot_px = abs(
            rng.gauss(
                cfg.overshoot_mean * target_size,
                cfg.overshoot_std  * target_size,
            )
        )

        if rng.random() < cfg.overshoot_probability:
            # Overshoot: cursor travels *past* the landing point.
            primary_frac = 1.0 + overshoot_px / max(dist, 1.0)
        else:
            # Undershoot: cursor stops *short* of landing.
            primary_frac = 1.0 - overshoot_px / max(dist, 1.0)
            primary_frac = max(0.15, primary_frac)   # must make at least 15% progress

        # Lateral (perpendicular) offset for the primary endpoint.
        lat_std  = dist * cfg.curvature_std
        lat_clip = dist * cfg.max_curvature_ratio
        lat1     = _clamp(rng.gauss(0.0, lat_std), -lat_clip, lat_clip)

        primary_x = sx + ux * dist * primary_frac + px * lat1
        primary_y = sy + uy * dist * primary_frac + py * lat1

        waypoints: List[Tuple[float, float]] = [(sx, sy), (primary_x, primary_y)]

        # ── Corrective sub-movements ──────────────────────────────────────
        n_corr  = rng.randint(cfg.num_corrections_min, cfg.num_corrections_max)
        current = (primary_x, primary_y)

        for i in range(n_corr):
            ex  = lx - current[0]
            ey  = ly - current[1]
            err = math.hypot(ex, ey)

            if err < 0.5:
                break   # already on target; no further correction needed

            # Fraction of remaining error to close in this correction.
            # Slight randomness prevents perfectly uniform convergence.
            frac = rng.uniform(cfg.correction_decay * 0.70,
                               cfg.correction_decay * 1.30)

            # Perpendicular direction at this step (re-computed per correction).
            epx = -ey / max(err, 1.0)
            epy =  ex / max(err, 1.0)

            # Lateral noise decays exponentially with each successive correction.
            lat_noise_sigma = lat_std * (0.30 ** (i + 1))
            lat_noise       = rng.gauss(0.0, lat_noise_sigma)

            nx = current[0] + ex * frac + epx * lat_noise
            ny = current[1] + ey * frac + epy * lat_noise
            waypoints.append((nx, ny))
            current = (nx, ny)

        waypoints.append(landing)
        return waypoints

    # ------------------------------------------------------------------
    # Private — time distribution
    # ------------------------------------------------------------------

    def _distribute_time(self, total_time: float, n_segments: int) -> List[float]:
        """
        Apportion *total_time* across *n_segments* using geometric decay.

        The primary segment (index 0) receives the majority of the time.
        Each subsequent segment receives a smaller share, reflecting the
        observation that corrective sub-movements are brief compared to
        the primary swing.

        Time distribution weights::

            w[0] = 1.5,  w[i] = 0.45^i   (i > 0)

        These are normalised so they sum to *total_time*.

        Parameters
        ----------
        total_time : float
            Total movement duration MT in seconds.
        n_segments : int
            Number of segments; must be ≥ 1.

        Returns
        -------
        list of float
            Per-segment durations.  Sum ≈ ``total_time``.
        """
        if n_segments == 1:
            return [total_time]

        decay   = 0.45
        weights = [decay ** i for i in range(n_segments)]
        weights[0] *= 1.5   # amplify the primary segment's weight

        w_sum  = sum(weights)
        return [total_time * w / w_sum for w in weights]

    # ------------------------------------------------------------------
    # Private — segment generation
    # ------------------------------------------------------------------

    def _generate_segment(
        self,
        p_start: Tuple[float, float],
        p_end: Tuple[float, float],
        seg_time: float,
        time_offset: float,
        phase: str,
        prev_x: float,
        prev_y: float,
    ) -> List[MousePoint]:
        """
        Generate :class:`MousePoint` samples for one Bézier sub-movement.

        Algorithm overview
        ------------------

        **Step 1 — Cubic Bézier geometry**
            A cubic Bézier is constructed from P0 (= *p_start*) to
            P3 (= *p_end*) with two interior control points:

            * P1 at 30 % along the chord + random perpendicular offset ``lat1``
            * P2 at 70 % along the chord + correlated offset ``lat2``

            The correlation between lat1 and lat2 ensures the curve bows
            consistently to *one* side rather than forming an S-shape.

        **Step 2 — Raised-cosine arc-length parameterisation**
            Normalised time τ ∈ [0, 1] is mapped to Bézier parameter u via
            the raised-cosine CDF::

                u(τ) = τ − sin(2π·τ) / (2π)

            This creates a bell-shaped speed profile:
            ``du/dτ = 1 − cos(2π·τ) = 2·sin²(π·τ)``
            — zero at both endpoints, maximum at τ = 0.5.

        **Step 3 — Lateral micro-tremor**
            At each sample an oscillating perpendicular displacement is added::

                Δx = A·sin(2π·fₓ·t + φₓ) · √(1 − τ)
                Δy = A·cos(2π·fᵧ·t + φᵧ) · √(1 − τ)

            The ``√(1 − τ)`` envelope ensures tremor is maximal at the start
            of each sub-movement and vanishes exactly at the endpoint.

            Independent phase offsets (φₓ, φᵧ) and slightly different
            (x, y) frequencies make the wobble look organic rather than
            diagonal.

        **Step 4 — Arc-length noise (speed jitter)**
            A small perturbation is applied to the u parameter::

                u_jitter = η·sin(2π·f_along·t + φ_along) · τ·(1−τ)

            The τ·(1−τ) factor forces u to remain 0 at t=0 and 1 at t=1,
            preserving exact start/end positions while creating natural
            fluctuations in mid-movement speed.

        **Step 5 — Numerical velocity**
            Instantaneous speed is computed as Euclidean distance to the
            previous sample divided by the inter-sample interval Δt.

        Parameters
        ----------
        p_start, p_end : (float, float)
            Endpoints of this segment.
        seg_time : float
            Duration assigned to this segment in seconds.
        time_offset : float
            Absolute elapsed time at the beginning of this segment (seconds).
        phase : str
            Movement phase label for all samples in this segment.
        prev_x, prev_y : float
            Last known cursor position before this segment (used to compute
            the initial velocity at the segment boundary).

        Returns
        -------
        list of MousePoint
            Sampled points, including both endpoints.
        """
        cfg = self.config
        rng = self._rng

        x0, y0 = p_start
        x3, y3 = p_end
        dx, dy  = x3 - x0, y3 - y0
        seg_dist = math.hypot(dx, dy)

        # Degenerate segment — no meaningful movement.
        if seg_dist < 0.5 or seg_time < 1e-5:
            t0  = time_offset
            vel = math.hypot(x0 - prev_x, y0 - prev_y) / max(seg_time, 1e-6)
            return [
                MousePoint(x0, y0, t0,  vel, phase),
                MousePoint(x3, y3, t0,  0.0, phase),
            ]

        # ── Bézier control points ─────────────────────────────────────────
        ux, uy   = dx / seg_dist,  dy / seg_dist   # unit along-segment vector
        perp_x   = -uy
        perp_y   =  ux                              # perpendicular unit vector

        # Both control points use correlated offsets → single bow direction.
        lat_scale  = seg_dist * cfg.curvature_std
        lat_clip   = seg_dist * cfg.max_curvature_ratio
        lat1       = _clamp(rng.gauss(0.0, lat_scale), -lat_clip, lat_clip)
        # P2's offset is lat1 plus a small independent perturbation.
        lat2       = _clamp(lat1 + rng.gauss(0.0, lat_scale * 0.35),
                            -lat_clip, lat_clip)

        cp1x = x0 + 0.30 * dx + perp_x * lat1
        cp1y = y0 + 0.30 * dy + perp_y * lat1
        cp2x = x0 + 0.70 * dx + perp_x * lat2
        cp2y = y0 + 0.70 * dy + perp_y * lat2

        # ── Sampling parameters ───────────────────────────────────────────
        n_steps = max(3, round(cfg.steps_per_second * seg_time))
        dt      = seg_time / n_steps

        # Tremor amplitude (pixels) — independent of distance; scales with config.
        tremor_amp = cfg.velocity_noise_amplitude * 4.5

        # Independent random phases for x/y tremor and along-path speed jitter.
        phi_x     = rng.uniform(0.0, 2.0 * math.pi)
        phi_y     = rng.uniform(0.0, 2.0 * math.pi)
        phi_along = rng.uniform(0.0, 2.0 * math.pi)

        # Along-path speed-jitter parameters.
        f_along         = cfg.velocity_noise_frequency * rng.uniform(0.6, 1.4)
        speed_jitter_amp = 0.06 * cfg.velocity_noise_amplitude  # subtle u-perturbation

        # Slightly different x/y tremor frequencies → non-diagonal wobble.
        fx = cfg.velocity_noise_frequency
        fy = cfg.velocity_noise_frequency * rng.uniform(0.80, 1.20)

        # ── Sample generation ─────────────────────────────────────────────
        points: List[MousePoint] = []
        last_x, last_y = prev_x, prev_y

        for i in range(n_steps + 1):
            tau = i / n_steps   # normalised time ∈ [0, 1]

            # ─── Raised-cosine CDF → arc-length parameter ─────────────────
            #   u(τ) = τ − sin(2πτ) / (2π)
            #   This maps [0,1] → [0,1] with a zero-derivative at both ends.
            u_base = tau - math.sin(2.0 * math.pi * tau) / (2.0 * math.pi)

            # Along-path speed jitter (leaves endpoints unchanged).
            # τ·(1−τ) is zero at τ=0 and τ=1 → exact start/end positions.
            t_abs   = time_offset + tau * seg_time
            u_delta = (
                speed_jitter_amp
                * math.sin(2.0 * math.pi * f_along * t_abs + phi_along)
                * tau * (1.0 - tau)
                * 4.0   # scale so peak effect ≈ speed_jitter_amp at τ=0.5
            )
            u = _clamp(u_base + u_delta, 0.0, 1.0)

            # ─── Cubic Bézier evaluation ──────────────────────────────────
            bx, by = _cubic_bezier((x0, y0), (cp1x, cp1y),
                                   (cp2x, cp2y), (x3, y3), u)

            # ─── Lateral micro-tremor ──────────────────────────────────────
            #   Amplitude envelope: √(1−τ) ensures tremor vanishes at endpoint.
            tremor_env = math.sqrt(max(0.0, 1.0 - tau))
            tx_ = tremor_amp * math.sin(2.0 * math.pi * fx * t_abs + phi_x) * tremor_env
            ty_ = tremor_amp * math.cos(2.0 * math.pi * fy * t_abs + phi_y) * tremor_env
            bx += tx_
            by += ty_

            # ─── Numerical velocity ────────────────────────────────────────
            if i == 0:
                vel = 0.0
            else:
                vel = math.hypot(bx - last_x, by - last_y) / dt

            points.append(MousePoint(bx, by, t_abs, vel, phase))
            last_x, last_y = bx, by

        return points


# ---------------------------------------------------------------------------
# Module-level helpers (pure functions, not methods)
# ---------------------------------------------------------------------------

def _clamp(value: float, lo: float, hi: float) -> float:
    """Return *value* clamped to [*lo*, *hi*]."""
    return max(lo, min(hi, value))


def _cubic_bezier(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    p3: Tuple[float, float],
    t: float,
) -> Tuple[float, float]:
    """
    Evaluate a cubic Bézier curve at parameter *t* ∈ [0, 1].

    Formula
    -------
    B(t) = (1−t)³·P0 + 3(1−t)²t·P1 + 3(1−t)t²·P2 + t³·P3

    Parameters
    ----------
    p0, p1, p2, p3 : (float, float)
        Control points.  P0 = start, P3 = end; P1 and P2 shape the curve.
    t : float
        Curve parameter in [0, 1].  At t=0 the result is P0; at t=1 it is P3.

    Returns
    -------
    (float, float)
        Interpolated (x, y) position on the curve.

    Notes
    -----
    Because the Bézier parameter is *not* arc-length, equal steps in *t* do
    not produce equal distances along the curve.  The :meth:`_generate_segment`
    method compensates for this via the raised-cosine re-parameterisation,
    which effectively approximates uniform arc-length traversal for the
    near-straight curves produced by this simulator's control-point geometry.
    """
    mt  = 1.0 - t
    mt2 = mt  * mt
    mt3 = mt2 * mt
    t2  = t   * t
    t3  = t2  * t

    x = mt3 * p0[0] + 3.0 * mt2 * t * p1[0] + 3.0 * mt * t2 * p2[0] + t3 * p3[0]
    y = mt3 * p0[1] + 3.0 * mt2 * t * p1[1] + 3.0 * mt * t2 * p2[1] + t3 * p3[1]
    return x, y


# ---------------------------------------------------------------------------
# Smoke-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("── fitts_mouse.py smoke test ──")
    sim  = FittsMouseSimulator(seed=42)
    path = sim.move_to(
        start=(100, 500),
        target_center=(900, 300),
        target_size=50,
    )
    last   = path[-1]
    peak_v = max(p.velocity for p in path)
    phases = sorted({p.phase for p in path})
    err    = math.hypot(last.x - 900, last.y - 300)

    print(f"  Samples      : {len(path)}")
    print(f"  Total time   : {last.t:.3f} s")
    print(f"  Peak speed   : {peak_v:.0f} px/s")
    print(f"  Phases       : {phases}")
    print(f"  Landing error: {err:.1f} px from target centre")
    print(f"  Final pos    : ({last.x:.1f}, {last.y:.1f})")
