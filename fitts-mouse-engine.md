# Fitts' Law Human Mouse Engine

A physics-accurate mouse-movement simulator.  Given a **start position**,
**target centre**, and **target width**, it returns a time-stamped waypoint
array that a driver can replay to produce convincingly human cursor motion.

---

## Core Concept

Movement time is predicted by the Shannon form of Fitts' Law:

$$MT = a + b \cdot \log_2\!\left(1 + \frac{2D}{W}\right)$$

| Symbol | Meaning | Default |
|--------|---------|---------|
| $D$ | Distance from cursor to target centre (px) | — |
| $W$ | Effective target width (px) | — |
| $a$ | MT intercept | 100 ms |
| $b$ | MT slope | 120 ms/bit |

On top of movement time, a **commit delay** (hesitation) separates *arriving* at
a target from *clicking* it.  This models deliberation: the user dwells on the
button for a variable time before their finger actually descends.

The trajectory is a cubic Bézier arc with a raised-cosine velocity profile,
followed by 0–N corrective sub-movements and a sinusoidal micro-tremor overlay.

---

## Output Format

`simulate(from, to, targetW, cfg)` returns:

```js
[
  { t: 0,    x: 120.3, y: 450.1 },
  { t: 8.3,  x: 124.7, y: 452.6 },
  // ...
  { t: 312,  x: 860.0, y: 300.5 },
]
```

- `t` — elapsed milliseconds since move start (monotonically increasing)
- `x`, `y` — cursor position in the same coordinate space as `from`/`to`

---

## Engine Source

Copy this into any browser page or Node.js context (no dependencies):

```js
function mkRng(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6D2B79F5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gauss(rng, mean, std) {
  let u; do { u = rng(); } while (u === 0);
  return mean + std * Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng());
}

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

function bezier(p0, p1, p2, p3, t) {
  const u = 1 - t;
  return p0*u*u*u + 3*p1*u*u*t + 3*p2*u*t*t + p3*t*t*t;
}

/**
 * Simulate a human mouse movement.
 *
 * @param {{ x: number, y: number }} from   - Start position (px)
 * @param {{ x: number, y: number }} to     - Target centre (px)
 * @param {number}                   targetW - Target width/height used for Fitts ID (px)
 * @param {object}                   cfg     - Physics config (see DEFAULT_CFG)
 * @param {number|null}              seed    - PRNG seed; null = random
 * @returns {{ t: number, x: number, y: number }[]}
 */
function simulate(from, to, targetW, cfg, seed = null) {
  const rng = mkRng(seed != null ? seed : (Math.random() * 0xFFFFFFFF) | 0);

  const dx = to.x - from.x;
  const dy = to.y - from.y;
  const D  = Math.hypot(dx, dy) || 1;

  // Fitts' MT
  const ID = Math.log2(1 + 2 * D / Math.max(1, targetW));
  const MT = Math.max(cfg.minMT, cfg.a + cfg.b * ID) * cfg.speed;

  // Primary arc
  const norm      = { x: -dy / D, y: dx / D };
  const overshoot = Math.abs(gauss(rng, 0, cfg.overshootSigma));
  const curveAmp  = (rng() * 2 - 1) * cfg.curvatureAmplitude * D;
  const cp1f      = 0.30 + rng() * 0.15;
  const cp2f      = 0.65 + rng() * 0.15;

  const p0 = from;
  const p3 = { x: to.x + (dx / D) * overshoot, y: to.y + (dy / D) * overshoot };
  const p1 = { x: p0.x + dx*cp1f + norm.x*curveAmp*0.7,
               y: p0.y + dy*cp1f + norm.y*curveAmp*0.7 };
  const p2 = { x: p0.x + dx*cp2f + norm.x*curveAmp*0.4,
               y: p0.y + dy*cp2f + norm.y*curveAmp*0.4 };

  const N = Math.max(24, Math.round(MT * 120 / 1000)); // ~120 Hz
  let pts = [];
  for (let i = 0; i <= N; i++) {
    const f = i / N;
    // Raised-cosine ease: smooth acceleration and deceleration
    const vel = 0.5 - 0.5 * Math.cos(Math.PI * f);
    const s   = f < 0.5 ? 2*vel*vel : 1 - Math.pow(-2*vel + 2, 2) / 2;
    pts.push({
      t: f * MT,
      x: bezier(p0.x, p1.x, p2.x, p3.x, s),
      y: bezier(p0.y, p1.y, p2.y, p3.y, s),
    });
  }

  // Sub-movement corrections (0–maxCorrections)
  const nCorr = Math.floor(rng() * (cfg.maxCorrections + 1));
  let cur = p3;
  for (let c = 0; c < nCorr; c++) {
    const reX  = to.x - cur.x, reY = to.y - cur.y;
    const frac = 0.3 + rng() * 0.3;
    const dst  = { x: cur.x + reX * frac, y: cur.y + reY * frac };
    const cMT  = MT * (0.08 + rng() * 0.12);
    const tOff = pts[pts.length - 1].t;
    const nS   = Math.max(6, Math.round(cMT * 120 / 1000));
    for (let i = 1; i <= nS; i++) {
      const s = 0.5 - 0.5 * Math.cos(Math.PI * i / nS);
      pts.push({
        t: tOff + (i / nS) * cMT,
        x: cur.x + (dst.x - cur.x) * s,
        y: cur.y + (dst.y - cur.y) * s,
      });
    }
    cur = dst;
  }

  // Micro-tremor
  const amp  = cfg.tremorAmplitude;
  const freq = 8 + rng() * 4; // 8–12 Hz hand tremor
  pts = pts.map(p => ({
    t: p.t,
    x: p.x + Math.sin(2*Math.PI*freq * p.t/1000 + rng()*6.28) * amp,
    y: p.y + Math.cos(2*Math.PI*freq * p.t/1000 + rng()*6.28) * amp,
  }));

  return pts;
}
```

---

## Configuration

```js
const DEFAULT_CFG = {
  // Fitts model
  a:    100,   // ms — MT intercept (reaction/startup cost)
  b:    120,   // ms/bit — MT slope (motor bandwidth)
  minMT: 80,   // ms — floor (very short moves still take this long)
  speed: 1.0,  // multiplier — <1 slower, >1 faster

  // Arc shape
  overshootSigma:     12,   // px std-dev of primary-arc overshoot
  curvatureAmplitude: 0.18, // fraction of D for lateral Bézier deviation

  // Corrective sub-movements
  maxCorrections: 3,   // upper bound on error-correction micro-moves

  // Hand tremor
  tremorAmplitude: 0.9, // px peak sinusoidal noise

  // Commit-click hesitation (dwell after arriving, before click fires)
  hesitationBase: 90,   // ms — baseline dwell time
  hesitationRand: 120,  // ms — triangle-distributed extra randomness
  // 8 % of clicks also add an extra 200–600 ms "am I sure?" pause
};
```

---

## Replaying the Path

### Browser (vanilla JS)

```js
async function replayMove(pts, onMove) {
  // onMove(x, y) — called for each waypoint
  let prev = 0;
  for (const pt of pts) {
    const delay = pt.t - prev;
    if (delay > 0) await new Promise(r => setTimeout(r, delay));
    onMove(pt.x, pt.y);
    prev = pt.t;
  }
}

// Example: move a custom cursor element
const cursor = document.getElementById('my-cursor');
const pts = simulate({ x: 100, y: 200 }, { x: 850, y: 430 }, 60, DEFAULT_CFG);
replayMove(pts, (x, y) => {
  cursor.style.left = x + 'px';
  cursor.style.top  = y + 'px';
});
```

### Playwright (Node.js / TypeScript)

```ts
import { Page } from 'playwright';

async function humanMove(
  page: Page,
  from: { x: number; y: number },
  to:   { x: number; y: number },
  targetW: number,
  cfg = DEFAULT_CFG,
) {
  // Inject engine once at page load (addScriptTag or addInitScript)
  const pts: { t: number; x: number; y: number }[] = await page.evaluate(
    ([f, t, w, c]) => simulate(f, t, w, c, null),
    [from, to, targetW, cfg] as const,
  );

  let prev = 0;
  for (const pt of pts) {
    const delay = pt.t - prev;
    if (delay > 0) await page.waitForTimeout(delay);
    await page.mouse.move(pt.x, pt.y);
    prev = pt.t;
  }
}

// Usage
const btnBox = await page.locator('#submit').boundingBox();
const target = {
  cx: btnBox.x + btnBox.width  / 2,
  cy: btnBox.y + btnBox.height / 2,
  w:  Math.min(btnBox.width, btnBox.height) * 0.75,
};
await humanMove(page, cursor, { x: target.cx, y: target.cy }, target.w);
await page.mouse.click(target.cx, target.cy, { delay: 40 + Math.random() * 60 });
```

### Python (Playwright)

```python
import asyncio, json, random, time
from playwright.async_api import async_playwright

ENGINE_JS = open('fitts_mouse_engine.js').read()  # the simulate() block above

async def human_move(page, from_pos, to_pos, target_w, cfg):
    pts = await page.evaluate(
        f"""([f, t, w, c]) => simulate(f, t, w, c, null)""",
        [from_pos, to_pos, target_w, cfg]
    )
    prev = 0
    for pt in pts:
        delay = (pt['t'] - prev) / 1000
        if delay > 0:
            await asyncio.sleep(delay)
        await page.mouse.move(pt['x'], pt['y'])
        prev = pt['t']
```

---

## Commit-Click Hesitation

The time between the cursor **stopping on a target** and the **click firing** is
sampled independently of movement time.  Use this to model cautious users,
confirmation dialogs, or high-stakes buttons.

```js
/**
 * Sample the dwell delay before a click is committed.
 *
 * @param {{ hesitationBase: number, hesitationRand: number }} cfg
 * @returns {number}  milliseconds to wait after arriving before clicking
 */
function hesitateMs(cfg) {
  // Triangle distribution on [0, rand] — peak near low end
  const jitter = (Math.random() + Math.random()) * cfg.hesitationRand / 2;
  // 8 % chance of an extra deliberation pause (+200–600 ms)
  const doubt  = Math.random() < 0.08 ? 200 + Math.random() * 400 : 0;
  return cfg.hesitationBase + jitter + doubt;
}
```

**Typical values:**

| Scenario | `hesitationBase` | `hesitationRand` |
|---|---|---|
| Impatient / automated feel | 0–30 ms | 20 ms |
| Normal human | 80–120 ms | 100–150 ms |
| Cautious / re-reading | 200–350 ms | 200–400 ms |
| Alarming / scary button | 300–600 ms | 400–600 ms |

To replay correctly, call `hesitateMs()` **after** the path finishes, sleep for
that duration (cursor stays still), then fire the click event.

```js
// Correct replay order:
await replayMove(pts, onMove);       // 1. cursor travels to target
await sleep(hesitateMs(cfg));        // 2. cursor dwells on target
await click(aimX, aimY);             // 3. click fires
await sleep(pauseMs(state, ...));    // 4. inter-move reading pause
```

---

## Aim-Point Randomisation

Real users don't always land on the exact centre.  Apply scatter and an
occasional miss before calling `simulate`:

```js
/**
 * Randomise the aim point within (or near the edge of) a target.
 *
 * @param {{ cx, cy, rw, rh }} btn - Target centre and half-extents (px)
 * @param {{ scatter, missRate }} cfg
 * @returns {{ x, y }}
 */
function aimPoint(btn, cfg) {
  if (Math.random() < cfg.missRate) {
    // Miss: land just past one horizontal edge
    const side = Math.random() < 0.5 ? -1 : 1;
    return {
      x: btn.cx + side * (btn.rw + 6 + Math.random() * 14),
      y: btn.cy + (Math.random() * 2 - 1) * btn.rh * 0.8,
    };
  }
  return {
    x: btn.cx + (Math.random() * 2 - 1) * btn.rw * cfg.scatter,
    y: btn.cy + (Math.random() * 2 - 1) * btn.rh * cfg.scatter,
  };
}

// Suggested defaults
// scatter:  0.40  (fraction of half-width, so ±40 % of radius)
// missRate: 0.07  (7 % of moves land outside the button)
```

---

## Algorithm Summary

| Stage | Details |
|---|---|
| **MT prediction** | Shannon Fitts' Law; floored at `minMT`; scaled by `speed` |
| **Primary arc** | Cubic Bézier; control points at 30–45 % and 65–80 % of D; lateral deviation ±18 % of D |
| **Velocity profile** | Raised-cosine (ease-in / ease-out) mapped onto Bézier parameter |
| **Overshoot** | Half-normal sample beyond target; cursor then corrects back |
| **Sub-movements** | 0–`maxCorrections`; each corrects 30–60 % of residual error; duration 8–20 % of primary MT |
| **Tremor** | Sinusoidal 8–12 Hz, ≈0.9 px amplitude, independent X/Y phase |
| **Sampling rate** | ≈120 Hz (one sample per ~8 ms); fewer samples for very short moves |
| **Commit hesitation** | Triangle-distributed dwell after arrival; baseline + random jitter + 8 % doubt pause |
