"""Automation curves: shapes, organic movement and structure-aware lanes.

All curves are lists of (beat, value) with values normalized to 0..1 over the
target parameter's range. `simplify()` drops points a straight line already
explains, so a long curve becomes a handful of AUTOMATE points.

"Organic" here means the sound is never static (PROJECT_SPEC.md section 1):
slow sines of incommensurate periods plus smoothed noise, so the movement
does not repeat bar after bar, scaled to stay inside a musical range.
"""

import math
import random

BEATS_PER_BAR = 4


def clamp(v, lo=0.0, hi=1.0):
    return max(lo, min(hi, v))


def sample(fn, beats: float, resolution: float = 0.5):
    """Evaluate fn(beat) every `resolution` beats from 0 to `beats` (inclusive)."""
    n = int(round(beats / resolution))
    return [(i * resolution, clamp(fn(i * resolution))) for i in range(n + 1)]


def ramp(start: float, end: float, t0: float, t1: float, curve: float = 1.0):
    """fn for a ramp from `start` at t0 to `end` at t1; curve > 1 starts slow (exponential feel)."""
    def fn(t):
        if t <= t0:
            return start
        if t >= t1:
            return end
        x = ((t - t0) / (t1 - t0)) ** curve
        return start + (end - start) * x
    return fn


def lfo(center: float, depth: float, period_beats: float, phase: float = 0.0, shape: str = "sine"):
    def fn(t):
        x = (t / period_beats + phase) % 1.0
        if shape == "sine":
            w = math.sin(2 * math.pi * x)
        elif shape == "triangle":
            w = 4 * abs(x - 0.5) - 1
        elif shape == "saw":
            w = 2 * x - 1
        else:
            raise ValueError(f"unknown LFO shape {shape!r}")
        return center + depth * w
    return fn


def smooth_noise(seed: int, period_beats: float):
    """Value noise in -1..1 with cosine interpolation between random knots."""
    rng = random.Random(seed)
    knots = {}

    def knot(i):
        if i not in knots:
            knots[i] = rng.uniform(-1, 1) if i >= 0 else 0.0
        return knots[i]

    def fn(t):
        x = t / period_beats
        i = math.floor(x)
        f = (1 - math.cos(math.pi * (x - i))) / 2
        return knot(i) * (1 - f) + knot(i + 1) * f
    return fn


def organic(center: float, depth: float, seed: int, slowness_bars: float = 8.0):
    """Never-static movement: two slow sines (incommensurate periods) plus smooth noise."""
    p = slowness_bars * BEATS_PER_BAR
    rng = random.Random(seed)
    ph1, ph2 = rng.random(), rng.random()
    noise = smooth_noise(seed, p / 3)

    def fn(t):
        w = (0.45 * math.sin(2 * math.pi * (t / p + ph1))
             + 0.25 * math.sin(2 * math.pi * (t / (p * 0.618) + ph2))
             + 0.30 * noise(t))
        return center + depth * w
    return fn


def sample_and_hold(seed: int, lo: float, hi: float, step_beats: float):
    rng = random.Random(seed)
    values = {}

    def fn(t):
        i = int(t // step_beats)
        if i not in values:
            values[i] = rng.uniform(lo, hi)
        return values[i]
    return fn


def simplify(points, tolerance: float = 0.01):
    """Ramer-Douglas-Peucker on (beat, value): keep points a line cannot explain."""
    if len(points) <= 2:
        return list(points)
    (t0, v0), (t1, v1) = points[0], points[-1]
    worst, idx = -1.0, 0
    for i in range(1, len(points) - 1):
        t, v = points[i]
        expected = v0 + (v1 - v0) * (t - t0) / (t1 - t0) if t1 != t0 else v0
        err = abs(v - expected)
        if err > worst:
            worst, idx = err, i
    if worst <= tolerance:
        return [points[0], points[-1]]
    left = simplify(points[:idx + 1], tolerance)
    right = simplify(points[idx:], tolerance)
    return left[:-1] + right


# ------------------------------------------------------------ structure
def energy_per_bar(notes, bars: int, kick_pitches=(35, 36)) -> list[float]:
    """0..1 energy of each bar of a drum part: half "is the kick playing", half density.

    A bar without kick (a breakdown) therefore stays at or below 0.5.
    Notes are dicts in beats ({"pitch", "start", ...}).
    """
    density, kick = [0.0] * bars, [0.0] * bars
    for n in notes:
        b = int(n["start"] // BEATS_PER_BAR)
        if 0 <= b < bars:
            density[b] += 1.0
            if n["pitch"] in kick_pitches:
                kick[b] = 1.0
    top = max(density) or 1.0
    return [0.5 * k + 0.5 * d / top for k, d in zip(kick, density)]


def sections(energy, phrase: int = 8, low: float = 0.6) -> list[dict]:
    """Group bars into phrases and label them: 'breakdown' (low energy) or 'groove'.

    Also flags the phrase right before a groove that follows a breakdown as a
    'build' target: the last bars before the drop.
    """
    out = []
    for start in range(0, len(energy), phrase):
        chunk = energy[start:start + phrase]
        mean = sum(chunk) / len(chunk)
        out.append({"start_bar": start, "bars": len(chunk), "energy": round(mean, 3),
                    "kind": "breakdown" if mean < low else "groove"})
    return out


STYLE_MOTION = {
    # how much and how fast things move
    "hypnotic": {"depth": 0.10, "slowness": 16.0, "phrase_open": 0.10, "sh": False},
    "hard_groove": {"depth": 0.15, "slowness": 8.0, "phrase_open": 0.20, "sh": False},
    "industrial": {"depth": 0.18, "slowness": 4.0, "phrase_open": 0.15, "sh": True},
    "experimental": {"depth": 0.25, "slowness": 3.0, "phrase_open": 0.10, "sh": True},
}


def filter_lane(energy, style: str, seed: int, base: float = 0.45, resolution: float = 0.5, motion=None):
    """Filter cutoff: opens across each phrase, closes in breakdowns, organic wobble on top."""
    m = motion or STYLE_MOTION.get(style, STYLE_MOTION["hypnotic"])
    bars = len(energy)
    wobble = organic(0.0, m["depth"], seed, m["slowness"])
    phrase_beats = 8 * BEATS_PER_BAR

    def fn(t):
        b = min(bars - 1, int(t // BEATS_PER_BAR))
        e = energy[b]
        in_phrase = (t % phrase_beats) / phrase_beats
        v = base + 0.35 * (e - 0.5) + m["phrase_open"] * in_phrase + wobble(t)
        if e <= 0.5:             # no kick (breakdown): a darker, closed filter
            v -= 0.15
        return v
    return simplify(sample(fn, bars * BEATS_PER_BAR, resolution), 0.012)


def space_lane(energy, style: str, seed: int, base: float = 0.25, resolution: float = 0.5, motion=None):
    """Reverb / send amount: more space when energy drops, a swell into each drop."""
    m = motion or STYLE_MOTION.get(style, STYLE_MOTION["hypnotic"])
    bars = len(energy)
    drift = organic(0.0, m["depth"] * 0.6, seed + 1, m["slowness"] * 1.5)

    def fn(t):
        b = min(bars - 1, int(t // BEATS_PER_BAR))
        e = energy[b]
        v = base + 0.4 * (1 - e) + drift(t)
        nxt = energy[b + 1] if b + 1 < bars else e
        if nxt - e > 0.3:        # last bar before a drop: swell
            x = (t % BEATS_PER_BAR) / BEATS_PER_BAR
            v += 0.3 * x * x
        return v
    return simplify(sample(fn, bars * BEATS_PER_BAR, resolution), 0.012)


def texture_lane(bars: int, style: str, seed: int, center: float = 0.5, resolution: float = 1.0):
    """Wavetable position / grain position: slow organic drift, stepped for industrial."""
    m = STYLE_MOTION.get(style, STYLE_MOTION["hypnotic"])
    if m["sh"]:
        sh = sample_and_hold(seed, 0.15, 0.85, 2 * BEATS_PER_BAR)
        drift = organic(0.0, 0.1, seed, m["slowness"])
        fn = lambda t: sh(t) + drift(t)  # noqa: E731
    else:
        fn = organic(center, 0.3, seed, m["slowness"] * 2)
    return simplify(sample(fn, bars * BEATS_PER_BAR, resolution), 0.015)


def drive_lane(energy, style: str, seed: int, resolution: float = 0.5):
    """Saturation drive: follows energy, pushes in the last 2 bars of every phrase."""
    m = STYLE_MOTION.get(style, STYLE_MOTION["hypnotic"])
    bars = len(energy)
    base = 0.35 if style == "industrial" else 0.2
    wobble = organic(0.0, m["depth"] * 0.4, seed + 2, m["slowness"])

    def fn(t):
        b = min(bars - 1, int(t // BEATS_PER_BAR))
        v = base + 0.2 * energy[b]
        if b % 8 >= 6:
            v += 0.15 * ((t / BEATS_PER_BAR) - (b - b % 8 + 6)) / 2
        return v + wobble(t)
    return simplify(sample(fn, bars * BEATS_PER_BAR, resolution), 0.015)


def volume_fade(bars: int, fade_in_bars: float = 0, fade_out_bars: float = 0, level: float = 0.85):
    """Track volume with optional fade in/out (normalized; Live's 0 dB is ~0.85)."""
    total = bars * BEATS_PER_BAR
    pts = []
    if fade_in_bars:
        pts += [(0.0, 0.0), (fade_in_bars * BEATS_PER_BAR, level)]
    else:
        pts.append((0.0, level))
    if fade_out_bars:
        pts += [(total - fade_out_bars * BEATS_PER_BAR, level), (float(total), 0.0)]
    else:
        pts.append((float(total), level))
    return pts


def drum_filter_lane(energy, low: float = 0.35, build_bars: int = 4, threshold: float = 0.5):
    """Low-pass on the drums: fully open in the grooves, closed in kick-less stretches, opening
    over their last `build_bars` bars and snapping open on the return of the kick."""
    bars = len(energy)
    pts = [(0.0, 1.0 if energy[0] > threshold else low)]
    b = 0
    while b < bars:
        if energy[b] > threshold:
            b += 1
            continue
        start = b
        while b < bars and energy[b] <= threshold:
            b += 1
        end = b                                           # first bar with the kick back (or the end)
        build = min(build_bars, max(1, (end - start) // 2))
        t0, t1 = start * BEATS_PER_BAR, end * BEATS_PER_BAR
        if start:
            pts += [(t0 - 0.01, 1.0), (t0, low)]
        pts.append(((end - build) * BEATS_PER_BAR, low))
        if end < bars:
            pts += [(t1 - 0.01, 0.92), (t1, 1.0)]
        else:
            pts.append((t1, 0.92))
    if pts[-1][0] < bars * BEATS_PER_BAR:
        pts.append((float(bars * BEATS_PER_BAR), pts[-1][1]))
    return pts
