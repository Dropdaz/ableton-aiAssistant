"""Learn how the author moves parameters, from the automation in their own .als sets.

The sets are only read. Every Arrangement envelope with enough points is
normalized to 0..1, simplified (Ramer-Douglas-Peucker, so a recorded knob
turn of 3000 points becomes the handful of gestures it really is) and cut
into segments:

  hold   the value stays put
  ramp   a move from one value to another over some time
  jump   a change at (almost) the same instant

and the segments are summarized per kind of parameter (filter, space,
macro, gain, other): how long holds and ramps last, how big a ramp is, how
often there are jumps, how far the parameter travels overall.

The profile is used by arrange.py / build_song.py (`--profile`) to make the
generated automation move at the author's pace: the organic wobble takes the
author's depth and slowness, and the author's typical gestures (sweeps of
their usual size and length, and jumps) are added at phrase boundaries.

Usage:
    python -m automation.learn "My Song Project/My Song.als" other.als --out generated/automation_profile.json
"""

import argparse
import json
import math
import random
import statistics
from pathlib import Path

from automation.curves import BEATS_PER_BAR, STYLE_MOTION, clamp, simplify

CATEGORIES = ("filter", "space", "macro", "gain", "other")
MIN_POINTS = 4
JUMP_BEATS = 0.05         # two points closer than this are a jump
HOLD_DELTA = 0.01         # a change smaller than this is a hold


def category(target: str) -> str:
    name = target.lower()
    param = name.split(":")[-1]
    if "pan" in name and "frequency" in param:            # Auto Pan rate, not a filter
        return "other"
    if any(w in param for w in ("cutoff", "filter_frequency", "freq")) and "delay" not in param:
        return "filter"
    if any(w in param for w in ("drywet", "mix", "send", "decay", "feedback")):
        return "space"
    if "macro" in param:
        return "macro"
    if "gain" in param or "volume" in param:
        return "gain"
    return "other"


def normalize(target: str, events, lo: float, hi: float):
    """Values to 0..1 using the parameter's usual range when it is known."""
    param = target.lower().split(":")[-1]
    if "macro" in param:
        lo, hi = 0.0, 127.0
    elif "cutoff" in param and hi <= 135.5:               # Auto Filter (MIDI-like 20..135)
        lo, hi = 20.0, 135.0
    elif "freq" in param and hi > 135.5:                   # Hz: perceptual (log) scale, 20 Hz .. 20 kHz
        return [(t, clamp(math.log(max(v, 20.0) / 20.0) / math.log(1000.0))) for t, v in events]
    elif hi <= 1.0 and lo >= 0.0:
        lo, hi = 0.0, 1.0
    span = hi - lo
    if span <= 0:
        return [(t, 0.0) for t, _ in events]
    return [(t, clamp((v - lo) / span)) for t, v in events]


def segments(points):
    """[(kind, beats, delta)] of a simplified, normalized envelope."""
    out = []
    for (t0, v0), (t1, v1) in zip(points, points[1:]):
        dt, dv = t1 - t0, v1 - v0
        if dt < JUMP_BEATS:
            if abs(dv) >= HOLD_DELTA:
                out.append(("jump", 0.0, dv))
        elif abs(dv) < HOLD_DELTA:
            out.append(("hold", dt, 0.0))
        else:
            out.append(("ramp", dt, dv))
    return out


def envelope_stats(target: str, events, lo: float, hi: float) -> dict | None:
    events = sorted(e for e in events if e[0] >= 0)
    if len(events) < MIN_POINTS:
        return None
    pts = simplify(normalize(target, events, lo, hi), 0.02)
    segs = segments(pts)
    if not segs:
        return None
    span_beats = max(pts[-1][0] - pts[0][0], BEATS_PER_BAR)
    values = [v for _, v in pts]
    return {
        "target": target,
        "category": category(target),
        "bars": span_beats / BEATS_PER_BAR,
        "depth": max(values) - min(values),
        "holds": [d / BEATS_PER_BAR for k, d, _ in segs if k == "hold"],
        "ramps": [(d / BEATS_PER_BAR, dv) for k, d, dv in segs if k == "ramp"],
        "jumps": sum(k == "jump" for k, _, _ in segs),
    }


def _median(xs, default):
    return round(statistics.median(xs), 4) if xs else default


def summarize(stats: list[dict]) -> dict:
    profile = {"envelopes": len(stats), "categories": {}}
    for cat in CATEGORIES:
        group = [s for s in stats if s["category"] == cat]
        if not group:
            continue
        holds = [h for s in group for h in s["holds"]]
        ramps = [r for s in group for r in s["ramps"]]
        bars = sum(s["bars"] for s in group)
        hold_time, ramp_time = sum(holds), sum(r[0] for r in ramps)
        profile["categories"][cat] = {
            "envelopes": len(group),
            "depth": _median([s["depth"] for s in group], 0.3),
            "hold_bars": _median(holds, 4.0),
            "ramp_bars": _median([r[0] for r in ramps], 2.0),
            "ramp_size": _median([abs(r[1]) for r in ramps], 0.2),
            "ramp_up_share": round(sum(r[1] > 0 for r in ramps) / len(ramps), 3) if ramps else 0.5,
            "hold_share": round(hold_time / (hold_time + ramp_time), 3) if hold_time + ramp_time else 0.5,
            "jumps_per_8_bars": round(8 * sum(s["jumps"] for s in group) / bars, 3) if bars else 0.0,
        }
    return profile


def learn(sets: list[dict]) -> dict:
    """Profile from parsed sets (analysis.als_parser.read_als output)."""
    stats = []
    for live_set in sets:
        for track in live_set["tracks"]:
            for env in track["automation"]:
                if env.get("range") and env.get("events"):
                    s = envelope_stats(env["target"], env["events"], *env["range"])
                    if s:
                        stats.append(s)
    profile = summarize(stats)
    profile["sources"] = [Path(s.get("source", "?")).name for s in sets]
    return profile


def learn_files(paths) -> dict:
    from analysis.als_parser import read_als
    return learn([read_als(p) for p in paths])


def load(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ------------------------------------------------------------ using a profile

def motion(style: str, profile: dict | None, cat: str = "filter", weight: float = 0.5) -> dict:
    """STYLE_MOTION for `style`, pulled `weight` of the way towards the author's pace."""
    m = dict(STYLE_MOTION.get(style, STYLE_MOTION["hypnotic"]))
    c = (profile or {}).get("categories", {}).get(cat)
    if not c:
        return m
    depth = 0.5 * c["depth"]                       # wobble is +/- depth: half the author's travel
    slowness = max(1.0, c["ramp_bars"] + c["hold_bars"])
    m["depth"] = round((1 - weight) * m["depth"] + weight * min(depth, 0.35), 4)
    m["slowness"] = round((1 - weight) * m["slowness"] + weight * min(slowness, 32.0), 3)
    return m


def gestures(points, profile: dict | None, cat: str, seed: int, phrase_bars: int = 8, chance: float = 0.6):
    """Add the author's typical moves to a lane: at some phrase ends a sweep of their usual size and
    length that comes back on the downbeat, and occasional jumps at their rate."""
    c = (profile or {}).get("categories", {}).get(cat)
    if not c or not points:
        return points
    rng = random.Random(seed)
    end = points[-1][0]
    phrase = phrase_bars * BEATS_PER_BAR

    def value_at(t):
        for (a, va), (b, vb) in zip(points, points[1:]):
            if a <= t <= b:
                return va if b == a else va + (vb - va) * (t - a) / (b - a)
        return points[-1][1]

    moves = []
    t = phrase
    while t <= end:
        if rng.random() < chance:
            length = min(max(0.5, rng.lognormvariate(math.log(max(c["ramp_bars"], 0.25)), 0.4)), phrase_bars / 2)
            size = min(0.5, rng.lognormvariate(math.log(max(c["ramp_size"], 0.02)), 0.35))
            sign = 1 if rng.random() < c["ramp_up_share"] else -1
            t0 = t - length * BEATS_PER_BAR
            moves.append((t0, t, sign * size))
        t += phrase
    jumps = []          # (time, size): a 2-bar step up or down inside a phrase
    for k in range(int(end // phrase)):
        if rng.random() < min(1.0, c["jumps_per_8_bars"] / 2):
            jumps.append((k * phrase + rng.choice([4, 6]) * BEATS_PER_BAR, rng.choice([-1, 1]) * c["ramp_size"] * 0.5))

    def offset(x):
        off = 0.0
        for t0, t1, size in moves:
            if t0 <= x < t1:
                off += size * ((x - t0) / (t1 - t0)) ** 1.5
        for j, size in jumps:
            if j <= x < j + 2 * BEATS_PER_BAR:
                off += size
        return off

    times = sorted({t for t, _ in points} | {round(x, 3) for t0, t1, _ in moves
                                              for x in (t0 + (t1 - t0) * i / 8 for i in range(9))}
                   | {x for j, _ in jumps for x in (j - 0.01, j, j + 2 * BEATS_PER_BAR - 0.01, j + 2 * BEATS_PER_BAR)})
    times = [t for t in times if 0 <= t <= end]
    out = [(t, clamp(value_at(t) + offset(t))) for t in times]
    return simplify(out, 0.008)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sets", nargs="+", type=Path, help=".als files (only read)")
    ap.add_argument("--out", type=Path, default=Path("generated/automation_profile.json"))
    args = ap.parse_args(argv)
    profile = learn_files(args.sets)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(profile, indent=1), encoding="utf-8")
    print(f"{profile['envelopes']} envelopes from {len(args.sets)} sets -> {args.out}")
    for cat, c in profile["categories"].items():
        print(f"  {cat:7} {c['envelopes']:3} env  depth {c['depth']:.2f}  holds {c['hold_bars']:.1f} bars  "
              f"ramps {c['ramp_bars']:.1f} bars / {c['ramp_size']:.2f}  up {c['ramp_up_share']:.0%}  "
              f"jumps {c['jumps_per_8_bars']:.2f}/8 bars")


if __name__ == "__main__":
    main()
