"""Descriptive statistics of a clip's notes: density, range, rhythm, role, chords.

Classic, deterministic analysis (no ML). Notes are dicts in beats:
{"pitch", "start", "duration", "velocity", "mute"}.
"""

import bisect
import statistics

from analysis.key_detection import NOTE_NAMES

BEATS_PER_BAR = 4
STEP = 0.25  # a 16th note in beats

# Chord templates: intervals above the root.
CHORDS = {
    "": (0, 4, 7), "m": (0, 3, 7), "dim": (0, 3, 6), "aug": (0, 4, 8),
    "sus2": (0, 2, 7), "sus4": (0, 5, 7), "5": (0, 7),
    "7": (0, 4, 7, 10), "maj7": (0, 4, 7, 11), "m7": (0, 3, 7, 10),
}

DRUM_NAMES = {35: "kick", 36: "kick", 37: "rim", 38: "snare", 39: "clap", 40: "snare", 41: "tom",
              42: "closed hat", 43: "tom", 44: "pedal hat", 45: "tom", 46: "open hat", 47: "tom",
              48: "tom", 49: "crash", 50: "tom", 51: "ride", 53: "ride bell", 54: "tambourine",
              56: "cowbell", 57: "crash", 59: "ride", 60: "bongo", 61: "bongo", 62: "conga",
              63: "conga", 64: "conga", 70: "shaker", 75: "claves", 76: "wood block", 77: "wood block"}


def note_name(pitch: int) -> str:
    """MIDI pitch -> name with Ableton's octave numbering (C3 = 60)."""
    return f"{NOTE_NAMES[pitch % 12]}{pitch // 12 - 2}"


def active(notes):
    return [n for n in notes if not n.get("mute")]


def polyphony(notes) -> tuple[int, float]:
    """(max, mean) number of notes sounding together, sampled at every onset."""
    notes = active(notes)
    if not notes:
        return 0, 0.0
    starts = sorted(n["start"] for n in notes)
    ends = sorted(n["start"] + n["duration"] for n in notes)
    # sounding at t = started at or before t minus already ended at or before t
    counts = [bisect.bisect_right(starts, t) - bisect.bisect_right(ends, t) for t in starts]
    return max(counts), statistics.fmean(counts)


def rhythm(notes) -> dict:
    """Onset statistics on the 16th grid.

    on_grid: share of onsets within 10% of a 16th of the grid.
    swing: mean delay of the off-beat 16ths (2nd and 4th of each beat) in
    fractions of a 16th; ~0 straight, ~0.33 a typical MPC-style swing.
    """
    onsets = sorted({round(n["start"], 4) for n in active(notes)})
    if not onsets:
        return {"onsets": 0}
    on_grid, hist, offbeat_delays = 0, [0] * 16, []
    for t in onsets:
        step = round(t / STEP)
        dev = t / STEP - step
        if abs(dev) <= 0.1:
            on_grid += 1
        hist[step % 16] += 1
        # position inside the 8th note: 0 = on the 8th, 0.5 = straight off-beat 16th
        phase = (t / (2 * STEP)) % 1.0
        if 0.3 <= phase < 0.85:
            offbeat_delays.append(phase * 2 - 1)  # delay in 16ths, 0 = straight
    return {
        "onsets": len(onsets),
        "on_grid": round(on_grid / len(onsets), 3),
        "swing": round(statistics.fmean(offbeat_delays), 3) if offbeat_delays else 0.0,
        "step_histogram": hist,  # onsets per 16th position of the bar
    }


def guess_role(notes, drum_hint: bool = False) -> str:
    """drums / bass / chords / lead / percussion-like, from pitches and polyphony."""
    notes = active(notes)
    if drum_hint:
        return "drums"
    if not notes:
        return "empty"
    pitches = [n["pitch"] for n in notes]
    distinct = set(pitches)
    # General MIDI drum signature: a kick plus a hat or snare/clap, nothing outside the drum map
    if distinct <= set(DRUM_NAMES) and distinct & {35, 36} and distinct & {38, 39, 40, 42, 44, 46}:
        return "drums"
    max_poly, mean_poly = polyphony(notes)
    if mean_poly >= 2.5:
        return "chords"
    if statistics.median(pitches) < 52 and mean_poly < 1.5:
        return "bass"
    if len(distinct) <= 3 and len(notes) >= 8 and statistics.fmean(n["duration"] for n in notes) <= 0.3:
        return "percussion-like"
    return "lead"


def chord_name(pcs: list[float]) -> str | None:
    """Best chord template for a weighted pitch-class vector, or None."""
    total = sum(pcs)
    if total <= 0:
        return None
    best, best_score = None, 0.0
    for root in range(12):
        for suffix, ivs in CHORDS.items():
            inside = sum(pcs[(root + i) % 12] for i in ivs)
            # covered share minus a penalty for missing chord tones
            missing = sum(1 for i in ivs if pcs[(root + i) % 12] == 0)
            score = inside / total - 0.15 * missing - 0.02 * len(ivs)
            if score > best_score:
                best, best_score = f"{NOTE_NAMES[root]}{suffix}", score
    return best if best_score >= 0.5 else None


def chords_per_bar(notes, length_beats: float) -> list[str | None]:
    """One chord label per bar (None where nothing chord-like plays)."""
    bars = max(1, int(round(length_beats / BEATS_PER_BAR)))
    out = []
    for b in range(bars):
        lo, hi = b * BEATS_PER_BAR, (b + 1) * BEATS_PER_BAR
        pcs = [0.0] * 12
        for n in active(notes):
            overlap = min(hi, n["start"] + n["duration"]) - max(lo, n["start"])
            if overlap > 0:
                pcs[n["pitch"] % 12] += overlap
        out.append(chord_name(pcs))
    return out


def describe_clip(notes, length_beats: float, drum_hint: bool = False) -> dict:
    """Everything we can say about one clip without knowing the rest of the set."""
    act = active(notes)
    length_beats = max(float(length_beats), STEP)
    bars = length_beats / BEATS_PER_BAR
    role = guess_role(act, drum_hint)
    info = {"notes": len(act), "length_beats": round(length_beats, 3), "role": role,
            "notes_per_bar": round(len(act) / bars, 2) if bars else 0.0}
    if not act:
        return info
    pitches = [n["pitch"] for n in act]
    vels = [n["velocity"] for n in act]
    info.update({
        "pitch_range": [note_name(min(pitches)), note_name(max(pitches))],
        "velocity": {"mean": round(statistics.fmean(vels), 1),
                     "std": round(statistics.pstdev(vels), 1)},
        "polyphony": dict(zip(("max", "mean"), (lambda p: (p[0], round(p[1], 2)))(polyphony(act)))),
        "rhythm": rhythm(act),
    })
    if role == "drums":
        counts = {}
        for p in pitches:
            name = DRUM_NAMES.get(p, f"note {p}")
            counts[name] = counts.get(name, 0) + 1
        info["drums"] = dict(sorted(counts.items(), key=lambda kv: -kv[1]))
        kicks = [n["start"] for n in act if n["pitch"] in (35, 36)]
        beats = {round(k) for k in kicks if abs(k - round(k)) < 0.05}
        whole = max(1, int(length_beats))
        info["four_on_the_floor"] = round(len(beats) / whole, 2)
    elif role == "chords":
        info["chords"] = chords_per_bar(act, length_beats)
    return info
