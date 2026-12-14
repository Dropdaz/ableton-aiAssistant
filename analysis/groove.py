"""Groove templates: the micro-timing and dynamics of a drum part, per 16th step.

Like a groove in Live's Groove Pool, but learned from the author's own clips:
for each of the 16 steps of a bar, the average distance of the notes from
the grid (in 16ths) and their average velocity relative to the clip's mean.
Only notes near a 16th (within 0.4 of a step) count, so 32nd rolls and flams
do not drag the template, and only clips that are on a 16th grid at all
(at least half of their notes within 0.2 of a step): a part played freely,
unquantized, has no template to learn (its "offsets" would just be noise).

    extract(notes)                 notes: dicts with start (beats) and velocity
    extract_set(live_set)          every drum clip of a parsed set, weighted by notes
    apply(score, groove, amount)   shifts and scales the notes of a symusic Score

Usage:
    python -m analysis.groove --als "My Song Project/My Song.als" --out generated/groove.json
    python -m analysis.groove --midi beat.mid
"""

import argparse
import json
from pathlib import Path

STEPS = 16
NEAR = 0.4          # a note counts for a step if it is within this many 16ths of it
TIGHT, ON_GRID = 0.2, 0.5   # a clip is on the 16th grid if ON_GRID of its notes are within TIGHT


def on_grid(notes) -> float:
    """Share of the notes within TIGHT of a 16th."""
    if not notes:
        return 0.0
    return sum(abs(n["start"] * 4 - round(n["start"] * 4)) <= TIGHT for n in notes) / len(notes)


def extract(notes, require_grid: bool = True) -> dict | None:
    """{"timing": [16 offsets in 16ths], "velocity": [16 ratios], "notes": n} or None."""
    sums = [[0.0, 0.0, 0] for _ in range(STEPS)]
    vels = [n.get("velocity", 100) for n in notes]
    if len(notes) < 16 or (require_grid and on_grid(notes) < ON_GRID):
        return None
    mean_vel = sum(vels) / len(vels) or 1
    for n in notes:
        pos = n["start"] * 4                       # in 16ths
        step = round(pos)
        off = pos - step
        if abs(off) > NEAR:
            continue
        s = sums[step % STEPS]
        s[0] += off
        s[1] += n.get("velocity", 100) / mean_vel
        s[2] += 1
    if sum(s[2] for s in sums) < 16:
        return None
    return {
        "timing": [round(s[0] / s[2], 4) if s[2] else 0.0 for s in sums],
        "velocity": [round(s[1] / s[2], 4) if s[2] else 1.0 for s in sums],
        "notes": sum(s[2] for s in sums),
    }


def merge(grooves: list[dict]) -> dict | None:
    grooves = [g for g in grooves if g]
    if not grooves:
        return None
    total = sum(g["notes"] for g in grooves)
    return {
        "timing": [round(sum(g["timing"][i] * g["notes"] for g in grooves) / total, 4) for i in range(STEPS)],
        "velocity": [round(sum(g["velocity"][i] * g["notes"] for g in grooves) / total, 4) for i in range(STEPS)],
        "notes": total,
    }


def drum_clips(live_set: dict) -> list[list[dict]]:
    from analysis.notes import guess_role
    from analysis.report import DRUM_TRACK_WORDS
    out = []
    for t in live_set["tracks"]:
        hint = t.get("drum_rack") or any(w in t["name"].lower() for w in DRUM_TRACK_WORDS)
        for c in t["clips"]:
            notes = [n for n in c["notes"] if not n.get("mute")]
            if notes and (hint or guess_role(notes) == "drums"):
                out.append(notes)
    return out


def extract_set(live_set: dict, require_grid: bool = True) -> dict | None:
    """Groove of every drum clip of a set (als_parser / live_reader output)."""
    return merge([extract(n, require_grid) for n in drum_clips(live_set)])



def swing(groove: dict) -> float:
    """Average delay of the off-beat 16ths minus that of the on-beat ones (in 16ths)."""
    t = groove["timing"]
    return round(sum(t[1::2]) / 8 - sum(t[0::2]) / 8, 4)


def apply(score, groove: dict, amount: float = 1.0, velocity_amount: float = 0.5, skip_pitches=()):
    """Shift every note of a symusic Score by its step's offset and scale its velocity (in place)."""
    tpq = score.ticks_per_quarter
    sixteenth = tpq / 4
    for track in score.tracks:
        for n in track.notes:
            if n.pitch in skip_pitches:
                continue
            step = round(n.time / sixteenth)
            if abs(n.time / sixteenth - step) > NEAR:
                continue
            i = step % STEPS
            n.time = max(0, round(n.time + amount * groove["timing"][i] * sixteenth))
            ratio = 1 + velocity_amount * (groove["velocity"][i] - 1)
            n.velocity = max(1, min(127, round(n.velocity * ratio)))
        track.notes.sort(key=lambda n: (n.time, n.pitch))
    return score


def describe(groove: dict) -> str:
    accents = sorted(range(STEPS), key=lambda i: -groove["velocity"][i])[:4]
    late = sorted(range(STEPS), key=lambda i: -groove["timing"][i])[:3]
    return (f"{groove['notes']} notes; swing {swing(groove):+.3f} of a 16th; "
            f"accents on steps {', '.join(str(i + 1) for i in sorted(accents))}; "
            f"latest steps {', '.join(f'{i + 1} ({groove['timing'][i]:+.3f})' for i in late)}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--als", type=Path, nargs="+", help=".als sets (only read)")
    src.add_argument("--midi", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, default=Path("generated/groove.json"))
    ap.add_argument("--free", action="store_true", help="also learn from clips that are not on a 16th grid")
    args = ap.parse_args(argv)
    if args.als:
        from analysis.als_parser import read_als
        sets = [read_als(p) for p in args.als]
    else:
        from analyze import read_midi
        sets = [read_midi(p) for p in args.midi]
    clips = [c for s in sets for c in drum_clips(s)]
    groove = merge([extract(c, not args.free) for c in clips])
    if not groove:
        if clips:
            share = sum(on_grid(c) * len(c) for c in clips) / sum(len(c) for c in clips)
            raise SystemExit(f"{len(clips)} drum clips found, but only {share:.0%} of their notes are near a 16th: "
                             "they look played freely (unquantized), so there is no 16th groove to learn "
                             "(--free learns one anyway)")
        raise SystemExit("no drum clips with enough notes found")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(groove, indent=1), encoding="utf-8")
    print(f"{args.out}: {describe(groove)}")


if __name__ == "__main__":
    main()
