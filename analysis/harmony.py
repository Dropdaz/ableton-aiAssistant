"""The author's harmonic habits, from the chord clips of their sets, for the pad.

Every clip that plays chords is read bar by bar (analysis.notes.chords_per_bar),
each chord is placed relative to the set's tonic (the key of the whole set,
with a major key read as its relative minor, as for the bass), and we count:

  roots        how often each chord root appears, in semitones above the tonic
  moves        root-to-root changes (what usually follows what)
  qualities    share of minor, major, 7th, sus and power chords
  bars         how many bars a chord usually lasts

progression() then walks those moves (a Markov chain from the tonic) to give
one chord per phrase for techno_pad.pad(), snapped to the target scale, so a
pad in F phrygian can still move the way the author moves in C# minor.

Usage:
    python -m analysis.harmony --als "My Song Project/My Song.als" --out generated/harmony.json
"""

import argparse
import json
import random
import statistics
from collections import Counter
from pathlib import Path

from analysis.key_detection import detect_key_tracks
from analysis.notes import NOTE_NAMES, active, chords_per_bar, guess_role

QUALITY = {"m": "minor", "m7": "minor", "": "major", "maj7": "major", "7": "major", "dim": "minor",
           "aug": "major", "sus2": "sus", "sus4": "sus", "5": "power"}


def split_chord(label: str) -> tuple[int, str]:
    root = label[:2] if len(label) > 1 and label[1] == "#" else label[:1]
    return NOTE_NAMES.index(root), label[len(root):]


def set_tonic(live_set: dict) -> int | None:
    """Tonic of the set as a minor key (a major key gives its relative minor)."""
    pitched = {}
    for t in live_set["tracks"]:
        for i, c in enumerate(t["clips"]):
            notes = active(c["notes"])
            if notes and guess_role(notes, t.get("drum_rack", False)) in ("bass", "chords", "lead"):
                pitched[f"{t['name']}/{i}"] = notes
    key = detect_key_tracks(pitched) if pitched else None
    if key is None:
        return None
    return key.tonic if key.mode != "major" else (key.tonic + 9) % 12


def habits(sets: list[dict]) -> dict | None:
    roots, moves, qualities, runs = Counter(), Counter(), Counter(), []
    clips = 0
    for live_set in sets:
        tonic = set_tonic(live_set)
        if tonic is None:
            continue
        seen = set()
        for t in live_set["tracks"]:
            for c in t["clips"]:
                notes = active(c["notes"])
                if not notes or guess_role(notes, t.get("drum_rack", False)) != "chords":
                    continue
                labels = chords_per_bar(notes, c["length"])
                if tuple(labels) in seen:           # the same clip in session and arrangement
                    continue
                seen.add(tuple(labels))
                clips += 1
                prev, run = None, 0
                for label in labels:
                    if label is None:
                        prev, run = None, 0
                        continue
                    root, suffix = split_chord(label)
                    rel = (root - tonic) % 12
                    roots[rel] += 1
                    qualities[QUALITY.get(suffix, "other")] += 1
                    qualities["seventh"] += suffix in ("7", "maj7", "m7")
                    if prev is not None and prev != rel:
                        moves[f"{prev}>{rel}"] += 1
                        runs.append(run)
                        run = 0
                    prev, run = rel, run + 1
                if run:
                    runs.append(run)
    if not roots:
        return None
    total = sum(roots.values())
    chords = total
    return {
        "clips": clips,
        "roots": {str(k): round(v / total, 3) for k, v in sorted(roots.items())},
        "moves": dict(moves.most_common(24)),
        "qualities": {k: round(v / chords, 3) for k, v in qualities.items()},
        "bars": statistics.median(runs) if runs else 1,
    }


def _snap(semitones: int, steps) -> int:
    """Scale degree (0-6) nearest to a root `semitones` above the tonic."""
    return min(range(7), key=lambda d: min((steps[d] - semitones) % 12, (semitones - steps[d]) % 12))


def progression(h: dict, scale_steps, phrases: int = 4, seed: int = 0) -> list[int]:
    """Scale degrees, one per phrase: starts on the tonic, then follows the author's moves."""
    rng = random.Random(seed)
    moves = {}
    for k, n in h["moves"].items():
        a, b = (int(x) for x in k.split(">"))
        moves.setdefault(a, []).append((b, n))
    roots = [(int(k), w) for k, w in h["roots"].items()]
    out, cur = [0], 0
    for _ in range(phrases - 1):
        options = moves.get(cur) or roots
        cur = rng.choices([o for o, _ in options], [w for _, w in options])[0]
        out.append(cur)
    return [_snap(s, scale_steps) for s in out]


def describe(h: dict) -> str:
    names = ["i", "bII", "II", "bIII", "III", "iv", "#iv", "v", "bVI", "VI", "bVII", "VII"]
    top = sorted(h["roots"].items(), key=lambda kv: -kv[1])[:5]
    moves = ", ".join(f"{names[int(a)]}->{names[int(b)]}" for a, b in
                      (k.split(">") for k in list(h["moves"])[:5]))
    q = h["qualities"]
    return (f"{h['clips']} chord clips; roots " + ", ".join(f"{names[int(k)]} {v:.0%}" for k, v in top)
            + f"; usual moves {moves}; sevenths {q.get('seventh', 0):.0%}, sus {q.get('sus', 0):.0%}; "
            f"a chord lasts {h['bars']} bar(s)")


def load(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--als", type=Path, nargs="+", required=True, help=".als sets (only read)")
    ap.add_argument("--out", type=Path, default=Path("generated/harmony.json"))
    args = ap.parse_args(argv)
    from analysis.als_parser import read_als
    h = habits([read_als(p) for p in args.als])
    if not h:
        raise SystemExit("no chord clips found")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(h, indent=1), encoding="utf-8")
    print(f"{args.out}: {describe(h)}")


if __name__ == "__main__":
    main()
