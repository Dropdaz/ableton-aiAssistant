"""Exploratory analysis of the Groove MIDI Dataset.

Answers the questions that drive the tokenizer configuration:
  1. Which drum pitches are used, and how often?
  2. How far do hits fall from the 16th-note grid (micro-timing)?
  3. Is there swing (off-beat 16ths played systematically late)?
  4. How are velocities distributed?
  5. How dense are the patterns (hits per bar)?

Usage:
    python data/explore.py
"""

import csv
from collections import Counter
from pathlib import Path

import numpy as np
from symusic import Score

GROOVE_DIR = Path(__file__).resolve().parent / "raw" / "groove"

# Pitch names as recorded in this dataset (Roland TD-11 mapping, per the GMD docs).
# It is close to, but not the same as, General MIDI.
GM_DRUMS = {
    22: "Hi-hat closed (edge)", 26: "Hi-hat open (edge)", 36: "Kick", 37: "Snare cross-stick",
    38: "Snare (head)", 40: "Snare (rim)", 42: "Hi-hat closed (bow)", 43: "Tom 3 (head)",
    44: "Hi-hat pedal", 45: "Tom 2 (head)", 46: "Hi-hat open (bow)", 47: "Tom 2 (rim)",
    48: "Tom 1 (head)", 49: "Crash 1 (bow)", 50: "Tom 1 (rim)", 51: "Ride (bow)",
    52: "Crash 2 (edge)", 53: "Ride (bell)", 55: "Crash 1 (edge)", 57: "Crash 2 (bow)",
    58: "Tom 3 (rim)", 59: "Ride (edge)",
}


def load_4_4_files() -> list[dict]:
    with open(GROOVE_DIR / "info.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [r for r in rows if r["time_signature"] == "4-4"]


def main() -> None:
    rows = load_4_4_files()
    pitches: Counter = Counter()
    offsets = []      # onset offset from the nearest 16th, in fractions of a 16th
    offbeat_flags = []  # True if the nearest 16th is an off-beat 16th ("e" or "a")
    velocities = []
    hits_per_bar = []

    for row in rows:
        score = Score(str(GROOVE_DIR / row["midi_filename"]))
        sixteenth = score.ticks_per_quarter / 4
        notes = score.tracks[0].notes
        if len(notes) == 0:
            continue
        times = np.array([n.time for n in notes], dtype=float)
        pos = times / sixteenth                # position measured in 16ths
        nearest = np.round(pos)
        offsets.append(pos - nearest)
        offbeat_flags.append(nearest % 2 == 1)
        velocities.extend(n.velocity for n in notes)
        pitches.update(n.pitch for n in notes)
        n_bars = max(1.0, (times[-1] - times[0]) / (sixteenth * 16))
        hits_per_bar.append(len(notes) / n_bars)

    offsets = np.concatenate(offsets)
    offbeat = np.concatenate(offbeat_flags)
    velocities = np.array(velocities)
    total = sum(pitches.values())

    print(f"Files analyzed (4/4): {len(rows)}   Total hits: {total:,}\n")

    print("1. Drum pitches (share of all hits)")
    for pitch, count in pitches.most_common():
        name = GM_DRUMS.get(pitch, "?")
        print(f"   {pitch:3d} {name:24s} {count / total:6.1%}")

    abs_off = np.abs(offsets)
    print("\n2. Micro-timing: distance from the nearest 16th (1.0 = one 16th note)")
    print(f"   median |offset|: {np.median(abs_off):.3f}   90th percentile: {np.percentile(abs_off, 90):.3f}")
    for limit in (1 / 32, 1 / 16, 1 / 8, 1 / 4):
        print(f"   within +/-{limit:.3f} of the grid: {np.mean(abs_off <= limit):6.1%}")

    print("\n3. Swing: mean signed offset (positive = late)")
    print(f"   on-beat 16ths  (1 and &): {offsets[~offbeat].mean():+.3f}")
    print(f"   off-beat 16ths (e and a): {offsets[offbeat].mean():+.3f}")

    print("\n4. Velocity")
    q = np.percentile(velocities, [5, 25, 50, 75, 95])
    print(f"   percentiles 5/25/50/75/95: {q.astype(int).tolist()}   distinct values: {len(np.unique(velocities))}")
    hist, edges = np.histogram(velocities, bins=8, range=(0, 128))
    for h, lo in zip(hist, edges[:-1]):
        print(f"   {int(lo):3d}-{int(lo) + 15:3d} {'#' * int(60 * h / hist.max())}")

    hpb = np.array(hits_per_bar)
    print("\n5. Density: hits per bar")
    print(f"   median: {np.median(hpb):.1f}   10th-90th percentile: {np.percentile(hpb, 10):.1f}-{np.percentile(hpb, 90):.1f}")


if __name__ == "__main__":
    main()
