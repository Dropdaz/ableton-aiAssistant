"""Check the round trip MIDI -> tokens -> MIDI on the whole dataset.

For every 4/4 file it compares the original (after drum-class mapping) with
the decoded result: number of hits, drum classes, timing and velocity.
It also writes a few examples to data/processed/roundtrip/ to listen to:
  <name>_original.mid   original performance, drum classes mapped
  <name>_tokens.mid     the same piece after encoding and decoding

Usage:
    python data/roundtrip.py
"""

import csv
from collections import Counter
from pathlib import Path

import numpy as np
from symusic import Score

from tokenize_midi import GROOVE_DIR, OUT_DIR, build_tokenizer, decode, encode, map_drum_classes

EXAMPLES = [  # (style keyword, beat_type): one listening example each
    ("funk", "beat"), ("latin", "beat"), ("afrobeat", "beat"), ("dance", "beat"), ("rock", "fill"),
]


def onsets_in_beats(score: Score) -> np.ndarray:
    return np.sort([n.time / score.ticks_per_quarter for n in score.tracks[0].notes])


def main() -> None:
    with open(GROOVE_DIR / "info.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["time_signature"] == "4-4"]
    tokenizer = build_tokenizer()
    example_dir = OUT_DIR / "roundtrip"
    example_dir.mkdir(parents=True, exist_ok=True)
    pending_examples = list(EXAMPLES)

    count_mismatch, class_mismatch = 0, 0
    timing_err_ms, velocity_err = [], []
    for row in rows:
        original = map_drum_classes(Score(str(GROOVE_DIR / row["midi_filename"])))
        decoded = decode(tokenizer, encode(tokenizer, original), bpm=int(row["bpm"]))

        orig_notes, dec_notes = original.tracks[0].notes, decoded.tracks[0].notes
        if len(orig_notes) != len(dec_notes):
            count_mismatch += 1
            continue
        if Counter(n.pitch for n in orig_notes) != Counter(n.pitch for n in dec_notes):
            class_mismatch += 1
        ms_per_beat = 60_000 / original.tempos[0].qpm
        timing_err_ms.append(np.abs(onsets_in_beats(original) - onsets_in_beats(decoded)) * ms_per_beat)
        # Compares the sorted velocity distributions, not note-by-note pairs.
        velocity_err.append(np.abs(
            np.sort([n.velocity for n in orig_notes]) - np.sort([n.velocity for n in dec_notes])
        ))

        for key in list(pending_examples):
            style, beat_type = key
            if row["style"].startswith(style) and row["beat_type"] == beat_type:
                name = Path(row["midi_filename"]).stem
                original.dump_midi(example_dir / f"{name}_original.mid")
                decoded.dump_midi(example_dir / f"{name}_tokens.mid")
                pending_examples.remove(key)

    timing = np.concatenate(timing_err_ms)
    velocity = np.concatenate(velocity_err)
    print(f"Files: {len(rows)}   hit-count mismatches: {count_mismatch}   drum-class mismatches: {class_mismatch}")
    print(f"Timing error (ms): median {np.median(timing):.1f}   p95 {np.percentile(timing, 95):.1f}   max {timing.max():.1f}")
    print(f"Velocity error:    median {np.median(velocity):.0f}   p95 {np.percentile(velocity, 95):.0f}   max {velocity.max():.0f}")
    print(f"Listening examples written to {example_dir}:")
    for path in sorted(example_dir.glob("*.mid")):
        print(f"   {path.name}")


if __name__ == "__main__":
    main()
