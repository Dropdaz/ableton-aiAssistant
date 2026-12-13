"""Build fine-tuning data for the Anticipatory Music Transformer (AMT).

Sources:
  - synthetic techno from data/techno_patterns.py (data/raw/techno_synth/)
  - the Groove MIDI Dataset (data/raw/groove/), so the model keeps human groove

Each piece becomes AMT "events" (time, duration, note) with times in 10 ms
steps and every note on the drum instrument (128). Pieces are padded with REST
events, joined with separator events, cut into 1023-token chunks, made
time-relative and prefixed with the AUTOREGRESS flag: exactly the format the
model was pretrained on (see anticipation/tokenize.py).

AMT drops velocity. Velocities are restored after generation by
model/velocity.py, which learns per-(drum, beat position) statistics from the
same data; this script writes them to velocity_stats.json.

Output (data/processed/amt/):
  train.npy, valid.npy    uint16 arrays of shape (n_sequences, 1024)
  velocity_stats.json
  meta.json               counts and sources

Usage:
    python data/amt_dataset.py              # needs techno_synth generated first
"""

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from anticipation import ops
from anticipation.config import EVENT_SIZE, M, MAX_DUR, MAX_PITCH, MAX_TIME, TIME_RESOLUTION
from anticipation.vocab import AUTOREGRESS, DUR_OFFSET, NOTE_OFFSET, SEPARATOR, TIME_OFFSET
from symusic import Score

ROOT = Path(__file__).resolve().parent
GROOVE_DIR = ROOT / "raw" / "groove"
SYNTH_DIR = ROOT / "raw" / "techno_synth"
OUT_DIR = ROOT / "processed" / "amt"
DRUMS = 128
SEQ_TOKENS = EVENT_SIZE * M        # 1023 tokens of events per sequence (+1 flag = 1024)

# Roland TD-11 (Groove MIDI Dataset) pitches that are not General MIDI.
GMD_TO_GM = {22: 42, 26: 46, 40: 38, 58: 43, 52: 49, 55: 49, 57: 49, 59: 51}


def score_to_events(score: Score, pitch_map: dict[int, int] | None = None,
                    pitched: bool = False) -> tuple[list[int], list[tuple]]:
    """Notes of a score -> AMT event tokens, plus (pitch, beat_pos, velocity) samples of the drums.

    Only drum tracks by default; with `pitched`, other tracks too, as their
    General MIDI program (AMT instrument = program, drums = 128).
    """
    tpq = score.ticks_per_quarter
    beat_samples = []
    for track in score.tracks:
        if track.is_drum:
            for n in track.notes:
                pitch = pitch_map.get(n.pitch, n.pitch) if pitch_map else n.pitch
                pos16 = round(n.time / tpq * 4) % 16       # 16th position in the bar (4/4)
                beat_samples.append((pitch, pos16, n.velocity))
    sec = score.to("second")
    notes = []
    for track in sec.tracks:
        if not track.is_drum and not pitched:
            continue
        instr = DRUMS if track.is_drum else track.program
        for n in track.notes:
            pitch = pitch_map.get(n.pitch, n.pitch) if (pitch_map and track.is_drum) else n.pitch
            t = round(n.time * TIME_RESOLUTION)
            d = min(max(round(n.duration * TIME_RESOLUTION), 1), MAX_DUR - 1)
            notes.append((t, instr * MAX_PITCH + pitch, d))
    notes.sort()
    events = []
    for t, note, d in notes:
        events += [TIME_OFFSET + t, DUR_OFFSET + d, NOTE_OFFSET + note]
    return events, beat_samples


def pack(pieces: list[list[int]], rng: random.Random, passes: int) -> np.ndarray:
    """Join pieces (shuffled, `passes` times) into fixed 1024-token training sequences."""
    seqs = []
    for _ in range(passes):
        order = pieces[:]
        rng.shuffle(order)
        buf: list[int] = []
        for events in order:
            buf += [SEPARATOR] * 3 + ops.pad(events, ops.max_time(events, seconds=False))
            while len(buf) >= SEQ_TOKENS:
                seq, buf = buf[:SEQ_TOKENS], buf[SEQ_TOKENS:]
                seq = ops.translate(seq, -ops.min_time(seq, seconds=False), seconds=False)
                if ops.max_time(seq, seconds=False) >= MAX_TIME:
                    continue
                seqs.append([AUTOREGRESS] + seq)
    return np.array(seqs, dtype=np.uint16)


def load_groove(split: str) -> list[Score]:
    with open(GROOVE_DIR / "info.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["time_signature"] == "4-4" and r["split"] == split]
    return [Score(str(GROOVE_DIR / r["midi_filename"])) for r in rows]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--synth-passes", type=int, default=2, help="shuffled passes over synthetic techno")
    p.add_argument("--groove-passes", type=int, default=1)
    p.add_argument("--valid-fraction", type=float, default=0.05, help="synthetic pieces held out")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    rng = random.Random(args.seed)

    synth_files = sorted(SYNTH_DIR.glob("*/*.mid"))
    if not synth_files:
        raise SystemExit(f"No synthetic techno in {SYNTH_DIR}: run data/techno_patterns.py first")
    rng.shuffle(synth_files)
    n_valid = max(1, int(len(synth_files) * args.valid_fraction))
    split_files = {"valid": synth_files[:n_valid], "train": synth_files[n_valid:]}

    velocity = defaultdict(list)
    out = {}
    counts = {}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for split, groove_split in (("train", "train"), ("valid", "validation")):
        synth = []
        for f in split_files[split]:
            events, samples = score_to_events(Score(str(f)))
            synth.append(events)
            if split == "train":
                for pitch, pos, v in samples:
                    velocity[f"{pitch}:{pos}"].append(v)
        groove = []
        for score in load_groove(groove_split):
            events, samples = score_to_events(score, GMD_TO_GM)
            if len(events) >= 3 * 16:
                groove.append(events)
                if split == "train":
                    for pitch, pos, v in samples:
                        velocity[f"{pitch}:{pos}"].append(v)
        a = pack(synth, rng, args.synth_passes)
        b = pack(groove, rng, args.groove_passes)
        out[split] = np.concatenate([a, b])
        np.save(OUT_DIR / f"{split}.npy", out[split])
        counts[split] = {"synthetic_pieces": len(synth), "groove_pieces": len(groove),
                         "synthetic_sequences": len(a), "groove_sequences": len(b)}
        print(f"{split:5s}: {len(synth)} synthetic + {len(groove)} groove pieces -> "
              f"{len(a)} + {len(b)} sequences of 1024 tokens")

    stats = {k: {"mean": float(np.mean(v)), "std": float(np.std(v)), "n": len(v)}
             for k, v in velocity.items() if len(v) >= 5}
    with open(OUT_DIR / "velocity_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=0, sort_keys=True)
    with open(OUT_DIR / "meta.json", "w", encoding="utf-8") as f:
        json.dump({"counts": counts, "args": vars(args)}, f, indent=1)


if __name__ == "__main__":
    main()
