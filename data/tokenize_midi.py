"""Tokenize the Groove MIDI Dataset into REMI token sequences.

Pipeline for each 4/4 file:
  1. Map the 22 recorded drum pitches to 9 drum classes (one GM pitch each).
  2. Encode with MidiTok REMI: 24 positions per beat, 16 velocity levels,
     no note durations (meaningless for drums).
  3. Store every split (train / validation / test, as defined by the dataset)
     as one .npz file plus a JSON file with per-piece metadata.

Output, in data/processed/:
  tokenizer.json         MidiTok tokenizer (vocabulary + config)
  <split>.npz            ids: all token ids concatenated (uint16)
                         offsets: start of each piece in `ids` (len = n_pieces + 1)
  <split>_meta.json      one entry per piece: file, style, bpm, beat_type, drummer

Usage:
    python data/tokenize_midi.py
"""

import csv
import json
from pathlib import Path

import numpy as np
from miditok import REMI, TokenizerConfig
from symusic import Score, Tempo

DATA_DIR = Path(__file__).resolve().parent
GROOVE_DIR = DATA_DIR / "raw" / "groove"
OUT_DIR = DATA_DIR / "processed"

# Drum classes, each written with a standard General MIDI pitch.
KICK, SIDE_STICK, SNARE, HH_CLOSED, HH_PEDAL, TOM, HH_OPEN, CRASH, RIDE = (
    36, 37, 38, 42, 44, 45, 46, 49, 51,
)
# Recorded pitch (Roland TD-11 mapping used by the dataset) -> drum class.
PITCH_TO_CLASS = {
    36: KICK,
    37: SIDE_STICK,
    38: SNARE, 40: SNARE,                      # head, rimshot
    42: HH_CLOSED, 22: HH_CLOSED,              # bow, edge
    44: HH_PEDAL,
    46: HH_OPEN, 26: HH_OPEN,                  # bow, edge
    43: TOM, 45: TOM, 47: TOM, 48: TOM, 50: TOM, 58: TOM,
    49: CRASH, 52: CRASH, 55: CRASH, 57: CRASH,
    51: RIDE, 53: RIDE, 59: RIDE,              # bow, bell, edge
}


def build_tokenizer() -> REMI:
    config = TokenizerConfig(
        beat_res={(0, 4): 24},        # 24 positions per beat (96 per 4/4 bar)
        num_velocities=16,
        use_programs=False,
        use_note_duration_programs=[],  # no Duration tokens at all
        use_time_signatures=False,    # every file is 4/4
        use_tempos=False,             # BPM becomes a control token in phase 2
        drums_pitch_range=(36, 52),   # only the 9 class pitches can appear
    )
    return REMI(config)


def map_drum_classes(score: Score) -> Score:
    """Return a copy of `score` with every hit mapped to its drum class.

    Unknown pitches are dropped (there are none in this dataset).
    """
    score = score.copy()
    for track in score.tracks:
        kept = []
        for note in track.notes:
            if note.pitch in PITCH_TO_CLASS:
                note.pitch = PITCH_TO_CLASS[note.pitch]
                kept.append(note)
        track.notes.clear()
        track.notes.extend(kept)
    return score


def encode(tokenizer: REMI, score: Score) -> list[int]:
    seq = tokenizer.encode(map_drum_classes(score))
    if isinstance(seq, list):  # one sequence per track in some configurations
        seq = seq[0]
    return seq.ids


def decode(tokenizer: REMI, ids: list[int], bpm: float | None = None) -> Score:
    """Token ids -> drum Score, ready to be written as a .mid file.

    Tempo is not part of the tokens, so pass `bpm` to set it in the output.
    """
    score = tokenizer.decode([ids])
    for track in score.tracks:
        track.is_drum = True  # MidiTok does not restore the drum flag here
    if bpm is not None:
        score.tempos.clear()
        score.tempos.append(Tempo(0, float(bpm)))
    return score


def main() -> None:
    with open(GROOVE_DIR / "info.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["time_signature"] == "4-4"]

    tokenizer = build_tokenizer()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer.save(OUT_DIR / "tokenizer.json")
    print(f"Vocabulary size: {len(tokenizer)}")

    for split in ("train", "validation", "test"):
        split_rows = [r for r in rows if r["split"] == split]
        all_ids, offsets, meta = [], [0], []
        for row in split_rows:
            ids = encode(tokenizer, Score(str(GROOVE_DIR / row["midi_filename"])))
            if len(ids) == 0:
                continue
            all_ids.extend(ids)
            offsets.append(len(all_ids))
            meta.append({
                "file": row["midi_filename"],
                "style": row["style"],
                "bpm": int(row["bpm"]),
                "beat_type": row["beat_type"],
                "drummer": row["drummer"],
            })
        np.savez(
            OUT_DIR / f"{split}.npz",
            ids=np.array(all_ids, dtype=np.uint16),
            offsets=np.array(offsets, dtype=np.int64),
        )
        with open(OUT_DIR / f"{split}_meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=1)
        lengths = np.diff(offsets)
        print(
            f"{split:10s} pieces: {len(meta):4d}   tokens: {len(all_ids):9,d}   "
            f"tokens/piece median: {int(np.median(lengths)):6d}   max: {lengths.max():6d}"
        )


if __name__ == "__main__":
    main()
