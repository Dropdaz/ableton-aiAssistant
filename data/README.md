# Data

Record of every dataset used: source, license, filters applied and statistics.
The files themselves (raw MIDI and tokenized data) are **not committed to Git**: they live in `data/raw/`, `data/processed/` and on Google Drive.

## Datasets

| Name | URL | License | Allowed use | Size | Status |
|---|---|---|---|---|---|
| Groove MIDI Dataset (GMD) | https://magenta.tensorflow.org/datasets/groove | CC BY 4.0 (Google LLC) | Yes, with attribution | 1,150 MIDI files, ~22,000 bars | Main candidate (not downloaded) |
| Off the Beaten Track (Techno subset) | https://arxiv.org/abs/1804.09808 | **Not verified** | ? | 484 techno patterns | Check license and availability |
| WaivOps EDM-TECH (Patchbanks) | https://zenodo.org/records/17584890 | CC BY 4.0 | Yes, with attribution | 11,270 loops | **Audio only (WAV + JSON)**, no MIDI: set aside for now |
| Tegridy MIDI Dataset | https://github.com/asigalov61/Tegridy-MIDI-Dataset | CC BY-NC-SA | Non-commercial only | — | Set aside for now |
| Own synthetic patterns | (rule-generated) | Own | Yes | Unlimited | To be designed in phase 1 |

Notes:
- GMD is human-played drumming (rock, funk, latin, jazz...), **not techno**, but it keeps real velocity and micro-timing: useful to learn *groove* (hard groove) and for pretraining.
- No large, open, genre-labeled techno MIDI dataset has been found. Techno will be covered with synthetic patterns and, if its license allows, the Off the Beaten Track subset.

## Groove MIDI Dataset: first look (from `info.csv`)

- 1,150 MIDI files, 13.6 hours in total. 10 drummers, recorded on a Roland TD-11 electronic kit.
- Official split: 897 train / 124 validation / 129 test.
- `beat_type`: 503 *beats* (long grooves; the 491 in 4/4 add up to 12.7 h, ~1.5 min on average) and 647 *fills* (short; the median over all files is 3.7 s).
- Time signature: 1,138 in 4/4; the remaining 12 are 3/4, 6/8, 5/4, 5/8.
- Styles: rock 341, funk 160, jazz 101, latin 97, hiphop 95, soul 63, afrocuban 60, punk 58... **only 7 "dance"**, no techno.
- Tempo: 50–290 BPM, median 110. 387 files fall in the techno range (120–150 BPM).

## Groove MIDI Dataset: exploratory analysis (`data/explore.py`, 4/4 files only)

- 1,138 files, 433,604 hits. One drum track per file, constant tempo, 480 ticks per quarter. Note durations are constant (~111 ticks): meaningless for drums.
- 22 distinct pitches (Roland TD-11 mapping). Snare 23%, kick 20%, hi-hat pedal 12%, ride 10%, closed hi-hat (edge + bow) 15%; crashes and tom rims are rare (<0.5% each).
- Micro-timing: median distance to the nearest 16th is 0.15 of a 16th; only 11% of hits are within 1/32 of a 16th of the grid. Hits are slightly early on average (-0.07 of a 16th on beats); no global 16th swing (it is style-dependent).
- Timing error when snapping to a grid of N positions per beat: 4 → 20 ms median / 60 ms p95; 8 → 16 / 35 ms; 12 → 11 / 24 ms; 24 → 6 / 12 ms.
- Velocity: 125 distinct values, median 63, broad spread, with a peak at 112–127.
- Density: median 16.7 hits per bar (p10–p90: 10–26).

## Filters applied

- Groove MIDI Dataset: only 4/4 files (1,138 of 1,150). All styles, tempos, beats and fills are kept.
- The official dataset split is kept: train 887 / validation 122 / test 129 pieces.

## Tokenization (`data/tokenize_midi.py`)

- 22 recorded pitches → 9 drum classes, written as GM pitches: kick 36, side stick 37, snare 38 (head + rimshot), closed hi-hat 42, pedal hi-hat 44, toms 45, open hi-hat 46, crash 49, ride 51.
- MidiTok REMI: 24 positions per beat, 16 velocity levels, no duration, time-signature or tempo tokens. Vocabulary: 223 tokens (many unused, e.g. melodic `Pitch_*` tokens).
- Result: 1.25M tokens (train 997k, validation 122k, test 126k).
- Round trip (`data/roundtrip.py`), all 1,138 files: no hits lost, no drum classes changed; timing error median 5.6 ms / p95 12.2 ms / max 25 ms; velocity error ≤ 4.

## Scripts

- `download.py` — reproducible download.
- `tokenize_midi.py` — cleaning, filtering and tokenization with MidiTok. (Not called `tokenize.py` so it doesn't shadow the standard library `tokenize` module.)
