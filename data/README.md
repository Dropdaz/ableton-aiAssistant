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

## Filters applied

_(pending)_

## Scripts

- `download.py` — reproducible download.
- `tokenize_midi.py` — cleaning, filtering and tokenization with MidiTok. (Not called `tokenize.py` so it doesn't shadow the standard library `tokenize` module.)
