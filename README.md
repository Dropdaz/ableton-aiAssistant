# ableton-aiAssistant

A small music model, trained from scratch, that generates **symbolic music** (MIDI notes, device parameters and automation) and will connect **directly to the set open in Ableton Live 12**.

- **No LLM.** The model is a small Transformer written by hand in PyTorch and trained on its own data.
- **No audio generation.** It outputs MIDI, parameters and automation; the sound comes from Ableton's own instruments.
- **Native Ableton devices only.** No third-party VST/AU plugins.
- **~€0 budget.** Development on a laptop CPU, training on free Google Colab.

The full specification lives in [PROJECT_SPEC.md](PROJECT_SPEC.md).

## Approach: learning first

This is a learning project as much as a tool. The value is in building each piece and understanding it:

- **Hand-written model.** The decoder-only Transformer (embeddings, causal multi-head attention, MLP, LayerNorm, residuals) is implemented in [model/transformer.py](model/transformer.py), without HuggingFace `transformers`. Libraries are used for MIDI tokenization ([MidiTok](https://github.com/Natooz/MidiTok)) and utilities.
- **Phase by phase.** Each phase ends with something that works and can be tested, and the next one starts only after that.
- **Verify before claiming.** Datasets, licenses and APIs are checked before anything is built on them. Results are measured and logged in [experiments/LOG.md](experiments/LOG.md).
- **Small, readable code** with minimal tests.

## Musical focus

- **Techno:** hard groove, industrial and hypnotic. Experimental electronic comes later, once the model works on techno.
- **Drums first** (kick, hi-hats, percussion), then the bassline, then multitrack.
- **Sound goal:** organic, enveloping textures with constant slow movement, humanized timing and space. The recent work of Skrillex is a style reference only, not something to copy. In this project that means automation, modulation, layered patches for native instruments and humanization, all produced as parameters and MIDI.

## Architecture

```
┌────────────────────┐
│  Interface         │  CLI → local web app → (optional) Max for Live device
└─────────┬──────────┘
          │ local HTTP
┌─────────▼──────────┐
│  Local server      │  analyze / generate / continue / vary / accompany
│  (Python)          │  model + tokenizer + deterministic decoder + analyzer
└─────────┬──────────┘
          │ local TCP socket (loopback)
┌─────────▼──────────┐
│  Remote Script     │  Python running inside Ableton (Live Object Model)
└─────────┬──────────┘
          │
   Open Ableton set
```

The model and the logic live in a local server. Interfaces are thin, interchangeable clients. Today only the data, model, training and generation parts exist; the server, the Ableton bridge and the interfaces are planned.

## Roadmap

| Phase | Goal | Status |
|---|---|---|
| 1. Data and tokenization | Dataset, tokenizer, round trip MIDI → tokens → MIDI | **Done** (2026-12-11) |
| 2. Model with control tokens | Hand-written Transformer, training, sampling, `.mid` output | **In progress** |
| 3. Ableton bridge (writing) | Remote Script + client: generations appear as new clips in the open set | Planned |
| 4. Reading and analyzing the set | Live + offline (`.als`) reading; key, chords, density, devices | Planned |
| 5. Native instruments and devices | Load native devices, parameter dump, device dictionary | Planned |
| 6. Generative editing | Continue, vary, infill and accompany existing clips (always into new clips) | Planned |
| 7. Automation and effects | Musically meaningful automation curves written into clips | Planned |
| 8. Interface and language | Full CLI, local web app, grammar commands, optional Max for Live device | Planned |

### Phase 1 — done

- **Data:** [Groove MIDI Dataset](https://magenta.tensorflow.org/datasets/groove), 1,138 drum performances in 4/4 (13.6 hours played by human drummers).
- **Tokenizer:** MidiTok REMI with 24 positions per beat, 16 velocity levels and no durations. The 22 recorded pitches are grouped into 9 drum classes (kick, side stick, snare, closed/pedal/open hi-hat, toms, crash, ride). The vocabulary has 223 tokens.
- **Round trip verified** on all 1,138 files: no hits lost, no drum classes changed, median timing error 5.6 ms (p95 12.2 ms). Also checked by ear in Ableton.
- Details and statistics are in [data/README.md](data/README.md).

### Phase 2 — in progress

Done so far:
- Token stream for next-token training ([model/dataset.py](model/dataset.py)).
- Hand-written GPT-style Transformer ([model/transformer.py](model/transformer.py)).
- Training loop with AdamW, warmup + cosine decay, gradient clipping, validation, and atomic checkpoints that can be resumed ([train.py](train.py)).
- Sampling with temperature, top-k and top-p ([model/sampling.py](model/sampling.py)), and `.mid` export ([generate.py](generate.py)).
- First CPU runs: the training loop overfits a single batch (loss 5.45 → 0.003), and the `tiny` preset (0.46M parameters) reaches a validation loss of 2.17 after 600 steps.

Next:
- Real training runs on Google Colab.
- Control tokens (style, BPM).
- Rule-generated techno patterns to complement the Groove MIDI Dataset, which has no techno.

## Repository layout

What exists today:

```
├── PROJECT_SPEC.md          full specification
├── pyproject.toml
├── data/
│   ├── README.md            datasets, licenses, statistics
│   ├── download.py          download + extract the Groove MIDI Dataset
│   ├── explore.py           exploratory analysis
│   ├── tokenize_midi.py     drum-class mapping + REMI tokenization
│   └── roundtrip.py         MIDI → tokens → MIDI check
├── model/
│   ├── dataset.py           token stream and batches
│   ├── transformer.py       hand-written Transformer
│   └── sampling.py          temperature / top-k / top-p
├── train.py                 training loop with checkpoints
├── generate.py              checkpoint → .mid files
├── tests/                   pytest tests
└── experiments/LOG.md       experiment log
```

Planned (folders exist as placeholders): `session/` (session language and decoder), `analysis/` (key and chord detection, `.als` parser), `ableton/` (Remote Script and client), `server/` (FastAPI), `ui/web/`, `notebooks/` (Colab launcher).

## Quickstart (Windows)

Requires Python 3.11+ (developed on 3.13). On Windows, use `py` to create the environment.

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install "miditok>=3.1" "torch>=2.6" pytest
```

Data (about 3 MB download, nothing is committed to Git):

```powershell
python data/download.py         # download and extract the Groove MIDI Dataset into data/raw/
python data/explore.py          # optional: dataset statistics
python data/tokenize_midi.py    # tokenize into data/processed/
python data/roundtrip.py        # optional: verify MIDI -> tokens -> MIDI, write listening examples
```

Tests:

```powershell
python -m pytest
```

Training and generation on CPU:

```powershell
# Sanity check: overfit one batch (the loss should drop close to 0)
python train.py --preset tiny --overfit-batch --max-iters 300 --lr 1e-3 --warmup-iters 0 --dropout 0 --out-dir checkpoints/overfit

# Short real run (resumes automatically if checkpoints/tiny already has a checkpoint)
python train.py --preset tiny --max-iters 600 --lr 1e-3 --out-dir checkpoints/tiny

# Generate 4 patterns of 8 bars at 130 BPM into generated/
python generate.py --checkpoint checkpoints/tiny/best.pt --bars 8 --num-samples 4 --bpm 130
```

Model presets in `train.py`:

| Preset | Layers / heads / dims | Context | Parameters | Use |
|---|---|---|---|---|
| `tiny` | 2 / 4 / 128 | 256 | ~0.5M | local debugging |
| `small` | 6 / 6 / 384 | 512 | ~11M | real runs (GPU) |
| `default` | 8 / 8 / 512 | 512 | ~26M | real runs (GPU) |

Drag the generated `.mid` files onto a MIDI track with a Drum Rack in Ableton. The drum classes use standard General MIDI notes (kick 36, snare 38, closed hi-hat 42...).

## Data and licenses

- **Groove MIDI Dataset**, by Google LLC (Magenta), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Attribution: Gillick, Roberts, Engel, Eck and Bamman, *Learning to Groove with Inverse Sequence Transformations* (ICML 2019).
- Datasets, tokenized data, checkpoints and generated MIDI are **not committed**. See [data/README.md](data/README.md) for every source, its license and the filters applied.
- The code is released under the [GNU General Public License v3.0 or later](LICENSE) (GPL-3.0-or-later). You can use, study, modify and share it, including commercially, but any distributed modified version must also be released as source code under the GPL. Versions published before this change remain available under the MIT License.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).
