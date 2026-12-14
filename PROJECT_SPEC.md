# Project: a home-made music generator connected to Ableton Live

> Specification document, written to be worked on with Claude Code.
> Repository language (code, comments, docs, commits): **English**, since the project is meant to be open source.
> Conversation language with the author: **Spanish**.

---

## 0. How Claude Code should work on this project

**The goal is the most capable tool possible** (decided 2026-12-11; the project started as a learning exercise). Therefore:

1. **Work phase by phase.** Do not move on to the next phase until the current one works and has been checked (tests, metrics and listening).
2. **Use the best available building blocks.** Pretrained models, Hugging Face `transformers` and established libraries are preferred over writing things from scratch, as long as their licenses are GPL-3.0-compatible.
3. **Base model: the pretrained Anticipatory Music Transformer** (see section 4), fine-tuned on our data. The hand-written GPT in `model/` stays as a baseline to measure against.
4. **Small, readable code with minimal tests.** Prefer clarity over abstraction.
5. **Never modify or overwrite the author's material in Ableton** (see section 7).
6. **Verify before claiming.** If an Ableton API, a library or a dataset has not been checked, say so and check it before building on top of it.
7. **Ask for confirmation** before downloading large datasets, installing heavy dependencies or touching the Remote Script installed in Ableton.

---

## 1. Project summary

Fine-tune **a pretrained symbolic music model** (originally: train a small model from scratch) that generates symbolic music (MIDI), instruments and automation from **control parameters** (key, BPM, style, mood...), and that:

- **Inserts the result directly into the Ableton Live set that is currently open** (no exporting/importing files).
- **Reads and analyzes the open set** (key, chords, density, devices, automation...).
- **Modifies or extends existing material** generatively (continue, vary, infill, accompany), never destroying the original.

Only **native Ableton devices** are used (no third-party VST/AU).

### Sound goal: organic, enveloping textures

Reference: the **organic, enveloping** sounds of Skrillex's recent tracks (living, warm textures with a lot of movement and space). This is a style reference, not a goal of copying specific tracks, sounds or samples.

What this project can contribute (the model generates MIDI + parameters + automation, not audio):
- **Slow, constant movement:** automation and modulation of filters, wavetable position, grain, drive, panning. "Organic" mostly means the sound is never static (phase 7).
- **Humanization:** unquantized micro-timing, velocity and durations (ties in with hard groove).
- **Generated patches:** parameter sets for native instruments, in layers (pad + texture + transient) (phase 5).
- **Space:** long reverbs, delays, stereo width and automated sends.
- **User material:** load the user's own samples (vocals, foley, field recordings) into Simpler/Sampler/Granulator and generate how they are played and modulated. Much of the organic character comes from real audio sources, which the model does not create.

Candidate native devices (**verify they exist in the Live 12.2 Suite install** with the phase 5 parameter dump): Meld, Wavetable, Drift, Operator, Simpler, Sampler, Granulator III, Corpus, Resonators, Spectral Resonator, Spectral Time, Roar, Hybrid Reverb, Echo, Auto Filter, Saturator.

### What this project is NOT

- It does not use a language model (Claude or any other) in the final product. The model is a symbolic music model, fine-tuned by the author.
- It does not use an MCP server (MCP lets an LLM call tools; there is no LLM here). The bridge to Ableton is direct.
- It does not generate Suno-style audio. It generates **MIDI + parameters + automation**; the sound comes from Ableton's instruments.
- It does not depend on paid services. Budget: ~€0.

### License

The project is open source under **GPL-3.0-or-later** (it was MIT until this change). Any reused code, model weights or libraries must have a GPL-3.0-compatible license (e.g. MIT, BSD, Apache-2.0); non-commercial licenses such as CC BY-NC-SA are not compatible.

---

## 2. Constraints and the author's environment

| Aspect | Value |
|---|---|
| Ableton | **Live 12.2 Suite** (confirmed). Max for Live: **confirmed**, shows up in Live's browser and its devices load and run |
| Operating system | **Windows** (confirmed). Remote Scripts live in Ableton's User Library (typically `Documents\Ableton\User Library\Remote Scripts`; verify the real path) |
| Local hardware | Laptop with an i7 and **Intel Iris Xe** (no CUDA) |
| Training | **Free Google Colab** (T4-class GPU, limited sessions) |
| Budget | Practically zero |
| Initial musical style | **Techno** (confirmed). Substyles: **hard groove, industrial techno and hypnotic techno**, plus **experimental electronic** (confirmed) |

Implications:
- Local (CPU): development, debugging with mini-models, tokenization, inference of small models, Ableton bridge, interface.
- Colab: real training runs only. **Frequent checkpoints to Google Drive** (sessions get cut off).
- Base model: **128M parameters** (Anticipatory Music Transformer small); fine-tuning on Colab with mixed precision. Generation must stay usable on the laptop CPU (measure it).

---

## 3. Overall architecture

```
┌────────────────────┐
│  Interface         │  CLI → local web app → (optional) Max for Live device
└─────────┬──────────┘
          │ local HTTP
┌─────────▼──────────┐
│  Local server      │  FastAPI: analyze / generate / continue / vary / accompany
│  (Python)          │
│  ├─ Model          │  Pretrained music Transformer, fine-tuned (HF transformers)
│  ├─ Tokenizer      │  Anticipatory event encoding + seconds ↔ beats conversion
│  ├─ Decoder        │  Tokens → session events (deterministic, no AI)
│  └─ Analyzer       │  Key, chords, density... (classic algorithms)
└─────────┬──────────┘
          │ local TCP socket (loopback)
┌─────────▼──────────┐
│  Remote Script     │  Python running inside Ableton (Control Surface)
│  (inside Live)     │  Accesses the Live Object Model (LOM)
└─────────┬──────────┘
          │
   Open Ableton set
```

**Key design principle:** the model and the logic live in a local server; interfaces are thin, interchangeable clients. Moving from CLI to web to Max for Live must not require touching the model.

### Remote Script and threading

- Live's API **can only be used from Live's main thread**. The Remote Script must receive commands on a separate thread (socket server) and queue them onto the main thread (for example with `schedule_message`). Getting this wrong causes hangs or random failures.
- The Remote Script is installed in the *Remote Scripts* folder of Ableton's User Library and enabled in *Options → Settings → Link, Tempo & MIDI → Control Surface* (in Live 12 "Preferences" is called "Settings"). Debug via Ableton's `Log.txt`.
- **Existing reference:** the open source project **AbletonMCP** (https://abletonmcp.com/, MIT license, by Wouter Stierhout) includes a Remote Script with loopback socket communication and covers session, tracks, clips, devices and automation. Options: (a) study it as a reference, (b) reuse its Remote Script, (c) write a minimal one of our own. **Before reusing it, read its code, check compatibility with the author's Live version and respect the license.** Default decision: study it and reuse/adapt only what is needed.

---

## 4. Model design

### 4.0 Base model (decided 2026-12-11)

**Anticipatory Music Transformer** (Thickstun et al., Stanford CRFM), checkpoint `stanford-crfm/music-small-800k`:
- 128M-parameter GPT-2-style model, loaded with Hugging Face `AutoModelForCausalLM`; code and weights under Apache-2.0 (GPL-3.0-compatible). Pinned helper package: `anticipation` at commit `af37397`.
- Pretrained on the Lakh MIDI Dataset; supports continuation and **anticipatory infilling** (generation conditioned on future "control" events), which covers continue / vary / fill / accompany (phase 6).
- Encoding: each note is 3 tokens (arrival time, duration, instrument × pitch); time in **seconds** at 10 ms resolution; drums are instrument 128 (MIDI channel 10); context 1024 tokens (~340 notes).
- Consequences: outputs must be converted from seconds to beats at the set's tempo to sit on Ableton's grid; the sampler cannot be restricted to drums, so non-drum output is filtered out.
- First probe (`experiments/LOG.md`, 2026-12-11): continues real drum grooves convincingly (disco close to the real recording); repeats a static techno loop with no variation, so it needs fine-tuning on techno.

The original plan below (MidiTok REMI tokens and a hand-written GPT) is kept as the baseline.

### 4.1 Representation (original plan, baseline)

Token sequence with this structure:

```
[CONTROL tokens] [SESSION/EVENT tokens] [EOS]
```

**Control tokens (conditioning):** key, mode, BPM (quantized into ranges), style, mood, instrument, number of bars.

**Events (phase 2):** MIDI notes via MidiTok (REMI or similar; evaluate BPE over musical tokens to compress sequences).

**Session language (phases 5–7), extending the sequence with events such as:**

```
TRACK name=pad device=Wavetable
NOTE pitch=C3 pos=1.0 dur=4.0 vel=80
AUTOMATE param=Filter_Freq points=[(bar1,0.2),(bar4,0.7),(bar8,0.3)]
```

A **deterministic decoder** (plain code) translates those events into Remote Script calls.

### 4.2 Architecture (baseline)

- **Decoder-only** Transformer written by hand in PyTorch (embeddings, multi-head causal attention, MLP, LayerNorm, residuals), in `model/`.
- 0.5–26M parameters (presets in `train.py`). Used as a baseline for the fine-tuned base model.
- Training: next-token cross-entropy, AdamW, warmup + decay, mixed precision, gradient clipping, periodic checkpoints to Drive.
- Sampling: temperature, top-k, top-p; try and compare.

### 4.3 Training tasks for editing (phase 6)

- **Infilling:** mask bars and reconstruct them.
- **Continuation** of a given clip.
- **Variation** of a clip.
- **Accompaniment:** melody → bass / chords / drums (paired data).

### 4.4 Evaluation

- Quantitative: validation loss/perplexity, simple metrics (pitch distribution, key consistency, repetition, rhythmic density).
- Qualitative: listen to samples in Ableton and keep an experiment log (what changed and how it sounded).
- Detect overfitting (memorization) by comparing generations with the dataset.

---

## 5. Data

| Need | Candidate source | Notes |
|---|---|---|
| General MIDI music | Lakh MIDI, MAESTRO (piano), Nottingham (folk), others | **Verify the license and terms of use** of each |
| MIDI with text descriptions (phase 8, optional) | MidiCaps-like datasets | Verify existence, size and license before using |
| Automation/effects | CC messages from MIDI files; **the author's own `.als` projects** (gzip-compressed XML, containing envelopes and devices); **synthetic** data (ramps, LFOs, sweeps) | The scarcest and most hand-made part of the project |

Rules:
- Store the dataset **already tokenized** (`.npy`/`.pt`) on Drive so preprocessing is not repeated.
- Split train/validation/test **by piece**, not by fragment, to avoid leakage.
- Document origin, license and filters applied in `data/README.md`.

---

## 6. Project phases

Each phase ends with something that works and can be tested. Do not move to the next phase without meeting the acceptance criteria.

### Phase 1 — Data and tokenization
**Focus:** understand the data and what a musical token is.
- Download a MIDI dataset in the chosen style.
- Clean, filter and tokenize with MidiTok.
- Exploratory analysis: distribution of notes, durations, keys, lengths.
- Save the tokenized dataset.

**Acceptance:** tokenized dataset reproducible with a script; short report with statistics; able to go back from tokens to MIDI and listen to it.

### Phase 2 — Model
**Focus:** a model that generates good drum patterns in the target styles.
- Done (baseline): hand-written Transformer, training loop, sampling, `generate.py`.
- Done: pretrained Anticipatory Music Transformer adopted as the base model (section 4.0). Its reference sampler needs 183 s for 4 bars on the laptop CPU; our sampler (`model/amt.py`: KV cache, jumping window, output layer only for valid tokens, drums-only constraint) is ~16x faster.
- Done: rule-based generator of techno drum patterns (`data/techno_patterns.py`: hard groove, industrial, hypnotic) with layers, mutations, fills, breakdowns and slow evolution: the missing techno data.
- Done: fine-tuning data (`data/amt_dataset.py`: synthetic techno + Groove MIDI in the pretraining format) and loop (`finetune_amt.py`, Colab T4).
- Done: style and tempo conditioning **by prompt**: rule-based seed bars in the requested style and tempo, which the model continues (`generate_techno.py`). AMT has no velocity, so velocities are restored from per-(drum, 16th position) statistics (`model/velocity.py`).
- Done: objective comparison script (`evaluate_techno.py`: density, grid, four-on-the-floor, bar repetition, distinct bars).
- Done: structure mode (`--lock kick`): rule-based parts as AMT anticipated controls, so the arrangement (breakdowns on phrase boundaries) comes from the rules and the variation from the model.
- Done (first version): bassline locked to the drums (`generate_bass.py`): drums as anticipated controls, rule-based seed bars in the key, pretrained model restricted to the bass instrument, the scale, one note at a time, with a pull towards the root.
- Next: listening tests; control tokens for style/energy if prompting proves too weak; a techno bass fine-tune if the pretrained bass is not convincing.

**Acceptance:** generates 8–16 bar drum patterns in the requested style that vary instead of looping, judged against the baseline by simple metrics and by ear.

### Phase 3 — Ableton bridge (writing)
**Focus:** integration with the open set.
- Remote Script (study/adapt AbletonMCP or write a minimal one) with a socket server and correct main-thread handling.
- Python client that sends commands: create MIDI track, create clip, write notes.
- Small CLI: `generate --key Am --bpm 130 --style hypnotic --bars 8` → a new clip appears in the open set.
- Terminal test client to debug without the model.

**Status (2026-12-13):** written and tested outside Live (fake object model + real socket server): `ableton/remote_script/MusicAI` (own minimal Remote Script, decision 3), `ableton/client.py`, `ableton/dev_console.py`, `ableton/install.py`, `generate_techno.py --ableton`, and the local server `server/app.py` (standard library HTTP instead of FastAPI: no extra dependency). Pending: first test inside Live 12.2 by the author.

**Acceptance:** a generation shows up as a new clip in the open set, without exporting files, and can be undone.

### Phase 4 — Reading and analyzing the set
**Focus:** understand the user's set (no heavy ML).
- Live reading via the Remote Script: tracks, clips, notes, devices, parameters, tempo, current selection.
- Offline reading of `.als` files (gzip + XML).
- Analysis: key/scale detection (e.g. Krumhansl profiles), chords, density, range, rhythm, summary of devices and automation.
- Text/JSON report.

**Acceptance:** `analyze` produces a correct report on a real set of the author's, validated by hand.

**Status (2026-12-14):** built. `analyze.py` (`--live`, `--als`, `--midi`), `analysis/` (Krumhansl key with modal flavour, chords per bar, roles, rhythm and swing, devices, automation). The `.als` parser was checked on two of the author's sets (Live 12.1, schema 12.0_12120): tempo, 19 tracks, devices inside racks, session/arrangement clips and automation targets all read correctly; the detected key of one (C# minor, chords F#m7 / C#m7 / E) matches its harmony. Pending: validation by the author; Live reading tested only against a fake object model.

### Phase 5 — Native instruments and devices
**Focus:** basic sound design.
- Load native devices by name (Wavetable, Operator, Drift (check it exists in 12.2 Suite), Simpler, Drum Rack; effects: Auto Filter, EQ Eight, Compressor, Reverb, Echo, Saturator, Utility). For the organic sound goal (section 1), add Meld, Granulator III, Corpus, Spectral Resonator, Roar and Hybrid Reverb, checking first that they are installed.
- A tool that **dumps every parameter** of each device (name, range, default value, quantized or not), and use that dump to build a **device dictionary** (aliases, useful ranges, what each parameter does). Real documentation for the installed version.
- Extend the session language with `TRACK`/`DEVICE`.

**Acceptance:** the model/decoder creates a track with the chosen device and notes inside it.

**Status (2026-12-14):** built. Remote Script protocol 3 (`load_device`, `set_device_parameter`, `add_automation`, `delete_device`/`delete_track` only on tracks MusicAI created in the current session), `session/devices.py` (device dictionary with candidate parameter names and fuzzy fallback), `session/language.py` + `session/decoder.py` (session language), `run_session.py`, `dump_devices.py`. Parameter names in the dictionary are from documentation and must be confirmed with `dump_devices.py` inside Live 12.2.

### Phase 6 — Generative editing of existing material
**Focus:** condition the model on the user's content.
- Train with infilling, continuation, variation and accompaniment tasks (section 4.3).
- Server actions: `continue`, `vary`, `fill`, `accompany`, applied to the selected clip/track.
- The result always goes to a **new clip**.

**Acceptance:** on a real clip, generates a continuation or variation coherent in key and rhythm.

**Status (2026-12-14):** continue and vary (drum clips), accompany (bass with the model, pad with rules, in the set's detected key), transpose into a new clip: in `continue_clip.py` and the server (`/vary`, `/accompany`, `/transpose`). No dedicated training for these tasks yet (the pretrained model's anticipation covers continuation and accompaniment). Fill (end of a loop) and infill (bars in the middle of a clip, with the following material as anticipated controls) added the same day. Also: continue / vary of pitched clips (chords, bass, lead) with the base model limited to the clip's pitch classes and range; accompany with stabs; on a chord clip, the bass and stabs follow its chords (`accompany.py`, also offline on a `.als`).

### Phase 7 — Automation and effects
**Focus:** generate musically meaningful automation curves.
- Data: synthetic + MIDI CC + the author's `.als` files.
- Extend the session language with `AUTOMATE`.
- Write envelopes into clips via the API.

**Acceptance:** generates filter/reverb/volume sweeps coherent with the music, written as real clip automation.

**Status (2026-12-14):** built with rules, not learned: `automation/curves.py` (organic movement, structure-aware lanes driven by per-bar drum energy), `data/techno_pad.py`, and `arrange.py`, which builds drums + bass + pad + stab (`data/techno_stab.py`, the pad's chords as rhythm; the bass follows the same chords) with native device chains and their automation as a session script. `automation/learn.py` learns the author's automation habits from their `.als` envelopes (read only): per kind of parameter (filter, space, macro, gain) how long holds and ramps last, how big a sweep is and how often values jump. With the profile (`--profile`, or automatically in the server and `musicai say` once `generated/automation_profile.json` exists) the filter and space lanes move at the author's depth and pace and get the author's typical sweeps and jumps. `build_song.py` adds song structure: intro, groove A, breakdown, groove B and outro as new scenes, with automation computed over the whole song.

### Phase 8 — Interface and language
**Focus:** user experience.
- **8a. Full CLI** (exists since phase 3).
- **8b. Local web app** (FastAPI + simple frontend): control selectors, action buttons, set report, reading Ableton's current selection.
- **8c. Grammar-based commands** (`transpose track 2 +3`, `filter track 1 = 0.4`) for deterministic edits.
- **8d. Keywords → tags** with rules ("dark", "slow", "in A minor").
- **8e. (Optional) Small text encoder**, pretrained and frozen (MiniLM-like, ~22M), to condition on phrases; or a small intent classifier.
- **8f. (Optional) Max for Live device** (Suite is available) as a thin layer calling the local server.

**Acceptance:** the full workflow can be used from the web app without touching the terminal.

**Status (2026-12-14):** 8a, 8b, 8c and 8d built (web page with text prompts, full track, drums, selected-clip actions, analysis; English/Spanish commands and keyword prompts in `interface/prompt.py`). 8a also has a single entry point, `musicai.py` (subcommands and `say "..."`). 8f: a Max for Live bridge (`m4l/`: a Node for Max script, tested against the server, and a patch not yet opened in Max). 8e (text encoder) not started: keyword prompts cover the vocabulary so far.

---

## 7. Safety of Ableton sets

- **Never overwrite or delete** existing material. All output goes to **new** tracks/clips, or to a duplicate of the original clip.
- Recommend **saving the set first** before any test; test on throwaway sets.
- Validate parameters (ranges, existing ids) before calling the API; clear errors, not opaque exceptions.
- Operations undoable whenever possible (Ctrl+Z in Live).
- A `--dry-run` mode that shows what would be done without touching the set.

---

## 8. Proposed repository layout

```
music-ai/
├── README.md
├── PROJECT_SPEC.md          # this document
├── pyproject.toml
├── data/
│   ├── README.md            # sources, licenses, filters
│   ├── download.py
│   ├── tokenize_midi.py     # not "tokenize.py": it would shadow the stdlib module
│   └── explore.ipynb
├── model/
│   ├── transformer.py       # hand-written architecture
│   ├── dataset.py
│   └── sampling.py
├── train.py                 # training loop with checkpoints
├── generate.py              # tokens → .mid
├── session/
│   ├── language.py          # session language definition
│   └── decoder.py           # events → Ableton commands
├── analysis/
│   ├── key_detection.py
│   ├── chords.py
│   └── als_parser.py
├── ableton/
│   ├── remote_script/       # runs inside Live
│   ├── client.py            # socket client
│   └── dev_console.py       # terminal test client
├── server/
│   └── app.py               # FastAPI
├── ui/
│   └── web/                 # phase 8b
├── notebooks/
│   └── colab_train.ipynb    # launcher only: clones the repo and runs train.py
├── tests/
└── experiments/
    └── LOG.md               # experiment log
```

Conventions:
- Code lives in Git; the Colab notebook only **clones the repo and launches** `train.py`.
- Every experiment is recorded in `experiments/LOG.md` (configuration, loss, listening notes).

---

## 9. Risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Live's main thread mishandled | Hangs/random failures | Queue + `schedule_message`; test client; study AbletonMCP |
| Device parameters with technical names | The model/decoder doesn't know what to move | Automatic dump + curated dictionary (phase 5) |
| Little automation data | Weak phase 7 | Synthetic data + CC + own `.als` files; start with simple cases |
| Colab cuts sessions | Lost training | Checkpoints every few minutes, resumable training |
| Long-range drift in generation | Incoherent music | Longer context, better tokenization, section-by-section generation |
| Damage to real sets | Lost work | Section 7 |
| Compatibility across Live versions | Script doesn't work | Confirm the installed version; test on an empty set first |
| Dataset licenses | Legal problems | Document and verify every dataset |
| Scope creep | Project never finished | Respect acceptance criteria; every phase delivers something usable |

---

## 10. Open decisions (ask the author before the indicated phase)

1. ~~Initial musical style~~ → **resolved: techno**, substyles **hard groove, industrial and hypnotic**, plus **experimental electronic**. First single track: **drums** (kick, hi-hats, percussion), the core of all three techno substyles; the **bassline** comes next, then multitrack.

> **Implications of the chosen substyles:**
> - **Hard groove:** very percussive (congas, bongos, claps, rides), looped patterns with *swing* and ghost notes, ~135–145 BPM. Keep **micro-timing and velocity** (don't fully quantize) because the groove lives there.
> - **Industrial:** distorted kicks, noise and metallic textures, ~130–150 BPM. Much of the character is **timbre** (Saturator, Auto Filter, Reverb): it weighs more on phases 5 and 7 than on the notes.
> - **Hypnotic:** very repetitive loops with slow, subtle evolution, ~125–135 BPM. Ideal for a small model; the interest lies in **minimal variation across many bars** and in automation.
> - **Experimental electronic:** irregular rhythms, non-4/4 meters, little grid. The hardest to model and to find as MIDI: **leave it for later**, once the model works on techno, or treat it as a style token with little data.
> - BPM control-token range: ~120–150 covers the three techno substyles; experimental may need separate ranges.

> **Techno-specific implications (keep in mind in phases 1–2 and 7):**
> - Narrow typical tempo (roughly 120–150 BPM depending on substyle): the BPM token can have few ranges and the rhythmic grid is very regular (mostly 16ths, 4/4).
> - **Drums and rhythm** are the core: four-on-the-floor kick, hi-hats, percussion. Patterns are short (1–4 bars) and repeat, so small models learn them well.
> - The **bass** is usually a repetitive line of few notes and harmonic melody is minimal, which reduces tokenization complexity.
> - Much of the musical interest is in **timbre evolution and automation** (filters, resonance, reverb, delays, volume per section), which maps directly onto phase 7.
> - Techno MIDI datasets are scarce and of uneven quality (many are loose loops or transcriptions). **Look for sources with genre labels** or hand-curate a subset, checking licenses; don't assume a large, clean dataset exists. **Synthetic data** (rule-generated patterns with variations) is a valid complement.
> - For structure, consider typical techno section tokens (intro, build-up, drop, breakdown, outro) in later phases.

> **Implications of electronic music in general (keep in mind in phases 1–2):**
> - Electronic music is **multitrack by nature** (drums, bass, chords, lead). That requires multitrack tokenization (check which schemes MidiTok offers) and longer sequences than a piano melody.
> - Much of its character is in **drums and rhythm** (percussion on MIDI channel 10, repetitive patterns) and in **sound design/automation**, which is exactly what this project is after.
> - Electronic MIDI datasets tend to be **less clean** than piano or classical ones, and the big ones (e.g. Lakh MIDI) **lack reliable genre labels**: filter, label, or use sources with genre (check availability and license). Curating a subset will probably be needed.
> - Upside: electronic music is very **repetitive and loop-based**, which helps a small model produce coherent results.
2. ~~Live version and OS~~ → **resolved: Live 12.2 Suite on Windows.** Max for Live also confirmed. Still pending: check which native devices this version includes.
3. ~~Reuse the AbletonMCP Remote Script or write a minimal one~~ → **resolved: own minimal Remote Script** (`ableton/remote_script/MusicAI`), same loopback-socket idea, with a main-thread queue drained in `update_display`; GPL-3.0-or-later. Note: the AbletonMCP site says it is validated on Live 12.4.16 and supports Live 11 and 12; **test it on 12.2** (some features, like VST/AU support, are 12.3/12.4-only and don't affect this project, which uses native devices only).
4. **Control-token vocabulary** (which styles and moods) → during phase 2.
5. **Which native devices to prioritize** given the installed edition/version → before phase 5.

---

## 11. First concrete step

Phase 1, no GPU and no Ableton:
1. ~~Narrow down the techno substyle and start with a single track~~ → done (hard groove / industrial / hypnotic; drums first).
2. ~~Create the repository with the layout from section 8~~ → done.
3. Choose and download a MIDI dataset (checking its license). Candidates in `data/README.md`.
4. Tokenize with MidiTok and do the exploratory analysis.
5. Check the round trip: MIDI → tokens → MIDI, and listen to it.
