# Experiment log

One entry per experiment: date, what changed, configuration, results (loss) and listening notes.

---

## 2026-12-11 — First training runs (CPU, tiny preset)
- **Change:** first version of `train.py` and the hand-written Transformer.
- **Configuration:** tiny preset (2 layers, 4 heads, 128 dims, block 256, 0.46M params), batch 16, peak lr 1e-3, warmup 100, cosine to 3e-5, dropout 0.1, Groove MIDI Dataset (REMI drum tokens).
- **Results:**
  - Overfit one fixed batch (300 steps, dropout 0): loss 5.45 → 0.003. Training loop and gradients OK.
  - Real run, 600 steps (~7 min on CPU): val loss 5.44 → 2.17. Resumed from checkpoint to step 650: val 2.17.
  - Val loss is below train loss: dropout is active when measuring train loss, not in evaluation.
- **Listening:** not yet (needs `generate.py`).
- **Conclusion / next step:** pipeline works end to end. Next: sampling + `generate.py`, then a real run on Colab.

---

## 2026-12-11 — Colab T4 speed check (free tier, via Colab CLI from WSL)
- **Change:** first run on Google Colab, driven with the Colab CLI (`colab new --gpu T4`, `colab upload`, `colab exec`). Free account, 0 compute units: the T4 was granted.
- **Configuration:** 60 steps per preset, batch 32, block 512, fp16 autocast. PyTorch 2.14.1+cu130 on the VM.
- **Results:**
  - small (10.9M params): ~0.26 s/step → ~64k tokens/s (~85x the laptop CPU). One pass over the train set (1M tokens) ≈ 16 s.
  - default (25.6M params): ~0.46 s/step → ~35k tokens/s (~100x the laptop CPU). One pass ≈ 28 s.
  - Val loss after 60 steps: small 2.91, default 2.82 (warmup not finished; not comparable to real runs).
- **Listening:** —
- **Conclusion / next step:** speed is not the bottleneck; data is. A 5,000-step run sees ~80 passes over the train set, so overfitting must be watched closely through the validation loss.

---

## 2026-12-11 — Pretrained Anticipatory Music Transformer: drum continuation probe
- **Change:** first test of a pretrained model instead of our own: Stanford CRFM `music-small-800k` (128M) and `music-medium-800k` (360M), Apache-2.0, loaded with `AutoModelForCausalLM` on a Colab T4 (`anticipation` package installed with `--no-deps` on recent transformers). The "token_out_embeddings UNEXPECTED" load warning is harmless: that entry is empty in the checkpoint and the config ties input/output embeddings.
- **Configuration:** prompt = first 4 bars of a drum loop; generate 16 s more; top-p 0.98; 2 seeds. Prompts: Groove MIDI disco 120 BPM, funk 138, afrobeat 94 (drum classes mapped), and a rule-made techno loop at 130 BPM. Outputs re-timed to the prompt tempo locally.
- **Results** (continuation only, vs the real next bars of the same recording):

  | Prompt | Real continuation | Generated (4 runs) |
  |---|---|---|
  | disco 120 | 165 hits, 86% near a 16th, kicks on the beat 97% | 136–175 hits, 78–95%, kicks 89–100%, same drum mix |
  | funk 138 | 239 hits, 76%, kicks 22% | 161–257 hits, 52–72%, kicks 4–37%, same drum mix (ride, pedal hat, snare) |
  | afrobeat 94 | 150 hits, 96%, kicks 72% | 136–146 hits, 54–57% (one run 98% but added bass and other instruments) |
  | techno 130 | — | all 4 runs repeat the loop exactly: coherent but no variation |

  The model sometimes adds non-drum instruments (bass, strings); they are filtered out in the `_drums` files.
- **Listening:** pending.
- **Conclusion / next step:** keeps style, drum mix and density very well; timing is looser on funk/afrobeat; on a static techno loop it just repeats. Decide after listening whether to fine-tune it on drums + techno.

---

## 2026-12-11 — Base model generation speed on the laptop CPU
- **Change:** `music-small-800k` (128M) run locally with the `anticipation` sampler (i7, 10 threads, no GPU).
- **Results:** model load 50 s (first run also downloads 512 MB). Continuation of a 4-bar prompt: 8 s of music (4 bars at 120 BPM) took **183 s**; 16 s of music took **533 s** (~0.3–0.4 notes/s).
- **Conclusion / next step:** unusable as is. The `anticipation` sampler re-runs the whole context for every token (no KV cache). Write our own sampler using Hugging Face's KV cache (`past_key_values`) before connecting the model to Ableton; re-measure.

---

## 2026-12-13 — Fast sampler, techno fine-tuning, base vs fine-tuned
- **Sampler:** `model/amt.py` (KV cache, jumping window, output layer only for valid tokens). 4 bars of a sparse groove: 183 s → 11.5 s on the laptop CPU; dense hard groove ~8 new hits/s. ~50 ms per token is the floor of the 128M model on this CPU (fewer threads or bf16 do not help).
- **Data:** 900 synthetic techno tracks (300 per style, 32 bars) + Groove MIDI train split ×3 → 8,224 sequences of 1,024 tokens (5,192 techno, 3,032 Groove).
- **Fine-tuning:** Colab T4, fp16, batch 16 (4×4 accumulation), lr 5e-5 cosine, 2 epochs = 1,028 steps, 41 min. Val loss 0.489 (pretrained) → 0.324. Note: the in-training val subset was the first 160 sequences (synthetic only); fixed afterwards to a shuffled subset.
- **Evaluation** (`evaluate_techno.py`, 8 seeds per style, 4 seed bars + 8 generated, unquantized):

| Model | Style | Hits/bar (seed) | On grid | Kick 4x4 | Bar repetition | Distinct bars |
|---|---|---|---|---|---|---|
| base | hypnotic | 29.6 (29.0) | 1.00 | 0.98 | 0.75 | 0.27 |
| base | hard groove | 57.1 (57.4) | 0.85 | 0.96 | 0.64 | 0.38 |
| base | industrial | 43.5 (43.3) | 0.98 | 0.99 | 0.59 | 0.38 |
| fine-tuned | hypnotic | 27.0 (29.0) | 1.00 | 0.99 | 0.84 | 0.27 |
| fine-tuned | hard groove | 53.7 (57.3) | 0.94 | 0.79 | 0.54 | 0.52 |
| fine-tuned | industrial | 40.7 (43.2) | 0.98 | 0.87 | 0.58 | 0.50 |

- **Conclusion:** fine-tuning adds variation where the styles need it (distinct bars +35–40% in hard groove and industrial), tightens hard-groove timing, and keeps hypnotic hypnotic (more repetition, as in its data). Side effect: it learned breakdowns but not where they belong in the phrase, so it sometimes drops the kick for several bars → `ensure_kick` in `generate_techno.py` keeps at most 2 kick-less bars. Next: phrase-position awareness (prompts aligned to phrase starts, or control tokens) and listening tests.

---

## 2026-12-13 — Structure mode (kick as anticipated control)
- **Change:** `--lock kick`: the kick of the rule-based arrangement is given to the fine-tuned model as AMT anticipated controls (revealed 5 s ahead); the model plays everything else. Same 8 seeds per style as the previous entry.

| Model | Style | Hits/bar (seed) | On grid | Kick 4x4 | Bar repetition | Distinct bars |
|---|---|---|---|---|---|---|
| fine-tuned + lock kick | hypnotic | 26.9 (28.9) | 1.00 | 0.98 | 0.64 | 0.36 |
| fine-tuned + lock kick | hard groove | 51.6 (57.3) | 0.94 | 0.84* | 0.40 | 0.61 |
| fine-tuned + lock kick | industrial | 39.1 (43.1) | 0.98 | 0.87* | 0.57 | 0.48 |

  \* kick-less bars now come only from the arrangement's breakdowns (end of a phrase), not from the model.
- **Conclusion:** the most varied setting so far (hypnotic distinct bars 0.27 → 0.36, hard groove 0.52 → 0.61) with structure under control. Made it the default in the web page. Density drops ~5–10% vs the seed bars: worth watching by ear.

---

## 2026-12-13 — Bassline and clip variation (first versions)
- **Bass** (`generate_bass.py`, pretrained model, drums as anticipated controls). Problems found and fixed in the sampler:
  1. With nothing forcing time forward, the model jumped straight to the last bars (training data always had an event, or a REST, at least every 1 s) → `max_gap` = 1 s.
  2. It then filled bars with REST (bass "dropping out" for 4–6 bars) → no REST for the bass.
  3. Without REST it stacked thousands of notes on one instant → `min_gap` = a 32nd note (monophonic).
  4. The tonal centre drifted (riff on B in A dorian) → logit bonus for the root (1.5) and the fifth (0.5).
  Result: steady riffs in key that leave space for the kick, after 1–3 hesitant bars. Needs ears.
- **Structure mode bug:** a control exactly at the prompt's end was dropped, so the first kick after the seed bars was missing. Fixed; the structure-mode listening examples were regenerated (the evaluation table above is barely affected: one kick in 8 bars).
- **Clip variation** (`continue_clip.py --mode vary --lock-kick`) on a 4-bar hard-groove loop: bar 1 almost identical (49/52 hits shared), then progressively thinner variations (37/49, 34/52, 32/50 shared).

---

## 2026-12-14 — Phases 4 to 8 (first versions, rules + models, not yet tested inside Live)
- **Set analysis on real sets:** the `.als` parser read two of the author's Live 12.1 sets completely. Key detection on the bigger one: C# minor (confidence 0.74, margin 0.19), consistent with the chord progression it finds (F#m7, C#m7, E, C#sus2). Bugs found while testing: drum racks counted in the key (now excluded by role), a swing estimate inflated by notes played slightly early (now measured as the phase inside the 8th note), a 1-bar GM drum loop without a Drum Rack classified as bass (now recognised by its kick + hat/snare signature).
- **Energy for automation:** the first version (density only) never saw a breakdown in the rule-based arrangements, because hats and percussion keep playing when the kick stops. Energy is now half "kick present" and half density, so a kick-less bar is at most 0.5; filters close and the reverb opens there.
- **Session language round trip:** every generated script parses back to the same statements. `#` only starts a comment after a space, since `F#2` is a pitch.
- **Decoder robustness:** with real sets some targets may not exist (no return track for `send a`, a device not installed, a parameter name not in the dictionary). In non-strict mode (used by `arrange.py` and the server) those statements are skipped with a warning instead of aborting the whole build.
- **Open questions for listening:** how the pad voicings and the automation depths sound in each style; whether Wavetable/Operator default patches are a good enough starting point for the bass (likely not: presets or parameter settings will be needed after `dump_devices.py`).

---

## 2026-12-14 — Song structure, Core Library presets, experimental style
- **Presets:** the instrument chains now load presets that exist in the author's Live 12 Suite Core Library (checked by listing `Resources/Core Library/Devices`), e.g. hypnotic bass *Drift/Dub Techno Bass*, industrial bass *Wavetable/Granite Face*, hypnotic pad *Wavetable/Drifting Ambient Pad*, kits *909 Core Kit*, *AG Techno Kit*, *Lo-Fi Tech Kit*, *Glas Kit*. `load_device` accepts "Device/Preset" to search only inside that device's presets.
- **Songs:** `build_song.py` (112 bars as 5 new scenes). The intro and outro reuse the kick and hats of the grooves, the breakdown keeps hats and percussion without kick/snare, and the automation is computed over the whole song then cut per clip.
- **Experimental:** rule-based skeleton (euclidean kick always starting on 1, displaced backbeat, hats on a 3/5/6-step cycle and percussion on a 10/12/14-step cycle drifting against the bar, ratchets, scattered kick-less bars). In structure mode the kick, clap and snare come from the rules (the fine-tuned model never saw this style). Bar 0 is four-on-the-floor in fewer than half of the seeds by design.

---

## 2026-12-14 — Learning the author's automation
- `python musicai.py learn` on the author's two sets: 68 envelopes with at least 4 points (66 from Tmardocompai). After simplification (RDP, 0.02) the author's filter moves are short and deep: median ramp 1 bar, median hold 0.8 bars, depth 0.46 of the range, about one jump per 8 bars; space (reverb / sends) moves 0.09 per ramp with 1.4-bar holds; macros are drawn almost as gates (3.2 jumps per 8 bars). The generated lanes were slower and shallower (hypnotic: wobble depth 0.12 over 16 bars).
- With the profile, the same hypnotic bass filter lane went from 25 points in 0.58–0.77 to 48 points in 0.47–0.81. The profile only blends halfway into the style's pace (`weight=0.5`) so the styles stay distinct.

---

## 2026-12-14 — Groove templates
- `analysis/groove.py` learns a 16-step template (mean offset from the grid and relative velocity per 16th) from drum clips and applies it to generated drums (`--groove`, kick left on the grid). On the hard-groove arrangement it reads swing +0.094 of a 16th, in the range the rule generator used (0.08–0.22).
- The author's own drums (Tmardocompai, 32 drum clips, 168 BPM) are played freely: only 3% of the notes fall within 7 ms of a 16th and 11% within 0.2 of a 16th (the best fitting grid is 32nds, 40%). A 16th template learned from that would be noise, so clips need half their notes within 0.2 of a step; `--free` overrides it. A better model of free playing (per-hit timing distributions) is future work.

---

## 2026-12-14 — CPU speed of the model (negative result)
- One decoding step of the 128M-parameter model takes ~33 ms on this CPU (about 30 tokens/s, 10 threads; 4 threads 27/s, 2 threads 23/s). The profile is 56% `addmm` at ~0.35 ms per 768x3072 product with batch 1, i.e. bound by reading the fp32 weights (~0.5 GB per token), plus 19% `cat` from the growing KV cache.
- Dynamic int8 quantization (GPT-2 Conv1D converted to Linear) gave 35 tokens/s, only 17% faster, and changed the predictions a lot (KL 1.09 nats, top-1 agreement 52% on 50 positions), so it is not used. bf16 is far slower (no bf16 hardware path on this CPU). The practical speed-ups stay: rules-only mode for fast drafts, and the GPU (Colab) when available.

---

## 2026-12-14 — The author's harmony for the pads
- `analysis/harmony.py` on the author's sets: 18 chord clips (Tmardocompai; Prototipo1 has none), placed against the set's tonic (C# minor). Roots: i 27%, bIII 22%, iv 17%, bVII 10%, bVI 8%; most common moves bIII->i, i->bIII, iv->i, i->iv, iv->bIII; 63% of the chords are 7ths, 15% sus; a chord usually lasts 1 bar.
- With `--harmony` (or automatically in the server once `generated/harmony.json` exists) the pad follows those moves as a Markov chain from the tonic, snapped to the target scale, and plays 7ths instead of 9ths. A hypnotic pad in F minor (seed 9) became Fm7 for 8 bars then Abmaj7 (i -> bIII), where the style default is i - i - VI - i. The pad still changes chord once per 8-bar phrase (techno pacing), not every bar like the author's songs.

---

## 2026-12-14 — Experimental style with the model
- `arrange.py --style experimental --key D --seed 21` (model, structure mode with kick, clap and snare locked from the rules): 1314 drum hits in 136 s, bass 114 notes in 160 s. The kick stays broken (kick in 29 of 32 bars, 0 bars four-on-the-floor), so the locked parts survive. The model fills the rest with its own techno habits: closed hats 464, tambourine 364, open hats 95. The polymetric hat cycles of the rules are not locked, so the model replaces them with a more regular pattern. Changed: experimental now also locks the hats (the model may not play them), so the polymeter survives and the model only adds percussion.
- Next fine-tune: regenerate `data/raw/techno_synth` (it now includes experimental) before building the dataset, so the model learns the broken kicks and the polymeters too.

---

## 2026-12-14 — Monotone model bass: follow the chords
- Hypnotic bass from the base model (32 bars over fine-tuned drums, F minor, seed 3), share of notes on the root:
  root_bias 1.5 → 100 % (2 pitches), 0.5 → 98 %, 0.0 → 98 %; with the new seed (a turn every second bar): 1.5 → 98 %, 0.5 → 99 %, 0.5 with 4 seed bars → 99 %. The pitch bias hardly matters: the model copies the root-heavy seed and stays there.
- Change: the bass now follows the pad's chords (`techno_bass.follow_chords`): within each chord, notes on the key's root move to the chord's root (nearest octave). The model keeps its rhythm, the harmony moves with the pad (e.g. hypnotic F, F, Db, F per 8 bars). Songs follow each section's own pad.
- Check (rules only, 5 seeds x 32 bars, F): bass notes that belong to the chord sounding in the pad: hypnotic 98 %, hard groove 87 %, industrial 84 %, experimental 79 %. The rest are the styles' passing colours (b2, 4th, 7th), on short notes.
- Stab part added (`data/techno_stab.py`): the pad's chords as rhythm an octave up, entering after the first phrase.

---

## 2026-12-14 — Varying pitched clips with the base model
- `continue_pitched` on clips of the author's set (read only, 168 BPM, first 16 beats, vary, seed 1): Strum (chords, 42 notes) → 13 notes; Coffee Leaf (chords, 20) → 9; Rose Bass (lead, 23) → 20. 2-3 s each on CPU. Every generated pitch class is one the clip already uses. Chord clips come out sparser than the original (fewer, longer chords); to watch in listening tests.
- Density over 3 seeds: Strum (5-voice chords + a melody, 42 notes) → 13-18 notes whatever the instrument program (keys 4, piano 0, strings 48, pad 89); Coffee Leaf (20) → 9-53. The model voices chords with 2-3 notes. Polyphony is now detected by overlapping notes (strummed chords never start together), not by shared onsets.

---

<!-- Template
## YYYY-MM-DD — short title
- **Change:**
- **Configuration:**
- **Results:**
- **Listening:**
- **Conclusion / next step:**
-->
