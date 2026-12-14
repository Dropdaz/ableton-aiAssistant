"""Rule-based generator of techno drum patterns (the techno data no open dataset has).

Each piece is 32 bars (4 phrases of 8) built from layers (kick, hats, claps,
percussion motifs...) that enter and leave between phrases, with per-bar
mutations, fills at the end of phrases, swing and humanized timing/velocity.

Styles:
  hypnotic     125-135 BPM  minimal, slowly shifting euclidean motifs, breathing hats
  hard_groove  135-145 BPM  swung, percussive (congas, bongos, shaker), ghost notes, flams
  industrial   130-150 BPM  driving, extra kicks, fast hats, metallic hits, snare rolls
  experimental 110-160 BPM  broken (euclidean) kicks, displaced claps, polymetric hats and
                            percussion that drift against the bar, glitchy ratchets

Notes use General MIDI drum pitches (what the pretrained base model and Ableton's
Drum Racks expect).

Usage:
    python data/techno_patterns.py --per-style 300            # -> data/raw/techno_synth/
    python data/techno_patterns.py --per-style 2 --out-dir generated/techno_preview
"""

import argparse
import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path

from symusic import Note, Score, Tempo, Track

# General MIDI drum map (subset).
KICK, RIM, SNARE, CLAP = 36, 37, 38, 39
HH_CLOSED, HH_PEDAL, HH_OPEN = 42, 44, 46
TOM_LOW, TOM_MID, TOM_HIGH = 45, 47, 50
CRASH, RIDE, RIDE_BELL = 49, 51, 53
TAMBOURINE, COWBELL = 54, 56
BONGO_HIGH, BONGO_LOW, CONGA_MUTE, CONGA_HIGH, CONGA_LOW = 60, 61, 62, 63, 64
SHAKER, CLAVES = 70, 75

TPQ = 480
STEP = TPQ // 4          # one 16th note in ticks
STEPS_PER_BAR = 16
BARS, PHRASE = 32, 8

STYLES = {
    "hypnotic": dict(bpm=(125, 135), swing=(0.0, 0.06), jitter_ms=3),
    "hard_groove": dict(bpm=(135, 145), swing=(0.08, 0.22), jitter_ms=6),
    "industrial": dict(bpm=(130, 150), swing=(0.0, 0.05), jitter_ms=3),
    "experimental": dict(bpm=(110, 160), swing=(0.0, 0.12), jitter_ms=8),
}
FOUR_ON_THE_FLOOR = ("hypnotic", "hard_groove", "industrial")


@dataclass
class Hit:
    step: float     # position in 16ths from the start of the bar (can be fractional)
    pitch: int
    velocity: int


def euclid(k: int, n: int = 16, rotation: int = 0) -> list[int]:
    """Steps of a Euclidean rhythm: k hits spread as evenly as possible over n steps."""
    return sorted(((i * n) // k + rotation) % n for i in range(k))


def vel(base: float, rng: random.Random, spread: float = 6) -> int:
    return max(1, min(127, round(rng.gauss(base, spread))))


# ---------------------------------------------------------------- layers
# Each layer is built once per piece (its "pattern") and rendered bar by bar.

@dataclass
class Layer:
    name: str
    hits: list[Hit]                       # one bar
    mutate: float = 0.0                   # chance per bar of a small change
    pool: list[int] = field(default_factory=list)  # pitches it may swap to when mutating
    cycle: int = 0                        # > 0: hits repeat every `cycle` 16ths across bar lines
                                          # (polymeter); their steps are positions in the cycle


def kick_layer(style: str, rng: random.Random) -> Layer:
    if style == "experimental":                                      # broken: euclidean, starts on 1
        k = rng.choice([3, 5, 5, 7])
        steps = sorted({0, *euclid(k, 16, rng.randrange(1, 16))})
        return Layer("kick", [Hit(s, KICK, 120 if s == 0 else vel(100, rng, 12)) for s in steps], mutate=0.2)
    hits = [Hit(s, KICK, 120) for s in (0, 4, 8, 12)]
    if style == "industrial" and rng.random() < 0.6:
        hits.append(Hit(rng.choice([3, 7, 14, 15]), KICK, 95))       # extra driving kick
    if style == "hard_groove" and rng.random() < 0.4:
        hits.append(Hit(rng.choice([7, 15]), KICK, 70))              # ghost kick
    return Layer("kick", hits)


def clap_layer(style: str, rng: random.Random) -> Layer:
    if style == "experimental":                                      # displaced backbeat
        pitch = rng.choice([CLAP, SNARE, RIM])
        steps = rng.choice([(6, 14), (4, 11), (7, 12), (10,)])
        return Layer("clap", [Hit(s, pitch, 105) for s in steps], mutate=0.2, pool=[CLAP, SNARE, RIM])
    pitch = rng.choice([CLAP, CLAP, SNARE]) if style != "hypnotic" else rng.choice([CLAP, RIM])
    hits = [Hit(4, pitch, 105), Hit(12, pitch, 108)]
    if style == "hard_groove":                                       # flams
        hits += [Hit(3.85, pitch, 70), Hit(11.85, pitch, 72)]
    return Layer("clap", hits, mutate=0.1)


def hats_layer(style: str, rng: random.Random) -> Layer:
    if style == "experimental":                                      # polymetric: a 3, 5 or 6-step cycle
        cycle = rng.choice([3, 5, 6])
        hits = [Hit(0, HH_CLOSED, 90)] + [Hit(i, HH_CLOSED, 55) for i in range(1, cycle) if rng.random() < 0.5]
        return Layer("hats", hits, mutate=0.15, cycle=cycle)
    if style == "hypnotic" and rng.random() < 0.5:
        steps = range(2, 16, 4)                                      # offbeat 8ths only
    elif style == "hard_groove":
        steps = range(0, 16, 2)                                      # 8ths: the shaker carries the 16ths
    else:
        steps = range(16)
    accent = rng.choice([(2, 95, 60), (4, 90, 55), (2, 85, 70)])     # (period, loud, soft)
    hits = [Hit(s, HH_CLOSED, accent[1] if s % accent[0] == accent[0] // 2 else accent[2]) for s in steps]
    if style == "industrial" and rng.random() < 0.4:
        hits += [Hit(s + 0.5, HH_CLOSED, 45) for s in rng.sample(range(16), 3)]   # 32nd rolls
    return Layer("hats", hits, mutate=0.15)


def open_hat_layer(style: str, rng: random.Random) -> Layer:
    return Layer("open_hat", [Hit(s, HH_OPEN, 88) for s in (2, 6, 10, 14)], mutate=0.05)


def ride_layer(style: str, rng: random.Random) -> Layer:
    if style == "hard_groove":
        hits = [Hit(s, RIDE, 80 if s % 4 == 2 else 62) for s in range(0, 16, 2)]
    else:
        hits = [Hit(s, RIDE_BELL if style == "industrial" else RIDE, 75) for s in (2, 6, 10, 14)]
    return Layer("ride", hits, mutate=0.05)


def motif_layer(style: str, rng: random.Random) -> Layer:
    """Euclidean percussion motif: the hypnotic/industrial signature."""
    pools = {
        "hypnotic": [RIM, CLAVES, COWBELL, CONGA_HIGH, BONGO_HIGH],
        "hard_groove": [CONGA_HIGH, CONGA_LOW, BONGO_HIGH, BONGO_LOW, RIM],
        "industrial": [COWBELL, RIDE_BELL, RIM, CLAVES, TOM_HIGH],
        "experimental": [CLAVES, RIM, TOM_HIGH, COWBELL, CONGA_MUTE],
    }
    pitch = rng.choice(pools[style])
    k = rng.choice([5, 7, 9, 11] if style == "industrial" else [3, 5, 7])
    steps = euclid(k, 16, rng.randrange(16))
    return Layer("motif", [Hit(s, pitch, vel(85, rng, 10)) for s in steps], mutate=0.1, pool=pools[style])


def congas_layer(style: str, rng: random.Random) -> Layer:
    """Busy two-drum hand percussion line with ghost notes (hard groove)."""
    hits = []
    for s in range(16):
        if rng.random() < 0.4:
            ghost = rng.random() < 0.45
            hits.append(Hit(s, rng.choice([CONGA_MUTE, CONGA_HIGH, CONGA_LOW]), 45 if ghost else 90))
    return Layer("congas", hits, mutate=0.25, pool=[CONGA_MUTE, CONGA_HIGH, CONGA_LOW, BONGO_HIGH, BONGO_LOW])


def shaker_layer(style: str, rng: random.Random) -> Layer:
    pitch = rng.choice([SHAKER, TAMBOURINE])
    return Layer("shaker", [Hit(s, pitch, 70 if s % 2 else 50) for s in range(16)], mutate=0.1)


def poly_perc_layer(style: str, rng: random.Random) -> Layer:
    """Euclidean percussion on a 10-14 step cycle, drifting against the 16-step bar."""
    cycle = rng.choice([10, 12, 14])
    pitch = rng.choice([TOM_LOW, TOM_MID, TOM_HIGH, COWBELL, CLAVES, CONGA_HIGH])
    hits = [Hit(s, pitch, vel(85, rng, 12)) for s in euclid(rng.choice([3, 4, 5]), cycle, 0)]
    return Layer("poly_perc", hits, mutate=0.1, pool=[TOM_LOW, TOM_MID, TOM_HIGH, CLAVES], cycle=cycle)


def glitch_layer(style: str, rng: random.Random) -> Layer:
    """Ratchets: bursts of 32nd/64th notes on one or two steps of the bar."""
    hits = []
    for start in rng.sample(range(16), rng.choice([1, 2])):
        n, pitch = rng.choice([2, 3, 4]), rng.choice([RIM, HH_CLOSED, SNARE, CLAVES])
        hits += [Hit(start + i / n, pitch, round(50 + 40 * i / n)) for i in range(n)]
    return Layer("glitch", hits, mutate=0.35, pool=[RIM, HH_CLOSED, SNARE, CLAVES, TOM_HIGH])


def metal_layer(style: str, rng: random.Random) -> Layer:
    steps = euclid(rng.choice([3, 5]), 16, rng.randrange(16))
    return Layer("metal", [Hit(s, rng.choice([COWBELL, RIDE_BELL]), 100) for s in steps], mutate=0.15)


LAYERS_BY_STYLE = {
    "hypnotic": [kick_layer, hats_layer, open_hat_layer, motif_layer, clap_layer, ride_layer],
    "hard_groove": [kick_layer, hats_layer, clap_layer, congas_layer, shaker_layer, ride_layer, motif_layer, open_hat_layer],
    "industrial": [kick_layer, hats_layer, clap_layer, metal_layer, motif_layer, open_hat_layer, ride_layer],
    "experimental": [kick_layer, hats_layer, clap_layer, poly_perc_layer, glitch_layer, motif_layer],
}
CORE = {"kick", "hats"}  # always present outside breakdowns


# ---------------------------------------------------------------- arrangement

def arrangement(layers: list[Layer], style: str, rng: random.Random) -> list[set[str]]:
    """Which layers play in each phrase: build up, peak, optional breakdown, return."""
    extras = [l.name for l in layers if l.name not in CORE]
    rng.shuffle(extras)
    n = len(extras)
    plan = [
        CORE | set(extras[: max(1, n // 3)]),
        CORE | set(extras[: max(2, 2 * n // 3)]),
        CORE | set(extras),
        CORE | set(extras[: max(1, n // 2)]) | {rng.choice(extras)},
    ]
    return plan


def fill(style: str, rng: random.Random) -> list[Hit]:
    """Last-beat(s) fill at the end of a phrase."""
    start = rng.choice([12, 8]) if style != "hypnotic" else 12
    if style == "experimental":                            # accelerating ratchet
        pitch = rng.choice([SNARE, RIM, TOM_MID])
        out, t = [], float(start)
        while t < 16:
            out.append(Hit(t, pitch, round(55 + 65 * (t - start) / (16 - start))))
            t += max(0.25, 1.0 - 0.75 * (t - start) / (16 - start))
        return out
    if style == "hard_groove":
        pitches = [CONGA_HIGH, CONGA_LOW, BONGO_HIGH, TOM_MID]
    elif style == "industrial":
        pitches = [SNARE, SNARE, TOM_LOW, TOM_MID]
    else:
        pitches = [RIM, CONGA_HIGH, TOM_MID]
    length = 16 - start
    return [Hit(s, rng.choice(pitches), round(60 + 60 * (s - start) / length)) for s in range(start, 16)]


def render_bar(layer: Layer, rng: random.Random, bar: int = 0) -> list[Hit]:
    if layer.cycle:   # polymeter: where the cycle falls in this bar
        hits = [Hit(s, h.pitch, h.velocity) for s in range(STEPS_PER_BAR) for h in layer.hits
                if (bar * STEPS_PER_BAR + s) % layer.cycle == h.step]
    else:
        hits = [Hit(h.step, h.pitch, h.velocity) for h in layer.hits]
    if layer.mutate and rng.random() < layer.mutate and hits:
        choice = rng.random()
        if choice < 0.4:                                   # drop a hit
            hits.pop(rng.randrange(len(hits)))
        elif choice < 0.8:                                 # add a ghost/extra hit
            hits.append(Hit(rng.randrange(16), rng.choice(layer.pool or [hits[0].pitch]), 50))
        elif layer.pool:                                   # swap a pitch
            hits[rng.randrange(len(hits))].pitch = rng.choice(layer.pool)
    return hits


def generate_piece(style: str, seed: int) -> tuple[Score, dict]:
    rng = random.Random(seed)
    cfg = STYLES[style]
    bpm = rng.randint(*cfg["bpm"])
    swing = rng.uniform(*cfg["swing"])                     # off-beat 16ths delayed by this fraction of a 16th
    jitter_steps = cfg["jitter_ms"] / 1000 * bpm / 60 * 4  # timing jitter, in 16ths

    layers = [make(style, rng) for make in LAYERS_BY_STYLE[style]]
    plan = arrangement(layers, style, rng)
    breakdown_bars = set()
    if style == "experimental":                            # scattered kick-less bars
        breakdown_bars = {b for b in range(BARS) if b % PHRASE and rng.random() < 0.12}
    elif style != "hypnotic" and rng.random() < 0.6:       # kick-less bars before the last phrase
        breakdown_bars = set(range(3 * PHRASE - rng.choice([1, 2, 4]), 3 * PHRASE))
    hat_lfo_period = rng.choice([8, 16, 32])               # bars, "breathing" hats (hypnotic feel)
    motif_rotate_every = rng.choice([8, 16])               # hypnotic: shift the motif slowly

    track = Track("Drums", 0, True)
    for bar in range(BARS):
        phrase = bar // PHRASE
        active = plan[phrase]
        bar_hits: list[Hit] = []
        for layer in layers:
            if layer.name not in active:
                continue
            if layer.name == "kick" and bar in breakdown_bars:
                continue
            hits = render_bar(layer, rng, bar)
            if layer.name == "motif" and style == "hypnotic":
                shift = bar // motif_rotate_every
                hits = [Hit((h.step + shift) % 16, h.pitch, h.velocity) for h in hits]
            if layer.name == "hats":
                lfo = 0.8 + 0.2 * math.sin(2 * math.pi * bar / hat_lfo_period)
                hits = [Hit(h.step, h.pitch, h.velocity * lfo) for h in hits]
            bar_hits += hits
        if bar % PHRASE == PHRASE - 1 and rng.random() < (0.5 if style == "hypnotic" else 0.85):
            bar_hits = [h for h in bar_hits if h.step < 12 or h.pitch == KICK] + fill(style, rng)
        if bar % PHRASE == 0 and bar > 0 and style in ("hard_groove", "industrial") and rng.random() < 0.7:
            bar_hits.append(Hit(0, CRASH, 105))

        for h in bar_hits:
            step = h.step + (swing if int(h.step) % 2 == 1 and h.step == int(h.step) else 0)
            step += rng.gauss(0, jitter_steps) if h.pitch not in (KICK,) else rng.gauss(0, jitter_steps / 3)
            tick = round((bar * STEPS_PER_BAR + step) * STEP)
            tick = min(max(0, tick), BARS * STEPS_PER_BAR * STEP - STEP // 2)   # stay inside the piece
            track.notes.append(Note(tick, STEP // 2, h.pitch, vel(h.velocity, rng, 5)))

    track.notes.sort(key=lambda n: (n.time, n.pitch))
    score = Score(TPQ)
    score.tempos.append(Tempo(0, float(bpm)))
    score.tracks.append(track)
    meta = {"style": style, "seed": seed, "bpm": bpm, "swing": round(swing, 3),
            "layers": [l.name for l in layers], "plan": [sorted(p) for p in plan],
            "breakdown_bars": sorted(breakdown_bars)}
    return score, meta


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--per-style", type=int, default=300)
    p.add_argument("--out-dir", default=str(Path(__file__).resolve().parent / "raw" / "techno_synth"))
    p.add_argument("--seed", type=int, default=0, help="first seed; piece i of a style uses seed + i")
    args = p.parse_args()

    out = Path(args.out_dir)
    all_meta = []
    for style in STYLES:
        (out / style).mkdir(parents=True, exist_ok=True)
        for i in range(args.per_style):
            seed = args.seed + i
            score, meta = generate_piece(style, seed)
            name = f"{style}/{style}_{seed:05d}_{meta['bpm']}bpm.mid"
            score.dump_midi(out / name)
            meta["file"] = name
            all_meta.append(meta)
    with open(out / "meta.json", "w", encoding="utf-8") as f:
        json.dump(all_meta, f, indent=1)
    print(f"Wrote {len(all_meta)} pieces ({args.per_style} per style, {BARS} bars each) to {out}")


if __name__ == "__main__":
    main()
