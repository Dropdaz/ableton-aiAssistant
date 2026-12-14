"""Rule-based pads and drones: the slow, enveloping layer under the groove.

Long chords from the key's scale, one change per phrase, with staggered note
entries and slightly different lengths so the voices breathe instead of
starting and stopping as a block (the "organic" goal in PROJECT_SPEC.md).
Most of the movement comes from automation (automation/curves.py) on the
instrument and effects the pad is played with.

  hypnotic     one chord held for long stretches, i - i - VI - i
  hard_groove  dorian i - IV - i - VII
  industrial   phrygian i - bII - i - i, darker, lower voicing
  experimental phrygian i - bII - v - i, without the 9th
"""

import random

from symusic import Note, Score, Tempo, Track

from techno_bass import SCALES, STYLE_SCALE, parse_key

TPQ = 480
BAR = 4 * TPQ
PAD_PROGRAM = 89            # General MIDI "Pad 2 (warm)" (0-based)
PROGRESSIONS = {             # scale degrees (0-based) of each phrase's chord root
    "hypnotic": [0, 0, 5, 0],
    "hard_groove": [0, 3, 0, 6],
    "industrial": [0, 1, 0, 0],
    "experimental": [0, 1, 4, 0],
}
REGISTER = {"hypnotic": 55, "hard_groove": 57, "industrial": 50, "experimental": 53}  # lowest pad voice, around G2..A2


def chord(root_pc: int, scale: str, degree: int, low: int, voices: int = 4, add9: bool = True,
          seventh: bool = False) -> list[int]:
    """Scale-tone chord on `degree` (stacked thirds), voiced upwards from `low`."""
    steps = SCALES[scale]
    pcs = [(root_pc + steps[(degree + 2 * k) % 7]) % 12 for k in range(3)]   # triad
    if seventh:
        pcs.append((root_pc + steps[(degree + 6) % 7]) % 12)                 # the 7th
    elif add9:
        pcs.append((root_pc + steps[(degree + 1) % 7]) % 12)                 # the 9th: soft colour
    pitches, p = [], low
    for pc in pcs[:voices]:
        while p % 12 != pc:
            p += 1
        pitches.append(p)
        p += 1
    return pitches


def pad(style: str, key: str, bars: int, bpm: float, seed: int = 0, scale: str | None = None,
        phrase_bars: int = 8, harmony: dict | None = None) -> Score:
    """harmony: the author's chord habits (analysis/harmony.py); the phrases then follow the author's
    usual chord moves, and use 7ths instead of 9ths when the author mostly plays 7th chords."""
    rng = random.Random(seed)
    root_pc = parse_key(key)
    scale = scale or STYLE_SCALE[style]
    prog = PROGRESSIONS.get(style, PROGRESSIONS["hypnotic"])
    seventh = False
    if harmony:
        from analysis.harmony import progression
        prog = progression(harmony, SCALES[scale], phrases=max(1, -(-bars // phrase_bars)), seed=seed)
        seventh = harmony.get("qualities", {}).get("seventh", 0) > 0.4
    low = REGISTER.get(style, 55)
    track = Track("Pad", PAD_PROGRAM, False)
    drone = Track("Drone", PAD_PROGRAM, False)
    for i, start_bar in enumerate(range(0, bars, phrase_bars)):
        span = min(phrase_bars, bars - start_bar) * BAR
        degree = prog[i % len(prog)]
        voices = chord(root_pc, scale, degree, low, voices=4, add9=style not in ("industrial", "experimental"),
                       seventh=seventh)
        for v, p in enumerate(voices):
            # staggered entries (up to half a beat), slightly different releases
            delay = round(rng.uniform(0, 0.5) * TPQ) if v else 0
            length = span - delay - round(rng.uniform(0, 0.75) * TPQ)
            vel = int(rng.uniform(58, 80))
            track.notes.append(Note(start_bar * BAR + delay, max(TPQ, length), p, vel))
    # drone: the root an octave below the pad, held across the whole piece in long notes
    root = low - 12 + (root_pc - (low - 12)) % 12
    for start_bar in range(0, bars, 2 * phrase_bars):
        span = min(2 * phrase_bars, bars - start_bar) * BAR
        drone.notes.append(Note(start_bar * BAR, span - TPQ // 4, root, 64))
    s = Score(TPQ)
    s.tempos.append(Tempo(0, float(bpm)))
    s.tracks.extend([track, drone])
    return s
