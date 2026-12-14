"""Rule-based stabs and arpeggios that follow the pad's chords.

The pad holds the harmony; the stab plays it as rhythm, an octave above:
    hypnotic      dub-techno chord stabs on the offbeats, a 2-bar call that echoes (Echo does the rest)
    hard_groove   short syncopated chord hits
    industrial    single dissonant notes (root, b2, b5) on a euclidean 16th pattern
    experimental  chord tones as an arpeggio on euclidean rhythms that rotate every 4 bars

The first phrase is left empty, so the stab enters after the groove is set.

    python data/techno_stab.py --style hypnotic --key F --bars 32
"""

import argparse
import random
import sys
from pathlib import Path

from symusic import Note, Score, Tempo, Track

sys.path.insert(0, str(Path(__file__).resolve().parent))
from techno_bass import SCALES, STYLE_SCALE, euclid_steps, parse_key  # noqa: E402

TPQ = 480
STEP = TPQ // 4
BAR = 16 * STEP
STAB_PROGRAM = 81            # General MIDI "Lead 2 (sawtooth)" (0-based)
STAB_RANGE = (60, 84)


def _chord_at(pad: Score, tick: int) -> list[int]:
    """Pitches of the pad's main track sounding at `tick` (scaled to this module's TPQ)."""
    if not pad.tracks:
        return []
    k = TPQ / pad.ticks_per_quarter
    return sorted(n.pitch for n in pad.tracks[0].notes
                  if n.time * k <= tick + 1 < (n.time + n.duration) * k + 1)


def _lift(pitches: list[int]) -> list[int]:
    """The chord moved into the stab register (an octave or two up), lowest voice first."""
    out = []
    for p in pitches:
        while p < STAB_RANGE[0]:
            p += 12
        while p > STAB_RANGE[1]:
            p -= 12
        out.append(p)
    return sorted(set(out))


def stab(style: str, key: str, pad: Score, bars: int, bpm: float, seed: int = 0, scale: str | None = None,
         rest_bars: int = 8) -> Score:
    rng = random.Random(seed)
    root_pc = parse_key(key)
    scale = scale or STYLE_SCALE[style]
    steps = SCALES[scale]
    track = Track("Stab", STAB_PROGRAM, False)

    def add(step, pitch, length, vel):
        track.notes.append(Note(round(step * STEP), max(1, round(length * STEP)), pitch, vel))

    call = None
    rhythm = []
    for bar in range(rest_bars, bars):
        base = bar * 16
        chord = _lift(_chord_at(pad, bar * BAR)) or _lift([60 + root_pc, 60 + root_pc + steps[2], 60 + root_pc + 7])
        if style == "hypnotic":
            if bar % 8 == 0 or call is None:           # a new 2-bar call each phrase
                call = sorted(rng.sample([2, 6, 10, 14, 18, 22, 26, 30], rng.choice([2, 3, 3, 4])))
            for s in call:
                if base // 16 % 2 == s // 16:          # the steps of this bar of the call
                    vel = 92 if s % 4 == 2 else 78
                    for p in chord[:3]:
                        add(base + s % 16, p, 0.9, vel + rng.randint(-6, 6))
        elif style == "hard_groove":
            hits = [s for s in (3, 6, 11, 14) if rng.random() < 0.6] or [6]
            for s in hits:
                for p in chord[:3]:
                    add(base + s, p, 0.6, rng.choice([88, 100, 112]))
        elif style == "industrial":
            if bar % 4 == 0 or not rhythm:
                rhythm = euclid_steps(rng.choice([5, 7]), 16, rng.randrange(16))
            low = chord[0] - 12 if chord[0] - 12 >= 48 else chord[0]
            colours = [low, low + 1, low + 6, low + 12]
            for s in rhythm:
                add(base + s, rng.choice(colours), 0.5, rng.choice([90, 105, 120]))
        else:  # experimental: arpeggio
            if bar % 4 == 0 or not rhythm:
                rhythm = euclid_steps(rng.choice([5, 7, 9]), 16, rng.randrange(16))
            tones = chord + [p + 12 for p in chord if p + 12 <= STAB_RANGE[1] + 12]
            i = rng.randrange(len(tones))
            for s in rhythm:
                add(base + s, tones[i % len(tones)], rng.choice([0.5, 0.9, 1.4]), rng.choice([80, 96, 110]))
                i += rng.choice([1, 1, 2, -1])
    score = Score(TPQ)
    score.tempos.append(Tempo(0, float(bpm)))
    score.tracks.append(track)
    return score


def main(argv=None) -> None:
    from techno_pad import pad as make_pad
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--style", choices=list(STYLE_SCALE), default="hypnotic")
    ap.add_argument("--key", default="F")
    ap.add_argument("--bars", type=int, default=32)
    ap.add_argument("--bpm", type=float, default=130)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="generated/stab.mid")
    args = ap.parse_args(argv)
    pads = make_pad(args.style, args.key, args.bars, args.bpm, args.seed)
    s = stab(args.style, args.key, pads, args.bars, args.bpm, args.seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    s.dump_midi(args.out)
    print(f"{args.out}: {len(s.tracks[0].notes)} notes")


if __name__ == "__main__":
    main()
