"""Rule-based techno basslines (seed bars for the model, and a fallback).

  hypnotic     rolling 16ths on the root, octave jumps, slow note changes
  hard_groove  off-beat bass ("and" of every beat) with syncopated pickups
  industrial   dark 16th rumble avoiding the kick, phrygian half-step moves
  experimental sparse euclidean stabs, octave leaps and the flat second, avoiding the kick

Pitches stay in a bass range (MIDI 28-52) of the chosen key and scale.
"""

import random

from symusic import Note, Score, Tempo, Track

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
SCALES = {
    "minor": (0, 2, 3, 5, 7, 8, 10),
    "phrygian": (0, 1, 3, 5, 7, 8, 10),
    "dorian": (0, 2, 3, 5, 7, 9, 10),
}
STYLE_SCALE = {"hypnotic": "minor", "hard_groove": "dorian", "industrial": "phrygian", "experimental": "phrygian"}
BASS_PROGRAM = 38           # General MIDI "Synth Bass 1" (0-based)
BASS_RANGE = (28, 52)
TPQ = 480
STEP = TPQ // 4


def parse_key(key: str) -> int:
    """'A', 'f#', 'Bb' -> pitch class (0 = C)."""
    k = key.strip()
    k = k[:1].upper() + k[1:]
    k = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#"}.get(k, k)
    if k not in NOTE_NAMES:
        raise ValueError(f"unknown key {key!r}; use one of {NOTE_NAMES} (or flats like Bb)")
    return NOTE_NAMES.index(k)


def scale_pitches(root_pc: int, scale: str, lo: int = BASS_RANGE[0], hi: int = BASS_RANGE[1]) -> tuple[int, ...]:
    steps = SCALES[scale]
    return tuple(p for p in range(lo, hi + 1) if (p - root_pc) % 12 in steps)


def root_pitch(root_pc: int) -> int:
    """The root in the low octave of the bass range (E1..D#2)."""
    p = BASS_RANGE[0] + (root_pc - BASS_RANGE[0]) % 12
    return p


def euclid_steps(k: int, n: int = 16, rotation: int = 0) -> list[int]:
    return sorted(((i * n) // k + rotation) % n for i in range(k))


def bassline(style: str, key: str, bars: int, bpm: float, seed: int = 0, scale: str | None = None) -> Score:
    rng = random.Random(seed)
    root_pc = parse_key(key)
    scale = scale or STYLE_SCALE[style]
    root = root_pitch(root_pc)
    degrees = SCALES[scale]
    fifth = root + 7
    alt = [root + degrees[i] for i in (2, 3, 4, 6)]          # 3rd, 4th, 5th, 7th
    track = Track("Bass", BASS_PROGRAM, False)

    def add(step, pitch, length, vel):
        track.notes.append(Note(round(step * STEP), max(1, round(length * STEP)), pitch, vel))

    for bar in range(bars):
        base = bar * 16
        if style == "hypnotic":
            note = root if (bar // 4) % 2 == 0 else rng.choice([root, fifth - 12 if fifth - 12 >= BASS_RANGE[0] else root])
            # every second bar ends with a small turn (7th below or 3rd), so the line breathes
            seventh = root + degrees[6] - 12
            turn = rng.choice([seventh if seventh >= BASS_RANGE[0] else root + degrees[6], root + degrees[2]]) \
                if bar % 2 == 1 and rng.random() < 0.75 else None
            for s in range(16):
                if s % 4 == 0 and rng.random() < 0.8:
                    continue                                 # leave room for the kick
                pitch = note + 12 if s % 8 == 6 and rng.random() < 0.5 else note
                if turn is not None and s in (13, 14):
                    pitch = turn
                add(base + s, pitch, 0.8, 90 if s % 2 else 105)
        elif style == "hard_groove":
            for beat in range(4):
                add(base + beat * 4 + 2, root, 1.6, 110)
                if rng.random() < 0.35:
                    add(base + beat * 4 + 3, rng.choice(alt), 0.8, 85)
            if bar % 4 == 3:
                add(base + 15, rng.choice(alt + [root + 12]), 0.9, 100)
        elif style == "experimental":
            if bar % 4 == 0:      # a new euclidean rhythm every 4 bars
                rhythm = euclid_steps(rng.choice([3, 5, 7]), 16, rng.randrange(16))
            colours = [root, root, root + 12, root + 1, fifth, root + degrees[2]]
            for s in rhythm:
                add(base + s, rng.choice(colours), rng.choice([0.5, 0.9, 1.8]), rng.choice([85, 100, 118]))
        else:  # industrial
            move = root + (1 if bar % 4 == 3 else 0)
            for s in range(16):
                if s % 4 == 0:
                    continue                                 # the kick owns the downbeats
                add(base + s, move if rng.random() < 0.85 else root + 12, 0.7, rng.choice([95, 110, 120]))
    score = Score(TPQ)
    score.tempos.append(Tempo(0, float(bpm)))
    score.tracks.append(track)
    return score


def chord_notes(pad: Score) -> list:
    """Notes of the pad's chord track: the one named "Pad" (not the drone), else the first."""
    track = next((t for t in pad.tracks if t.name == "Pad"), pad.tracks[0] if pad.tracks else None)
    return list(track.notes) if track is not None else []


def follow_chords(bass: Score, pad: Score, key: str) -> Score:
    """The bass moves with the pad's chords: within each chord, notes on the key's root go to the
    chord's root (nearest octave, kept in the bass range). Rhythm, the other notes and the input are
    left alone. Lines played mostly on the root (the model's habit) then follow the harmony."""
    key_pc = parse_key(key)
    chords = chord_notes(pad)
    scale_t = bass.ticks_per_quarter / pad.ticks_per_quarter

    def chord_root(t):
        sounding = [n.pitch for n in chords if n.time * scale_t <= t + 1 < (n.time + n.duration) * scale_t + 1]
        return min(sounding) % 12 if sounding else None

    out = Score(bass.ticks_per_quarter)
    for tempo in bass.tempos:
        out.tempos.append(Tempo(tempo.time, tempo.qpm))
    for tr in bass.tracks:
        new = Track(tr.name, tr.program, tr.is_drum)
        for n in tr.notes:
            pitch = n.pitch
            target = chord_root(n.time)
            if target is not None and pitch % 12 == key_pc and target != key_pc:
                shift = (target - key_pc) % 12
                pitch += shift if shift <= 6 else shift - 12
                while pitch < BASS_RANGE[0]:
                    pitch += 12
                while pitch > BASS_RANGE[1] + 12:
                    pitch -= 12
            new.notes.append(Note(n.time, n.duration, pitch, n.velocity))
        out.tracks.append(new)
    return out
