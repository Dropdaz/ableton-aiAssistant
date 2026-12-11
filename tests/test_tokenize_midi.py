"""Minimal tests for the drum tokenizer. They don't need the dataset."""

from symusic import Note, Score, Track

from tokenize_midi import (
    HH_CLOSED, KICK, PITCH_TO_CLASS, SNARE,
    build_tokenizer, decode, encode, map_drum_classes,
)

TPQ = 480


def make_score(hits: list[tuple[int, int, int]]) -> Score:
    """hits: (time in ticks, pitch, velocity)."""
    score = Score(TPQ)
    track = Track("drums", 0, True)
    for time, pitch, velocity in hits:
        track.notes.append(Note(time, 60, pitch, velocity))
    score.tracks.append(track)
    return score


def techno_bar() -> list[tuple[int, int, int]]:
    """Four-on-the-floor kick, off-beat closed hi-hat, clap/snare on 2 and 4."""
    hits = []
    for beat in range(4):
        hits.append((beat * TPQ, KICK, 112))
        hits.append((beat * TPQ + TPQ // 2, HH_CLOSED, 80))
    hits += [(1 * TPQ, SNARE, 96), (3 * TPQ, SNARE, 96)]
    return hits


def test_every_class_maps_to_itself():
    classes = set(PITCH_TO_CLASS.values())
    assert len(classes) == 9
    assert all(PITCH_TO_CLASS[c] == c for c in classes)


def test_mapping_merges_edge_and_bow_hi_hat():
    score = map_drum_classes(make_score([(0, 22, 80), (120, 42, 80)]))
    assert [n.pitch for n in score.tracks[0].notes] == [HH_CLOSED, HH_CLOSED]


def test_on_grid_pattern_round_trips_exactly():
    tokenizer = build_tokenizer()
    original = make_score(techno_bar())
    decoded = decode(tokenizer, encode(tokenizer, original), bpm=130)

    def hits(score):
        ticks_per_beat = score.ticks_per_quarter
        return sorted((n.time / ticks_per_beat, n.pitch) for n in score.tracks[0].notes)

    assert hits(decoded) == hits(original)
    assert decoded.tracks[0].is_drum
    assert round(decoded.tempos[0].qpm) == 130


def test_off_grid_hit_moves_less_than_half_a_position():
    tokenizer = build_tokenizer()
    late_kick = 13  # ticks late: a little over 1/40 of a beat
    decoded = decode(tokenizer, encode(tokenizer, make_score([(TPQ + late_kick, KICK, 100)])))
    onset_beats = decoded.tracks[0].notes[0].time / decoded.ticks_per_quarter
    assert abs(onset_beats - (TPQ + late_kick) / TPQ) <= 1 / 48  # half of 1/24 beat
