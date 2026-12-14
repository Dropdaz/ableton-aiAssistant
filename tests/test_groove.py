from symusic import Note, Score, Track

from analysis.groove import apply, extract, extract_set, on_grid, swing


def swung(bars=4, late=0.3):
    """16ths with the off-beat ones `late` of a 16th late, accents on the beats."""
    notes = []
    for i in range(bars * 16):
        notes.append({"pitch": 42, "start": (i + (late if i % 2 else 0)) / 4, "duration": 0.1,
                      "velocity": 110 if i % 4 == 0 else 70})
    return notes


def test_extract_swing_and_accents():
    g = extract(swung())
    assert abs(swing(g) - 0.3) < 1e-6
    assert g["velocity"][0] > 1 > g["velocity"][1]


def test_free_playing_has_no_template():
    free = [{"pitch": 38, "start": i * 0.25 + 0.075, "velocity": 90} for i in range(64)]
    assert on_grid(free) == 0.0 and extract(free) is None
    assert extract(free, require_grid=False) is not None


def test_extract_set_uses_drum_tracks_only():
    live_set = {"tracks": [
        {"name": "Drums", "drum_rack": True, "clips": [{"notes": swung()}]},
        {"name": "Pad", "drum_rack": False, "clips": [{"notes": [{"pitch": 60, "start": 0.0, "duration": 4.0, "velocity": 80}] * 20}]},
    ]}
    assert abs(swing(extract_set(live_set)) - 0.3) < 1e-6


def test_apply_moves_hats_not_kick():
    score = Score(480)
    t = Track("d", 0, True)
    for i in range(16):
        t.notes.append(Note(i * 120, 60, 36 if i % 4 == 0 else 42, 100))
    score.tracks.append(t)
    apply(score, extract(swung()), skip_pitches=(36,))
    kicks = [n.time for n in score.tracks[0].notes if n.pitch == 36]
    offs = [n.time % 240 for n in score.tracks[0].notes if n.pitch == 42 and (n.time // 120) % 2]
    assert kicks == [0, 480, 960, 1440]
    assert all(o == 120 + 36 for o in offs)               # 0.3 of a 16th (120 ticks) later
