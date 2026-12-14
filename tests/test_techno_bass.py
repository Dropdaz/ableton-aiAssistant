

def test_bass_follows_the_pad_chords():
    from techno_bass import bassline, follow_chords
    from techno_pad import pad
    bass = bassline("hypnotic", "F", 32, 130, seed=3)
    pads = pad("hypnotic", "F", 32, 130, seed=3)           # chords F, F, Db, F (one per 8 bars)
    out = follow_chords(bass, pads, "F")
    bar = 4 * bass.ticks_per_quarter
    third = [n for n in out.tracks[0].notes if 16 * bar <= n.time < 24 * bar]
    rest = [n for n in out.tracks[0].notes if n.time < 16 * bar]
    assert sum(n.pitch % 12 == 1 for n in third) > 0.6 * len(third)      # Db
    assert [n.pitch for n in rest] == [n.pitch for n in bass.tracks[0].notes if n.time < 16 * bar]
    assert len(out.tracks[0].notes) == len(bass.tracks[0].notes)
    assert all(28 <= n.pitch <= 64 for n in out.tracks[0].notes)
