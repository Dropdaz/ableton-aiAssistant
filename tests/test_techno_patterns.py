from techno_patterns import BARS, KICK, STYLES, TPQ, euclid, generate_piece


def test_euclid_spreads_hits_evenly():
    assert euclid(4, 16) == [0, 4, 8, 12]
    assert euclid(3, 8) == [0, 2, 5]
    assert len(euclid(5, 16, rotation=3)) == 5


def test_same_seed_same_piece():
    a, meta_a = generate_piece("hard_groove", 7)
    b, meta_b = generate_piece("hard_groove", 7)
    assert meta_a == meta_b
    assert [(n.time, n.pitch, n.velocity) for n in a.tracks[0].notes] == \
           [(n.time, n.pitch, n.velocity) for n in b.tracks[0].notes]


def test_pieces_respect_style_tempo_length_and_kick_grid():
    for style, cfg in STYLES.items():
        for seed in range(5):
            score, meta = generate_piece(style, seed)
            lo, hi = cfg["bpm"]
            assert lo <= meta["bpm"] <= hi
            assert score.tracks[0].is_drum
            notes = score.tracks[0].notes
            assert max(n.time for n in notes) < BARS * 4 * TPQ
            assert all(1 <= n.velocity <= 127 for n in notes)
            # Four-on-the-floor: every bar outside a breakdown has a kick near each beat
            # (extra off-beat kicks are allowed on top).
            for bar in range(BARS):
                if bar in meta["breakdown_bars"]:
                    continue
                for beat in range(4):
                    target = (bar * 4 + beat) * TPQ
                    assert any(n.pitch == KICK and abs(n.time - target) <= TPQ // 16 for n in notes), \
                        (style, seed, bar, beat)
