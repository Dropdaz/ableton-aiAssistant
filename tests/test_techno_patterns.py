from techno_patterns import BARS, FOUR_ON_THE_FLOOR, KICK, STYLES, TPQ, euclid, generate_piece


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
            # (extra off-beat kicks are allowed on top). Experimental breaks the grid on purpose.
            if style not in FOUR_ON_THE_FLOOR:
                continue
            for bar in range(BARS):
                if bar in meta["breakdown_bars"]:
                    continue
                for beat in range(4):
                    target = (bar * 4 + beat) * TPQ
                    assert any(n.pitch == KICK and abs(n.time - target) <= TPQ // 16 for n in notes), \
                        (style, seed, bar, beat)


def test_experimental_is_broken_and_polymetric():
    from techno_patterns import HH_CLOSED, render_bar, hats_layer
    import random
    four = 0
    for seed in range(6):
        score, meta = generate_piece("experimental", seed)
        notes = score.tracks[0].notes
        kicks_bar0 = sorted(round(n.time / (TPQ // 4)) for n in notes if n.pitch == KICK and n.time < 4 * TPQ)
        four += kicks_bar0 == [0, 4, 8, 12]
    assert four < 3                                   # mostly not four-on-the-floor
    rng = random.Random(1)
    layer = hats_layer("experimental", rng)
    assert layer.cycle in (3, 5, 6)
    bars = [[h.step for h in render_bar(layer, random.Random(0), b) if h.pitch == HH_CLOSED] for b in range(3)]
    assert bars[0] != bars[1]                         # the cycle drifts against the bar
