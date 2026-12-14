import sys
from pathlib import Path

from automation.curves import (energy_per_bar, filter_lane, lfo, organic, ramp, sample, sections, simplify,
                               space_lane, texture_lane, volume_fade)
from session import language as L

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))


def test_shapes_and_simplify():
    pts = sample(ramp(0.2, 0.8, 0, 16), 16, 0.5)
    assert pts[0] == (0.0, 0.2) and pts[-1] == (16.0, 0.8)
    assert simplify(pts) == [(0.0, 0.2), (16.0, 0.8)]          # a straight line needs 2 points
    wave = sample(lfo(0.5, 0.4, 8), 32, 0.25)
    assert max(v for _, v in wave) <= 0.9 + 1e-9 and min(v for _, v in wave) >= 0.1 - 1e-9
    assert 4 < len(simplify(wave, 0.01)) < len(wave)
    vals = [v for _, v in sample(organic(0.5, 0.3, seed=1), 128, 1.0)]
    assert all(0 <= v <= 1 for v in vals) and max(vals) - min(vals) > 0.1   # moves, stays in range
    assert len({round(v, 3) for v in vals[:16]}) > 8                        # never static


def test_energy_and_sections():
    notes = []
    for bar in range(16):
        notes += [{"pitch": 42, "start": bar * 4 + i * 0.5} for i in range(8)]
        if not 8 <= bar < 12:                                           # bars 8-11: no kick
            notes += [{"pitch": 36, "start": bar * 4 + b} for b in range(4)]
    e = energy_per_bar(notes, 16)
    assert e[0] == 1.0 and e[9] <= 0.5
    secs = sections(e, phrase=4)
    assert [s["kind"] for s in secs] == ["groove", "groove", "breakdown", "groove"]
    f = dict(filter_lane(e, "hard_groove", 0, resolution=1.0))
    before = [v for t, v in f.items() if 28 <= t < 32]
    inside = [v for t, v in f.items() if 36 <= t < 44]
    assert inside and before and min(before) > max(inside) - 0.05          # filter closes in the breakdown
    s = space_lane(e, "hypnotic", 0)
    assert all(0 <= v <= 1 for _, v in s) and s[-1][0] == 64


def test_texture_and_fades():
    tex = texture_lane(16, "industrial", 3)
    assert tex[0][0] == 0 and tex[-1][0] == 64
    assert volume_fade(8, fade_in_bars=2) == [(0.0, 0.0), (8.0, 0.85), (32.0, 0.85)]


def test_arrange_rules_only_script(tmp_path):
    from arrange import build_script, make_parts, score_notes
    parts, bpm = make_parts("industrial", "E", 16, 1, rules_only=True, log=lambda *_: None)
    assert set(parts) == {"drums", "bass", "pad", "stab"}
    assert all(len(s.tracks) and s.note_num() > 0 for s in parts.values())
    energy = energy_per_bar(score_notes(parts["drums"]), 16)
    ops = build_script("industrial", "E", 16, bpm, {p: f"{p}.mid" for p in parts}, energy, 1, kit="909")
    text = L.to_text(ops)
    assert L.parse(text) == ops                                             # round trip
    assert 'AUTOMATE drums mixer "send a"' in text and "DEVICE bass Roar" in text
    autos = [o for o in ops if isinstance(o, L.AutomateOp)]
    assert all(0 <= v <= 1 and 0 <= t <= 64 for o in autos for t, v in o.points)


def test_rescript_rebuilds_the_same_script(tmp_path):
    from arrange import rescript, write_arrangement
    info = write_arrangement("hard_groove", "A", 8, 2, tmp_path, rules_only=True, log=lambda *_: None)
    script = Path(info["script"])
    before = script.read_text(encoding="utf-8")
    assert 'KIT drums "AG Techno Kit"' in before and 'DEVICE bass "Operator/House Bass"' in before
    script.write_text(before.replace("TEMPO", "# edited\nTEMPO"), encoding="utf-8")
    rescript(script.parent)
    assert script.read_text(encoding="utf-8") == before


def test_drum_filter_closes_in_breakdowns_and_opens_into_the_drop():
    from automation.curves import BEATS_PER_BAR, drum_filter_lane
    energy = [1.0] * 8 + [0.3] * 8 + [1.0] * 8
    pts = drum_filter_lane(energy)

    def at(bar):
        t = bar * BEATS_PER_BAR
        for (a, va), (b, vb) in zip(pts, pts[1:]):
            if a <= t <= b:
                return va if b == a else va + (vb - va) * (t - a) / (b - a)
        return pts[-1][1]
    assert at(4) == 1.0 and at(9) == 0.35 and at(11.9) == 0.35
    assert 0.35 < at(14) < at(15.5) < 1.0 and at(17) == 1.0
    assert pts[-1][0] == 24 * BEATS_PER_BAR
    assert drum_filter_lane([1.0] * 4) == [(0.0, 1.0), (16.0, 1.0)]


def test_rescript_adds_the_stab_to_older_runs(tmp_path):
    from arrange import rescript, write_arrangement
    info = write_arrangement("hypnotic", "F", 16, 3, tmp_path, rules_only=True, log=lambda *_: None)
    folder = Path(info["script"]).parent
    (folder / "stab.mid").unlink()
    rescript(folder)
    assert (folder / "stab.mid").exists() and "TRACK stab" in (folder / "session.txt").read_text(encoding="utf-8")
