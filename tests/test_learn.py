from automation.curves import BEATS_PER_BAR
from automation.learn import category, gestures, learn, motion, normalize, segments


def fake_set():
    sweep = [(0.0, 20.0), (16.0, 20.0), (20.0, 135.0), (20.01, 40.0), (36.0, 40.0), (40.0, 100.0)]
    macro = [e for t in range(0, 64, 4) for e in ((float(t), 127.0 * (t % 8 < 4)), (t + 3.99, 127.0 * (t % 8 < 4)))]
    return {"source": "x.als", "tracks": [{"automation": [
        {"target": "Auto Filter: Cutoff", "points": len(sweep), "range": [20.0, 135.0], "events": sweep},
        {"target": "Bass: MacroControls.0", "points": len(macro), "range": [0.0, 127.0], "events": macro},
        {"target": "Reverb: FreezeOn", "points": 3, "range": None, "events": []},
    ]}]}


def test_categories_and_normalize():
    assert category("Auto Filter: Cutoff") == "filter"
    assert category("Mello: Filter_Frequency") == "filter"
    assert category("Auto Pan: Frequency") == "other"
    assert category("Hybrid Reverb: DryWet") == "space"
    assert category("Mixer: Send") == "space"
    assert category("Rack: MacroControls.3") == "macro"
    assert normalize("X: MacroControls.0", [(0, 127.0)], 0, 127) == [(0, 1.0)]
    hz = normalize("X: Filter_Frequency", [(0, 20.0), (1, 20000.0)], 20, 20000)
    assert hz[0][1] == 0.0 and abs(hz[1][1] - 1.0) < 1e-9


def test_segments():
    segs = segments([(0, 0.0), (4, 0.0), (8, 1.0), (8.01, 0.2)])
    assert [k for k, _, _ in segs] == ["hold", "ramp", "jump"]


def test_learn_and_use_profile():
    p = learn([fake_set()])
    f = p["categories"]["filter"]
    assert f["envelopes"] == 1 and f["depth"] == 1.0 and f["ramp_bars"] == 1.0
    assert p["categories"]["macro"]["jumps_per_8_bars"] > 0
    m = motion("hypnotic", p, "filter", weight=1.0)
    assert abs(m["slowness"] - (f["ramp_bars"] + f["hold_bars"])) < 1e-2
    flat = [(0.0, 0.5), (64 * BEATS_PER_BAR, 0.5)]
    moved = gestures(flat, p, "filter", seed=1, chance=1.0)
    assert len(moved) > 2 and all(0 <= v <= 1 for _, v in moved)
    assert moved[0][0] == 0 and moved[-1][0] == 64 * BEATS_PER_BAR
    assert gestures(flat, None, "filter", 1) == flat
