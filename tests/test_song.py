from pathlib import Path

import pytest

from build_song import SECTIONS, slice_points, write_song
from live_fakes import Client, song  # noqa: F401  (song is a fixture)
from session.decoder import Decoder
from session import language as L


def test_slice_points():
    pts = [(0.0, 0.0), (10.0, 1.0), (20.0, 0.0)]
    assert slice_points(pts, 5, 15) == [(0.0, 0.5), (5.0, 1.0), (10.0, 0.5)]
    assert slice_points(pts, 20, 30) == [(0.0, 0.0), (10.0, 0.0)]


def test_song_goes_to_new_scenes(tmp_path, song):  # noqa: F811
    info = write_song("hard_groove", "A", 1, tmp_path, rules_only=True, log=lambda *_: None)
    assert info["bars"] == sum(b for _, b in SECTIONS)
    script = Path(info["script"])
    from symusic import Score
    full = Score(str(script.parent / "full_song.mid"))
    assert full.tracks[0].end() > (info["bars"] - 1) * 4 * full.ticks_per_quarter
    ops = L.parse(script.read_text(encoding="utf-8"))
    assert sum(isinstance(o, L.SceneOp) for o in ops) == len(SECTIONS)
    user_rows = len(song.scenes)
    dec = Decoder(Client(song), base_dir=script.parent, strict=False, log=lambda *_: None)
    dec.run(ops)
    assert len(song.scenes) == user_rows + len(SECTIONS)
    drums, bass, pad = song.tracks[1:4]
    rows = range(user_rows, user_rows + len(SECTIONS))
    assert [drums.clip_slots[r].has_clip for r in rows] == [True] * 5
    assert [bass.clip_slots[r].has_clip for r in rows] == [False, True, False, True, False]
    breakdown = drums.clip_slots[user_rows + 2].clip
    assert breakdown.notes and not any(n[0] in (35, 36) for n in breakdown.notes)     # no kick
    intro = drums.clip_slots[user_rows].clip
    assert {n[0] for n in intro.notes} <= {35, 36, 42, 44, 46}
    assert all(not s.has_clip for s in song.tracks[0].clip_slots)                        # user track untouched
    vol = pad.clip_slots[user_rows].clip.envelopes["Track Volume"].steps
    assert vol[0][2] < vol[-1][2]                                                        # intro fades in


def test_resong_with_profile(tmp_path):
    from build_song import resong
    info = write_song("industrial", "E", 3, tmp_path, rules_only=True, log=lambda *_: None)
    before = Path(info["script"]).read_text(encoding="utf-8")
    profile = {"categories": {"filter": {"depth": 0.5, "hold_bars": 1, "ramp_bars": 1, "ramp_size": 0.2,
                                         "ramp_up_share": 0.5, "hold_share": 0.5, "jumps_per_8_bars": 1}}}
    after = resong(Path(info["dir"]), profile=profile).read_text(encoding="utf-8")
    assert before.splitlines()[0] == after.splitlines()[0] and before != after
    assert len(L.parse(after)) == len(L.parse(before))


@pytest.mark.parametrize("form", ["extended", "dj"])
def test_forms(tmp_path, form):
    from build_song import FORMS, sections
    info = write_song("hypnotic", "C", 2, tmp_path, rules_only=True, log=lambda *_: None, form=form)
    assert info["bars"] == sum(b for _, b in sections(form)) == 144
    ops = L.parse(Path(info["script"]).read_text(encoding="utf-8"))
    assert sum(isinstance(o, L.SceneOp) for o in ops) == len(FORMS[form])
    from symusic import Score
    if form == "dj":    # the intro is drums only, with the kick
        intro = Score(str(Path(info["dir"]) / "intro_drums.mid"))
        assert any(n.pitch == 36 for n in intro.tracks[0].notes)
        assert not (Path(info["dir"]) / "intro_pad.mid").exists()


def test_breakdown_builds_up():
    from build_song import SNARE, build_up
    from symusic import Score, Track
    s = Score(480)
    s.tracks.append(Track("d", 0, True))
    build_up(s, 16)
    roll = [n for n in s.tracks[0].notes if n.pitch == SNARE]
    assert roll[0].time == 14 * 4 * 480 and roll[-1].velocity > roll[0].velocity
    gaps = [b.time - a.time for a, b in zip(roll, roll[1:])]
    assert gaps[0] == 240 and gaps[-1] == 60                   # 8ths -> 32nds
