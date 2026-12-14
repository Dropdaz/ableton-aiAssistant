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
