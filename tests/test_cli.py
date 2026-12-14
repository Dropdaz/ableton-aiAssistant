import importlib
from pathlib import Path

import pytest

import musicai


def test_every_command_module_has_main():
    for name, (module, _) in musicai.COMMANDS.items():
        assert callable(getattr(importlib.import_module(module), "main", None)), name


def test_usage_and_unknown(capsys):
    musicai.main([])
    assert "song" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        musicai.main(["nope"])


def test_say_dispatches_to_the_server_prompt(capsys, tmp_path, monkeypatch):
    import server.app as app
    seen = {}

    def fake_prompt(self, req):
        seen.update(req)
        return {"result": {"text": "done"}}
    monkeypatch.setattr(musicai, "ROOT", tmp_path)
    monkeypatch.setattr(app.Generator, "prompt", fake_prompt)
    musicai.main(["say", "--no-live", "industrial", "track", "in", "E"])
    out = capsys.readouterr().out
    assert "-> arrange" in out and "done" in out
    assert seen["text"] == "industrial track in E" and seen["ableton"] is False


def test_personalize(tmp_path, monkeypatch, capsys):
    import analysis.als_parser as P
    from test_harmony import chords_set
    from test_groove import swung
    live_set = chords_set()
    live_set["tracks"].append({"name": "Drums", "drum_rack": True, "clips": [{"notes": swung(), "length": 16.0}]})
    live_set["tracks"][0]["automation"] = [{"target": "Auto Filter: Cutoff", "points": 4, "range": [20.0, 135.0],
                                            "events": [(0.0, 20.0), (8.0, 20.0), (12.0, 135.0), (16.0, 60.0)]}]
    for t in live_set["tracks"][1:]:
        t["automation"] = []
    monkeypatch.setattr(P, "read_als", lambda p: live_set)
    musicai.main(["personalize", "x.als", "--out-dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert {p.name for p in tmp_path.iterdir()} == {"automation_profile.json", "harmony.json", "groove.json"}
    assert "swing +0.300" in out


def test_latest_lists_newest_results(tmp_path, monkeypatch, capsys):
    import musicai
    for name, file in (("old", "session.txt"), ("new", "song.txt")):
        d = tmp_path / "generated" / name
        d.mkdir(parents=True)
        (d / file).write_text("x")
        (d / "preview.wav").write_text("x")
    import os
    import time
    old = time.time() - 100
    os.utime(tmp_path / "generated" / "old" / "session.txt", (old, old))
    monkeypatch.setattr(musicai, "ROOT", tmp_path)
    folders = musicai.latest([])
    assert [f.name for f in folders] == ["new", "old"]


def test_accompany_offline_from_a_set(tmp_path, monkeypatch):
    import accompany
    live_set = {"source": "x.als", "tempo": 128.0, "tracks": [{
        "index": 0, "name": "Keys", "kind": "midi", "devices": [], "nested_devices": [], "drum_rack": False,
        "audio_clips": 0, "automation": [],
        "clips": [{"name": "chords", "where": "session", "slot": 0, "length": 16.0, "notes":
                   [{"pitch": p, "start": 0.0, "duration": 8.0, "velocity": 90, "mute": False} for p in (53, 56, 60)]
                   + [{"pitch": p, "start": 8.0, "duration": 8.0, "velocity": 90, "mute": False} for p in (49, 53, 56)]}]}]}
    import analysis.als_parser
    monkeypatch.setattr(analysis.als_parser, "read_als", lambda path: live_set)
    r = accompany.main(["--als", "x.als", "--track", "keys", "--part", "bass", "--key", "F", "--scale", "minor",
                        "--style", "hypnotic", "--out-dir", str(tmp_path)])
    out = Path(r["dir"])
    assert r["follows"] and {p.name for p in out.iterdir()} == {"bass.mid", "source.mid", "preview.wav"}
