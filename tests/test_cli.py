import importlib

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
