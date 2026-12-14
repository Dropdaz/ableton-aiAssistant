import shutil

import doctor
from ableton.install import SOURCE


def test_remote_script_check(tmp_path, capsys):
    assert doctor.check_remote_script(tmp_path) == [doctor.FAIL]
    target = tmp_path / "Remote Scripts" / "MusicAI"
    shutil.copytree(SOURCE, target, ignore=shutil.ignore_patterns("__pycache__"))
    assert doctor.check_remote_script(tmp_path) == [doctor.OK]
    (target / "commands.py").write_text("# old", encoding="utf-8")
    assert doctor.check_remote_script(tmp_path) == [doctor.WARN]
    assert "differs" in capsys.readouterr().out


def test_live_unreachable_is_a_warning(monkeypatch):
    from ableton import client
    monkeypatch.setattr(client, "PORT", 1)
    monkeypatch.setattr(client.AbletonClient.__init__, "__defaults__", ("127.0.0.1", 1, 1.0, False))
    assert doctor.check_live() == [doctor.WARN]


def test_preset_check(tmp_path):
    import doctor
    from arrange import CHAINS, KITS
    lib = tmp_path / "Core Library"
    for styles in CHAINS.values():
        for chain in styles.values():
            for d in chain:
                if "/" in d:
                    dev, preset = d.split("/", 1)
                    f = lib / "Devices" / "Instruments" / dev / "Some Folder" / f"{preset}.adv"
                    f.parent.mkdir(parents=True, exist_ok=True)
                    f.write_text("x")
    for k in KITS.values():
        f = lib / "Racks" / "Drum Racks" / f"{k}.adg"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("x")
    assert doctor.check_presets(lib)[0] == doctor.OK
    next(lib.rglob("A Soft Chord.adv")).unlink()
    assert doctor.check_presets(lib)[0] == doctor.WARN
