import sys
from pathlib import Path

import pytest
from symusic import Note, Score, Tempo, Track

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ableton" / "remote_script" / "MusicAI"))
import commands  # noqa: E402

from ableton.client import AbletonClient, score_to_clip_notes, send_midi_file  # noqa: E402


# ------------------------------------------------------------ fakes of Live's object model
class FakeClip:
    def __init__(self, length):
        self.length, self.name, self.notes, self.is_midi_clip, self.fired = length, "", [], True, False

    def add_new_notes(self, notes):
        self.notes += list(notes)


class FakeSlot:
    def __init__(self):
        self.clip = None

    @property
    def has_clip(self):
        return self.clip is not None

    def create_clip(self, length):
        assert self.clip is None
        self.clip = FakeClip(length)

    def fire(self):
        self.clip.fired = True


class FakeTrack:
    def __init__(self, name, midi=True, n_slots=4):
        self.name, self.has_midi_input = name, midi
        self.clip_slots = [FakeSlot() for _ in range(n_slots)]
        self.devices = []


class FakeSong:
    def __init__(self):
        self.tracks = [FakeTrack("Audio", midi=False), FakeTrack("Keys")]
        self.tempo, self.is_playing = 120.0, False
        self.signature_numerator, self.signature_denominator = 4, 4

    def create_midi_track(self, index):
        t = FakeTrack("MIDI")
        self.tracks.insert(len(self.tracks) if index == -1 else index, t)


def run(song, command, **params):
    return commands.execute(song, {"command": command, "params": params})


def test_session_and_track_creation():
    song = FakeSong()
    assert run(song, "ping")["result"]["pong"]
    r = run(song, "create_midi_track", name="AI drums")
    assert r["ok"] and r["result"]["track_index"] == 2 and song.tracks[2].name == "AI drums"
    info = run(song, "get_session")["result"]
    assert [t["name"] for t in info["tracks"]] == ["Audio", "Keys", "AI drums"]


def test_clips_never_overwrite_existing_material():
    song = FakeSong()
    song.tracks[1].clip_slots[0].create_clip(8)
    original = song.tracks[1].clip_slots[0].clip
    r = run(song, "create_clip", track_index=1, length_beats=16)
    assert r["ok"] and r["result"]["clip_index"] == 1               # first EMPTY slot
    r = run(song, "create_clip", track_index=1, length_beats=4, clip_index=0)
    assert not r["ok"] and "refusing to overwrite" in r["error"]
    assert song.tracks[1].clip_slots[0].clip is original


def test_validation_errors_are_clear():
    song = FakeSong()
    assert "out of range" in run(song, "create_clip", track_index=9, length_beats=4)["error"]
    assert "not a MIDI track" in run(song, "create_clip", track_index=0, length_beats=4)["error"]
    assert "unknown command" in run(song, "delete_everything")["error"]
    assert "bpm" in run(song, "set_tempo", bpm=5000)["error"]
    run(song, "create_clip", track_index=1, length_beats=4)
    bad = [{"pitch": 300, "start": 0, "duration": 1, "velocity": 100}]
    assert "out of range" in run(song, "add_notes", track_index=1, clip_index=0, notes=bad)["error"]
    assert "bad parameters" in run(song, "create_clip", track_index=1)["error"]


def test_add_notes_and_fire():
    song = FakeSong()
    run(song, "create_clip", track_index=1, length_beats=4)
    notes = [{"pitch": 36, "start": b, "duration": 0.25, "velocity": 110} for b in range(4)]
    assert run(song, "add_notes", track_index=1, clip_index=0, notes=notes)["result"]["added"] == 4
    assert run(song, "fire_clip", track_index=1, clip_index=0)["ok"]
    clip = song.tracks[1].clip_slots[0].clip
    assert len(clip.notes) == 4 and clip.fired


def test_midi_file_to_clip_notes(tmp_path):
    tr = Track("d", 0, True)
    tr.notes.extend([Note(0, 120, 36, 120), Note(480 * 5, 120, 42, 80)])  # second note in bar 2
    s = Score(480)
    s.tempos.append(Tempo(0, 133.0))
    s.tracks.append(tr)
    notes, length = score_to_clip_notes(s)
    assert length == 8.0 and notes[1]["start"] == 5.0 and notes[0]["duration"] == 0.25
    path = tmp_path / "x.mid"
    s.dump_midi(path)
    with AbletonClient(dry_run=True) as live:
        r = send_midi_file(live, path, set_tempo=True)
    assert r["notes"] == 2 and r["beats"] == 8.0


def test_socket_server_end_to_end(monkeypatch):
    """Run the real control surface with a fake _Framework, pumping update_display like Live."""
    import importlib
    import threading
    import time
    import types

    class FakeControlSurface:
        def __init__(self, c_instance):
            self._song = c_instance

        def song(self):
            return self._song

        def log_message(self, *a):
            pass

        def show_message(self, *a):
            pass

        def update_display(self):
            pass

        def disconnect(self):
            pass

    fw = types.ModuleType("_Framework")
    cs = types.ModuleType("_Framework.ControlSurface")
    cs.ControlSurface = FakeControlSurface
    monkeypatch.setitem(sys.modules, "_Framework", fw)
    monkeypatch.setitem(sys.modules, "_Framework.ControlSurface", cs)
    pkg_root = Path(__file__).resolve().parent.parent / "ableton" / "remote_script"
    monkeypatch.syspath_prepend(str(pkg_root))
    surface_mod = importlib.import_module("MusicAI.MusicAI")
    monkeypatch.setattr(surface_mod, "PORT", 19878)

    song = FakeSong()
    surface = surface_mod.MusicAI(song)
    stop = threading.Event()

    def live_main_thread():
        while not stop.is_set():
            surface.update_display()
            time.sleep(0.01)

    pump = threading.Thread(target=live_main_thread, daemon=True)
    pump.start()
    try:
        time.sleep(0.2)
        with AbletonClient(port=19878, timeout=5) as live:
            assert live.call("ping")["pong"]
            t = live.call("create_midi_track", name="AI")["track_index"]
            c = live.call("create_clip", track_index=t, length_beats=4)["clip_index"]
            live.call("add_notes", track_index=t, clip_index=c,
                      notes=[{"pitch": 36, "start": 0, "duration": 0.25, "velocity": 100}])
            with pytest.raises(Exception, match="out of range"):
                live.call("create_clip", track_index=42, length_beats=4)
        assert len(song.tracks[t].clip_slots[c].clip.notes) == 1
    finally:
        stop.set()
        surface.disconnect()


def test_get_clip_notes_reads_without_changing():
    song = FakeSong()
    run(song, "create_clip", track_index=1, length_beats=4, name="loop")
    notes = [{"pitch": 36, "start": b, "duration": 0.25, "velocity": 110} for b in (3, 0, 2, 1)]
    run(song, "add_notes", track_index=1, clip_index=0, notes=notes)
    before = list(song.tracks[1].clip_slots[0].clip.notes)
    r = run(song, "get_clip_notes", track_index=1, clip_index=0)["result"]
    assert [n["start"] for n in r["notes"]] == [0, 1, 2, 3] and r["length"] == 4 and r["name"] == "loop"
    assert song.tracks[1].clip_slots[0].clip.notes == before
