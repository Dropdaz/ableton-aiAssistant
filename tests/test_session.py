import sys
import types
from pathlib import Path

import pytest

from session import language as L
from session.decoder import Decoder, DecodeError, run_script
from session.devices import resolve

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ableton" / "remote_script" / "MusicAI"))
import commands  # noqa: E402

SCRIPT = """
TEMPO 132
TRACK bass name="AI bass"   # a comment
DEVICE bass Wavetable
DEVICE bass "Auto Filter"
SET bass "Auto Filter" cutoff=0.35 resonance=0.2
SET bass mixer volume=0.7
CLIP bass length=8 name="riff"
NOTE bass A1 start=0 dur=0.5 vel=100
NOTE bass F#2 start=1.5 dur=0.25
AUTOMATE bass "Auto Filter" cutoff 0:0.2 8:0.8
FIRE bass
"""


def test_parse_and_round_trip():
    ops = L.parse(SCRIPT)
    assert isinstance(ops[0], L.Tempo) and ops[0].bpm == 132
    assert ops[1] == L.TrackOp("bass", "AI bass")
    assert ops[4] == L.SetOp("bass", "Auto Filter", {"cutoff": 0.35, "resonance": 0.2})
    notes = [o for o in ops if isinstance(o, L.NoteOp)]
    assert [n.pitch for n in notes] == [45, 54] and notes[1].velocity == 100
    assert ops[-2].points == [(0.0, 0.2), (8.0, 0.8)]
    assert L.parse(L.to_text(ops)) == ops


@pytest.mark.parametrize("bad, msg", [
    ("NOTE x C3", "unknown track"),
    ("TRACK a\nSET a Wavetable cutoff=2", "between 0 and 1"),
    ("TRACK a\nCLIP a", "length"),
    ("TRACK a\nNOTE a H2", "bad pitch"),
    ("JUMP", "unknown statement"),
    ("TRACK a\nAUTOMATE a mixer volume 3", "beat:value"),
])
def test_syntax_errors(bad, msg):
    with pytest.raises(L.SessionSyntaxError, match=msg):
        L.parse(bad)


def test_pitch_names():
    assert L.parse_pitch("C3") == 60 and L.parse_pitch("C-2") == 0 and L.parse_pitch("Bb0") == 34
    assert L.pitch_name(45) == "A1"


def test_resolve_controls():
    wt = ["Device On", "Osc 1 Pos", "Filter 1 Freq", "Filter 1 Res", "Volume"]
    assert resolve("Wavetable", "cutoff", wt) == "Filter 1 Freq"
    assert resolve("Wavetable", "filter 1 res", wt) == "Filter 1 Res"      # raw name, any case
    af = ["Device On", "Frequency", "Resonance", "Dry/Wet"]
    assert resolve("Auto Filter", "mix", af) == "Dry/Wet"
    assert resolve("Echo", "feedback", ["Device On", "Feedback L", "Dry Wet"]) == "Feedback L"  # fuzzy
    assert resolve("Wavetable", "nonsense", wt) is None


# ------------------------------------------------------------ fake Live, run through the real commands
class Param:
    def __init__(self, name, lo=0.0, hi=1.0):
        self.name, self.min, self.max, self.value = name, lo, hi, lo
        self.is_quantized, self.value_items, self.is_enabled, self.default_value = False, [], True, lo


class Device:
    def __init__(self, name, class_name, dtype, params):
        self.name, self.class_name, self.type = name, class_name, dtype
        self.parameters = [Param("Device On")] + [Param(p) for p in params]
        self.can_have_drum_pads = self.can_have_chains = False


class Envelope:
    def __init__(self):
        self.steps = []

    def insert_step(self, t, d, v):
        self.steps.append((t, d, v))


class Clip:
    def __init__(self, length):
        self.length, self.name, self.notes, self.is_midi_clip, self.fired = length, "", [], True, False
        self.envelopes = {}

    def add_new_notes(self, notes):
        self.notes += list(notes)

    def automation_envelope(self, p):
        return self.envelopes.get(p.name)

    def create_automation_envelope(self, p):
        self.envelopes[p.name] = Envelope()
        return self.envelopes[p.name]


class Slot:
    def __init__(self):
        self.clip = None

    @property
    def has_clip(self):
        return self.clip is not None

    def create_clip(self, length):
        self.clip = Clip(length)

    def fire(self):
        self.clip.fired = True


class Mixer:
    def __init__(self):
        self.volume, self.panning, self.sends = Param("Track Volume"), Param("Track Panning", -1, 1), []


class Track:
    def __init__(self, name):
        self.name, self.has_midi_input, self.devices = name, True, []
        self.clip_slots = [Slot() for _ in range(4)]
        self.mixer_device = Mixer()

    def delete_device(self, i):
        del self.devices[i]


class View:
    def __init__(self):
        self.selected_track, self.selected_device = None, None

    def select_device(self, d):
        self.selected_device = d


class Song:
    def __init__(self):
        self.tracks = [Track("user track")]
        self.tempo, self.is_playing, self.signature_numerator, self.signature_denominator = 120.0, False, 4, 4
        self.view = View()

    def create_midi_track(self, index):
        self.tracks.insert(len(self.tracks) if index == -1 else index, Track("MIDI"))

    def delete_track(self, i):
        del self.tracks[i]


BROWSER_DEVICES = {
    "Wavetable": ("instruments", "InstrumentVector", 1, ["Osc 1 Pos", "Filter 1 Freq", "Filter 1 Res", "Volume"]),
    "Auto Filter": ("audio_effects", "AutoFilter", 2, ["Frequency", "Resonance", "Dry/Wet"]),
}


class Item:
    def __init__(self, name, children=(), device=False):
        self.name, self.children, self.is_device = name, list(children), device
        self.is_loadable, self.is_folder, self.uri = device, not device, name


class Browser:
    def __init__(self, song):
        self.song = song
        by_cat = {}
        for name, (cat, *_rest) in BROWSER_DEVICES.items():
            by_cat.setdefault(cat, []).append(Item(name, device=True))
        for cat in commands.DEVICE_CATEGORIES:
            setattr(self, cat, Item(cat, by_cat.get(cat, [])))

    def load_item(self, item):
        _, cls, dtype, params = BROWSER_DEVICES[item.name]
        self.song.view.selected_track.devices.append(Device(item.name, cls, dtype, params))


@pytest.fixture
def song(monkeypatch):
    s = Song()
    browser = Browser(s)
    live_mod = types.SimpleNamespace(
        Application=types.SimpleNamespace(get_application=lambda: types.SimpleNamespace(browser=browser)),
        Device=types.SimpleNamespace(DeviceType=types.SimpleNamespace(instrument=1)),
        Clip=types.SimpleNamespace(MidiNoteSpecification=lambda **kw: (
            kw["pitch"], kw["start_time"], kw["duration"], kw["velocity"], kw["mute"])))
    monkeypatch.setitem(sys.modules, "Live", live_mod)
    monkeypatch.setattr(commands, "CREATED_TRACKS", [])
    return s


class Client:
    dry_run = False

    def __init__(self, song):
        self.song, self.calls = song, []

    def call(self, command, **params):
        self.calls.append(command)
        reply = commands.execute(self.song, {"command": command, "params": params})
        if not reply["ok"]:
            from ableton.client import LiveError
            raise LiveError(reply["error"])
        return reply["result"]


def test_decoder_builds_track_devices_notes_and_automation(song):
    result = run_script(Client(song), SCRIPT)
    assert result == {"bass": {"track_index": 1, "clip_index": 0}}
    track = song.tracks[1]
    assert song.tempo == 132 and track.name == "AI bass"
    assert [d.name for d in track.devices] == ["Wavetable", "Auto Filter"]
    af = track.devices[1]
    assert {p.name: p.value for p in af.parameters}["Frequency"] == pytest.approx(0.35)
    assert track.mixer_device.volume.value == pytest.approx(0.7)
    clip = track.clip_slots[0].clip
    assert len(clip.notes) == 2 and clip.fired
    steps = clip.envelopes["Frequency"].steps
    assert len(steps) == 32 and steps[0][2] < steps[-1][2] and steps[0][0] == 0


def test_user_tracks_are_protected(song):
    live = Client(song)
    with pytest.raises(Exception, match="not created by MusicAI"):
        live.call("load_device", track_index=0, name="Wavetable")
    with pytest.raises(Exception, match="not created by MusicAI"):
        live.call("delete_track", track_index=0)
    t = live.call("create_midi_track", name="AI")["track_index"]
    live.call("load_device", track_index=t, name="Wavetable")
    with pytest.raises(Exception, match="already has an instrument"):
        live.call("load_device", track_index=t, name="Wavetable")
    with pytest.raises(Exception, match="out of range"):
        live.call("set_device_parameter", track_index=t, device_index=0, parameter="Volume", value=5.0)
    live.call("delete_device", track_index=t, device_index=0)
    live.call("delete_track", track_index=t)
    assert [x.name for x in song.tracks] == ["user track"]


def test_decoder_errors_are_clear(song):
    with pytest.raises(DecodeError, match="needs a CLIP"):
        run_script(Client(song), "TRACK a\nNOTE a C3")
    with pytest.raises(DecodeError, match="no parameter for 'wobble'"):
        run_script(Client(song), "TRACK a\nDEVICE a Wavetable\nSET a Wavetable wobble=0.5")


def test_dry_run_decoder(capsys):
    from ableton.client import AbletonClient
    with AbletonClient(dry_run=True) as live:
        Decoder(live).run(L.parse(SCRIPT))
    out = capsys.readouterr().out
    assert "load_device" in out and "add_automation" in out


def test_dump_devices_cleans_up(song):
    from dump_devices import check, dump
    result = dump(Client(song), ["Wavetable", "Auto Filter", "Nope"], log=lambda *_: None)
    assert set(result["devices"]) == {"Wavetable", "Auto Filter"} and result["missing"] == ["Nope"]
    assert result["devices"]["Wavetable"]["parameters"][2]["name"] == "Filter 1 Freq"
    assert [t.name for t in song.tracks] == ["user track"]          # temporary track removed
    rep = check(result, log=lambda *_: None)
    assert rep["Auto Filter"]["resolved"]["cutoff"] == "Frequency"
    assert "attack" in rep["Wavetable"]["unresolved"]
