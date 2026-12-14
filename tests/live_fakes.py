"""Fakes of Live's object model, driven through the real Remote Script commands."""

import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ableton" / "remote_script" / "MusicAI"))
import commands  # noqa: E402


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
    def __init__(self, length, notes=()):
        self.length, self.name, self.notes, self.is_midi_clip, self.fired = length, "", list(notes), True, False
        self.loop_start, self.loop_end = 0.0, length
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

    @property
    def arrangement_clips(self):
        return sorted(getattr(self, "_arr", []), key=lambda c: c.start_time)

    def create_midi_clip(self, start, length):
        c = Clip(length)
        c.start_time, c.end_time = start, start + length
        self._arr = getattr(self, "_arr", []) + [c]
        return c


class View:
    def __init__(self):
        self.selected_track, self.selected_device = None, None
        self.selected_scene, self.highlighted_clip_slot = None, None

    def select_device(self, d):
        self.selected_device = d


class Song:
    def __init__(self):
        self.tracks = [Track("user track")]
        self.tempo, self.is_playing, self.signature_numerator, self.signature_denominator = 120.0, False, 4, 4
        self.view = View()
        self.scenes = [Scene() for _ in range(4)]

    def create_midi_track(self, index):
        t = Track("MIDI")
        t.clip_slots = [Slot() for _ in self.scenes]
        self.tracks.insert(len(self.tracks) if index == -1 else index, t)

    def delete_track(self, i):
        del self.tracks[i]

    def create_scene(self, index):
        self.scenes.append(Scene())
        for t in self.tracks:
            t.clip_slots.append(Slot())


class Scene:
    name = ""


BROWSER_DEVICES = {
    "Wavetable": ("instruments", "InstrumentVector", 1, ["Osc 1 Pos", "Filter 1 Freq", "Filter 1 Res", "Volume"]),
    "Auto Filter": ("audio_effects", "AutoFilter", 2, ["Frequency", "Resonance", "Dry/Wet"]),
}


PRESETS = {"Wavetable": ["Sub Terrain", "Drifting Ambient Pad"]}


class Item:
    def __init__(self, name, children=(), device=False, preset_of=None):
        self.name, self.children, self.is_device = name, list(children), device
        self.is_loadable, self.is_folder, self.uri = device or bool(preset_of), not (device or preset_of), name
        self.device_name = preset_of or name


class Browser:
    def __init__(self, song):
        self.song = song
        by_cat = {}
        for name, (cat, *_rest) in BROWSER_DEVICES.items():
            presets = [Item(f"{p}.adv", preset_of=name) for p in PRESETS.get(name, [])]
            by_cat.setdefault(cat, []).append(Item(name, presets, device=True))
        for cat in commands.DEVICE_CATEGORIES:
            setattr(self, cat, Item(cat, by_cat.get(cat, [])))

    def load_item(self, item):
        _, cls, dtype, params = BROWSER_DEVICES[item.device_name]
        name = item.name[:-4] if item.name.endswith(".adv") else item.name
        self.song.view.selected_track.devices.append(Device(name, cls, dtype, params))


def install_live(monkeypatch, s):
    """Make `import Live` inside commands.py see a fake browser for song `s`."""
    browser = Browser(s)
    live_mod = types.SimpleNamespace(
        Application=types.SimpleNamespace(get_application=lambda: types.SimpleNamespace(browser=browser)),
        Device=types.SimpleNamespace(DeviceType=types.SimpleNamespace(instrument=1)),
        Clip=types.SimpleNamespace(MidiNoteSpecification=lambda **kw: (
            kw["pitch"], kw["start_time"], kw["duration"], kw["velocity"], kw["mute"])))
    monkeypatch.setitem(sys.modules, "Live", live_mod)
    monkeypatch.setattr(commands, "CREATED_TRACKS", [])


@pytest.fixture
def song(monkeypatch):
    s = Song()
    install_live(monkeypatch, s)
    return s


def song_with_drum_loop(monkeypatch, bpm=128.0):
    """A set whose first track holds a selected 1-bar drum loop (kick, hats)."""
    s = Song()
    s.tempo = bpm
    notes = [(36, float(b), 0.25, 110.0, False) for b in range(4)]
    notes += [(42, b + 0.5, 0.1, 80.0, False) for b in range(4)]
    s.tracks[0].clip_slots[0].clip = Clip(4.0, notes)
    s.tracks[0].clip_slots[0].clip.name = "loop"
    s.view.selected_track = s.tracks[0]
    s.view.highlighted_clip_slot = s.tracks[0].clip_slots[0]
    install_live(monkeypatch, s)
    return s


class Client:
    dry_run = False

    def __init__(self, song):
        self.song, self.calls = song, []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def call(self, command, **params):
        self.calls.append(command)
        reply = commands.execute(self.song, {"command": command, "params": params})
        if not reply["ok"]:
            from ableton.client import LiveError
            raise LiveError(reply["error"])
        return reply["result"]


