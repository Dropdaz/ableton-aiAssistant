import sys
import types

from live_fakes import Item, Song, commands  # noqa: F401


def test_top_level_device_wins_over_a_deep_preset_with_the_same_name():
    decoy = Item("Auto Filter.adv", preset_of="Wavetable")
    browser = types.SimpleNamespace(
        instruments=Item("instruments", [Item("Wavetable", [Item("Pads", [decoy])], device=True)]),
        audio_effects=Item("audio_effects", [Item("Auto Filter", device=True)]))
    item, cat = commands._find_browser_item(browser, "Auto Filter", ("instruments", "audio_effects"))
    assert cat == "audio_effects" and item.is_device
    item, cat = commands._find_browser_item(browser, "Wavetable/Auto Filter", ("instruments", "audio_effects"))
    assert item is decoy


def test_load_drum_kit_skips_the_empty_drum_rack(monkeypatch):
    loaded = []
    kits = Item("drums", [Item("Drum Rack", device=True), Item("909 Kick.wav", preset_of="x"), Item("Kits", [Item("909 Core Kit.adg", preset_of="x"),
                                                                        Item("Lo-Fi Tech Kit.adg", preset_of="x")])])
    browser = types.SimpleNamespace(drums=kits, load_item=loaded.append)
    live = types.SimpleNamespace(
        Application=types.SimpleNamespace(get_application=lambda: types.SimpleNamespace(browser=browser)),
        Device=types.SimpleNamespace(DeviceType=types.SimpleNamespace(instrument=1)))
    monkeypatch.setitem(sys.modules, "Live", live)
    s = Song()
    assert commands.load_drum_kit(s, 0, "")["loaded"] == "909 Core Kit.adg"
    assert commands.load_drum_kit(s, 0, "lo-fi")["loaded"] == "Lo-Fi Tech Kit.adg"
    assert [i.name for i in loaded] == ["909 Core Kit.adg", "Lo-Fi Tech Kit.adg"]


def test_kit_search_ignores_samples(monkeypatch):
    loaded = []
    kits = Item("drums", [Item("909 Kick.wav", preset_of="x"), Item("909 Core Kit.adg", preset_of="x")])
    browser = types.SimpleNamespace(drums=kits, load_item=loaded.append)
    live = types.SimpleNamespace(
        Application=types.SimpleNamespace(get_application=lambda: types.SimpleNamespace(browser=browser)),
        Device=types.SimpleNamespace(DeviceType=types.SimpleNamespace(instrument=1)))
    monkeypatch.setitem(sys.modules, "Live", live)
    assert commands.load_drum_kit(Song(), 0, "909")["loaded"] == "909 Core Kit.adg"
