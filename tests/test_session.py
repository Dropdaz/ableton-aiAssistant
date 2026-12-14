import pytest

from live_fakes import Client, song  # noqa: F401  (song is a fixture)
from session import language as L
from session.decoder import Decoder, DecodeError, run_script
from session.devices import resolve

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


def test_presets_by_device_and_name(song):
    script = """TRACK pad
DEVICE pad "Wavetable/Drifting Ambient Pad"
DEVICE pad "Auto Filter"
SET pad Wavetable cutoff=0.5
CLIP pad length=4
AUTOMATE pad "Drifting Ambient Pad" position 0:0.2 4:0.6
"""
    live = Client(song)
    run_script(live, script)
    track = song.tracks[1]
    assert [d.name for d in track.devices] == ["Drifting Ambient Pad", "Auto Filter"]
    wt = {p.name: p.value for p in track.devices[0].parameters}
    assert wt["Filter 1 Freq"] == pytest.approx(0.5)
    assert "Osc 1 Pos" in track.clip_slots[0].clip.envelopes
    with pytest.raises(Exception, match="no device or preset"):
        live.call("load_device", track_index=1, name="Wavetable/Nope")


def test_missing_preset_falls_back_to_the_bare_device(song):  # noqa: F811
    from ableton.client import LiveError
    client = Client(song)
    real = client.call

    def call(command, **params):
        if command == "load_device" and "/" in params.get("name", ""):
            raise LiveError("no device or preset called %r found in the browser" % params["name"])
        return real(command, **params)
    client.call = call
    dec = Decoder(client, strict=False, log=lambda *_: None)
    dec.run(L.parse('TRACK s name="AI stab"\nDEVICE s "Wavetable/Not A Preset"\nSET s Wavetable position=0.3'))
    assert dec.tracks["s"].devices == [("Wavetable/Not A Preset", 0)]
    assert len(dec.warnings) == 1
