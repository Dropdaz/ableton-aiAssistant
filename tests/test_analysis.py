import gzip
import sys
from pathlib import Path

from analysis.als_parser import read_als
from analysis.key_detection import detect_key
from analysis.live_reader import read_live
from analysis.notes import chords_per_bar, describe_clip, rhythm
from analysis.report import analyze_set, format_report

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ableton" / "remote_script" / "MusicAI"))
import commands  # noqa: E402


def n(pitch, start, dur=0.5, vel=100):
    return {"pitch": pitch, "start": start, "duration": dur, "velocity": vel, "mute": False}


def scale_run(tonic, steps, weights=None):
    weights = weights or [1] * len(steps)
    out, t = [], 0.0
    for s, w in zip(steps, weights):
        out.append(n(60 + tonic + s, t, dur=w))
        t += w
    return out


def test_detect_major_and_minor_keys():
    c_major = scale_run(0, [0, 2, 4, 5, 7, 9, 11, 0, 4, 7], [2, 1, 2, 1, 2, 1, 1, 2, 1, 2])
    k = detect_key(c_major)
    assert k.name == "C major" and k.confidence > 0.7
    a_minor = scale_run(9, [0, 3, 7, 0, 2, 3, 5, 7, 8, 10, 0, 7], [2, 1, 2, 2, 1, 1, 1, 2, 1, 1, 2, 1])
    k = detect_key(a_minor)
    assert (k.tonic, k.mode) == (9, "minor") and k.scale == "minor"
    assert detect_key([n(60, 0)]) is None  # one pitch class: no key


def test_modal_flavours():
    phrygian = scale_run(4, [0, 1, 0, 3, 7, 0, 1, 5, 7, 8, 0], [2, 1, 2, 1, 2, 2, 1, 1, 1, 1, 2])
    k = detect_key(phrygian)
    assert k.tonic == 4 and k.scale == "phrygian"
    dorian = scale_run(2, [0, 3, 7, 9, 0, 2, 3, 5, 7, 9, 10, 0], [2, 1, 2, 1, 2, 1, 1, 1, 2, 1, 1, 2])
    k = detect_key(dorian)
    assert k.tonic == 2 and k.scale == "dorian"


def test_chords_and_rhythm():
    bar1 = [n(p, 0, 4) for p in (57, 60, 64)]          # A minor
    bar2 = [n(p, 4, 4) for p in (53, 57, 60, 64)]      # F maj7
    assert chords_per_bar(bar1 + bar2, 8) == ["Am", "Fmaj7"]
    straight = [n(36, i * 0.25, 0.1) for i in range(16)]
    r = rhythm(straight)
    assert r["on_grid"] == 1.0 and abs(r["swing"]) < 0.01
    swung = [n(42, b * 0.5 + (0.25 + 0.08 if b % 2 else 0), 0.1) for b in range(8)]  # late off-beat 16ths
    assert rhythm(swung)["swing"] > 0.2


def test_describe_drum_clip():
    notes = [n(36, b, 0.25) for b in range(8)] + [n(42, b + 0.5, 0.1) for b in range(8)]
    d = describe_clip(notes, 8, drum_hint=True)
    assert d["role"] == "drums" and d["four_on_the_floor"] == 1.0 and d["drums"]["kick"] == 8
    bass = [n(33 + (i % 2) * 7, i * 0.5, 0.4) for i in range(16)]
    assert describe_clip(bass, 8)["role"] == "bass"


ALS = """<?xml version="1.0" encoding="UTF-8"?>
<Ableton MajorVersion="5" MinorVersion="12.0_12120" Creator="Ableton Live 12.1.11">
<LiveSet>
 <Tracks>
  <MidiTrack Id="1">
   <Name><EffectiveName Value="Bass" /></Name>
   <AutomationEnvelopes><Envelopes>
    <AutomationEnvelope Id="0"><EnvelopeTarget><PointeeId Value="500" /></EnvelopeTarget>
     <Automation><Events>
      <FloatEvent Id="1" Time="-63072000" Value="0.5" />
      <FloatEvent Id="2" Time="0" Value="0.1" /><FloatEvent Id="3" Time="16" Value="0.9" />
     </Events></Automation></AutomationEnvelope>
   </Envelopes></AutomationEnvelopes>
   <DeviceChain>
    <MainSequencer><ClipSlotList>
     <ClipSlot Id="0"><ClipSlot><Value>
      <MidiClip Id="0" Time="0">
       <CurrentStart Value="0" /><CurrentEnd Value="4" /><Name Value="riff" />
       <Loop><LoopStart Value="0" /><LoopEnd Value="4" /><LoopOn Value="true" /></Loop>
       <Notes><KeyTracks>
        <KeyTrack Id="0"><Notes>
         <MidiNoteEvent Time="0" Duration="1" Velocity="100" IsEnabled="true" />
         <MidiNoteEvent Time="2" Duration="1" Velocity="90" IsEnabled="false" />
        </Notes><MidiKey Value="33" /></KeyTrack>
        <KeyTrack Id="1"><Notes>
         <MidiNoteEvent Time="1" Duration="1" Velocity="80" IsEnabled="true" />
        </Notes><MidiKey Value="36" /></KeyTrack>
       </KeyTracks></Notes>
      </MidiClip>
     </Value></ClipSlot></ClipSlot>
     <ClipSlot Id="1"><ClipSlot><Value /></ClipSlot></ClipSlot>
    </ClipSlotList></MainSequencer>
    <DeviceChain><Devices>
     <InstrumentVector Id="0"><UserName Value="" /><On><Manual Value="true" /></On>
      <FilterCutoff><Manual Value="0.5" /><AutomationTarget Id="500" /></FilterCutoff>
     </InstrumentVector>
     <AutoFilter Id="1"><UserName Value="Dark" /><On><Manual Value="false" /></On></AutoFilter>
    </Devices></DeviceChain>
   </DeviceChain>
  </MidiTrack>
 </Tracks>
 <MainTrack><DeviceChain><Mixer><Tempo><Manual Value="133" /></Tempo></Mixer></DeviceChain></MainTrack>
 <InKey Value="true" />
 <ScaleInformation><Root Value="9" /><Name Value="1" /></ScaleInformation>
</LiveSet>
</Ableton>"""


def test_read_als(tmp_path):
    path = tmp_path / "song.als"
    with gzip.open(path, "wb") as f:
        f.write(ALS.encode("utf-8"))
    s = read_als(path)
    assert s["tempo"] == 133.0 and s["scale"] == {"root": 9, "name": "1"}
    bass = s["tracks"][0]
    assert bass["name"] == "Bass" and bass["kind"] == "midi"
    assert [d["name"] for d in bass["devices"]] == ["Wavetable", "Dark"]
    assert bass["devices"][1]["on"] is False
    clip = bass["clips"][0]
    assert clip["slot"] == 0 and clip["length"] == 4 and clip["name"] == "riff"
    assert [(x["pitch"], x["start"], x["mute"]) for x in clip["notes"]] == [(33, 0, False), (36, 1, False), (33, 2, True)]
    auto = bass["automation"][0]
    assert (auto["target"], auto["points"], auto["range"]) == ("Wavetable: FilterCutoff", 2, [0.1, 0.9])
    assert [v for _, v in auto["events"]] == [0.1, 0.9]
    report = analyze_set(s)
    assert report["tracks"][0]["automation"] == ["Wavetable: FilterCutoff (2 pts)"]
    assert "Bass" in format_report(report)


# ------------------------------------------------------------ Live reading through the Remote Script
class P:
    def __init__(self, name, value, lo=0.0, hi=1.0, quantized=False, items=()):
        self.name, self.value, self.min, self.max = name, value, lo, hi
        self.is_quantized, self.value_items, self.default_value = quantized, list(items), lo

    def str_for_value(self, v):
        return f"{v:.2f}"


class Dev:
    def __init__(self, name, class_name, dtype, params, drums=False):
        self.name, self.class_name, self.type, self.parameters = name, class_name, dtype, params
        self.can_have_drum_pads, self.can_have_chains = drums, drums


class Clip:
    def __init__(self, length, notes):
        self.length, self.loop_start, self.loop_end = length, 0.0, length
        self.name, self.is_midi_clip, self.notes, self.start_time = "c", True, notes, 0.0


class Slot:
    def __init__(self, clip=None):
        self.clip = clip

    @property
    def has_clip(self):
        return self.clip is not None


class Track:
    def __init__(self, name, slots, devices, arrangement=()):
        self.name, self.has_midi_input, self.clip_slots = name, True, slots
        self.devices, self.arrangement_clips = devices, list(arrangement)


class View:
    pass


class Song:
    def __init__(self):
        drums = [(36, float(b), 0.25, 110.0, False) for b in range(4)]
        bass = [(33, b * 0.5, 0.4, 100.0, False) for b in range(8)] + [(40, 3.5, 0.4, 100.0, False)]
        self.tracks = [
            Track("Drums", [Slot(Clip(4.0, drums)), Slot()], [Dev("Kit", "DrumGroupDevice", 1, [], drums=True)]),
            Track("Bass", [Slot()], [Dev("Wavetable", "InstrumentVector", 1,
                                         [P("Device On", 1.0, quantized=True, items=("Off", "On")),
                                          P("Filter 1 Freq", 0.4)])],
                  arrangement=[Clip(4.0, bass)]),
        ]
        self.scenes = ["s0", "s1"]
        self.tempo, self.is_playing, self.signature_numerator, self.signature_denominator = 128.0, False, 4, 4
        self.view = View()
        self.view.selected_track = self.tracks[1]
        self.view.selected_scene = "s1"
        self.view.highlighted_clip_slot = self.tracks[1].clip_slots[0]


class FakeClient:
    def __init__(self, song):
        self.song = song

    def call(self, command, **params):
        reply = commands.execute(self.song, {"command": command, "params": params})
        assert reply["ok"], reply
        return reply["result"]


def test_live_inspection_commands():
    song = Song()
    live = FakeClient(song)
    d = live.call("get_track_details", track_index=1)
    assert d["devices"][0]["type"] == "instrument" and d["arrangement_clips"][0]["length"] == 4.0
    params = live.call("get_device_parameters", track_index=1, device_index=0)["parameters"]
    assert params[0]["items"] == ["Off", "On"] and params[1]["name"] == "Filter 1 Freq"
    assert params[1]["display"] == "0.40"
    sel = live.call("get_selection")
    assert sel == {"track_index": 1, "track_name": "Bass", "scene_index": 1, "clip_index": 0, "has_clip": False}
    reply = commands.execute(song, {"command": "get_device_parameters",
                                    "params": {"track_index": 1, "device_index": 5}})
    assert not reply["ok"] and "out of range" in reply["error"]


def test_read_live_and_report():
    s = read_live(FakeClient(Song()))
    assert s["tempo"] == 128.0 and s["tracks"][0]["drum_rack"]
    assert s["tracks"][1]["devices"][0]["type"] == "Wavetable"
    assert s["tracks"][1]["clips"][0]["where"] == "arrangement"
    report = analyze_set(s)
    roles = [t["main_clip"]["role"] for t in report["tracks"]]
    assert roles == ["drums", "bass"]
    assert report["key"]["tonic"] == "A"


def test_match_settings_and_cli_args(monkeypatch):
    import argparse
    from analysis import report as R
    live_set = {"source": "x", "tempo": 172.0, "tracks": [{"index": 0, "name": "Bass", "kind": "midi", "devices": [],
                "nested_devices": [], "drum_rack": False, "audio_clips": 0, "automation": [],
                "clips": [{"name": "b", "where": "session", "slot": 0, "length": 8.0, "notes": [
                    {"pitch": p, "start": i * 0.5, "duration": 0.4, "velocity": 100, "mute": False}
                    for i, p in enumerate([33, 33, 36, 40, 33, 31, 33, 28] * 2)]}]}]}
    m = R.match_settings(live_set)
    assert m["bpm"] == 172 and m["key"] == "A" and m["scale"] in ("minor", "dorian", "phrygian")
    args = argparse.Namespace(match="x.als", key=None, scale=None, bpm=140)
    monkeypatch.setattr(R, "read_match", lambda src: m)
    R.apply_match(args, log=lambda *_: None)
    assert (args.key, args.bpm) == ("A", 140)           # an explicit --bpm wins
