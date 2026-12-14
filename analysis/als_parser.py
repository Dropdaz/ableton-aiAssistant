"""Offline reader for Ableton Live sets (.als = gzip-compressed XML). Read-only.

Checked against sets saved by Live 12.1 (schema "12.0_12120"). Extracts:
tempo, time signature, the set's scale (if "In Key" is used), tracks (MIDI,
audio, return, main), their devices (including the ones nested in racks),
MIDI clips with notes (session slots, arrangement and take lanes) and
automation envelopes with the device/parameter they move.

The file is only opened for reading; nothing is ever written back.

    from analysis.als_parser import read_als
    live_set = read_als("My Project/My Song.als")
"""

import gzip
import xml.etree.ElementTree as ET
from pathlib import Path

# Live's XML tag -> name shown in Live's browser.
DEVICE_NAMES = {
    "InstrumentVector": "Wavetable", "OriginalSimpler": "Simpler", "MultiSampler": "Sampler",
    "UltraAnalog": "Analog", "LoungeLizard": "Electric", "StringStudio": "Tension",
    "InstrumentMeld": "Meld", "Eq8": "EQ Eight", "Compressor2": "Compressor",
    "DrumGroupDevice": "Drum Rack", "InstrumentGroupDevice": "Instrument Rack",
    "AudioEffectGroupDevice": "Audio Effect Rack", "MidiEffectGroupDevice": "MIDI Effect Rack",
    "StereoGain": "Utility", "AutoFilter": "Auto Filter", "AutoPan": "Auto Pan",
    "Resonator": "Resonators", "SpectralResonator": "Spectral Resonator",
    "SpectralTime": "Spectral Time", "Hybrid": "Hybrid Reverb", "GlueCompressor": "Glue Compressor",
    "FilterDelay": "Filter Delay", "GrainDelay": "Grain Delay", "MultibandDynamics": "Multiband Dynamics",
    "PluginDevice": "Plug-in", "AuPluginDevice": "Plug-in",
    "MxDeviceInstrument": "Max for Live instrument", "MxDeviceAudioEffect": "Max for Live audio effect",
    "MxDeviceMidiEffect": "Max for Live MIDI effect",
}
TRACK_TAGS = {"MidiTrack": "midi", "AudioTrack": "audio", "ReturnTrack": "return", "GroupTrack": "group"}


def _val(elem, path, default=None, cast=str):
    e = elem.find(path)
    if e is None or e.get("Value") is None:
        return default
    try:
        return cast(e.get("Value"))
    except ValueError:
        return default


def _bool(s: str) -> bool:
    return s.lower() == "true"


def _device_name(dev) -> str:
    user = _val(dev, "UserName", "")
    if user:
        return user
    if dev.tag in ("PluginDevice", "AuPluginDevice"):
        name = _val(dev, ".//PluginDesc//PlugName", "") or _val(dev, ".//PluginDesc//Name", "")
        if name:
            return name
    return DEVICE_NAMES.get(dev.tag, dev.tag)


def _device_type(dev) -> str:
    return DEVICE_NAMES.get(dev.tag, dev.tag)


def _notes(clip) -> list[dict]:
    notes = []
    for kt in clip.findall("Notes/KeyTracks/KeyTrack"):
        pitch = _val(kt, "MidiKey", 0, int)
        for ev in kt.findall("Notes/MidiNoteEvent"):
            notes.append({
                "pitch": pitch,
                "start": float(ev.get("Time", 0)),
                "duration": float(ev.get("Duration", 0)),
                "velocity": float(ev.get("Velocity", 100)),
                "mute": not _bool(ev.get("IsEnabled", "true")),
            })
    return sorted(notes, key=lambda n: (n["start"], n["pitch"]))


def _clip(clip, where: str, position) -> dict:
    start = _val(clip, "CurrentStart", 0.0, float)
    end = _val(clip, "CurrentEnd", 0.0, float)
    loop_on = _val(clip, "Loop/LoopOn", "false") == "true"
    loop_start = _val(clip, "Loop/LoopStart", 0.0, float)
    loop_end = _val(clip, "Loop/LoopEnd", end - start, float)
    return {
        "name": _val(clip, "Name", ""),
        "where": where,                       # "session", "arrangement" or "take"
        "slot" if where == "session" else "time": position,
        "length": round(loop_end - loop_start if loop_on else end - start, 6),
        "loop": [loop_start, loop_end] if loop_on else None,
        "disabled": _val(clip, "Disabled", "false") == "true",
        "notes": _notes(clip),
        "clip_envelopes": len(clip.findall("Envelopes/Envelopes/ClipEnvelope")),
    }


def _automation_targets(root, parent) -> dict[str, str]:
    """AutomationTarget id -> "Device: Parameter" (or "Mixer: Volume")."""
    names = {}
    for at in root.iter("AutomationTarget"):
        param = parent.get(at)
        if param is None:
            continue
        label, node = param.tag, parent.get(param)
        while node is not None:
            if node.tag == "Mixer":
                label = f"Mixer: {param.tag}"
                break
            if parent.get(node) is not None and parent[node].tag == "Devices":
                label = f"{_device_name(node)}: {param.tag}"
                break
            if node.tag in TRACK_TAGS or node.tag in ("MainTrack", "MasterTrack"):
                break
            node = parent.get(node)
        names[at.get("Id")] = label
    return names


def _track(t, kind: str, index: int, targets: dict) -> dict:
    chain = t.find("DeviceChain")
    top = chain.find("DeviceChain/Devices") if chain is not None else None
    devices = [{"name": _device_name(d), "type": _device_type(d), "on": _val(d, "On/Manual", "true") == "true"}
               for d in (list(top) if top is not None else [])]
    nested = set()
    if chain is not None:
        for devs in chain.iter("Devices"):
            if devs is not top:
                nested.update(_device_type(d) for d in devs)
    clips = []
    if chain is not None:
        for j, slot in enumerate(chain.findall("MainSequencer/ClipSlotList/ClipSlot")):
            for c in slot.findall("ClipSlot/Value/MidiClip"):
                clips.append(_clip(c, "session", j))
        for c in chain.findall("MainSequencer/ClipTimeable/ArrangerAutomation/Events/MidiClip"):
            clips.append(_clip(c, "arrangement", round(_val(c, "CurrentStart", 0.0, float), 4)))
    audio_clips = len(t.findall(".//AudioClip"))
    automation = []
    for env in t.findall("AutomationEnvelopes/Envelopes/AutomationEnvelope"):
        pid = _val(env, "EnvelopeTarget/PointeeId", "")
        events = env.findall("Automation/Events/*")
        # The first event at a huge negative time is Live's "value before the song starts".
        real = [e for e in events if float(e.get("Time", 0)) > -1e6]
        values = [float(e.get("Value")) for e in real if e.get("Value") not in (None, "true", "false")]
        automation.append({"target": targets.get(pid, f"id {pid}"), "points": len(real),
                           "range": [min(values), max(values)] if values else None,
                           "events": [(round(float(e.get("Time")), 4), float(e.get("Value"))) for e in real
                                      if e.get("Value") not in (None, "true", "false")]})
    return {
        "index": index,
        "name": _val(t, "Name/EffectiveName", ""),
        "kind": kind,
        "devices": devices,
        "nested_devices": sorted(nested),
        "drum_rack": any(d["type"] == "Drum Rack" for d in devices) or "Drum Rack" in nested,
        "clips": clips,
        "audio_clips": audio_clips,
        "automation": automation,
    }


def read_als(path) -> dict:
    """Parse a .als file into a plain dict (see module docstring)."""
    path = Path(path)
    with gzip.open(path, "rb") as f:
        root = ET.fromstring(f.read())
    live_set = root.find("LiveSet")
    if live_set is None:
        raise ValueError(f"{path} does not look like an Ableton Live set")
    parent = {c: p for p in root.iter() for c in p}
    targets = _automation_targets(root, parent)

    main = live_set.find("MainTrack")
    if main is None:
        main = live_set.find("MasterTrack")  # Live 11 and older
    tempo = _val(main, ".//Tempo/Manual", 120.0, float) if main is not None else 120.0
    num = _val(main, ".//TimeSignature//Numerator", None, int) if main is not None else None

    tracks = []
    for i, t in enumerate(live_set.find("Tracks")):
        tracks.append(_track(t, TRACK_TAGS.get(t.tag, t.tag), i, targets))
    if main is not None:
        tracks.append(_track(main, "main", len(tracks), targets))

    scale = None
    if _val(live_set, "InKey", "false") == "true":
        scale = {"root": _val(live_set, "ScaleInformation/Root", 0, int),
                 "name": _val(live_set, "ScaleInformation/Name", "0")}
    return {
        "source": str(path),
        "creator": root.get("Creator"),
        "tempo": tempo,
        "signature_numerator": num,
        "scale": scale,
        "tracks": tracks,
    }
