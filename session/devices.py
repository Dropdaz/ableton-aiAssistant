"""Device dictionary: friendly control names -> Live parameter names.

Live's parameter names differ between devices and versions ("Filter 1 Freq"
in Wavetable, "Frequency" in Auto Filter...). Generators and the session
language use short, stable control names ("cutoff", "resonance", "mix",
"drive", "position"...), and `resolve()` finds the matching parameter among
the ones the device really has (read with get_device_parameters).

The candidate lists come from Live's documentation and the parameter names
seen in saved sets. They are checked against the real install with
`dump_devices.py`, which writes the exact parameter list of every device:
when a candidate is wrong the fuzzy fallback usually still finds it, and the
dump shows what to fix here.
"""

import re

# Devices this project cares about, by role (PROJECT_SPEC.md phase 5).
CORE_DEVICES = {
    "instruments": ["Wavetable", "Operator", "Drift", "Simpler", "Sampler", "Analog", "Meld", "Collision",
                    "Tension", "Electric", "Drum Rack"],
    "audio_effects": ["Auto Filter", "EQ Eight", "Compressor", "Glue Compressor", "Saturator", "Roar",
                      "Reverb", "Hybrid Reverb", "Echo", "Delay", "Utility", "Corpus", "Resonators",
                      "Spectral Resonator", "Spectral Time", "Auto Pan", "Chorus-Ensemble", "Phaser-Flanger",
                      "Redux", "Erosion", "Overdrive", "Pedal", "Grain Delay", "Beat Repeat"],
    "midi_effects": ["Arpeggiator", "Chord", "Note Echo", "Random", "Scale", "Velocity"],
}

# Max for Live devices shipped with Suite (loaded the same way, from the browser).
MAX_DEVICES = ["Granulator III", "LFO", "Envelope Follower", "Shaper"]

# control -> candidate parameter names, most likely first.
COMMON = {
    "mix": ["Dry/Wet", "Dry Wet", "DryWet", "Mix"],
    "volume": ["Volume", "Output", "Gain", "Out Gain"],
    "on": ["Device On"],
}

CONTROLS = {
    "Wavetable": {
        "cutoff": ["Filter 1 Freq"], "resonance": ["Filter 1 Res"], "drive": ["Filter 1 Drive"],
        "position": ["Osc 1 Pos"], "position2": ["Osc 2 Pos"], "attack": ["Amp Attack"],
        "decay": ["Amp Decay"], "sustain": ["Amp Sustain"], "release": ["Amp Release"],
        "volume": ["Volume"],
    },
    "Operator": {
        "cutoff": ["Filter Freq"], "resonance": ["Filter Res"], "attack": ["Ae Attack"],
        "decay": ["Ae Decay"], "release": ["Ae Release"], "tone": ["Tone"], "volume": ["Volume"],
    },
    "Drift": {
        "cutoff": ["Filter Freq", "Filter Frequency", "LP Freq"], "resonance": ["Filter Res", "Resonance"],
        "shape": ["Osc 1 Shape", "Shape"], "attack": ["Env 1 Attack", "Attack"],
        "decay": ["Env 1 Decay", "Decay"], "release": ["Env 1 Release", "Release"], "volume": ["Volume"],
    },
    "Simpler": {
        "cutoff": ["Filter Freq"], "resonance": ["Filter Res"], "attack": ["Ve Attack"],
        "decay": ["Ve Decay"], "release": ["Ve Release"], "start": ["S Start"], "volume": ["Volume"],
    },
    "Analog": {
        "cutoff": ["F1 Freq"], "resonance": ["F1 Resonance"], "volume": ["Volume"],
    },
    "Meld": {
        "cutoff": ["A Filter Frequency", "A Filter Freq"], "resonance": ["A Filter Resonance", "A Filter Res"],
        "volume": ["Volume"],
    },
    "Auto Filter": {
        "cutoff": ["Frequency", "Filter Frequency"], "resonance": ["Resonance", "Res"],
        "drive": ["Drive"], "lfo_amount": ["LFO Amount", "LFO Amt"], "lfo_rate": ["LFO Frequency", "LFO Rate"],
    },
    "Saturator": {"drive": ["Drive"], "output": ["Output"]},
    "Roar": {"drive": ["Stage 1 Amount", "Drive", "Input Drive"], "output": ["Output Gain", "Output"]},
    "Reverb": {"decay": ["Decay Time"], "size": ["Room Size"], "predelay": ["Predelay"],
               "freeze": ["Freeze On", "Freeze"]},
    "Hybrid Reverb": {"decay": ["Decay", "Decay Time"], "size": ["Size"], "predelay": ["Predelay"],
                      "freeze": ["Freeze"]},
    "Echo": {"feedback": ["Feedback"], "time": ["L Time", "L Sync"], "reverb": ["Reverb Level"],
             "modulation": ["Mod Depth", "Modulation"]},
    "Delay": {"feedback": ["Feedback"], "time": ["L Time", "L Sync"]},
    "Utility": {"gain": ["Gain"], "width": ["Stereo Width", "Width"], "pan": ["Balance", "Panorama"],
                "mono": ["Mono"]},
    "Corpus": {"decay": ["Decay"], "tune": ["Tune"], "brightness": ["Brightness", "Bright"]},
    "Resonators": {"decay": ["Decay"], "brightness": ["Const"]},
    "Spectral Resonator": {"decay": ["Decay"], "frequency": ["Freq", "Frequency"], "stretch": ["Stretch"]},
    "Spectral Time": {"freeze": ["Freeze On", "Freeze"], "time": ["Delay Time", "Time"],
                      "feedback": ["Feedback"]},
    "Auto Pan": {"amount": ["Amount"], "rate": ["Frequency", "Rate"]},
    "Granulator III": {"position": ["Position"], "grain_size": ["Grain Size", "Size"], "spray": ["Spray"],
                       "density": ["Density"]},
    "EQ Eight": {"low_cut": ["1 Frequency A"], "high_cut": ["8 Frequency A"]},
    "Compressor": {"threshold": ["Threshold"], "ratio": ["Ratio"]},
}


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def control_names(device_type: str) -> list[str]:
    return sorted(set(CONTROLS.get(device_type, {})) | set(COMMON))


def resolve(device_type: str, control: str, parameter_names: list[str]) -> str | None:
    """The real parameter name for `control` on a device, or None.

    Order: an exact parameter name; the dictionary candidates (exact, then
    case/punctuation-insensitive); finally a parameter whose name contains the
    control word (e.g. "cutoff" -> nothing, "feedback" -> "Feedback L").
    """
    by_norm = {_norm(p): p for p in parameter_names}
    if control in parameter_names:
        return control
    if _norm(control) in by_norm:
        return by_norm[_norm(control)]
    candidates = CONTROLS.get(device_type, {}).get(control, []) + COMMON.get(control, [])
    for c in candidates:
        if c in parameter_names:
            return c
    for c in candidates:
        if _norm(c) in by_norm:
            return by_norm[_norm(c)]
    word = _norm(control)
    if len(word) >= 4:
        matches = [p for p in parameter_names if word in _norm(p)]
        if len(matches) == 1:
            return matches[0]
    return None
