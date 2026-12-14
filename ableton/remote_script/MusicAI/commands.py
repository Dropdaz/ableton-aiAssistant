"""Commands the MusicAI Remote Script understands.

Pure logic on top of Live's object model (song, tracks, clip slots, clips),
with no sockets or threads, so it can be unit-tested with fake objects outside
Live. Every function runs on Live's main thread (see MusicAI.py).

Safety rules (PROJECT_SPEC.md section 7):
- never delete or overwrite: clips are only created in EMPTY slots,
  tracks are only added;
- validate every index and value and raise CommandError with a clear message.
"""

PROTOCOL_VERSION = 2


class CommandError(Exception):
    pass


def _track(song, index):
    tracks = list(song.tracks)
    if not isinstance(index, int) or not 0 <= index < len(tracks):
        raise CommandError("track_index %r out of range (0..%d)" % (index, len(tracks) - 1))
    return tracks[index]


def _slot(track, index):
    slots = list(track.clip_slots)
    if not isinstance(index, int) or not 0 <= index < len(slots):
        raise CommandError("clip_index %r out of range (0..%d)" % (index, len(slots) - 1))
    return slots[index]


def _midi_clip(song, track_index, clip_index):
    slot = _slot(_track(song, track_index), clip_index)
    if not slot.has_clip:
        raise CommandError("no clip in track %d, slot %d" % (track_index, clip_index))
    clip = slot.clip
    if not clip.is_midi_clip:
        raise CommandError("clip in track %d, slot %d is not a MIDI clip" % (track_index, clip_index))
    return clip


def ping(song, **_):
    return {"pong": True, "protocol": PROTOCOL_VERSION}


def get_session(song, **_):
    tracks = []
    for i, t in enumerate(song.tracks):
        slots = list(t.clip_slots)
        tracks.append({
            "index": i,
            "name": t.name,
            "midi": bool(t.has_midi_input),
            "clips": [j for j, s in enumerate(slots) if s.has_clip],
            "slots": len(slots),
        })
    return {"tempo": song.tempo, "is_playing": song.is_playing,
            "signature": [song.signature_numerator, song.signature_denominator], "tracks": tracks}


def set_tempo(song, bpm, **_):
    if not isinstance(bpm, (int, float)) or not 20 <= bpm <= 999:
        raise CommandError("bpm must be a number between 20 and 999")
    song.tempo = float(bpm)
    return {"tempo": song.tempo}


def create_midi_track(song, name=None, index=-1, **_):
    """Add a MIDI track (at the end by default). Returns its index."""
    n = len(list(song.tracks))
    if not isinstance(index, int) or not (index == -1 or 0 <= index <= n):
        raise CommandError("index must be -1 (end) or 0..%d" % n)
    song.create_midi_track(index)
    new_index = n if index == -1 else index
    track = list(song.tracks)[new_index]
    if name:
        track.name = str(name)[:100]
    return {"track_index": new_index, "name": track.name}


def first_empty_slot(song, track_index, **_):
    for j, s in enumerate(_track(song, track_index).clip_slots):
        if not s.has_clip:
            return {"clip_index": j}
    raise CommandError("track %d has no empty clip slot" % track_index)


def create_clip(song, track_index, length_beats, clip_index=None, name=None, **_):
    """Create an empty MIDI clip in an empty slot (the first empty one by default)."""
    if not isinstance(length_beats, (int, float)) or not 0 < length_beats <= 4096:
        raise CommandError("length_beats must be > 0 and <= 4096")
    track = _track(song, track_index)
    if not track.has_midi_input:
        raise CommandError("track %d is not a MIDI track" % track_index)
    if clip_index is None:
        clip_index = first_empty_slot(song, track_index)["clip_index"]
    slot = _slot(track, clip_index)
    if slot.has_clip:
        raise CommandError("slot %d of track %d already has a clip: refusing to overwrite" % (clip_index, track_index))
    slot.create_clip(float(length_beats))
    if name:
        slot.clip.name = str(name)[:100]
    return {"track_index": track_index, "clip_index": clip_index}


def _validate_notes(notes):
    out = []
    if not isinstance(notes, list) or not notes:
        raise CommandError("notes must be a non-empty list")
    for k, n in enumerate(notes):
        try:
            pitch, start, dur, vel = int(n["pitch"]), float(n["start"]), float(n["duration"]), float(n["velocity"])
        except (KeyError, TypeError, ValueError):
            raise CommandError("note %d needs numeric pitch, start, duration, velocity" % k)
        if not (0 <= pitch <= 127 and start >= 0 and dur > 0 and 1 <= vel <= 127):
            raise CommandError("note %d out of range: %r" % (k, n))
        out.append((pitch, start, dur, vel, bool(n.get("mute", False))))
    return out


def add_notes(song, track_index, clip_index, notes, **_):
    """Add notes (beats) to an existing MIDI clip. Existing notes are kept."""
    clip = _midi_clip(song, track_index, clip_index)
    checked = _validate_notes(notes)
    try:
        import Live  # only available inside Ableton
        spec = Live.Clip.MidiNoteSpecification
        clip.add_new_notes(tuple(spec(pitch=p, start_time=s, duration=d, velocity=v, mute=m)
                                 for p, s, d, v, m in checked))
    except ImportError:
        clip.add_new_notes(tuple(checked))  # fake clips in tests
    return {"added": len(checked)}


def _read_notes(clip):
    length = float(clip.length)
    if hasattr(clip, "get_notes_extended"):
        end = max(length, float(getattr(clip, "loop_end", length)))
        raw = clip.get_notes_extended(0, 128, 0.0, end)
        notes = [{"pitch": int(n.pitch), "start": float(n.start_time), "duration": float(n.duration),
                  "velocity": float(n.velocity), "mute": bool(n.mute)} for n in raw]
    else:  # fakes in tests: list of tuples
        notes = [{"pitch": p, "start": st, "duration": d, "velocity": v, "mute": m} for p, st, d, v, m in clip.notes]
    return sorted(notes, key=lambda n: (n["start"], n["pitch"]))


def _clip_info(clip):
    length = float(clip.length)
    return {"name": clip.name, "length": length, "loop_start": float(getattr(clip, "loop_start", 0.0)),
            "loop_end": float(getattr(clip, "loop_end", length)), "is_midi": bool(clip.is_midi_clip)}


def get_clip_notes(song, track_index, clip_index, **_):
    """Read a MIDI clip (read-only): its notes in beats, length, loop and name."""
    clip = _midi_clip(song, track_index, clip_index)
    info = _clip_info(clip)
    info.update({"track_name": _track(song, track_index).name, "notes": _read_notes(clip)})
    return info


def _arrangement_clip(song, track_index, clip_index):
    track = _track(song, track_index)
    clips = list(getattr(track, "arrangement_clips", []))
    if not isinstance(clip_index, int) or not 0 <= clip_index < len(clips):
        raise CommandError("arrangement clip %r out of range (0..%d)" % (clip_index, len(clips) - 1))
    clip = clips[clip_index]
    if not clip.is_midi_clip:
        raise CommandError("arrangement clip %d of track %d is not a MIDI clip" % (clip_index, track_index))
    return clip


def get_arrangement_clip_notes(song, track_index, clip_index, **_):
    """Read a MIDI clip of the arrangement (read-only)."""
    clip = _arrangement_clip(song, track_index, clip_index)
    info = _clip_info(clip)
    info.update({"start": float(getattr(clip, "start_time", 0.0)), "notes": _read_notes(clip)})
    return info


DEVICE_TYPES = {1: "instrument", 2: "audio_effect", 4: "midi_effect"}


def _device(song, track_index, device_index):
    devices = list(_track(song, track_index).devices)
    if not isinstance(device_index, int) or not 0 <= device_index < len(devices):
        raise CommandError("device_index %r out of range (0..%d)" % (device_index, len(devices) - 1))
    return devices[device_index]


def _device_info(index, d):
    return {"index": index, "name": d.name, "class_name": d.class_name,
            "type": DEVICE_TYPES.get(int(d.type), "other"),
            "drum_rack": bool(getattr(d, "can_have_drum_pads", False)),
            "rack": bool(getattr(d, "can_have_chains", False)),
            "parameters": len(list(d.parameters))}


def get_track_details(song, track_index, **_):
    """Devices, session clips and arrangement clips of one track (read-only)."""
    track = _track(song, track_index)
    session = []
    for j, s in enumerate(track.clip_slots):
        if s.has_clip:
            info = _clip_info(s.clip)
            info["slot"] = j
            session.append(info)
    arrangement = []
    for j, c in enumerate(getattr(track, "arrangement_clips", [])):
        info = _clip_info(c)
        info.update({"index": j, "start": float(getattr(c, "start_time", 0.0))})
        arrangement.append(info)
    return {"index": track_index, "name": track.name, "midi": bool(track.has_midi_input),
            "devices": [_device_info(i, d) for i, d in enumerate(track.devices)],
            "session_clips": session, "arrangement_clips": arrangement}


def _param_info(index, p):
    info = {"index": index, "name": p.name, "value": float(p.value), "min": float(p.min), "max": float(p.max),
            "quantized": bool(p.is_quantized), "default": float(getattr(p, "default_value", p.min))}
    if p.is_quantized:
        info["items"] = [str(v) for v in getattr(p, "value_items", [])]
    if hasattr(p, "str_for_value"):
        try:
            info["display"] = p.str_for_value(p.value)
        except Exception:  # some parameters refuse it
            pass
    return info


def get_device_parameters(song, track_index, device_index, **_):
    """Every parameter of a device: name, value, range, default (read-only)."""
    d = _device(song, track_index, device_index)
    info = _device_info(device_index, d)
    info["parameters"] = [_param_info(i, p) for i, p in enumerate(d.parameters)]
    return info


def _index_of(items, wanted):
    for i, x in enumerate(items):
        if x == wanted:
            return i
    return None


def get_selection(song, **_):
    """What the user has selected in Live: track, highlighted clip slot, scene."""
    view = song.view
    tracks = list(song.tracks)
    track_index = _index_of(tracks, view.selected_track)
    out = {"track_index": track_index, "track_name": view.selected_track.name if view.selected_track else None,
           "scene_index": _index_of(list(song.scenes), view.selected_scene), "clip_index": None}
    slot = getattr(view, "highlighted_clip_slot", None)
    if slot is not None and track_index is not None:
        out["clip_index"] = _index_of(list(tracks[track_index].clip_slots), slot)
        out["has_clip"] = bool(slot.has_clip)
    return out


def fire_clip(song, track_index, clip_index, **_):
    _midi_clip(song, track_index, clip_index)
    _slot(_track(song, track_index), clip_index).fire()
    return {"fired": True}


def load_drum_kit(song, track_index, name_contains="", **_):
    """Load a Drum Rack kit from Live's browser (Drums category) onto a track.

    Uses the first loadable kit whose name contains `name_contains`
    (case-insensitive). Loading adds a device; it never removes one, but the
    track must have no instrument yet, to avoid replacing the user's.
    """
    import Live
    track = _track(song, track_index)
    if any(d.type == Live.Device.DeviceType.instrument for d in track.devices):
        raise CommandError("track %d already has an instrument" % track_index)
    browser = Live.Application.get_application().browser
    wanted = str(name_contains).lower()
    stack = [browser.drums]
    visited = 0
    while stack and visited < 2000:
        item = stack.pop(0)
        visited += 1
        is_kit = ".adg" in item.name.lower() or ".adg" in str(getattr(item, "uri", "")).lower()
        if item.is_loadable and is_kit and wanted in item.name.lower():
            song.view.selected_track = track
            browser.load_item(item)
            return {"loaded": item.name}
        if item.is_folder:
            stack.extend(item.children)
    raise CommandError("no drum kit matching %r found in the browser" % name_contains)


COMMANDS = {f.__name__: f for f in (ping, get_session, set_tempo, create_midi_track, first_empty_slot,
                                    create_clip, add_notes, get_clip_notes, fire_clip, load_drum_kit,
                                    get_arrangement_clip_notes, get_track_details, get_device_parameters,
                                    get_selection)}

# Commands that change the set (the rest only read it).
WRITE_COMMANDS = {"set_tempo", "create_midi_track", "create_clip", "add_notes", "fire_clip", "load_drum_kit"}


def execute(song, request):
    """Run one request {"command": name, "params": {...}} and build the reply."""
    name = request.get("command")
    if name not in COMMANDS:
        return {"ok": False, "error": "unknown command %r" % name}
    try:
        return {"ok": True, "result": COMMANDS[name](song, **(request.get("params") or {}))}
    except CommandError as e:
        return {"ok": False, "error": str(e)}
    except TypeError as e:  # wrong or missing parameters
        return {"ok": False, "error": "bad parameters for %s: %s" % (name, e)}
