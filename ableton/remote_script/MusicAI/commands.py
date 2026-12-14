"""Commands the MusicAI Remote Script understands.

Pure logic on top of Live's object model (song, tracks, clip slots, clips),
with no sockets or threads, so it can be unit-tested with fake objects outside
Live. Every function runs on Live's main thread (see MusicAI.py).

Safety rules (PROJECT_SPEC.md section 7):
- never delete or overwrite: clips are only created in EMPTY slots,
  tracks are only added;
- validate every index and value and raise CommandError with a clear message;
- devices, parameters and automation are only changed on tracks this script
  created during the current Live session (CREATED_TRACKS), unless the caller
  passes force=True. Deleting is only allowed on those tracks.
"""

PROTOCOL_VERSION = 5


class CommandError(Exception):
    pass


# Tracks created through create_midi_track since Live started. Live's API
# objects compare equal when they wrap the same track.
CREATED_TRACKS = []


def _is_created(track):
    return any(track == t for t in CREATED_TRACKS)


def _own_track(song, index, force=False):
    track = _track(song, index)
    if not force and not _is_created(track):
        raise CommandError("track %d was not created by MusicAI in this session: refusing to change it "
                           "(pass force=true to allow)" % index)
    return track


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
    CREATED_TRACKS.append(track)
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


def create_scene(song, name=None, **_):
    """Append an empty scene at the end of the set (existing scenes are untouched)."""
    n = len(list(song.scenes))
    song.create_scene(-1)
    scene = list(song.scenes)[n]
    if name:
        scene.name = str(name)[:100]
    return {"scene_index": n}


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


def _target_clip(song, track_index, clip_index, arrangement=False):
    """A session clip (slot index) or, with arrangement=True, an Arrangement clip (its index)."""
    if arrangement:
        return _arrangement_clip(song, track_index, clip_index)
    return _midi_clip(song, track_index, clip_index)


def create_arrangement_clip(song, track_index, start_beats, length_beats, name=None, force=False, **_):
    """Create an empty MIDI clip in the Arrangement (Live 12.1+), only on a track MusicAI created
    in this session, and only where the track has no clip yet."""
    track = _own_track(song, track_index, force)
    if not hasattr(track, "create_midi_clip"):
        raise CommandError("this Live version cannot create Arrangement clips from a script (Live 12.1+)")
    for v, lo, hi in (("start_beats", 0, 100000), ("length_beats", 0.25, 4096)):
        x = locals()[v]
        if not isinstance(x, (int, float)) or not lo <= x <= hi:
            raise CommandError("%s must be between %g and %g" % (v, lo, hi))
    start, end = float(start_beats), float(start_beats) + float(length_beats)
    for c in track.arrangement_clips:
        if c.start_time < end - 1e-6 and start < c.end_time - 1e-6:
            raise CommandError("track %d already has a clip at %g..%g: refusing to overlap"
                               % (track_index, c.start_time, c.end_time))
    clip = track.create_midi_clip(start, float(length_beats))
    if name:
        clip.name = str(name)[:100]
    index = _index_of(list(track.arrangement_clips), clip)
    return {"track_index": track_index, "clip_index": index, "start": start}


def add_notes(song, track_index, clip_index, notes, arrangement=False, **_):
    """Add notes (beats) to an existing MIDI clip. Existing notes are kept."""
    clip = _target_clip(song, track_index, clip_index, arrangement)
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
            "quantized": bool(p.is_quantized)}
    try:  # Live raises "no default value available" for some parameters (e.g. macros, rack chains)
        info["default"] = float(p.default_value)
    except Exception:
        info["default"] = float(p.min)
    if p.is_quantized:
        try:
            info["items"] = [str(v) for v in p.value_items]
        except Exception:
            info["items"] = []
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
        # a kit preset: not the empty "Drum Rack" device listed next to the kits, not a one-shot sample
        low = item.name.lower()
        is_sample = low.endswith((".wav", ".aif", ".aiff", ".flac", ".mp3", ".ogg"))
        is_kit = not is_sample and (".adg" in low or ".adg" in str(getattr(item, "uri", "")).lower()
                                    or not getattr(item, "is_device", False))
        if item.is_loadable and is_kit and wanted in item.name.lower():
            song.view.selected_track = track
            browser.load_item(item)
            return {"loaded": item.name}
        if item.is_folder:
            stack.extend(item.children)
    raise CommandError("no drum kit matching %r found in the browser" % name_contains)


DEVICE_CATEGORIES = ("instruments", "audio_effects", "midi_effects", "drums", "max_for_live")


def _strip_ext(name):
    low = name.lower()
    for ext in (".adv", ".adg", ".amxd"):
        if low.endswith(ext):
            return low[:-len(ext)]
    return low


def _search(root, wanted, limit=20000):
    """Breadth-first search under `root` for a loadable item called `wanted` (devices first)."""
    stack, visited, fallback = [root], 0, None
    while stack and visited < limit:
        item = stack.pop(0)
        visited += 1
        if item.is_loadable and _strip_ext(item.name) == wanted:
            if getattr(item, "is_device", False):
                return item
            fallback = fallback or item
        if item.is_folder or getattr(item, "is_device", False):
            stack.extend(item.children)
    return fallback


def _top_level(root, wanted):
    """A loadable item called `wanted` directly under `root` (where Live lists its devices)."""
    for item in root.children:
        if item.is_loadable and _strip_ext(item.name) == wanted:
            return item
    return None


def _find_browser_item(browser, name, categories):
    """A device ("Wavetable"), a preset ("Dub Techno Bass") or a preset of a device
    ("Drift/Dub Techno Bass", faster and unambiguous). Returns (item, category).

    Every category's top level is checked before any deep search: browsing all
    the instrument presets to find "Auto Filter" would take longer than a reply may.
    """
    text = str(name).strip()
    device, preset = (text.split("/", 1) + [None])[:2] if "/" in text else (text, None)
    roots = [(cat, getattr(browser, cat, None)) for cat in categories]
    roots = [(cat, root) for cat, root in roots if root is not None]
    wanted = device.strip().lower()
    found = [(cat, _top_level(root, wanted)) for cat, root in roots]
    found = [(cat, item) for cat, item in found if item is not None]
    if not found:
        found = [(cat, _search(root, wanted)) for cat, root in roots]
    for cat, item in found:
        if item is None:
            continue
        if preset is None:
            return item, cat
        found = _search(item, preset.strip().lower())
        if found is not None:
            return found, cat
    return None, None


def load_device(song, track_index, name, category=None, force=False, **_):
    """Load a native device ("Wavetable", "Auto Filter"), a preset ("Dub Techno Bass") or a
    device's preset ("Drift/Dub Techno Bass") at the end of a track.

    An instrument is refused if the track already has one (loading would
    replace it). Effects are appended after the last device.
    """
    import Live
    track = _own_track(song, track_index, force)
    cats = (category,) if category else DEVICE_CATEGORIES
    if category and category not in DEVICE_CATEGORIES:
        raise CommandError("category must be one of %s" % ", ".join(DEVICE_CATEGORIES))
    browser = Live.Application.get_application().browser
    item, found_in = _find_browser_item(browser, name, cats)
    if item is None:
        raise CommandError("no device or preset called %r found in the browser" % name)
    before = list(track.devices)
    has_instrument = any(d.type == Live.Device.DeviceType.instrument for d in before)
    if has_instrument and found_in in ("instruments", "drums"):
        raise CommandError("track %d already has an instrument" % track_index)
    song.view.selected_track = track
    if before:
        song.view.select_device(before[-1])
    browser.load_item(item)
    after = list(track.devices)
    new = [i for i, d in enumerate(after) if not any(d == b for b in before)]
    return {"loaded": item.name, "category": found_in, "device_index": new[0] if new else None,
            "devices": len(after)}


def _parameter(device, parameter):
    params = list(device.parameters)
    if isinstance(parameter, int):
        if not 0 <= parameter < len(params):
            raise CommandError("parameter index %r out of range (0..%d)" % (parameter, len(params) - 1))
        return params[parameter]
    wanted = str(parameter).strip().lower()
    for p in params:
        if p.name.lower() == wanted or str(getattr(p, "original_name", "")).lower() == wanted:
            return p
    raise CommandError("device %r has no parameter %r" % (device.name, parameter))


MIXER_PARAMETERS = ("volume", "pan", "send a", "send b", "send c", "send d")


def _target_parameter(track, device_index, parameter):
    """A device parameter, or a mixer one when device_index == "mixer"."""
    if device_index == "mixer":
        mixer = track.mixer_device
        key = str(parameter).strip().lower()
        if key == "volume":
            return mixer.volume
        if key in ("pan", "panning"):
            return mixer.panning
        if key.startswith("send "):
            sends = list(mixer.sends)
            i = ord(key[-1]) - ord("a")
            if 0 <= i < len(sends):
                return sends[i]
        raise CommandError("mixer parameter must be one of %s" % ", ".join(MIXER_PARAMETERS))
    devices = list(track.devices)
    if not isinstance(device_index, int) or not 0 <= device_index < len(devices):
        raise CommandError("device_index %r out of range (0..%d)" % (device_index, len(devices) - 1))
    return _parameter(devices[device_index], parameter)


def _to_value(p, value, normalized):
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise CommandError("value %r is not a number" % (value,))
    if normalized:
        if not 0.0 <= v <= 1.0:
            raise CommandError("normalized value %r must be between 0 and 1" % v)
        v = p.min + v * (p.max - p.min)
    if not p.min <= v <= p.max:
        raise CommandError("value %r out of range for %r (%g..%g)" % (v, p.name, p.min, p.max))
    if p.is_quantized:
        v = float(round(v))
    return v


def set_device_parameter(song, track_index, device_index, parameter, value, normalized=False, force=False, **_):
    """Set one parameter (by index or name) of a device, or of the mixer ("mixer")."""
    track = _own_track(song, track_index, force)
    p = _target_parameter(track, device_index, parameter)
    if not getattr(p, "is_enabled", True):
        raise CommandError("parameter %r is disabled (e.g. controlled by a macro)" % p.name)
    p.value = _to_value(p, value, normalized)
    return {"parameter": p.name, "value": p.value}


def add_automation(song, track_index, clip_index, device_index, parameter, points, normalized=True,
                   step=0.25, force=False, arrangement=False, **_):
    """Write an automation envelope into a session clip.

    points: [[beat, value], ...] in clip time, linear in between. The envelope
    is drawn as steps of `step` beats (Live's API has no ramp primitive).
    """
    track = _own_track(song, track_index, force)
    clip = _target_clip(song, track_index, clip_index, arrangement)
    p = _target_parameter(track, device_index, parameter)
    if not isinstance(points, list) or len(points) < 1:
        raise CommandError("points must be a non-empty list of [beat, value]")
    try:
        pts = sorted((float(t), _to_value(p, v, normalized)) for t, v in points)
    except (TypeError, ValueError):
        raise CommandError("points must be [beat, value] pairs")
    if not isinstance(step, (int, float)) or not 1.0 / 64 <= step <= 16:
        raise CommandError("step must be between 1/64 and 16 beats")
    end = float(clip.length)
    if pts[0][0] < 0 or pts[-1][0] > end + 1e-6:
        raise CommandError("automation points must lie inside the clip (0..%g beats)" % end)
    env = clip.automation_envelope(p)
    if env is None:
        env = clip.create_automation_envelope(p)
    if env is None:
        raise CommandError("Live refused to create an envelope for %r" % p.name)
    written, t = 0, pts[0][0]
    if len(pts) == 1:
        env.insert_step(0.0, end, pts[0][1])
        return {"parameter": p.name, "steps": 1}
    while t < pts[-1][0] - 1e-9:
        mid = t + step / 2.0
        for (t0, v0), (t1, v1) in zip(pts, pts[1:]):
            if t0 <= mid <= t1:
                v = v0 if t1 == t0 else v0 + (v1 - v0) * (mid - t0) / (t1 - t0)
                break
        else:
            v = pts[-1][1]
        if p.is_quantized:
            v = float(round(v))
        env.insert_step(t, min(step, pts[-1][0] - t), v)
        written += 1
        t += step
    return {"parameter": p.name, "steps": written}


def delete_device(song, track_index, device_index, **_):
    """Remove a device, only on a track MusicAI created in this session."""
    track = _own_track(song, track_index)
    devices = list(track.devices)
    if not isinstance(device_index, int) or not 0 <= device_index < len(devices):
        raise CommandError("device_index %r out of range" % (device_index,))
    track.delete_device(device_index)
    return {"deleted": device_index}


def delete_track(song, track_index, **_):
    """Remove a track, only one MusicAI created in this session."""
    track = _own_track(song, track_index)
    song.delete_track(track_index)
    CREATED_TRACKS[:] = [t for t in CREATED_TRACKS if not t == track]
    return {"deleted": track_index}


COMMANDS = {f.__name__: f for f in (ping, get_session, set_tempo, create_midi_track, first_empty_slot,
                                    create_clip, add_notes, get_clip_notes, fire_clip, load_drum_kit,
                                    get_arrangement_clip_notes, get_track_details, get_device_parameters,
                                    get_selection, load_device, set_device_parameter, add_automation,
                                    delete_device, delete_track, create_scene, create_arrangement_clip)}

# Commands that change the set (the rest only read it).
WRITE_COMMANDS = {"set_tempo", "create_midi_track", "create_clip", "add_notes", "fire_clip", "load_drum_kit",
                  "load_device", "set_device_parameter", "add_automation", "delete_device", "delete_track",
                  "create_scene", "create_arrangement_clip"}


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
