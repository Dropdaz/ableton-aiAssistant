"""Deterministic decoder: session-language statements -> Remote Script calls.

    from ableton.client import AbletonClient
    from session.decoder import run_script
    with AbletonClient() as live:
        run_script(live, open("my_session.txt").read())

Everything goes to NEW tracks and clips (the Remote Script refuses to change
tracks it did not create). With a dry-run client, every call is printed and
control names are not resolved against real parameter lists.
"""

from pathlib import Path

from symusic import Score

from analysis.als_parser import DEVICE_NAMES
from session import language as L
from session.devices import resolve

NOTE_BATCH = 500


class DecodeError(RuntimeError):
    pass


class _Track:
    def __init__(self, index):
        self.index = index
        self.devices = []          # [(requested name, device index)]
        self.clip = None           # clip slot index of the last CLIP (or Arrangement clip index)
        self.arrangement = False   # whether self.clip is an Arrangement clip
        self.pending = []          # notes waiting to be sent to self.clip
        self.params = {}           # device index -> (device type, [parameter names])


class Decoder:
    def __init__(self, live, base_dir: Path | None = None, log=print, strict: bool = True):
        """strict=False: a control that no parameter matches is skipped with a warning."""
        self.live, self.base_dir, self.log, self.strict = live, base_dir or Path.cwd(), log, strict
        self.warnings = []
        self.tracks: dict[str, _Track] = {}
        self.scenes: dict[str, int] = {}
        self.dry = getattr(live, "dry_run", False)

    # ------------------------------------------------------------ helpers
    def _flush(self, t: _Track):
        for i in range(0, len(t.pending), NOTE_BATCH):
            self.live.call("add_notes", track_index=t.index, clip_index=t.clip, notes=t.pending[i:i + NOTE_BATCH],
                           **self._where(t))
        t.pending = []

    @staticmethod
    def _where(t: _Track) -> dict:
        return {"arrangement": True} if t.arrangement else {}

    def _device_index(self, t: _Track, name: str) -> int:
        wanted = name.lower()
        for requested, idx in reversed(t.devices):
            # "Drift/Dub Techno Bass" can be referred to as the whole, "Drift" or "Dub Techno Bass"
            if wanted in {requested.lower(), *(part.strip().lower() for part in requested.split("/"))}:
                return idx
        if self.dry:
            raise DecodeError(f"device {name!r} was not loaded on this track")
        details = self.live.call("get_track_details", track_index=t.index)
        for d in reversed(details["devices"]):
            if wanted in (d["name"].lower(), DEVICE_NAMES.get(d["class_name"], d["class_name"]).lower()):
                return d["index"]
        raise DecodeError(f"no device {name!r} on track {t.index}")

    def _param_name(self, t: _Track, device_index: int, control: str) -> str:
        if self.dry:
            return control
        if device_index not in t.params:
            info = self.live.call("get_device_parameters", track_index=t.index, device_index=device_index)
            dtype = DEVICE_NAMES.get(info["class_name"], info["class_name"])
            t.params[device_index] = (dtype, [p["name"] for p in info["parameters"]])
        dtype, names = t.params[device_index]
        found = resolve(dtype, control, names)
        if found is None:
            raise DecodeError(f"{dtype} has no parameter for {control!r}; it has: {', '.join(names)}")
        return found

    def _target(self, t: _Track, device: str, control: str):
        if device.lower() == "mixer":
            return "mixer", control
        idx = self._device_index(t, device)
        return idx, self._param_name(t, idx, control)

    def _need_clip(self, t: _Track, handle: str, what: str):
        if t.clip is None:
            raise DecodeError(f"{what} on {handle!r} needs a CLIP first")

    def _lenient(self, fn, *args):
        from ableton.client import LiveError
        try:
            return fn(*args)
        except (DecodeError, LiveError) as e:
            if self.strict:
                raise
            self.warnings.append(str(e))
            self.log(f"warning: {e} (skipped)")
            return None

    def _lenient_call(self, command, **params):
        from ableton.client import LiveError
        try:
            return self.live.call(command, **params)
        except LiveError as e:
            if self.strict:
                raise
            self.warnings.append(str(e))
            self.log(f"warning: {e} (skipped)")
            return None

    # ------------------------------------------------------------ statements
    def run(self, ops) -> dict:
        for op in ops:
            self.step(op)
        for t in self.tracks.values():
            if t.pending:
                self._flush(t)
        return {h: {"track_index": t.index, "clip_index": t.clip} for h, t in self.tracks.items()}

    def step(self, op):
        live = self.live
        if isinstance(op, L.Tempo):
            live.call("set_tempo", bpm=op.bpm)
            return
        if isinstance(op, L.SceneOp):
            self.scenes[op.handle] = live.call("create_scene", name=op.name or op.handle)["scene_index"]
            return
        if isinstance(op, L.TrackOp):
            r = live.call("create_midi_track", name=op.name or op.handle)
            self.tracks[op.handle] = _Track(r["track_index"])
            return
        t = self.tracks[op.handle]
        if isinstance(op, L.DeviceOp):
            r = self._lenient_call("load_device", track_index=t.index, name=op.device)
            if r is None and "/" in op.device:
                # preset not in this Live install: the bare device ("Wavetable") still plays the part
                base = op.device.split("/")[0]
                r = self._lenient_call("load_device", track_index=t.index, name=base)
                if r is not None:
                    self.log(f"{op.handle}: preset {op.device!r} not found, loaded {base} instead")
            if r is None:
                return
            idx = r.get("device_index")
            if idx is None:   # Live had not updated the device list yet
                idx = len(live.call("get_track_details", track_index=t.index)["devices"]) - 1
            t.devices.append((op.device, idx))
        elif isinstance(op, L.KitOp):
            r = self._lenient_call("load_drum_kit", track_index=t.index, name_contains=op.name_contains)
            if r is None:
                return
            t.devices.append(("Drum Rack", 0))
            self.log(f"{op.handle}: loaded kit {r.get('loaded')}")
        elif isinstance(op, L.SetOp):
            for control, value in op.values.items():
                target = self._lenient(self._target, t, op.device, control)
                if target is None:
                    continue
                dev, param = target
                self._lenient_call("set_device_parameter", track_index=t.index, device_index=dev, parameter=param,
                          value=value, normalized=True)
        elif isinstance(op, L.ClipOp):
            if t.pending:
                self._flush(t)
            if op.at is not None:
                r = live.call("create_arrangement_clip", track_index=t.index, start_beats=op.at,
                              length_beats=op.length, name=op.name)
            else:
                r = live.call("create_clip", track_index=t.index, length_beats=op.length, name=op.name,
                              clip_index=self.scenes[op.scene] if op.scene else None)
            t.clip, t.arrangement = r["clip_index"], op.at is not None
        elif isinstance(op, L.NoteOp):
            self._need_clip(t, op.handle, "NOTE")
            t.pending.append({"pitch": op.pitch, "start": op.start, "duration": op.duration,
                              "velocity": op.velocity})
        elif isinstance(op, L.NotesFileOp):
            from ableton.client import score_to_clip_notes
            path = Path(op.path)
            if not path.is_absolute():
                path = self.base_dir / path
            notes, length = score_to_clip_notes(Score(str(path)))
            if t.clip is None:
                t.clip = live.call("create_clip", track_index=t.index, length_beats=length,
                                   name=path.stem)["clip_index"]
            t.pending.extend(notes)
        elif isinstance(op, L.AutomateOp):
            self._need_clip(t, op.handle, "AUTOMATE")
            target = self._lenient(self._target, t, op.device, op.control)
            if target is None:
                return
            dev, param = target
            self._lenient_call("add_automation", track_index=t.index, clip_index=t.clip, device_index=dev,
                               parameter=param, points=[[b, v] for b, v in op.points], normalized=True,
                               **self._where(t))
        elif isinstance(op, L.FireOp):
            self._need_clip(t, op.handle, "FIRE")
            if t.arrangement:
                raise DecodeError("FIRE plays Session clips; the last CLIP of this track is in the Arrangement")
            if t.pending:
                self._flush(t)
            live.call("fire_clip", track_index=t.index, clip_index=t.clip)


def run_script(live, text: str, base_dir: Path | None = None, strict: bool = True) -> dict:
    """Parse and execute a whole session script. Returns handle -> track/clip indexes."""
    return Decoder(live, base_dir, strict=strict).run(L.parse(text))
