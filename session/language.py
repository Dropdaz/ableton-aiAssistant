"""The session language: a small text format describing what to build in Live.

Generators (rules or models) write it; `session.decoder` turns it into Remote
Script calls. One statement per line, ` #` starts a comment, values with spaces
go in double quotes. Times are in beats (a 4/4 bar = 4 beats); normalized
values are 0..1 over the parameter's range.

    TEMPO 132
    TRACK bass name="AI bass"                 # new MIDI track, called "bass" below
    DEVICE bass Wavetable                     # native device or preset, by browser name
    DEVICE bass "Auto Filter"
    KIT drums "909"                           # first Drum Rack kit whose name contains "909"
    SET bass "Auto Filter" cutoff=0.35 resonance=0.2
    SET bass mixer volume=0.7
    CLIP bass length=16 name="riff"           # new clip in the first empty slot
    SCENE drop name="AI drop"                 # new scene at the end of the set
    CLIP bass length=64 scene=drop            # a clip in that scene's row
    CLIP bass length=64 at=128                # a clip in the Arrangement, at beat 128 (Live 12.1+)
    NOTE bass A1 start=0 dur=0.5 vel=100      # into the track's last clip; C3 = 60
    NOTES bass file=generated/bass.mid        # all notes of a MIDI file
    AUTOMATE bass "Auto Filter" cutoff 0:0.2 32:0.8 64:0.3
    AUTOMATE bass mixer volume 0:0 4:0.8
    FIRE bass

The same script can be built in Python with the dataclasses below and
printed with `to_text()`.
"""

import re
import shlex
from dataclasses import dataclass, field

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
FLATS = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#"}
COMMENT = re.compile(r"(^|\s)#.*$")   # "#" after a space starts a comment ("F#2" is a pitch)


class SessionSyntaxError(ValueError):
    def __init__(self, line_no, message):
        super().__init__(f"line {line_no}: {message}")
        self.line_no = line_no


@dataclass
class Tempo:
    bpm: float


@dataclass
class TrackOp:
    handle: str
    name: str | None = None


@dataclass
class DeviceOp:
    handle: str
    device: str


@dataclass
class KitOp:
    handle: str
    name_contains: str


@dataclass
class SetOp:
    handle: str
    device: str                      # device name/type, or "mixer"
    values: dict = field(default_factory=dict)   # control -> normalized value


@dataclass
class SceneOp:
    handle: str
    name: str | None = None


@dataclass
class ClipOp:
    handle: str
    length: float
    name: str | None = None
    scene: str | None = None         # a SCENE handle: the clip goes to that scene's row
    at: float | None = None          # beats: the clip goes to the Arrangement at that position


@dataclass
class NoteOp:
    handle: str
    pitch: int
    start: float
    duration: float
    velocity: float = 100.0


@dataclass
class NotesFileOp:
    handle: str
    path: str


@dataclass
class AutomateOp:
    handle: str
    device: str
    control: str
    points: list                     # [(beat, normalized value)]


@dataclass
class FireOp:
    handle: str


def parse_pitch(text: str) -> int:
    """'A1' / 'F#2' / 'Bb0' / '-1' octave (Ableton numbering, C3 = 60) or a MIDI number."""
    if text.lstrip("-").isdigit():
        p = int(text)
    else:
        i = 2 if len(text) > 1 and text[1] in "#b" else 1
        name, octave = text[:i], text[i:]
        name = name[:1].upper() + name[1:]
        name = FLATS.get(name, name)
        if name not in NOTE_NAMES or not octave.lstrip("-").isdigit():
            raise ValueError(f"bad pitch {text!r}")
        p = NOTE_NAMES.index(name) + (int(octave) + 2) * 12
    if not 0 <= p <= 127:
        raise ValueError(f"pitch {text!r} out of range")
    return p


def pitch_name(p: int) -> str:
    return f"{NOTE_NAMES[p % 12]}{p // 12 - 2}"


def _kv(tokens, line_no):
    out = {}
    for t in tokens:
        if "=" not in t:
            raise SessionSyntaxError(line_no, f"expected key=value, got {t!r}")
        k, v = t.split("=", 1)
        out[k.strip().lower()] = v
    return out


def _num(v, line_no, what, lo=None, hi=None):
    try:
        x = float(v)
    except ValueError:
        raise SessionSyntaxError(line_no, f"{what} must be a number, got {v!r}") from None
    if (lo is not None and x < lo) or (hi is not None and x > hi):
        raise SessionSyntaxError(line_no, f"{what} must be between {lo} and {hi}, got {x}")
    return x


def parse(text: str) -> list:
    ops, handles, scenes = [], set(), set()
    for line_no, raw in enumerate(text.splitlines(), 1):
        line = COMMENT.sub("", raw).strip()
        if not line:
            continue
        try:
            tok = shlex.split(line)
        except ValueError as e:
            raise SessionSyntaxError(line_no, str(e)) from None
        cmd, args = tok[0].upper(), tok[1:]

        def need(n, usage):
            if len(args) < n:
                raise SessionSyntaxError(line_no, f"usage: {usage}")

        def known(h):
            if h not in handles:
                raise SessionSyntaxError(line_no, f"unknown track {h!r} (declare it with TRACK first)")
            return h

        if cmd == "TEMPO":
            need(1, "TEMPO bpm")
            ops.append(Tempo(_num(args[0], line_no, "bpm", 20, 999)))
        elif cmd == "TRACK":
            need(1, "TRACK handle [name=...]")
            kv = _kv(args[1:], line_no)
            handles.add(args[0])
            ops.append(TrackOp(args[0], kv.get("name")))
        elif cmd == "DEVICE":
            need(2, "DEVICE handle device-name")
            ops.append(DeviceOp(known(args[0]), " ".join(args[1:])))
        elif cmd == "KIT":
            need(1, "KIT handle [name-part]")
            ops.append(KitOp(known(args[0]), " ".join(args[1:])))
        elif cmd == "SET":
            need(3, "SET handle device control=value ...")
            values = {k: _num(v, line_no, k, 0, 1) for k, v in _kv(args[2:], line_no).items()}
            ops.append(SetOp(known(args[0]), args[1], values))
        elif cmd == "SCENE":
            need(1, "SCENE handle [name=...]")
            scenes.add(args[0])
            ops.append(SceneOp(args[0], _kv(args[1:], line_no).get("name")))
        elif cmd == "CLIP":
            need(1, "CLIP handle length=beats [name=...] [scene=handle]")
            kv = _kv(args[1:], line_no)
            if "length" not in kv:
                raise SessionSyntaxError(line_no, "CLIP needs length=beats")
            scene = kv.get("scene")
            if scene is not None and scene not in scenes:
                raise SessionSyntaxError(line_no, f"unknown scene {scene!r} (declare it with SCENE first)")
            at = _num(kv["at"], line_no, "at", 0, 100000) if "at" in kv else None
            if at is not None and scene is not None:
                raise SessionSyntaxError(line_no, "CLIP takes scene= or at=, not both")
            ops.append(ClipOp(known(args[0]), _num(kv["length"], line_no, "length", 0.25, 4096), kv.get("name"),
                              scene, at))
        elif cmd == "NOTE":
            need(2, "NOTE handle pitch start=beats dur=beats [vel=1..127]")
            try:
                pitch = parse_pitch(args[1])
            except ValueError as e:
                raise SessionSyntaxError(line_no, str(e)) from None
            kv = _kv(args[2:], line_no)
            ops.append(NoteOp(known(args[0]), pitch, _num(kv.get("start", "0"), line_no, "start", 0),
                              _num(kv.get("dur", "0.25"), line_no, "dur", 1 / 128),
                              _num(kv.get("vel", "100"), line_no, "vel", 1, 127)))
        elif cmd == "NOTES":
            need(2, "NOTES handle file=path.mid")
            kv = _kv(args[1:], line_no)
            if "file" not in kv:
                raise SessionSyntaxError(line_no, "NOTES needs file=path")
            ops.append(NotesFileOp(known(args[0]), kv["file"]))
        elif cmd == "AUTOMATE":
            need(4, "AUTOMATE handle device control beat:value ...")
            points = []
            for p in args[3:]:
                if ":" not in p:
                    raise SessionSyntaxError(line_no, f"expected beat:value, got {p!r}")
                t, v = p.split(":", 1)
                points.append((_num(t, line_no, "beat", 0), _num(v, line_no, "value", 0, 1)))
            ops.append(AutomateOp(known(args[0]), args[1], args[2], sorted(points)))
        elif cmd == "FIRE":
            need(1, "FIRE handle")
            ops.append(FireOp(known(args[0])))
        else:
            raise SessionSyntaxError(line_no, f"unknown statement {tok[0]!r}")
    return ops


def _q(s: str) -> str:
    return f'"{s}"' if (" " in s or not s) else s


def _f(x: float) -> str:
    return f"{x:g}" if abs(x) >= 1e-4 or x == 0 else f"{x:.6f}"


def to_text(ops) -> str:
    """Inverse of parse()."""
    lines = []
    for op in ops:
        if isinstance(op, Tempo):
            lines.append(f"TEMPO {_f(op.bpm)}")
        elif isinstance(op, TrackOp):
            lines.append(f"TRACK {op.handle}" + (f" name={_q(op.name)}" if op.name else ""))
        elif isinstance(op, DeviceOp):
            lines.append(f"DEVICE {op.handle} {_q(op.device)}")
        elif isinstance(op, KitOp):
            lines.append(f"KIT {op.handle} {_q(op.name_contains)}".rstrip())
        elif isinstance(op, SetOp):
            vals = " ".join(f"{k}={_f(round(v, 4))}" for k, v in op.values.items())
            lines.append(f"SET {op.handle} {_q(op.device)} {vals}")
        elif isinstance(op, SceneOp):
            lines.append(f"SCENE {op.handle}" + (f" name={_q(op.name)}" if op.name else ""))
        elif isinstance(op, ClipOp):
            lines.append(f"CLIP {op.handle} length={_f(op.length)}" + (f" name={_q(op.name)}" if op.name else "")
                         + (f" scene={op.scene}" if op.scene else "")
                         + (f" at={_f(op.at)}" if op.at is not None else ""))
        elif isinstance(op, NoteOp):
            lines.append(f"NOTE {op.handle} {pitch_name(op.pitch)} start={_f(op.start)} dur={_f(op.duration)} "
                         f"vel={_f(op.velocity)}")
        elif isinstance(op, NotesFileOp):
            lines.append(f"NOTES {op.handle} file={_q(op.path)}")
        elif isinstance(op, AutomateOp):
            pts = " ".join(f"{_f(round(t, 4))}:{_f(round(v, 4))}" for t, v in op.points)
            lines.append(f"AUTOMATE {op.handle} {_q(op.device)} {_q(op.control)} {pts}")
        elif isinstance(op, FireOp):
            lines.append(f"FIRE {op.handle}")
    return "\n".join(lines) + "\n"
