"""Local generation server: keeps the models loaded and answers JSON over HTTP.

Interfaces (the web page, the CLI, a future Max for Live device) stay thin
and talk to this server; the server talks to Ableton through the Remote
Script. Standard library only, bound to 127.0.0.1.

    python -m server.app                       # web page at http://127.0.0.1:8765

Endpoints (POST bodies are JSON objects, every field optional unless noted):
  GET  /health
  GET  /live                 session overview + current selection (needs Live)
  POST /generate             drums: style, bpm, bars, seed_bars, seed, top_p, temperature, quantize,
                             lock (["kick"]), bass_key, ableton, drum_kit, dry_run, set_tempo
  POST /arrange              full track: style, key, scale, bars (8..32), bpm, seed, rules_only, kit,
                             ableton, dry_run
  POST /song                 whole track as new scenes (intro .. outro): style, key, scale, bpm, seed,
                             form (classic, extended, dj), arrangement (timeline instead of scenes,
                             Live 12.1+), rules_only, kit, ableton, dry_run
  GET  /history              latest arrangements and songs (preview, script)
  POST /send                 send an earlier result to Live: script (session.txt / song.txt), arrangement
  POST /analyze              als (path to a .als file) or, without it, the open set
  POST /vary                 track, clip (default: the selected clip), mode (vary|continue|fill|infill),
                             bars (continue), start_bar + end_bar (infill), lock_kick, seed, dry_run
  POST /accompany            part (bass|pad), track, clip (default: selection), key, scale, style,
                             seed, dry_run
  POST /transpose            track, clip (default: selection), semitones (required), dry_run
  POST /prompt               text (required): a command or a description, see interface/prompt.py
Results always go to NEW tracks or clips; the original material is only read.
"""

import argparse
import json
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data"))

from generate_bass import BASE_MODEL, generate_bass  # noqa: E402
from ableton.client import LiveError  # noqa: E402
from generate_techno import DEFAULT_MODEL, STYLES, generate  # noqa: E402
from symusic import Score, Tempo  # noqa: E402
from model.amt import load_model  # noqa: E402
from model.velocity import VelocityModel  # noqa: E402

LIMITS = {"bars": (2, 128), "seed_bars": (1, 16), "bpm": (60, 200), "top_p": (0.5, 1.0),
          "temperature": (0.5, 1.5), "quantize": (0.0, 1.0)}
SCALES = ("minor", "dorian", "phrygian")


def _num(req, key, default, lo, hi, cast=float):
    v = req.get(key)
    if v is None:
        return default
    try:
        v = cast(v)
    except (TypeError, ValueError):
        raise ValueError(f"{key} must be a number") from None
    if not lo <= v <= hi:
        raise ValueError(f"{key} must be between {lo} and {hi}")
    return v


from accompany import style_for_tempo  # noqa: E402,F401  (also used by the tests)


def describe(r: dict) -> str | None:
    """A few readable lines for a result (the web page shows them instead of the raw JSON)."""
    if not isinstance(r, dict):
        return None
    if isinstance(r.get("result"), dict):                 # /prompt wraps the action's result
        return describe(r["result"])
    lines = []
    where = r.get("dir") or r.get("file")
    if "form" in r and "sections" in r:
        lines.append(f"Song: {r.get('style', '')} in {r.get('key', '')} {r.get('scale', '')}, {r.get('bpm')} BPM, "
                     f"{r.get('bars')} bars, form {r['form']}: {', '.join(r['sections'])}.")
    elif "sections" in r:
        lines.append(f"Track: {r.get('style', '')} in {r.get('key', '')} {r.get('scale', '')}, {r.get('bpm')} BPM, "
                     f"{r.get('bars', '')} bars ({', '.join(r['sections'])}).")
    elif "clip_kind" in r:
        src = r.get("source", {})
        lines.append(f"New clip from the {r['clip_kind']} clip in track {src.get('track')} slot {src.get('clip')}: "
                     f"{r.get('notes')} notes.")
    elif "follows" in r:
        lines.append(f"New part: {r.get('style', '')} in {r.get('key', '')} {r.get('scale') or ''}, {r.get('bars')} bars"
                     + (", following the clip's chords." if r.get("follows") else "."))
    else:
        return None
    if r.get("matched"):
        m = r["matched"]
        lines.append(f"Matched the set: {m.get('key')} {m.get('scale')}, {m.get('bpm')} BPM.")
    live = r.get("ableton")
    if isinstance(live, dict) and "track_index" in live:
        lines.append(f"In Live: track {live['track_index']}" + (f", clip {live['clip_index']}." if "clip_index" in live else "."))
    elif live:
        lines.append("In Live: sent.")
    if r.get("warnings"):
        lines.append(f"{len(r['warnings'])} warnings (presets or parameters Live did not find).")
    if where:
        lines.append(f"Files: {where}")
    return "\n".join(lines)


class Generator:
    def __init__(self, model_path: str, out_dir: Path, device: str = "cpu"):
        self.model_path = model_path
        self.model = load_model(model_path, device)
        self.velocity = VelocityModel.load()
        self.out_dir = out_dir
        self.lock = threading.Lock()          # one generation at a time (CPU bound)
        self._bass_model = None

    PROFILE = ROOT / "generated" / "automation_profile.json"

    def profile(self, req: dict):
        """The author's automation habits (automation/learn.py), used when the file exists,
        unless the request says personal=false."""
        if req.get("personal") is False or not self.PROFILE.exists():
            return None
        from automation.learn import load
        return load(self.PROFILE)

    def _to_live(self, req: dict, info: dict, send) -> None:
        """Send freshly generated material to Live. Its files are already written, so when Live
        cannot be reached the result is still returned, with the reason in info["ableton_error"]."""
        try:
            with self.client(req) as live:
                info["ableton"] = send(live)
        except LiveError as e:
            info["ableton_error"] = f"{e} (the MIDI files and the session script are saved; send them later)"

    HARMONY = ROOT / "generated" / "harmony.json"

    def harmony(self, req: dict):
        """The author's chord habits (analysis/harmony.py) for pads, when the file exists,
        unless the request says personal=false."""
        if req.get("personal") is False or not self.HARMONY.exists():
            return None
        return json.loads(self.HARMONY.read_text(encoding="utf-8"))

    # ------------------------------------------------------------ earlier results
    def _roots(self):
        return [(ROOT / "generated").resolve(), Path(self.out_dir).resolve()]

    def history(self, req: dict | None = None) -> dict:
        """The latest arrangements and songs (newest first), with their preview and script."""
        items, seen = [], set()
        for root in {r for r in self._roots() if r.exists()}:
            for script in list(root.glob("**/session.txt")) + list(root.glob("**/song.txt")):
                if script.resolve() in seen:          # the server's folder can be inside generated/
                    continue
                seen.add(script.resolve())
                folder = script.parent
                wav = next((folder / n for n in ("full_song.wav", "preview.wav") if (folder / n).exists()), None)
                items.append({"name": folder.name, "kind": "song" if script.name == "song.txt" else "track",
                              "script": str(script), "preview": str(wav) if wav else None,
                              "time": script.stat().st_mtime})
        items.sort(key=lambda x: -x["time"])
        return {"items": items[:int((req or {}).get("limit", 30))]}

    def send(self, req: dict) -> dict:
        """Send an earlier result (its session.txt / song.txt) to Live, on new tracks."""
        script = Path(str(req.get("script", ""))).resolve()
        if script.name not in ("session.txt", "song.txt") or not script.is_file()                 or not any(script.is_relative_to(r) for r in self._roots()):
            raise ValueError("script must be a session.txt or song.txt from the generated folder")
        from build_song import send_song
        with self.client(req) as live:
            return send_song(live, script, bool(req.get("arrangement")) and script.name == "song.txt",
                             log=lambda *_: None)

    def _match(self, req: dict) -> dict:
        """Fill key / scale / bpm from req["match"] ("live" or a .als path), unless given."""
        src = req.get("match")
        if not src:
            return req
        from analysis.report import match_settings, read_match
        if str(src).lower() == "live":
            from analysis.live_reader import read_live
            with self.client(req) as live:
                m = match_settings(read_live(live))
        else:
            m = read_match(src)
        req = dict(req)
        if not req.get("key") and m["key"]:
            req["key"] = m["key"]
            req.setdefault("scale", m["scale"])
        if not req.get("bpm") and m["bpm"]:
            req["bpm"] = m["bpm"]
        req["matched"] = m
        return req

    def bass_model(self):
        """The pretrained model plays bass (the drum fine-tune never saw any); loaded on first use."""
        if self._bass_model is None:
            self._bass_model = self.model if self.model_path == BASE_MODEL else load_model(BASE_MODEL)
        return self._bass_model

    @staticmethod
    def client(req):
        from ableton.client import AbletonClient
        return AbletonClient(dry_run=bool(req.get("dry_run")))

    # ------------------------------------------------------------ drums
    def run(self, req: dict) -> dict:
        style = req.get("style", "hard_groove")
        if style not in STYLES:
            raise ValueError(f"style must be one of {sorted(STYLES)}")
        params = {"bars": 16, "seed_bars": 4, "bpm": None, "top_p": 0.95, "temperature": 1.0, "quantize": 0.5}
        for k in params:
            if req.get(k) is not None:
                lo, hi = LIMITS[k]
                v = _num(req, k, None, lo, hi)
                params[k] = int(v) if k in ("bars", "seed_bars", "bpm") else v
        seed = int(req.get("seed", time.time_ns() % 100000))
        lock = req.get("lock") or []
        if isinstance(lock, str):
            lock = [x for x in lock.split(",") if x]
        with self.lock:
            score, info = generate(self.model, self.velocity, style, params["bars"], params["seed_bars"],
                                   params["bpm"], seed, params["top_p"], params["temperature"], params["quantize"],
                                   lock=tuple(lock))
        self.out_dir.mkdir(parents=True, exist_ok=True)
        path = self.out_dir / f"{style}_{info['bpm']}bpm_{seed:05d}.mid"
        score.dump_midi(path)
        info["file"] = str(path)
        bass_path = None
        if req.get("bass_key"):
            with self.lock:
                track, binfo = generate_bass(self.bass_model(), score, style, str(req["bass_key"]),
                                             seed_bars=min(4, params["bars"] - 1), seed=seed)
            bass = Score(score.ticks_per_quarter)
            bass.tempos.append(Tempo(0, float(info["bpm"])))
            bass.tracks.append(track)
            bass_path = path.with_name(path.stem + f"_bass_{binfo['key'].replace('#', 's')}.mid")
            bass.dump_midi(bass_path)
            info["bass"] = {**binfo, "file": str(bass_path)}
        if req.get("ableton") or req.get("dry_run"):
            from ableton.client import send_midi_file
            def send(live):
                r = send_midi_file(live, path, track_name=f"AI {style} {info['bpm']}", drum_kit=req.get("drum_kit"),
                                   set_tempo=bool(req.get("set_tempo", False)))
                if bass_path:
                    info["ableton_bass"] = send_midi_file(live, bass_path, track_name=f"AI bass {req['bass_key']}")
                return r
            self._to_live(req, info, send)
        return info

    # ------------------------------------------------------------ full track
    def arrange(self, req: dict) -> dict:
        req = self._match(req)
        from arrange import send_arrangement, write_arrangement
        from techno_bass import parse_key
        style = req.get("style", "hypnotic")
        if style not in STYLES:
            raise ValueError(f"style must be one of {sorted(STYLES)}")
        key = str(req.get("key") or "F")
        parse_key(key)
        scale = req.get("scale")
        if scale is not None and scale not in SCALES:
            raise ValueError(f"scale must be one of {SCALES}")
        bars = _num(req, "bars", 32, 8, 32, int)
        bpm = _num(req, "bpm", None, 60, 200, int)
        seed = int(req.get("seed", time.time_ns() % 100000))
        models = {"drums": self.model, "velocity": self.velocity}
        rules_only = bool(req.get("rules_only"))
        with self.lock:
            if not rules_only:
                models["bass"] = self.bass_model()
            info = write_arrangement(style, key, bars, seed, self.out_dir / "arrange", bpm, rules_only, scale,
                                     str(req.get("kit") or ""), models, log=lambda *_: None,
                                     profile=self.profile(req), harmony=self.harmony(req), parts=req.get("parts"))
        if req.get("ableton") or req.get("dry_run"):
            self._to_live(req, info, lambda live: send_arrangement(live, Path(info["script"]), log=lambda *_: None))
        info.update({"style": style, "key": key, "bars": bars, "seed": seed, "matched": req.get("matched")})
        return info

    def song(self, req: dict) -> dict:
        """A whole track as new scenes (build_song.py)."""
        req = self._match(req)
        from build_song import write_song
        from techno_bass import parse_key
        style = req.get("style", "hypnotic")
        if style not in STYLES:
            raise ValueError(f"style must be one of {sorted(STYLES)}")
        key = str(req.get("key") or "F")
        parse_key(key)
        scale = req.get("scale")
        if scale is not None and scale not in SCALES:
            raise ValueError(f"scale must be one of {SCALES}")
        bpm = _num(req, "bpm", None, 60, 200, int)
        seed = int(req.get("seed", time.time_ns() % 100000))
        rules_only = bool(req.get("rules_only"))
        form = str(req.get("form") or "classic")
        models = {"drums": self.model, "velocity": self.velocity}
        with self.lock:
            if not rules_only:
                models["bass"] = self.bass_model()
            info = write_song(style, key, seed, self.out_dir / "songs", bpm, rules_only, scale,
                              str(req.get("kit") or ""), models, log=lambda *_: None,
                              profile=self.profile(req), form=form, harmony=self.harmony(req),
                              parts=req.get("parts"))
        if req.get("ableton") or req.get("dry_run"):
            from build_song import send_song
            self._to_live(req, info, lambda live: send_song(live, Path(info["script"]), bool(req.get("arrangement")),
                                                            log=lambda *_: None))
        info.update({"style": style, "key": key, "seed": seed, "matched": req.get("matched")})
        return info

    # ------------------------------------------------------------ reading the set
    def analyze(self, req: dict) -> dict:
        from analysis.report import analyze_set, format_report
        if req.get("als"):
            from analysis.als_parser import read_als
            path = Path(str(req["als"]))
            if path.suffix.lower() != ".als" or not path.is_file():
                raise ValueError("als must be the path of an existing .als file")
            live_set = read_als(path)
        else:
            from analysis.live_reader import read_live
            with self.client({}) as live:
                live_set = read_live(live)
        report = analyze_set(live_set)
        return {"report": report, "text": format_report(report)}

    def live_overview(self) -> dict:
        with self.client({}) as live:
            return {"session": live.call("get_session"), "selection": live.call("get_selection")}

    @staticmethod
    def _selected(live, req) -> tuple[int, int]:
        track, clip = req.get("track"), req.get("clip")
        if track is None or clip is None:
            sel = live.call("get_selection")
            track = sel["track_index"] if track is None else track
            clip = sel.get("clip_index") if clip is None else clip
        if track is None or clip is None:
            raise ValueError("no track/clip given and nothing selected in Live")
        return int(track), int(clip)

    def _read_clip(self, req):
        """(track, clip, clip info, tempo) of the requested or selected clip (always read from Live)."""
        with self.client({}) as live:
            track, clip = self._selected(live, req)
            info = live.call("get_clip_notes", track_index=track, clip_index=clip)
            bpm = live.call("get_session")["tempo"]
        if not [n for n in info["notes"] if not n.get("mute")]:
            raise ValueError(f"clip {clip} of track {track} has no notes")
        return track, clip, info, bpm

    # ------------------------------------------------------------ editing existing material (phase 6)
    def vary(self, req: dict) -> dict:
        """vary / continue / fill (last bar) / infill (start_bar..end_bar) a clip, into a NEW clip."""
        from ableton.client import score_to_clip_notes
        from continue_clip import ROLE_PROGRAM, continue_loop, continue_pitched, fill_loop, infill, notes_to_score,             pitched_role
        mode = req.get("mode", "vary")
        if mode not in ("vary", "continue", "fill", "infill"):
            raise ValueError("mode must be vary, continue, fill or infill")
        bars = _num(req, "bars", 8, 1, 64, int)
        seed = int(req.get("seed", time.time_ns() % 100000))
        track, clip, info, bpm = self._read_clip(req)
        loop_beats = (info["loop_end"] - info["loop_start"]) or info["length"]
        role = pitched_role(info["notes"], info["length"])     # None: a drum clip
        if role:                                               # a Drum Rack on the track means drums anyway
            with self.client({}) as live:
                devices = live.call("get_track_details", track_index=track)["devices"]
            if any(d.get("drum_rack") for d in devices):
                role = None
        lock_kick = bool(req.get("lock_kick"))
        if role and mode in ("fill", "infill"):
            raise ValueError(f"{mode} works on drum clips; this clip looks like {role}: use vary or continue")
        source = notes_to_score(info["notes"], bpm, ROLE_PROGRAM[role] if role else None)
        with self.lock:
            if role:
                new = continue_pitched(self.bass_model(), source, loop_beats, mode, bars, seed=seed)
            elif mode == "fill":
                new = fill_loop(self.model, self.velocity, source, loop_beats, lock_kick=lock_kick, seed=seed)
            elif mode == "infill":
                start = _num(req, "start_bar", None, 0, 1024, int)
                end = _num(req, "end_bar", None, 1, 1024, int)
                if start is None or end is None or end <= start or end * 4 > loop_beats + 1e-6:
                    raise ValueError("infill needs start_bar < end_bar inside the clip")
                new = infill(self.model, self.velocity, source, start * 4.0, end * 4.0, lock_kick, seed)
            else:
                new = continue_loop(self.model, self.velocity, source, loop_beats, mode, bars,
                                    lock_kick=lock_kick, seed=seed)
        notes, length = score_to_clip_notes(new)
        if mode != "continue":
            length = loop_beats
        self.out_dir.mkdir(parents=True, exist_ok=True)
        path = self.out_dir / f"track{track}_clip{clip}_{mode}_{seed:05d}.mid"
        new.dump_midi(path)
        out = {"file": str(path), "notes": len(notes), "source": {"track": track, "clip": clip},
               "clip_kind": role or "drums"}
        if notes:
            with self.client(req) as live:
                c = live.call("create_clip", track_index=track, length_beats=length,
                              name=f"{info['name'] or 'clip'} AI {mode}")
                live.call("add_notes", track_index=track, clip_index=c["clip_index"], notes=notes)
            out["ableton"] = {"track_index": track, "clip_index": c["clip_index"]}
        return out

    def accompany(self, req: dict) -> dict:
        """A bassline, a pad or stabs for a clip of the set, in its key, on a NEW track (accompany.py)."""
        from arrange import part_ops
        from session import language as L
        from session.decoder import Decoder
        from techno_bass import parse_key
        part = req.get("part", "bass")
        if part not in ("bass", "pad", "stab"):
            raise ValueError("part must be bass, pad or stab")
        scale = req.get("scale")
        if scale is not None and scale not in SCALES:
            raise ValueError(f"scale must be one of {SCALES}")
        seed = int(req.get("seed", time.time_ns() % 100000))
        track, clip, info, bpm = self._read_clip(req)
        key = req.get("key")
        if not key:                       # the set's key, from the analysis
            suggestion = self.analyze({})["report"].get("suggested_bass") or {}
            key, scale = suggestion.get("key", "A"), scale or suggestion.get("scale")
        parse_key(str(key))
        style = req.get("style") or style_for_tempo(bpm)
        if style not in STYLES:
            raise ValueError(f"style must be one of {sorted(STYLES)}")
        loop_beats = (info["loop_end"] - info["loop_start"]) or info["length"]
        from accompany import make_part

        def bass_model():
            return self.bass_model()
        with self.lock:
            score, energy, bars, follows = make_part(
                [n for n in info["notes"] if not n.get("mute")], info["length"], loop_beats, bpm, part, str(key),
                scale, style, seed, bass_model, harmony=self.harmony(req))
        self.out_dir.mkdir(parents=True, exist_ok=True)
        path = self.out_dir / f"track{track}_clip{clip}_{part}_{str(key).replace('#', 's')}_{seed:05d}.mid"
        score.dump_midi(path)
        ops = part_ops(part, style, str(key), bars, path.name, energy, seed, name=f"AI {part} {key}",
                       profile=self.profile(req))
        with self.client(req) as live:
            dec = Decoder(live, base_dir=path.parent, strict=False, log=lambda *_: None)
            result = dec.run(ops)
        return {"file": str(path), "key": key, "scale": scale, "style": style, "bars": bars,
                "follows": "the clip's chords" if follows else None,
                "ableton": result[part], "warnings": dec.warnings, "script": L.to_text(ops)}

    def transpose(self, req: dict) -> dict:
        semis = req.get("semitones")
        if not isinstance(semis, int) or isinstance(semis, bool) or not -48 <= semis <= 48:
            raise ValueError("semitones must be an integer between -48 and 48")
        track, clip, info, _ = self._read_clip(req)
        notes = [{k: n[k] for k in ("start", "duration", "velocity", "mute")} | {"pitch": n["pitch"] + semis}
                 for n in info["notes"] if 0 <= n["pitch"] + semis <= 127]
        with self.client(req) as live:
            c = live.call("create_clip", track_index=track, length_beats=info["length"],
                          name=f"{info['name'] or 'clip'} {semis:+d}")
            live.call("add_notes", track_index=track, clip_index=c["clip_index"], notes=notes)
        return {"notes": len(notes), "dropped": len(info["notes"]) - len(notes),
                "ableton": {"track_index": track, "clip_index": c["clip_index"]}}

    # ------------------------------------------------------------ text
    def prompt(self, req: dict) -> dict:
        from interface.prompt import parse_prompt
        text = req.get("text")
        if not isinstance(text, str):
            raise ValueError("text is required")
        parsed = parse_prompt(text)
        action, params = parsed["action"], dict(parsed["params"])
        passthrough = {k: req[k] for k in ("ableton", "dry_run", "kit", "drum_kit") if k in req}
        if action == "analyze":
            result = self.analyze({})
        elif action == "set_tempo":
            with self.client(req) as live:
                result = live.call("set_tempo", bpm=params["bpm"])
        elif action == "vary":
            result = self.vary({**params, **passthrough})
        elif action == "accompany":
            result = self.accompany({**{k: v for k, v in params.items() if v is not None}, **passthrough})
        elif action == "transpose":
            result = self.transpose({**params, **passthrough})
        elif action == "song":
            params.pop("bars", None)
            result = self.song({**params, **passthrough})
        elif action == "drums":
            params.pop("key", None)
            params.pop("scale", None)
            result = self.run({**params, "lock": ["kick"], **passthrough})
        else:
            result = self.arrange({**params, **passthrough})
        return {"parsed": parsed, "result": result}


ROUTES = {"/generate": "run", "/arrange": "arrange", "/song": "song", "/analyze": "analyze", "/vary": "vary",
          "/accompany": "accompany", "/transpose": "transpose", "/prompt": "prompt", "/send": "send"}


def make_handler(gen: Generator):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: dict) -> None:
            data = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _guard(self, fn, *args):
            from ableton.client import LiveError
            try:
                result = fn(*args)
                if isinstance(result, dict) and "text" not in result and (text := describe(result)):
                    result = {**result, "text": text}
                self._send(200, {"ok": True, "result": result})
            except (ValueError, TypeError) as e:
                self._send(400, {"ok": False, "error": str(e)})
            except LiveError as e:
                self._send(502, {"ok": False, "error": f"Ableton: {e}"})
            except Exception as e:
                self._send(500, {"ok": False, "error": f"{type(e).__name__}: {e}"})

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                data = (Path(__file__).parent / "index.html").read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            elif self.path == "/health":
                self._send(200, {"ok": True, "model": gen.model_path, "styles": sorted(STYLES)})
            elif self.path == "/live":
                self._guard(gen.live_overview)
            elif self.path == "/history":
                self._guard(gen.history)
            elif self.path.startswith("/audio?path="):
                self._audio(urllib.parse.unquote(self.path.split("=", 1)[1]))
            else:
                self._send(404, {"ok": False, "error": "not found"})

        def _audio(self, raw: str):
            """A .wav preview, only from inside generated/ (or the server's output folder)."""
            path = Path(raw).resolve()
            roots = [(ROOT / "generated").resolve(), Path(gen.out_dir).resolve()]
            if path.suffix != ".wav" or not path.is_file() or not any(path.is_relative_to(r) for r in roots):
                return self._send(404, {"ok": False, "error": "not found"})
            data = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            if self.path not in ROUTES:
                return self._send(404, {"ok": False, "error": "not found"})
            try:
                length = int(self.headers.get("Content-Length", 0))
                req = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(req, dict):
                    raise ValueError("body must be a JSON object")
            except ValueError as e:
                return self._send(400, {"ok": False, "error": str(e)})
            self._guard(getattr(gen, ROUTES[self.path]), req)

        def log_message(self, fmt, *args):
            print(f"[server] {self.address_string()} {fmt % args}")

    return Handler


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--out-dir", default=str(ROOT / "generated" / "server"))
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    gen = Generator(args.model, Path(args.out_dir), args.device)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(gen))
    print(f"MusicAI server on http://127.0.0.1:{args.port} (model: {args.model})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
