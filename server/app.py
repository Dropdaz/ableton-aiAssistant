"""Local generation server: keeps the model loaded and answers JSON over HTTP.

Interfaces (CLI, a future web page or Max for Live device) stay thin and talk
to this server; the server talks to Ableton through the Remote Script.
Standard library only, bound to 127.0.0.1.

    python -m server.app                       # web page at http://127.0.0.1:8765
    curl http://127.0.0.1:8765/health
    curl -X POST http://127.0.0.1:8765/generate -d "{\\"style\\": \\"hypnotic\\", \\"bars\\": 16, \\"ableton\\": true}"

POST /generate fields (all optional): style, bpm, bars, seed_bars, seed, top_p,
temperature, quantize, bass_key (e.g. "A": also a bassline), lock (e.g. ["kick"]: structure mode),
ableton (send to the open set), drum_kit, dry_run.
"""

import argparse
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from generate_bass import BASE_MODEL, generate_bass  # noqa: E402
from generate_techno import DEFAULT_MODEL, STYLES, generate  # noqa: E402
from symusic import Score, Tempo  # noqa: E402
from model.amt import load_model  # noqa: E402
from model.velocity import VelocityModel  # noqa: E402

LIMITS = {"bars": (2, 128), "seed_bars": (1, 16), "bpm": (60, 200), "top_p": (0.5, 1.0),
          "temperature": (0.5, 1.5), "quantize": (0.0, 1.0)}


class Generator:
    def __init__(self, model_path: str, out_dir: Path, device: str = "cpu"):
        self.model_path = model_path
        self.model = load_model(model_path, device)
        self.velocity = VelocityModel.load()
        self.out_dir = out_dir
        self.lock = threading.Lock()          # one generation at a time (CPU bound)
        self._bass_model = None

    def bass_model(self):
        """The pretrained model plays bass (the drum fine-tune never saw any); loaded on first use."""
        if self._bass_model is None:
            self._bass_model = self.model if self.model_path == BASE_MODEL else load_model(BASE_MODEL)
        return self._bass_model

    def run(self, req: dict) -> dict:
        style = req.get("style", "hard_groove")
        if style not in STYLES:
            raise ValueError(f"style must be one of {sorted(STYLES)}")
        params = {"bars": 16, "seed_bars": 4, "bpm": None, "top_p": 0.95, "temperature": 1.0, "quantize": 0.5}
        for k in params:
            if req.get(k) is not None:
                v = float(req[k])
                lo, hi = LIMITS[k]
                if not lo <= v <= hi:
                    raise ValueError(f"{k} must be between {lo} and {hi}")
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
            from ableton.client import AbletonClient, send_midi_file
            with AbletonClient(dry_run=bool(req.get("dry_run"))) as live:
                info["ableton"] = send_midi_file(live, path, track_name=f"AI {style} {info['bpm']}",
                                                 drum_kit=req.get("drum_kit"),
                                                 set_tempo=bool(req.get("set_tempo", False)))
                if bass_path:
                    info["ableton_bass"] = send_midi_file(live, bass_path, track_name=f"AI bass {req['bass_key']}")
        return info


def make_handler(gen: Generator):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: dict) -> None:
            data = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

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
            else:
                self._send(404, {"ok": False, "error": "not found"})

        def do_POST(self):
            if self.path != "/generate":
                return self._send(404, {"ok": False, "error": "not found"})
            try:
                length = int(self.headers.get("Content-Length", 0))
                req = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(req, dict):
                    raise ValueError("body must be a JSON object")
                self._send(200, {"ok": True, "result": gen.run(req)})
            except (ValueError, TypeError) as e:
                self._send(400, {"ok": False, "error": str(e)})
            except Exception as e:  # e.g. Live not reachable
                self._send(500, {"ok": False, "error": f"{type(e).__name__}: {e}"})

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
