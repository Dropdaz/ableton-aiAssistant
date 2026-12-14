"""Client for the MusicAI Remote Script, and helpers to send MIDI to Live.

    from ableton.client import AbletonClient, send_midi_file
    with AbletonClient() as live:
        print(live.call("get_session"))
        send_midi_file(live, "generated/techno/hard_groove_141bpm_000.mid", track_name="AI drums")

With dry_run=True nothing is sent: every request is printed and a plausible
reply is faked, so the whole flow can be checked without Live.
"""

import itertools
import json
import socket
from pathlib import Path

from symusic import Score

HOST, PORT = "127.0.0.1", 9878


class LiveError(RuntimeError):
    pass


class AbletonClient:
    def __init__(self, host: str = HOST, port: int = PORT, timeout: float = 40.0, dry_run: bool = False):
        self.host, self.port, self.timeout, self.dry_run = host, port, timeout, dry_run
        self._sock = None
        self._buf = b""
        self._ids = itertools.count(1)
        self._fake_tracks = 0
        self._fake_devices = {}

    def __enter__(self):
        if not self.dry_run:
            try:
                self._sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
            except OSError as e:
                raise LiveError(
                    f"Cannot reach Ableton on {self.host}:{self.port} ({e}). Is Live open with the "
                    "MusicAI control surface enabled (Settings -> Link, Tempo & MIDI)?") from e
        return self

    def __exit__(self, *exc):
        if self._sock:
            self._sock.close()

    def call(self, command: str, **params):
        request = {"id": next(self._ids), "command": command, "params": params}
        if self.dry_run:
            shown = {k: (f"<{len(v)} notes>" if k == "notes" else v) for k, v in params.items()}
            print(f"[dry run] {command} {shown}")
            return self._fake(command, params)
        self._sock.sendall((json.dumps(request) + "\n").encode("utf-8"))
        while b"\n" not in self._buf:
            data = self._sock.recv(65536)
            if not data:
                raise LiveError("Ableton closed the connection")
            self._buf += data
        line, self._buf = self._buf.split(b"\n", 1)
        reply = json.loads(line)
        if not reply.get("ok"):
            raise LiveError(f"{command}: {reply.get('error')}")
        return reply["result"]

    def _fake(self, command, params):
        if command == "create_midi_track":
            self._fake_tracks += 1
            return {"track_index": 99 + self._fake_tracks, "name": params.get("name")}
        if command == "create_clip":
            idx = params.get("clip_index")
            return {"track_index": params["track_index"], "clip_index": 0 if idx is None else idx}
        if command == "add_notes":
            return {"added": len(params["notes"])}
        if command == "load_device":
            self._fake_devices[params["track_index"]] = self._fake_devices.get(params["track_index"], -1) + 1
            return {"loaded": params["name"], "device_index": self._fake_devices[params["track_index"]]}
        if command == "add_automation":
            return {"parameter": params["parameter"], "steps": 0}
        if command == "create_arrangement_clip":
            self._fake_arr = getattr(self, "_fake_arr", -1) + 1
            return {"track_index": params["track_index"], "clip_index": self._fake_arr, "start": params["start_beats"]}
        if command == "create_scene":
            self._fake_scenes = getattr(self, "_fake_scenes", 7) + 1
            return {"scene_index": self._fake_scenes}
        if command == "get_session":
            return {"tempo": 120.0, "is_playing": False, "signature": [4, 4], "tracks": []}
        return {}


def score_to_clip_notes(score: Score) -> tuple[list[dict], float]:
    """All notes of a score in beats (Live's clip unit), and the clip length in whole bars."""
    tpq = score.ticks_per_quarter
    notes = []
    end = 0
    for track in score.tracks:
        for n in track.notes:
            notes.append({"pitch": n.pitch, "start": n.time / tpq, "duration": max(n.duration, 1) / tpq,
                          "velocity": max(1, min(127, n.velocity))})
            end = max(end, n.end)
    bars = max(1, -(-end // (4 * tpq)))       # ceil to whole 4/4 bars
    return notes, float(bars * 4)


def send_midi_file(live: AbletonClient, path: str | Path, track_name: str | None = None,
                   track_index: int | None = None, drum_kit: str | None = None,
                   set_tempo: bool = False, fire: bool = False) -> dict:
    """Put a MIDI file into the open set as a NEW clip (on a new track by default)."""
    score = Score(str(path))
    notes, length = score_to_clip_notes(score)
    if set_tempo and score.tempos:
        live.call("set_tempo", bpm=round(score.tempos[0].qpm, 2))
    if track_index is None:
        track_index = live.call("create_midi_track", name=track_name or Path(path).stem)["track_index"]
        if drum_kit is not None:
            try:
                live.call("load_drum_kit", track_index=track_index, name_contains=drum_kit)
            except LiveError as e:
                print(f"warning: {e}")
    clip = live.call("create_clip", track_index=track_index, length_beats=length, name=Path(path).stem)
    for i in range(0, len(notes), 500):   # keep each message small
        live.call("add_notes", track_index=track_index, clip_index=clip["clip_index"], notes=notes[i:i + 500])
    if fire:
        live.call("fire_clip", track_index=track_index, clip_index=clip["clip_index"])
    return {"track_index": track_index, "clip_index": clip["clip_index"], "notes": len(notes), "beats": length}
