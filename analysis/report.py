"""Set report: per-track description plus the key of the whole set.

Works on the plain dict built by `als_parser.read_als` or
`live_reader.read_live`.
"""

from analysis.key_detection import NOTE_NAMES, detect_key, detect_key_tracks
from analysis.notes import describe_clip

PITCHED_ROLES = {"bass", "chords", "lead"}
DRUM_TRACK_WORDS = ("drum", "kick", "beat", "perc", "hat", "snare", "bateria", "batería")
# key_detection scale name -> data/techno_bass.py scale name
BASS_SCALES = {"minor": "minor", "dorian": "dorian", "phrygian": "phrygian", "major": None}


def _main_clip(track):
    """The clip that best represents a track: the one with the most notes."""
    clips = [c for c in track["clips"] if c["notes"] and not c.get("disabled")]
    return max(clips, key=lambda c: len(c["notes"])) if clips else None


def _automation_summary(track, limit=6):
    autos = sorted((a for a in track["automation"] if a["points"] > 1), key=lambda a: -a["points"])
    return [f"{a['target']} ({a['points']} pts)" for a in autos[:limit]]


def analyze_set(live_set: dict) -> dict:
    tracks_out, pitched = [], {}
    for t in live_set["tracks"]:
        entry = {
            "index": t["index"], "name": t["name"], "kind": t["kind"],
            "devices": [d["name"] if d["name"] == d["type"] else f"{d['name']} ({d['type']})"
                        for d in t["devices"]],
            "midi_clips": len(t["clips"]),
            "audio_clips": t.get("audio_clips", 0),
            "automation": _automation_summary(t),
        }
        main = _main_clip(t)
        if main is not None:
            hint = t.get("drum_rack", False) or any(w in t["name"].lower() for w in DRUM_TRACK_WORDS)
            desc = describe_clip(main["notes"], main["length"], drum_hint=hint)
            entry["main_clip"] = {"name": main["name"], "where": main["where"], **desc}
            all_notes = [n for c in t["clips"] for n in c["notes"] if not c.get("disabled")]
            if desc["role"] in PITCHED_ROLES:
                pitched[t["name"]] = all_notes
                k = detect_key(all_notes)
                entry["key"] = k.name if k else None
        tracks_out.append(entry)

    key = detect_key_tracks(pitched) if pitched else None
    report = {"source": live_set["source"], "creator": live_set.get("creator"),
              "tempo": live_set["tempo"], "tracks": tracks_out,
              "key": key.as_dict() if key else None}
    if live_set.get("scale"):
        root = live_set["scale"]["root"]
        report["set_scale_setting"] = {"root": NOTE_NAMES[root % 12], "name_id": live_set["scale"]["name"]}
    if key:
        scale = BASS_SCALES.get(key.scale)
        if scale is None:  # major key: use its relative minor for a techno bass
            tonic, scale = (key.tonic + 9) % 12, "minor"
        else:
            tonic = key.tonic
        report["suggested_bass"] = {"key": NOTE_NAMES[tonic], "scale": scale,
                                    "args": f"--key {NOTE_NAMES[tonic]} --scale {scale}"}
    return report


def format_report(report: dict) -> str:
    lines = [f"Set: {report['source']}  ({report.get('creator') or 'unknown version'})",
             f"Tempo: {report['tempo']:g} BPM"]
    k = report.get("key")
    if k:
        alts = ", ".join(f"{n} {c:+.2f}" for n, c in k["ranking"][1:4])
        lines.append(f"Key: {k['key']}  (confidence {k['confidence']:.2f}, margin {k['margin']:.2f}; next: {alts})")
    else:
        lines.append("Key: no pitched MIDI material found")
    if report.get("suggested_bass"):
        lines.append(f"Bass suggestion: generate_bass.py {report['suggested_bass']['args']}")
    lines.append("")
    for t in report["tracks"]:
        head = f"[{t['index']:2}] {t['kind']:<6} {t['name']}"
        lines.append(head)
        if t["devices"]:
            lines.append(f"       devices: {', '.join(t['devices'])}")
        counts = []
        if t["midi_clips"]:
            counts.append(f"{t['midi_clips']} MIDI clips")
        if t["audio_clips"]:
            counts.append(f"{t['audio_clips']} audio clips")
        if counts:
            lines.append(f"       clips: {', '.join(counts)}")
        m = t.get("main_clip")
        if m:
            bits = [f"role {m['role']}", f"{m['notes_per_bar']} notes/bar"]
            if "pitch_range" in m:
                bits.append(f"range {m['pitch_range'][0]}-{m['pitch_range'][1]}")
            if m.get("rhythm", {}).get("onsets"):
                r = m["rhythm"]
                bits.append(f"on grid {r['on_grid']:.0%}")
                if r["swing"] > 0.08:
                    bits.append(f"swing {r['swing']:.2f}")
            if t.get("key"):
                bits.append(f"key {t['key']}")
            lines.append(f"       main clip \"{m['name']}\": {', '.join(bits)}")
            if m.get("drums"):
                lines.append("       drums: " + ", ".join(f"{k} {v}" for k, v in list(m["drums"].items())[:6]))
            if m.get("chords"):
                lines.append("       chords: " + " | ".join(c or "-" for c in m["chords"][:16]))
        if t["automation"]:
            lines.append(f"       automation: {', '.join(t['automation'])}")
    return "\n".join(lines)


def read_match(source: str) -> dict:
    """match_settings() of the set open in Live ("live") or of a .als file (only read)."""
    if str(source).lower() == "live":
        from ableton.client import AbletonClient
        from analysis.live_reader import read_live
        with AbletonClient() as live:
            return match_settings(read_live(live))
    from analysis.als_parser import read_als
    return match_settings(read_als(source))


def apply_match(args, log=print) -> None:
    """Fill key / scale / bpm of parsed CLI args from --match, unless given explicitly."""
    if not getattr(args, "match", None):
        if args.key is None:
            args.key = "F"
        return
    m = read_match(args.match)
    log(f"matching {args.match}: key {m['key']} {m['scale']} (confidence {m['confidence']}), {m['bpm']} BPM")
    if args.key is None:
        args.key = m["key"] or "F"
        if args.scale is None and m["scale"]:
            args.scale = m["scale"]
    if args.bpm is None and m["bpm"]:
        args.bpm = m["bpm"]


def match_settings(live_set: dict) -> dict:
    """Key, scale and tempo for new material that fits a set: the suggested (minor-family) key
    and the set's tempo, rounded and kept in a techno range (half/double time when far off)."""
    report = analyze_set(live_set)
    out = {"bpm": None, "key": None, "scale": None, "confidence": None}
    tempo = float(report.get("tempo") or 0)
    if tempo > 0:
        while tempo < 100:
            tempo *= 2
        while tempo > 175:
            tempo /= 2
        out["bpm"] = int(round(tempo))
    if report.get("suggested_bass"):
        out["key"], out["scale"] = report["suggested_bass"]["key"], report["suggested_bass"]["scale"]
        out["confidence"] = report["key"]["confidence"]
    return out
