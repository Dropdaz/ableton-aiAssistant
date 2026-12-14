"""Analyze an Ableton set: key, tempo, tracks, devices, clips, rhythm, chords, automation.

Read-only. The set can be the one open in Live (through the MusicAI Remote
Script), a saved .als file, or a MIDI file.

Usage:
    python analyze.py --live                      # the open set
    python analyze.py --als "My Song Project/My Song.als"
    python analyze.py --midi loop.mid --bpm 130
    python analyze.py --als song.als --json report.json
"""

import argparse
import json
import sys
from pathlib import Path

from analysis.als_parser import read_als
from analysis.report import analyze_set, format_report


def read_midi(path, bpm=None) -> dict:
    """A MIDI file as a set: one track per MIDI track, one clip each."""
    from symusic import Score
    score = Score(str(path))
    tpq = score.ticks_per_quarter
    tempo = bpm or (score.tempos[0].qpm if len(score.tempos) else 120.0)
    tracks = []
    for i, tr in enumerate(score.tracks):
        notes = [{"pitch": n.pitch, "start": n.time / tpq, "duration": n.duration / tpq,
                  "velocity": float(n.velocity), "mute": False} for n in tr.notes]
        end = max((n["start"] + n["duration"] for n in notes), default=0.0)
        length = max(4.0, -(-end // 4) * 4)
        tracks.append({"index": i, "name": tr.name or f"Track {i + 1}", "kind": "midi", "devices": [],
                       "nested_devices": [], "drum_rack": tr.is_drum, "audio_clips": 0, "automation": [],
                       "clips": [{"name": tr.name, "where": "file", "length": length, "loop": None,
                                  "disabled": False, "notes": notes, "clip_envelopes": 0}]})
    return {"source": str(path), "creator": "MIDI file", "tempo": tempo, "signature_numerator": None,
            "scale": None, "tracks": tracks}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--live", action="store_true", help="analyze the set open in Live")
    src.add_argument("--als", type=Path, help="a saved Live set")
    src.add_argument("--midi", type=Path, help="a MIDI file")
    ap.add_argument("--bpm", type=float, help="tempo for --midi (default: the file's)")
    ap.add_argument("--no-arrangement", action="store_true", help="--live: skip arrangement clips")
    ap.add_argument("--json", type=Path, help="also write the full report as JSON")
    args = ap.parse_args(argv)

    if args.live:
        from ableton.client import AbletonClient, LiveError
        from analysis.live_reader import read_live
        try:
            with AbletonClient() as live:
                live_set = read_live(live, include_arrangement=not args.no_arrangement)
        except LiveError as e:
            sys.exit(str(e))
    elif args.als:
        live_set = read_als(args.als)
    else:
        live_set = read_midi(args.midi, args.bpm)

    report = analyze_set(live_set)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(format_report(report))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nJSON report: {args.json}")
    return report


if __name__ == "__main__":
    main()
