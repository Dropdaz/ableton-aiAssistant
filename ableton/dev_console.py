"""Terminal client to talk to the MusicAI Remote Script by hand (no model needed).

    python -m ableton.dev_console
    > ping
    > get_session
    > create_midi_track {"name": "test"}
    > create_clip {"track_index": 3, "length_beats": 4}
    > add_notes {"track_index": 3, "clip_index": 0, "notes": [{"pitch": 36, "start": 0, "duration": 0.25, "velocity": 110}]}
    > send generated/techno/hard_groove_141bpm_000.mid
"""

import argparse
import json

from ableton.client import AbletonClient, LiveError, send_midi_file


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=9878)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    with AbletonClient(port=args.port, dry_run=args.dry_run) as live:
        while True:
            try:
                line = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not line:
                continue
            if line in ("quit", "exit"):
                break
            command, _, rest = line.partition(" ")
            try:
                if command == "send":
                    print(send_midi_file(live, rest.strip()))
                else:
                    print(json.dumps(live.call(command, **(json.loads(rest) if rest else {})), indent=1))
            except (LiveError, ValueError, OSError) as e:
                print(f"error: {e}")


if __name__ == "__main__":
    main()
