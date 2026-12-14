"""Build things in the open Live set from a session-language script.

Usage:
    python run_session.py examples/sessions/hypnotic_bass.txt
    python run_session.py my_script.txt --dry-run      # print the calls, touch nothing

See session/language.py for the statements (TRACK, DEVICE, SET, CLIP, NOTE,
NOTES, AUTOMATE, FIRE, TEMPO). Everything goes to new tracks and clips.
"""

import argparse
import sys
from pathlib import Path

from ableton.client import AbletonClient, LiveError
from session.decoder import DecodeError, run_script
from session.language import SessionSyntaxError


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("script", type=Path)
    ap.add_argument("--dry-run", action="store_true", help="print the Remote Script calls instead of sending them")
    args = ap.parse_args(argv)
    text = args.script.read_text(encoding="utf-8")
    try:
        with AbletonClient(dry_run=args.dry_run) as live:
            result = run_script(live, text, base_dir=args.script.parent)
    except (SessionSyntaxError, DecodeError, LiveError) as e:
        sys.exit(f"error: {e}")
    for handle, r in result.items():
        print(f"{handle}: track {r['track_index']}, clip {r['clip_index']}")


if __name__ == "__main__":
    main()
