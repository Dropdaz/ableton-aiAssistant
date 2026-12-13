"""Install (or update) the MusicAI Remote Script into Ableton's User Library.

Copies ableton/remote_script/MusicAI to
  <Documents>/Ableton/User Library/Remote Scripts/MusicAI
Only that folder is touched. Then, in Live 12: Settings -> Link, Tempo & MIDI ->
Control Surface: pick "MusicAI" (Input and Output: None). Restart Live after
updating the script.

Usage:
    python ableton/install.py [--user-library PATH] [--uninstall]
"""

import argparse
import shutil
from pathlib import Path

SOURCE = Path(__file__).resolve().parent / "remote_script" / "MusicAI"


def default_user_library() -> Path:
    return Path.home() / "Documents" / "Ableton" / "User Library"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--user-library", type=Path, default=default_user_library())
    p.add_argument("--uninstall", action="store_true")
    args = p.parse_args()

    if not args.user_library.is_dir():
        raise SystemExit(f"User Library not found at {args.user_library}; pass --user-library")
    target = args.user_library / "Remote Scripts" / "MusicAI"
    if target.exists():
        shutil.rmtree(target)                     # our own folder only
    if args.uninstall:
        print(f"Removed {target}")
        return
    shutil.copytree(SOURCE, target, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    print(f"Installed to {target}")
    print("In Live: Settings -> Link, Tempo & MIDI -> Control Surface -> MusicAI (restart Live if it was open)")


if __name__ == "__main__":
    main()
