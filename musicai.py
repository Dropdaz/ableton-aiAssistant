"""One entry point for everything (phase 8a).

    python musicai.py say "canción hipnótica en Fa menor"      # any text prompt, straight into Live
    python musicai.py say "analyze"
    python musicai.py say "bajo en La para la pista 2" --dry-run
    python musicai.py song --style industrial --key E --ableton
    python musicai.py arrange --style hypnotic --key F --rules-only
    python musicai.py drums --style hard_groove --bars 16 --lock kick
    python musicai.py analyze --als "My Song Project/My Song.als"
    python musicai.py learn "My Song Project/My Song.als" other.als   # your automation habits
    python musicai.py serve                                     # web page at http://127.0.0.1:8765

Every subcommand except `say` forwards its arguments to the script it names
(run `python musicai.py <command> --help` for its options).
"""

import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data"))

COMMANDS = {
    "drums": ("generate_techno", "techno drums (style, tempo, bars, structure mode)"),
    "bass": ("generate_bass", "a bassline locked to a drum MIDI file"),
    "arrange": ("arrange", "32-bar track: drums, bass, pad, devices and automation"),
    "song": ("build_song", "whole song as new scenes: intro, groove A, breakdown, groove B, outro"),
    "clip": ("continue_clip", "continue / vary / fill / infill a clip of the open set or a MIDI file"),
    "render": ("render_audio", "quick WAV preview of MIDI files with a built-in synth (no Live needed)"),
    "analyze": ("analyze", "report of the open set, a .als file or a MIDI file"),
    "groove": ("analysis.groove", "groove template (timing + accents per 16th) from your drum clips"),
    "harmony": ("analysis.harmony", "your chord habits from your sets, for the pads (used automatically)"),
    "learn": ("automation.learn", "learn your automation habits from your .als sets (used automatically)"),
    "session": ("run_session", "send a session-language script to Live"),
    "dump-devices": ("dump_devices", "dump native device parameters, check the device dictionary"),
    "evaluate": ("evaluate_techno", "objective metrics of generated drums"),
    "install": ("ableton.install", "copy the Remote Script into Live's User Library"),
    "serve": ("server.app", "local server and web page"),
}


def usage() -> str:
    lines = [__doc__.strip(), "", "Commands:", f"  {'say':14} a text command or description (English or Spanish)"]
    lines += [f"  {name:14} {desc}" for name, (_, desc) in COMMANDS.items()]
    return "\n".join(lines)


def say(argv) -> None:
    import argparse
    ap = argparse.ArgumentParser(prog="musicai say", description="Run a text prompt (see interface/prompt.py).")
    ap.add_argument("text", nargs="+")
    ap.add_argument("--no-live", action="store_true", help="only write MIDI files, do not send anything to Live")
    ap.add_argument("--dry-run", action="store_true", help="print the Live commands instead of sending them")
    ap.add_argument("--kit", default=None, help="Drum Rack kit name for drums")
    args = ap.parse_args(argv)
    text = " ".join(args.text)

    from interface.prompt import PromptError, parse_prompt
    try:
        parsed = parse_prompt(text)
    except PromptError as e:
        sys.exit(f"error: {e}")
    print(f"-> {parsed['action']} {parsed['params']}")

    from ableton.client import LiveError
    from generate_techno import DEFAULT_MODEL
    from server.app import Generator
    gen = Generator(DEFAULT_MODEL, ROOT / "generated" / "cli")
    req = {"text": text, "ableton": not args.no_live, "dry_run": args.dry_run}
    if args.kit:
        req["kit"] = req["drum_kit"] = args.kit
    try:
        out = gen.prompt(req)["result"]
    except (ValueError, LiveError) as e:
        sys.exit(f"error: {e}")
    print(out.get("text") or json.dumps(out, indent=1, ensure_ascii=False, default=str))


def main(argv=None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(usage())
        return
    cmd, rest = argv[0], argv[1:]
    if cmd == "say":
        return say(rest)
    if cmd not in COMMANDS:
        sys.exit(f"unknown command {cmd!r}\n\n{usage()}")
    module = importlib.import_module(COMMANDS[cmd][0])
    sys.argv = [f"musicai {cmd}"] + rest
    module.main()


if __name__ == "__main__":
    main()
