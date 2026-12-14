"""One entry point for everything (phase 8a).

    python musicai.py say "canción hipnótica en Fa menor"      # any text prompt, straight into Live
    python musicai.py say "analyze"
    python musicai.py say "bajo en La para la pista 2" --dry-run
    python musicai.py song --style industrial --key E --ableton
    python musicai.py arrange --style hypnotic --key F --rules-only
    python musicai.py drums --style hard_groove --bars 16 --lock kick
    python musicai.py analyze --als "My Song Project/My Song.als"
    python musicai.py learn "My Song Project/My Song.als" other.als   # your automation habits
    python musicai.py personalize "My Song Project/My Song.als"   # learn your habits (sets only read)
    python musicai.py serve                                     # web page at http://127.0.0.1:8765
    python musicai.py latest --play                             # the newest results, open the last preview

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
    "accompany": ("accompany", "bass, pad or stabs for a clip of a .als set, offline, with a WAV preview"),
    "clip": ("continue_clip", "continue / vary / fill / infill a clip of the open set or a MIDI file"),
    "render": ("render_audio", "quick WAV preview of MIDI files with a built-in synth (no Live needed)"),
    "analyze": ("analyze", "report of the open set, a .als file or a MIDI file"),
    "groove": ("analysis.groove", "groove template (timing + accents per 16th) from your drum clips"),
    "harmony": ("analysis.harmony", "your chord habits from your sets, for the pads (used automatically)"),
    "learn": ("automation.learn", "learn your automation habits from your .als sets (used automatically)"),
    "session": ("run_session", "send a session-language script to Live"),
    "dump-devices": ("dump_devices", "dump native device parameters, check the device dictionary"),
    "evaluate": ("evaluate_techno", "objective metrics of generated drums"),
    "doctor": ("doctor", "check the installation and the connection to Live (changes nothing)"),
    "install": ("ableton.install", "copy the Remote Script into Live's User Library"),
    "serve": ("server.app", "local server and web page"),
}


def usage() -> str:
    lines = [__doc__.strip(), "", "Commands:", f"  {'say':14} a text command or description (English or Spanish)",
             f"  {'personalize':14} learn your automation, harmony and groove from your .als sets (read only)",
             f"  {'latest':14} the newest tracks and songs in generated/ (--play opens the last preview)"]
    lines += [f"  {name:14} {desc}" for name, (_, desc) in COMMANDS.items()]
    return "\n".join(lines)


def latest(argv) -> list[Path]:
    """The newest arrangements and songs (folders with session.txt / song.txt), newest first."""
    import argparse
    ap = argparse.ArgumentParser(prog="musicai latest", description="List the newest results in generated/.")
    ap.add_argument("-n", type=int, default=8)
    ap.add_argument("--play", action="store_true", help="open the newest preview WAV in the default player")
    args = ap.parse_args(argv)
    scripts = [p for name in ("session.txt", "song.txt") for p in (ROOT / "generated").glob(f"**/{name}")]
    scripts.sort(key=lambda p: -p.stat().st_mtime)
    folders = list(dict.fromkeys(p.parent for p in scripts))[:args.n]
    if not folders:
        print("nothing generated yet: try  python musicai.py say \"canción hipnótica en Fa menor\"")
        return []
    import time
    for f in folders:
        wav = next((f / n for n in ("full_song.wav", "preview.wav") if (f / n).exists()), None)
        when = time.strftime("%d %b %H:%M", time.localtime(max(p.stat().st_mtime for p in f.iterdir())))
        print(f"{when}  {f.relative_to(ROOT)}" + (f"  ({wav.name})" if wav else ""))
    if args.play:
        wav = next((f / n for f in folders for n in ("full_song.wav", "preview.wav") if (f / n).exists()), None)
        if wav is None:
            print("no preview WAV yet")
        else:
            print(f"playing {wav}")
            import os
            if hasattr(os, "startfile"):
                os.startfile(wav)                      # Windows: the default player
            else:
                import subprocess
                subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(wav)])
    return folders


def personalize(argv) -> None:
    """Learn everything that can be learned from the author's sets, in one go (all read only)."""
    import argparse
    ap = argparse.ArgumentParser(prog="musicai personalize",
                                 description="Learn your automation, harmony and groove habits from your .als sets "
                                             "(they are only read). The server and `say` use them automatically.")
    ap.add_argument("sets", nargs="+", type=Path)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "generated")
    args = ap.parse_args(argv)
    from analysis.als_parser import read_als
    from analysis import groove as G, harmony as H
    from automation import learn as A
    sets = [read_als(p) for p in args.sets]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    profile = A.learn(sets)
    (args.out_dir / "automation_profile.json").write_text(json.dumps(profile, indent=1), encoding="utf-8")
    cats = ", ".join(f"{k} ({v['envelopes']})" for k, v in profile["categories"].items())
    print(f"automation: {profile['envelopes']} envelopes -> automation_profile.json [{cats}]")

    h = H.habits(sets)
    if h:
        (args.out_dir / "harmony.json").write_text(json.dumps(h, indent=1), encoding="utf-8")
        print(f"harmony: {H.describe(h)} -> harmony.json")
    else:
        print("harmony: no chord clips found")

    clips = [c for s in sets for c in G.drum_clips(s)]
    g = G.merge([G.extract(c) for c in clips])
    if g:
        (args.out_dir / "groove.json").write_text(json.dumps(g, indent=1), encoding="utf-8")
        print(f"groove: {G.describe(g)} -> groove.json (use it with --groove)")
    elif clips:
        share = sum(G.on_grid(c) * len(c) for c in clips) / sum(len(c) for c in clips)
        print(f"groove: {len(clips)} drum clips but only {share:.0%} of their notes near a 16th "
              "(played freely): no template")
    else:
        print("groove: no drum clips found")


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
    from server.app import describe
    print(out.get("text") or describe(out) or json.dumps(out, indent=1, ensure_ascii=False, default=str))


def main(argv=None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(usage())
        return
    cmd, rest = argv[0], argv[1:]
    if cmd == "say":
        return say(rest)
    if cmd == "personalize":
        return personalize(rest)
    if cmd == "latest":
        latest(rest)
        return
    if cmd not in COMMANDS:
        sys.exit(f"unknown command {cmd!r}\n\n{usage()}")
    module = importlib.import_module(COMMANDS[cmd][0])
    sys.argv = [f"musicai {cmd}"] + rest
    module.main()


if __name__ == "__main__":
    main()
