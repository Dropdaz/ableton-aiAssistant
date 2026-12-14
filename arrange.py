"""Build a whole techno track: drums, bass and an organic pad, with native
devices and automation that follows the structure. Phases 5 and 7 together.

The result is a session-language script (session/language.py) plus the MIDI
files it plays. Send it to Live with --ableton (or later with
run_session.py), or just read/edit the script first.

  drums  fine-tuned AMT in structure mode (kick and breakdowns from the rules)
  bass   pretrained AMT locked to the drums, in the key
  pad    rule-based chords + drone (data/techno_pad.py)
  automation  filter opening over each phrase and closing in breakdowns,
         reverb swelling into drops, slow organic drift of wavetable position,
         drive pushes at phrase ends (automation/curves.py)

Usage:
    python arrange.py --style hypnotic --key F --bars 32
    python arrange.py --style industrial --key E --rules-only        # no model, seconds
    python arrange.py --style hard_groove --key A --ableton --kit 909
"""

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "data"))

from symusic import Score, Tempo  # noqa: E402

from automation.curves import (drive_lane, drum_filter_lane, energy_per_bar, filter_lane, organic, sample,  # noqa: E402
                               sections, simplify, space_lane, texture_lane, volume_fade)
from session import language as L  # noqa: E402
from techno_bass import STYLE_SCALE, bassline, follow_chords  # noqa: E402
from techno_stab import stab  # noqa: E402
from techno_pad import pad  # noqa: E402

BEATS_PER_BAR = 4

# Instrument and effect chains per part and style. "Device/Preset" names are
# presets of Live 12 Suite's Core Library (checked in
# Resources/Core Library/Devices); the device type stays addressable as
# "Drift", "Wavetable"... in SET and AUTOMATE.
CHAINS = {
    "bass": {
        "hypnotic": ["Drift/Dub Techno Bass", "Auto Filter", "Saturator"],
        "hard_groove": ["Operator/House Bass", "Auto Filter", "Saturator"],
        "industrial": ["Wavetable/Granite Face", "Roar", "Auto Filter"],
        "experimental": ["Wavetable/Particle Breakup", "Roar", "Auto Filter"],
    },
    "pad": {
        "hypnotic": ["Wavetable/Drifting Ambient Pad", "Auto Filter", "Hybrid Reverb", "Utility"],
        "hard_groove": ["Drift/Rising Fog Pad", "Auto Filter", "Echo", "Hybrid Reverb"],
        "industrial": ["Wavetable/Grungey Ambient Pad", "Corpus", "Auto Filter", "Hybrid Reverb"],
        "experimental": ["Wavetable/Martian Ham Radio", "Spectral Time", "Auto Filter", "Hybrid Reverb"],
    },
    "stab": {
        "hypnotic": ["Wavetable/A Soft Chord", "Auto Filter", "Echo", "Hybrid Reverb"],
        "hard_groove": ["Operator/Percussive Keys", "Auto Filter", "Echo"],
        "industrial": ["Operator/Harsh Keys", "Roar", "Auto Filter"],
        "experimental": ["Drift/Tiny Echoes", "Auto Filter", "Spectral Time"],
    },
}
PARTS = ("drums", "bass", "pad", "stab")
KITS = {"hypnotic": "909 Core Kit", "hard_groove": "AG Techno Kit", "industrial": "Lo-Fi Tech Kit",
        "experimental": "Glas Kit"}
# Effects after the kit: a low-pass that closes in breakdowns and opens into the drop.
DRUM_CHAIN = ["Auto Filter"]
# Parts kept from the rule-based arrangement in structure mode (the model plays the rest).
LOCK = {"experimental": ("kick", "clap", "snare", "hats")}   # keeps the polymetric hats


def score_notes(score: Score) -> list[dict]:
    tpq = score.ticks_per_quarter
    return [{"pitch": n.pitch, "start": n.time / tpq, "duration": n.duration / tpq} for t in score.tracks
            for n in t.notes]


def _single_track(track, bpm, tpq=480) -> Score:
    s = Score(tpq)
    s.tempos.append(Tempo(0, float(bpm)))
    s.tracks.append(track)
    return s


def make_parts(style, key, bars, seed, bpm=None, rules_only=False, log=print, scale=None, models=None,
               harmony=None, follow=True, need=PARTS):
    """Drums, bass and pad scores for one track.

    models: optional {"drums": model, "velocity": VelocityModel, "bass": model}
    already loaded (the server keeps them in memory); otherwise loaded here.
    """
    from generate_techno import rule_section
    scale = scale or STYLE_SCALE[style]
    if rules_only:
        drums, bpm = rule_section(style, seed, 0, bars, bpm)
        bass = bassline(style, key, bars, bpm, seed, scale)
    else:
        from generate_bass import BASE_MODEL, generate_bass
        from generate_techno import DEFAULT_MODEL, DEFAULT_STATS, generate
        from model.amt import load_model
        from model.velocity import VelocityModel
        models = models or {}
        if "drums" not in models:
            log("loading the drum model...")
        if "drums" in need:
            drum_model = models.get("drums") or load_model(DEFAULT_MODEL, "cpu")
            velocity = models.get("velocity") or VelocityModel.load(DEFAULT_STATS)
            drums, info = generate(drum_model, velocity, style, bars, 4, bpm, seed, lock=LOCK.get(style, ("kick",)))
            bpm = info["bpm"]
            log(f"drums: {info['hits']} hits in {info['seconds']}s")
            del drum_model
        else:                    # left out: rule drums, only to shape the automation
            drums, bpm = rule_section(style, seed, 0, bars, bpm)
        if "bass" in need:
            if "bass" not in models:
                log("loading the bass model...")
            bass_model = models.get("bass") or load_model(BASE_MODEL, "cpu")
            track, binfo = generate_bass(bass_model, drums, style, key, scale, seed=seed)
            bass = _single_track(track, bpm)
            log(f"bass: {binfo['notes']} notes in {binfo['seconds']}s")
        else:
            bass = bassline(style, key, bars, bpm, seed, scale)
    pads = pad(style, key, bars, bpm, seed, scale, harmony=harmony)
    stabs = stab(style, key, pads, bars, bpm, seed + 7, scale)
    # follow=False: the caller lays the bass under other pads (songs) and follows those itself
    return {"drums": drums, "bass": follow_chords(bass, pads, key) if follow else bass, "pad": pads,
            "stab": stabs}, bpm


def automation_for(style, energy, seed, profile=None) -> dict:
    """part -> [(device, control, points)] in normalized values.

    profile: the author's automation habits (automation/learn.py); the filter and space lanes then
    move at the author's pace and get the author's typical sweeps and jumps.
    """
    from automation.learn import gestures, motion
    fm, sm = (motion(style, profile, "filter"), motion(style, profile, "space")) if profile else (None, None)

    def filt(seed_, base):
        lane = filter_lane(energy, style, seed_, base=base, motion=fm)
        return gestures(lane, profile, "filter", seed_ + 1) if profile else lane

    def space(seed_, base):
        lane = space_lane(energy, style, seed_, base=base, motion=sm)
        return gestures(lane, profile, "space", seed_ + 1, chance=0.35) if profile else lane

    bars = len(energy)
    total = bars * BEATS_PER_BAR
    bass_chain, pad_chain, stab_chain = CHAINS["bass"][style], CHAINS["pad"][style], CHAINS["stab"][style]
    lanes = {
        "drums": [("mixer", "send a", space(seed + 10, 0.05)),
                  ("Auto Filter", "cutoff", drum_filter_lane(energy))],
        "bass": [("Auto Filter", "cutoff", filt(seed + 20, 0.5))],
        "pad": [
            ("Auto Filter", "cutoff", filt(seed + 30, 0.4)),
            ("Hybrid Reverb", "mix", space(seed + 40, 0.35)),
            ("mixer", "volume", volume_fade(bars, fade_in_bars=4, level=0.75)),
        ],
        "stab": [("Auto Filter", "cutoff", filt(seed + 100, 0.45)), ("mixer", "send a", space(seed + 110, 0.2))],
    }
    if "Echo" in stab_chain:
        lanes["stab"].append(("Echo", "feedback", simplify(sample(organic(0.45, 0.15, seed + 120, 8), total, 1.0), 0.02)))
    if "Roar" in stab_chain:
        lanes["stab"].append(("Roar", "drive", drive_lane(energy, style, seed + 130)))
    if "Spectral Time" in stab_chain:
        lanes["stab"].append(("Spectral Time", "mix", space(seed + 140, 0.25)))
    if "Saturator" in bass_chain:
        lanes["bass"].append(("Saturator", "drive", drive_lane(energy, style, seed + 21)))
    if "Roar" in bass_chain:
        lanes["bass"].append(("Roar", "drive", drive_lane(energy, style, seed + 21)))
    if pad_chain[0].split("/")[0] == "Wavetable":
        lanes["pad"].append(("Wavetable", "position", texture_lane(bars, style, seed + 50)))
    if "Utility" in pad_chain:
        width = simplify(sample(organic(0.7, 0.2, seed + 60, 12), total, 1.0), 0.02)
        lanes["pad"].append(("Utility", "width", width))
    if "Echo" in pad_chain:
        fb = simplify(sample(organic(0.4, 0.15, seed + 70, 8), total, 1.0), 0.02)
        lanes["pad"].append(("Echo", "feedback", fb))
    if "Spectral Time" in pad_chain:
        lanes["pad"].append(("Spectral Time", "mix", space(seed + 90, 0.15)))
    if "Corpus" in pad_chain:
        lanes["pad"].append(("Corpus", "mix", space(seed + 80, 0.2)))
    return lanes


def part_ops(part, style, key, bars, file, energy, seed, kit="", name=None, profile=None) -> list:
    """Statements for one part: new track, devices (or kit), clip, notes, automation."""
    lanes = automation_for(style, energy, seed, profile)
    ops = [L.TrackOp(part, name or f"AI {part} ({style}, {key})")]
    if part == "drums":
        ops.append(L.KitOp(part, kit or KITS.get(style, "")))
        ops.extend(L.DeviceOp(part, d) for d in DRUM_CHAIN)
    else:
        ops.extend(L.DeviceOp(part, d) for d in CHAINS[part][style])
    ops.append(L.ClipOp(part, float(bars * BEATS_PER_BAR), f"{style} {part}"))
    ops.append(L.NotesFileOp(part, str(file)))
    for device, control, points in lanes[part]:
        ops.append(L.AutomateOp(part, device, control, [(round(t, 3), round(v, 4)) for t, v in points]))
    return ops


def build_script(style, key, bars, bpm, files: dict, energy, seed, kit="", name_prefix="AI", profile=None) -> list:
    ops = [L.Tempo(bpm)]
    for part in (p for p in PARTS if p in files):
        ops += part_ops(part, style, key, bars, files[part], energy, seed, kit,
                        name=f"{name_prefix} {part} ({style}, {key})", profile=profile)
    return ops


def check_parts(parts) -> tuple:
    """The parts to keep (all by default), validated."""
    if not parts:
        return PARTS
    unknown = set(parts) - set(PARTS)
    if unknown or not parts:
        raise ValueError(f"parts must be among {PARTS}, got {sorted(unknown)}")
    return tuple(p for p in PARTS if p in parts)


def write_arrangement(style, key, bars, seed, out_root: Path, bpm=None, rules_only=False, scale=None,
                      kit="", models=None, log=print, profile=None, groove=None, harmony=None, parts=None) -> dict:
    """Generate the parts, write their MIDI files and the session script. Returns paths and info.
    groove: a template from analysis/groove.py applied to the drums (the kick stays on the grid).
    parts: which parts to keep (default all); the drums still shape the automation when left out."""
    keep = check_parts(parts)
    parts, bpm = make_parts(style, key, bars, seed, bpm, rules_only, log, scale, models, harmony, need=keep)
    if groove:
        from analysis.groove import apply
        apply(parts["drums"], groove, skip_pitches=(35, 36))
    scale = scale or STYLE_SCALE[style]
    out = out_root / f"{style}_{key.replace('#', 's')}_{scale}_{bpm}bpm_{seed:03d}"
    out.mkdir(parents=True, exist_ok=True)
    energy = energy_per_bar(score_notes(parts["drums"]), bars)
    parts = {p: s for p, s in parts.items() if p in keep}
    files = {}
    for part, score in parts.items():
        path = out / f"{part}.mid"
        score.dump_midi(path)
        files[part] = path.name
    ops = build_script(style, key, bars, bpm, files, energy, seed, kit, profile=profile)
    script = out / "session.txt"
    secs = sections(energy)
    script.write_text(script_header(style, key, scale, bpm, bars, seed, secs, keep) + L.to_text(ops), encoding="utf-8")
    from render_audio import render, write_wav
    write_wav(render(list(parts.values())), out / "preview.wav")
    return {"dir": str(out), "script": str(script), "files": files, "bpm": bpm, "scale": scale,
            "sections": [s["kind"] for s in secs], "preview": str(out / "preview.wav"), "parts": list(keep)}


HEADER = re.compile(r"# (\w+) in ([A-G]#?) (\w+), (\d+) BPM, (\d+) bars, seed (\d+)")


def script_header(style, key, scale, bpm, bars, seed, secs, keep=PARTS) -> str:
    """First lines of session.txt; rescript() reads them back (HEADER, then the parts)."""
    return (f"# {style} in {key} {scale}, {bpm} BPM, {bars} bars, seed {seed}\n"
            f"# sections: {', '.join(s['kind'] for s in secs)}\n"
            f"# parts: {', '.join(keep)}\n")


def rescript(folder: Path, kit: str = "", profile=None) -> Path:
    """Rewrite session.txt of an earlier arrangement from its MIDI files (e.g. after
    changing CHAINS or the automation), without running the models again."""
    script = Path(folder) / "session.txt"
    lines = script.read_text(encoding="utf-8").splitlines()
    m = HEADER.match(lines[0])
    keep = next((tuple(p.strip() for p in ln[len("# parts:"):].split(",")) for ln in lines[1:4]
                 if ln.startswith("# parts:")), PARTS)            # older runs: all parts
    if not m:
        raise ValueError(f"{script} has no arrangement header")
    style, key, scale, bpm, bars, seed = m.groups()
    bpm, bars, seed = int(bpm), int(bars), int(seed)
    folder = Path(folder)
    if (folder / "pad.mid").exists():
        pads = Score(str(folder / "pad.mid"))
        if (folder / "bass.mid").exists():         # older runs: the bass did not follow the chords
            follow_chords(Score(str(folder / "bass.mid")), pads, key).dump_midi(folder / "bass.mid")
        if "stab" in keep and not (folder / "stab.mid").exists():     # older runs: no stab part
            stab(style, key, pads, bars, bpm, seed + 7, scale).dump_midi(folder / "stab.mid")
    files = {p: f"{p}.mid" for p in PARTS if (folder / f"{p}.mid").exists()}
    from render_audio import render, write_wav
    write_wav(render([Score(str(folder / f)) for f in files.values()]), folder / "preview.wav")
    energy = (energy_per_bar(score_notes(Score(str(folder / files["drums"]))), bars) if "drums" in files
              else [1.0] * bars)
    ops = build_script(style, key, bars, bpm, files, energy, seed, kit, profile=profile)
    script.write_text(script_header(style, key, scale, bpm, bars, seed, sections(energy), keep) + L.to_text(ops),
                      encoding="utf-8")
    return script


def send_arrangement(live, script: Path, log=print) -> dict:
    from session.decoder import Decoder
    dec = Decoder(live, base_dir=Path(script).parent, strict=False, log=log)
    result = dec.run(L.parse(Path(script).read_text(encoding="utf-8")))
    return {"tracks": result, "warnings": dec.warnings}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--style", choices=list(STYLE_SCALE), default="hypnotic")
    ap.add_argument("--key", default=None, help="default F, or from --match")
    ap.add_argument("--match", default=None, help='take key, scale and tempo from a set: "live" (the open set) '
                    'or a .als file (only read); --key/--scale/--bpm still win')
    ap.add_argument("--scale", choices=["minor", "dorian", "phrygian"], default=None,
                    help="default depends on the style")
    ap.add_argument("--bars", type=int, default=32, help="up to 32 (structure mode)")
    ap.add_argument("--bpm", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rules-only", action="store_true", help="no model: rule-based drums and bass (fast)")
    ap.add_argument("--kit", default="", help="Drum Rack kit whose name contains this (default: one per style)")
    ap.add_argument("--profile", type=Path, default=None,
                    help="automation habits learned from your sets (python -m automation.learn your.als ...)")
    ap.add_argument("--groove", type=Path, default=None,
                    help="groove template for the drums (python -m analysis.groove --als your.als / --midi beat.mid)")
    ap.add_argument("--harmony", type=Path, default=None,
                    help="your chord habits for the pad (python -m analysis.harmony --als your.als)")
    ap.add_argument("--out-dir", type=Path, default=Path("generated/arrange"))
    ap.add_argument("--ableton", action="store_true", help="build it in the open Live set")
    ap.add_argument("--ableton-dry-run", action="store_true", help="print the Live calls instead")
    ap.add_argument("--from-dir", type=Path, help="reuse the MIDI files of an earlier arrangement folder "
                    "(rewrites its session.txt; no generation)")
    args = ap.parse_args(argv)
    from analysis.report import apply_match
    apply_match(args)
    profile = None
    if args.profile:
        from automation.learn import load
        profile = load(args.profile)
    if args.from_dir:
        script = rescript(args.from_dir, args.kit, profile)
        print(f"rewrote {script}")
        if args.ableton or args.ableton_dry_run:
            from ableton.client import AbletonClient
            with AbletonClient(dry_run=args.ableton_dry_run) as live:
                r = send_arrangement(live, script)
            print("Live:", ", ".join(f"{h} -> track {x['track_index']}" for h, x in r["tracks"].items()))
        return

    info = write_arrangement(args.style, args.key, args.bars, args.seed, args.out_dir, args.bpm,
                             args.rules_only, args.scale, args.kit, profile=profile,
                             groove=json.loads(args.groove.read_text(encoding="utf-8")) if args.groove else None,
                             harmony=json.loads(args.harmony.read_text(encoding="utf-8")) if args.harmony else None)
    print(f"wrote {info['script']} and {', '.join(info['files'].values())} (sections: {', '.join(info['sections'])})")
    if args.ableton or args.ableton_dry_run:
        from ableton.client import AbletonClient
        with AbletonClient(dry_run=args.ableton_dry_run) as live:
            r = send_arrangement(live, Path(info["script"]))
        print("Live:", ", ".join(f"{h} -> track {x['track_index']}" for h, x in r["tracks"].items()))
        if r["warnings"]:
            print(f"{len(r['warnings'])} warnings (run dump_devices.py to check parameter names)")


if __name__ == "__main__":
    main()
