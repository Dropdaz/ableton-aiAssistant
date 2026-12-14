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
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "data"))

from symusic import Score, Tempo  # noqa: E402

from automation.curves import (drive_lane, energy_per_bar, filter_lane, organic, sample,  # noqa: E402
                               sections, simplify, space_lane, texture_lane, volume_fade)
from session import language as L  # noqa: E402
from techno_bass import STYLE_SCALE, bassline  # noqa: E402
from techno_pad import pad  # noqa: E402

BEATS_PER_BAR = 4

# Instrument and effect chains per part and style (native Live 12 Suite devices).
CHAINS = {
    "bass": {
        "hypnotic": ["Operator", "Auto Filter", "Saturator"],
        "hard_groove": ["Wavetable", "Auto Filter", "Saturator"],
        "industrial": ["Wavetable", "Roar", "Auto Filter"],
    },
    "pad": {
        "hypnotic": ["Wavetable", "Auto Filter", "Hybrid Reverb", "Utility"],
        "hard_groove": ["Drift", "Auto Filter", "Echo", "Hybrid Reverb"],
        "industrial": ["Wavetable", "Corpus", "Auto Filter", "Hybrid Reverb"],
    },
}


def score_notes(score: Score) -> list[dict]:
    tpq = score.ticks_per_quarter
    return [{"pitch": n.pitch, "start": n.time / tpq, "duration": n.duration / tpq} for t in score.tracks
            for n in t.notes]


def _single_track(track, bpm, tpq=480) -> Score:
    s = Score(tpq)
    s.tempos.append(Tempo(0, float(bpm)))
    s.tracks.append(track)
    return s


def make_parts(style, key, bars, seed, bpm=None, rules_only=False, log=print):
    """Drums, bass and pad scores for one track."""
    from generate_techno import rule_section
    if rules_only:
        drums, bpm = rule_section(style, seed, 0, bars, bpm)
        bass = bassline(style, key, bars, bpm, seed)
    else:
        from generate_bass import BASE_MODEL, generate_bass
        from generate_techno import DEFAULT_MODEL, DEFAULT_STATS, generate
        from model.amt import load_model
        from model.velocity import VelocityModel
        log("loading the drum model...")
        model = load_model(DEFAULT_MODEL, "cpu")
        drums, info = generate(model, VelocityModel.load(DEFAULT_STATS), style, bars, 4, bpm, seed,
                               lock=("kick",))
        bpm = info["bpm"]
        log(f"drums: {info['hits']} hits in {info['seconds']}s")
        del model
        log("loading the bass model...")
        bass_model = load_model(BASE_MODEL, "cpu")
        track, binfo = generate_bass(bass_model, drums, style, key, seed=seed)
        bass = _single_track(track, bpm)
        log(f"bass: {binfo['notes']} notes in {binfo['seconds']}s")
    pads = pad(style, key, bars, bpm, seed)
    return {"drums": drums, "bass": bass, "pad": pads}, bpm


def automation_for(style, energy, seed) -> dict:
    """part -> [(device, control, points)] in normalized values."""
    bars = len(energy)
    total = bars * BEATS_PER_BAR
    bass_chain, pad_chain = CHAINS["bass"][style], CHAINS["pad"][style]
    lanes = {
        "drums": [("mixer", "send a", space_lane(energy, style, seed + 10, base=0.05))],
        "bass": [("Auto Filter", "cutoff", filter_lane(energy, style, seed + 20, base=0.5))],
        "pad": [
            ("Auto Filter", "cutoff", filter_lane(energy, style, seed + 30, base=0.4)),
            ("Hybrid Reverb", "mix", space_lane(energy, style, seed + 40, base=0.35)),
            ("mixer", "volume", volume_fade(bars, fade_in_bars=4, level=0.75)),
        ],
    }
    if "Saturator" in bass_chain:
        lanes["bass"].append(("Saturator", "drive", drive_lane(energy, style, seed + 21)))
    if "Roar" in bass_chain:
        lanes["bass"].append(("Roar", "drive", drive_lane(energy, style, seed + 21)))
    if pad_chain[0] == "Wavetable":
        lanes["pad"].append(("Wavetable", "position", texture_lane(bars, style, seed + 50)))
    if "Utility" in pad_chain:
        width = simplify(sample(organic(0.7, 0.2, seed + 60, 12), total, 1.0), 0.02)
        lanes["pad"].append(("Utility", "width", width))
    if "Echo" in pad_chain:
        fb = simplify(sample(organic(0.4, 0.15, seed + 70, 8), total, 1.0), 0.02)
        lanes["pad"].append(("Echo", "feedback", fb))
    if "Corpus" in pad_chain:
        lanes["pad"].append(("Corpus", "mix", space_lane(energy, style, seed + 80, base=0.2)))
    return lanes


def build_script(style, key, bars, bpm, files: dict, energy, seed, kit="", name_prefix="AI") -> list:
    ops = [L.Tempo(bpm)]
    lanes = automation_for(style, energy, seed)
    total = float(bars * BEATS_PER_BAR)
    for part in ("drums", "bass", "pad"):
        ops.append(L.TrackOp(part, f"{name_prefix} {part} ({style}, {key})"))
        if part == "drums":
            ops.append(L.KitOp(part, kit))
        else:
            ops.extend(L.DeviceOp(part, d) for d in CHAINS[part][style])
        ops.append(L.ClipOp(part, total, f"{style} {part}"))
        ops.append(L.NotesFileOp(part, files[part]))
        for device, control, points in lanes[part]:
            ops.append(L.AutomateOp(part, device, control, [(round(t, 3), round(v, 4)) for t, v in points]))
    return ops


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--style", choices=list(STYLE_SCALE), default="hypnotic")
    ap.add_argument("--key", default="F")
    ap.add_argument("--bars", type=int, default=32, help="up to 32 (structure mode)")
    ap.add_argument("--bpm", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rules-only", action="store_true", help="no model: rule-based drums and bass (fast)")
    ap.add_argument("--kit", default="", help="Drum Rack kit whose name contains this (default: the first kit)")
    ap.add_argument("--out-dir", type=Path, default=Path("generated/arrange"))
    ap.add_argument("--ableton", action="store_true", help="build it in the open Live set")
    ap.add_argument("--ableton-dry-run", action="store_true", help="print the Live calls instead")
    args = ap.parse_args(argv)

    parts, bpm = make_parts(args.style, args.key, args.bars, args.seed, args.bpm, args.rules_only)
    out = args.out_dir / f"{args.style}_{args.key.replace('#', 's')}_{bpm}bpm_{args.seed:03d}"
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for part, score in parts.items():
        path = out / f"{part}.mid"
        score.dump_midi(path)
        files[part] = path.name
    energy = energy_per_bar(score_notes(parts["drums"]), args.bars)
    ops = build_script(args.style, args.key, args.bars, bpm, files, energy, args.seed, args.kit)
    script = out / "session.txt"
    header = (f"# {args.style} in {args.key} {STYLE_SCALE[args.style]}, {bpm} BPM, {args.bars} bars, seed {args.seed}\n"
              f"# sections: {', '.join(s['kind'] for s in sections(energy))}\n")
    script.write_text(header + L.to_text(ops), encoding="utf-8")
    print(f"wrote {script} and {', '.join(files.values())}")

    if args.ableton or args.ableton_dry_run:
        from ableton.client import AbletonClient
        from session.decoder import Decoder
        with AbletonClient(dry_run=args.ableton_dry_run) as live:
            dec = Decoder(live, base_dir=out, strict=False)
            result = dec.run(L.parse(script.read_text(encoding="utf-8")))
        print("Live:", ", ".join(f"{h} -> track {r['track_index']}" for h, r in result.items()))
        if dec.warnings:
            print(f"{len(dec.warnings)} warnings (run dump_devices.py to check parameter names)")


if __name__ == "__main__":
    random.seed(0)
    main()
