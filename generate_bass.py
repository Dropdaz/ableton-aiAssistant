"""Generate a techno bassline that locks to an existing drum track.

The drums are given to the model as anticipated controls (it sees each hit
5 s ahead), a couple of rule-based bass bars in the chosen key and style set
the idea, and the model continues the bass in that key, playing around the
kick. Uses the pretrained model by default: the drum fine-tune never saw bass.

Usage:
    python generate_bass.py --drums generated/listen/hard_groove_137bpm_100.mid --key A --style hard_groove
    python generate_bass.py --drums my_drums.mid --key F# --scale phrygian --ableton
"""

import argparse
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "data"))

from anticipation.config import MAX_PITCH, TIME_RESOLUTION  # noqa: E402
from anticipation.vocab import DUR_OFFSET, NOTE_OFFSET, TIME_OFFSET  # noqa: E402
from symusic import Note, Score, Tempo, Track  # noqa: E402

from amt_dataset import score_to_events  # noqa: E402
from model.amt import SamplingConfig, continue_events, load_model  # noqa: E402
from techno_bass import BASS_PROGRAM, SCALES, STYLE_SCALE, bassline, parse_key, scale_pitches  # noqa: E402

BASE_MODEL = "stanford-crfm/music-small-800k"


def _triples(events: list[int]) -> list[list[int]]:
    return [events[i:i + 3] for i in range(0, len(events), 3)]


def bass_events_to_track(events: list[int], bpm: float, tpq: int, quantize: float,
                         rng: random.Random) -> Track:
    ticks_per_sec = bpm / 60 * tpq
    step = tpq // 4
    track = Track("AI bass", BASS_PROGRAM, False)
    for t, d, n in _triples(events):
        note = n - NOTE_OFFSET
        if note // MAX_PITCH != BASS_PROGRAM:
            continue
        tick = (t - TIME_OFFSET) / TIME_RESOLUTION * ticks_per_sec
        grid = round(tick / step) * step
        tick = round(tick + quantize * (grid - tick))
        dur = max(step // 2, round((d - DUR_OFFSET) / TIME_RESOLUTION * ticks_per_sec))
        offbeat = (grid // step) % 4 == 2
        vel = max(1, min(127, round(rng.gauss(110 if offbeat else 96, 6))))
        track.notes.append(Note(tick, dur, note % MAX_PITCH, vel))
    track.notes.sort(key=lambda x: (x.time, x.pitch))
    # Monophonic bass: cut each note at the start of the next one.
    for a, b in zip(track.notes, track.notes[1:]):
        if a.time + a.duration > b.time:
            a.duration = max(1, b.time - a.time)
    return track


def generate_bass(model, drums: Score, style: str, key: str, scale: str | None = None, seed_bars: int = 2,
                  seed: int = 0, top_p: float = 0.95, temperature: float = 1.0,
                  quantize: float = 0.75, root_bias: float = 1.5) -> tuple[Track, dict]:
    bpm = drums.tempos[0].qpm if len(drums.tempos) else 120.0
    tpq = drums.ticks_per_quarter
    end_tick = max(n.end for t in drums.tracks for n in t.notes)
    bars = max(seed_bars + 1, -(-end_tick // (4 * tpq)))
    sec_per_bar = 4 * 60 / bpm
    scale = scale or STYLE_SCALE[style]

    drum_events, _ = score_to_events(drums)
    seed_end = TIME_OFFSET + round(seed_bars * sec_per_bar * TIME_RESOLUTION)
    bass_seed, _ = score_to_events(bassline(style, key, seed_bars, bpm, seed, scale), pitched=True)
    prompt = sorted([tr for tr in _triples(drum_events) if tr[0] < seed_end] + _triples(bass_seed))
    controls = [t for tr in _triples(drum_events) if tr[0] >= seed_end for t in tr]

    root_pc = parse_key(key)
    bias = {p: root_bias if (p - root_pc) % 12 == 0 else root_bias / 3 if (p - root_pc) % 12 == 7 else 0.0
            for p in range(128)}
    # No REST: the bass may not drop out for bars (it tends to, with the drums taking the whole context).
    cfg = SamplingConfig(top_p=top_p, temperature=temperature, instrument=BASS_PROGRAM, allow_rest=False,
                         min_gap=round(TIME_RESOLUTION * 60 / bpm / 8),   # a 32nd note: monophonic
                         allowed_pitches=scale_pitches(parse_key(key), scale), pitch_bias=bias)
    t0 = time.time()
    out = continue_events(model, [t for tr in prompt for t in tr], seed_bars * sec_per_bar, bars * sec_per_bar,
                          cfg, seed=seed, controls=controls)
    track = bass_events_to_track(out, bpm, tpq, quantize, random.Random(seed))
    info = {"style": style, "key": key, "scale": scale, "bpm": bpm, "bars": bars,
            "notes": len(track.notes), "seconds": round(time.time() - t0, 1)}
    return track, info


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--drums", required=True, help="drum MIDI file (e.g. from generate_techno.py)")
    p.add_argument("--style", choices=list(STYLE_SCALE), default="hard_groove")
    p.add_argument("--key", default="A")
    p.add_argument("--scale", choices=list(SCALES), default=None, help="default depends on the style")
    p.add_argument("--seed-bars", type=int, default=2)
    p.add_argument("--model", default=BASE_MODEL)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--quantize", type=float, default=0.75)
    p.add_argument("--root-bias", type=float, default=1.5, help="logit bonus for the root (fifth: a third of it)")
    p.add_argument("--out-dir", default="generated/bass")
    p.add_argument("--ableton", action="store_true", help="also send the bass to the open Live set")
    p.add_argument("--ableton-dry-run", action="store_true")
    args = p.parse_args()

    drums = Score(args.drums)
    model = load_model(args.model)
    track, info = generate_bass(model, drums, args.style, args.key, args.scale, args.seed_bars, args.seed,
                                args.top_p, args.temperature, args.quantize, args.root_bias)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{Path(args.drums).stem}_bass_{args.key.replace('#', 's')}_{info['scale']}_{args.seed:03d}"
    bass = Score(drums.ticks_per_quarter)
    bass.tempos.append(Tempo(0, float(info["bpm"])))
    bass.tracks.append(track)
    bass.dump_midi(out / f"{stem}.mid")
    both = drums.copy()
    both.tracks.append(track.copy())
    both.dump_midi(out / f"{stem}_with_drums.mid")
    print(f"{out / stem}.mid: {info['notes']} notes, {info['bars']} bars, key {args.key} {info['scale']}, "
          f"{info['seconds']:.0f}s (+ _with_drums.mid for listening)")
    if args.ableton or args.ableton_dry_run:
        from ableton.client import AbletonClient, send_midi_file
        with AbletonClient(dry_run=args.ableton_dry_run) as live:
            r = send_midi_file(live, out / f"{stem}.mid", track_name=f"AI bass {args.key} {info['scale']}")
        print(f"  -> Live: track {r['track_index']}, slot {r['clip_index']}, {r['notes']} notes")


if __name__ == "__main__":
    main()
