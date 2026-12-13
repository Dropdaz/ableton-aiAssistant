"""Generate techno drum tracks: rule-based seed bars + AMT continuation.

1. data/techno_patterns.py builds a full-arrangement groove in the chosen style
   and tempo; its first bars become the prompt (this sets style and tempo,
   since the model has no style token).
2. The Anticipatory Music Transformer (pretrained or fine-tuned) continues it,
   adding variation instead of copying the loop.
3. Optional quantization towards the 16th-note grid, velocities restored by
   model/velocity.py, and the result written as a MIDI file on the beat grid
   at the right tempo (drag it into a Drum Rack in Ableton).

Usage:
    python generate_techno.py --style hard_groove --bars 16
    python generate_techno.py --style hypnotic --bpm 128 --model checkpoints/amt-techno --num 4
    python generate_techno.py --style industrial --ableton          # new clip in the open Live set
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
from model.velocity import DEFAULT_STATS, VelocityModel  # noqa: E402
from techno_patterns import PHRASE, STYLES, generate_piece  # noqa: E402

TPQ = 480
FINETUNED = ROOT / "checkpoints" / "amt-techno"
DEFAULT_MODEL = str(FINETUNED) if (FINETUNED / "config.json").exists() else "stanford-crfm/music-small-800k"


LOCKABLE = {"kick": (36,), "clap": (39,), "snare": (38,), "hats": (42, 46)}


def rule_section(style: str, seed: int, start_bar: int, bars: int, bpm: int | None) -> tuple[Score, int]:
    """`bars` bars of a rule-based piece from `start_bar`, moved to time 0.

    Patterns are written in beats, so any tempo can be imposed afterwards
    (only the few ms of humanization jitter were tied to the original tempo).
    """
    score, meta = generate_piece(style, seed)
    tpq = score.ticks_per_quarter
    start = start_bar * 4 * tpq
    clip = score.clip(start, start + bars * 4 * tpq, clip_end=False).shift_time(-start)
    real_bpm = bpm or meta["bpm"]
    clip.tempos.clear()
    clip.tempos.append(Tempo(0, float(real_bpm)))
    return clip, real_bpm


def seed_bars(style: str, seed: int, bars: int, bpm: int | None) -> tuple[Score, int]:
    """`bars` bars from the fullest phrase (the 3rd: every layer playing)."""
    return rule_section(style, seed, 2 * PHRASE, bars, bpm)


def events_to_score(events: list[int], bpm: int, quantize: float, velocity: VelocityModel,
                    rng: random.Random) -> Score:
    ticks_per_sec = bpm / 60 * TPQ
    step = TPQ // 4
    track = Track("Drums", 0, True)
    for t, d, n in zip(events[0::3], events[1::3], events[2::3]):
        note = n - NOTE_OFFSET
        if note // MAX_PITCH != 128:
            continue
        pitch = note % MAX_PITCH
        tick = (t - TIME_OFFSET) / TIME_RESOLUTION * ticks_per_sec
        grid = round(tick / step) * step
        tick = round(tick + quantize * (grid - tick))
        pos16 = (grid // step) % 16
        dur = max(1, round((d - DUR_OFFSET) / TIME_RESOLUTION * ticks_per_sec))
        track.notes.append(Note(tick, min(dur, step), pitch, velocity.velocity(pitch, pos16, rng)))
    track.notes.sort(key=lambda x: (x.time, x.pitch))
    score = Score(TPQ)
    score.tempos.append(Tempo(0, float(bpm)))
    score.tracks.append(track)
    return score


def ensure_kick(score: Score, max_gap_bars: int = 2, kick: int = 36) -> int:
    """Restore four-on-the-floor kicks in long kick-less stretches.

    The fine-tuned model learned breakdowns from the synthetic data but does
    not know where it is in the phrase, so it sometimes never brings the kick
    back. A run of kick-less bars keeps only its last `max_gap_bars` bars as a
    breakdown; earlier bars get kicks on every beat. Returns kicks added.
    """
    tpq = score.ticks_per_quarter
    bar_len = 4 * tpq
    notes = score.tracks[0].notes
    if not len(notes):
        return 0
    n_bars = max(n.time for n in notes) // bar_len + 1
    has_kick = [False] * n_bars
    for n in notes:
        if n.pitch == kick:
            has_kick[min(n_bars - 1, (n.time + tpq // 8) // bar_len)] = True
    vel = [n.velocity for n in notes if n.pitch == kick] or [115]
    velocity = round(sum(vel) / len(vel))
    added = 0
    run: list[int] = []
    for b in list(range(n_bars)) + [None]:
        if b is not None and not has_kick[b]:
            run.append(b)
            continue
        for bar in run[:-max_gap_bars] if max_gap_bars else run:
            for beat in range(4):
                notes.append(Note(bar * bar_len + beat * tpq, tpq // 4, kick, velocity))
                added += 1
        run = []
    notes.sort(key=lambda x: (x.time, x.pitch))
    return added


def bar_repetition(score: Score) -> float:
    """Fraction of bars whose 16th-quantized onsets equal the previous bar's (1.0 = pure loop)."""
    step = score.ticks_per_quarter // 4
    bars: dict[int, set] = {}
    for n in score.tracks[0].notes:
        s = round(n.time / step)
        bars.setdefault(s // 16, set()).add((s % 16, n.pitch))
    keys = sorted(bars)
    same = sum(bars[a] == bars[b] for a, b in zip(keys, keys[1:]))
    return same / max(1, len(keys) - 1)


def generate(model, velocity: VelocityModel, style: str, bars: int = 16, seed_bars_n: int = 4,
             bpm: int | None = None, seed: int = 0, top_p: float = 0.95, temperature: float = 1.0,
             quantize: float = 0.5, max_kickless_bars: int | None = 2,
             lock: tuple[str, ...] = ()) -> tuple[Score, dict]:
    """One techno drum track: rule-based seed bars continued by the model.

    With `lock` (e.g. ("kick",)), "structure mode": those parts come from the
    rule-based arrangement for the whole length (so breakdowns land on phrase
    boundaries) and the model plays everything else around them.
    """
    if not 1 <= seed_bars_n < bars:
        raise ValueError("need 1 <= seed bars < bars")
    unknown = set(lock) - set(LOCKABLE)
    if unknown:
        raise ValueError(f"cannot lock {sorted(unknown)}; choose from {sorted(LOCKABLE)}")
    rng = random.Random(seed)
    controls = None
    locked = tuple(p for name in lock for p in LOCKABLE[name])
    if locked:
        if bars > 4 * PHRASE:
            raise ValueError(f"structure mode supports up to {4 * PHRASE} bars")
        start_bar = 2 * PHRASE if bars <= 2 * PHRASE else 4 * PHRASE - bars
        section, bpm = rule_section(style, seed, start_bar, bars, bpm)
        all_events, _ = score_to_events(section)
        seed_end = TIME_OFFSET + round(seed_bars_n * 4 * 60 / bpm * TIME_RESOLUTION)
        triples = [all_events[i:i + 3] for i in range(0, len(all_events), 3)]
        events = [t for tr in triples if tr[0] < seed_end for t in tr]
        controls = [t for tr in triples if (tr[2] - NOTE_OFFSET) % MAX_PITCH in locked for t in tr]
    else:
        prompt, bpm = seed_bars(style, seed, seed_bars_n, bpm)
        events, _ = score_to_events(prompt)
    sec_per_bar = 4 * 60 / bpm
    t0 = time.time()
    cfg = SamplingConfig(top_p=top_p, temperature=temperature, exclude_pitches=locked)
    result = continue_events(model, events, seed_bars_n * sec_per_bar, bars * sec_per_bar, cfg,
                             seed=seed, controls=controls)
    score = events_to_score(result, bpm, quantize, velocity, rng)
    use_guard = max_kickless_bars is not None and "kick" not in lock
    kicks_added = ensure_kick(score, max_kickless_bars) if use_guard else 0
    info = {"style": style, "bpm": bpm, "bars": bars, "seed": seed, "lock": list(lock),
            "hits": len(score.tracks[0].notes), "bar_repetition": round(bar_repetition(score), 3),
            "kicks_added": kicks_added, "seconds": round(time.time() - t0, 1)}
    return score, info


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--style", choices=list(STYLES), default="hard_groove")
    p.add_argument("--bpm", type=int, default=None, help="default: chosen by the style")
    p.add_argument("--bars", type=int, default=16, help="total length, including the seed bars")
    p.add_argument("--seed-bars", type=int, default=4)
    p.add_argument("--model", default=DEFAULT_MODEL, help="HF id or fine-tuned folder")
    p.add_argument("--num", type=int, default=1)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--quantize", type=float, default=0.5, help="0 = keep model timing, 1 = hard 16th grid")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--velocity-stats", default=str(DEFAULT_STATS))
    p.add_argument("--out-dir", default="generated/techno")
    p.add_argument("--device", default="cpu")
    p.add_argument("--lock", default="", help="structure mode: comma-separated parts kept from the rule-based "
                   f"arrangement, played around by the model ({', '.join(LOCKABLE)}), e.g. --lock kick")
    p.add_argument("--ableton", action="store_true", help="also send each result to the open Live set")
    p.add_argument("--ableton-dry-run", action="store_true", help="print the Live commands instead")
    p.add_argument("--drum-kit", default="", help="load the first Drum Rack kit whose name contains this")
    args = p.parse_args()

    model = load_model(args.model, args.device)
    velocity = VelocityModel.load(args.velocity_stats)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for i in range(args.num):
        score, info = generate(model, velocity, args.style, args.bars, args.seed_bars, args.bpm,
                               args.seed + i, args.top_p, args.temperature, args.quantize,
                               lock=tuple(x for x in args.lock.split(",") if x))
        name = out / f"{args.style}_{info['bpm']}bpm_{info['seed']:03d}.mid"
        score.dump_midi(name)
        print(f"{name}: {info['hits']} hits, {args.bars} bars, "
              f"bar repetition {info['bar_repetition']:.2f}, {info['seconds']:.0f}s")
        if args.ableton or args.ableton_dry_run:
            from ableton.client import AbletonClient, send_midi_file
            with AbletonClient(dry_run=args.ableton_dry_run) as live:
                r = send_midi_file(live, name, track_name=f"AI {args.style} {info['bpm']}",
                                   drum_kit=args.drum_kit, set_tempo=(i == 0))
            print(f"  -> Live: track {r['track_index']}, slot {r['clip_index']}, {r['notes']} notes")


if __name__ == "__main__":
    main()
