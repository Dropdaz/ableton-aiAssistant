"""Compare models on techno generation with simple objective metrics.

For each style and seed: 4 rule-based seed bars, the model generates the rest
(unquantized), and only the generated bars are measured:

  hits/bar         density (compare with the seed bars)
  on_grid          share of hits within 20 ms of a 16th-note position
  kick_4x4         share of beats with a kick within 30 ms (four-on-the-floor)
  bar_repetition   share of bars identical to the previous one (1.0 = pure loop)
  distinct_bars    distinct bar patterns / generated bars (variation)

Usage:
    python evaluate_techno.py --models stanford-crfm/music-small-800k checkpoints/amt-techno --seeds 3
"""

import argparse
import json
import random
import statistics
import time
from pathlib import Path

from generate_techno import events_to_score, seed_bars  # also puts data/ on sys.path
from amt_dataset import score_to_events
from model.amt import SamplingConfig, continue_events, load_model
from model.velocity import VelocityModel
from techno_patterns import STYLES

KICK = 36


def measure(score, bpm: int, from_bar: int) -> dict:
    tpq = score.ticks_per_quarter
    sec_per_tick = 60 / bpm / tpq
    step = tpq // 4
    notes = [n for n in score.tracks[0].notes if n.time >= from_bar * 4 * tpq]
    if not notes:
        return {"hits_per_bar": 0, "on_grid": 0, "kick_4x4": 0, "bar_repetition": 0, "distinct_bars": 0}
    last_bar = max(n.time for n in notes) // (4 * tpq)
    n_bars = max(1, last_bar - from_bar + 1)
    on_grid = sum(abs(n.time - round(n.time / step) * step) * sec_per_tick <= 0.020 for n in notes) / len(notes)
    kicks = [n.time for n in notes if n.pitch == KICK]
    beats = range(from_bar * 4, (last_bar + 1) * 4)
    kick_ok = sum(any(abs(k - b * tpq) * sec_per_tick <= 0.030 for k in kicks) for b in beats) / len(beats)
    bars = {}
    for n in notes:
        s = round(n.time / step)
        bars.setdefault(s // 16, set()).add((s % 16, n.pitch))
    return {"hits_per_bar": len(notes) / n_bars, "on_grid": on_grid, "kick_4x4": kick_ok,
            "bar_repetition": _repetition(bars),
            "distinct_bars": len({frozenset(v) for v in bars.values()}) / n_bars}


def _repetition(bars: dict) -> float:
    keys = sorted(bars)
    return sum(bars[a] == bars[b] for a, b in zip(keys, keys[1:])) / max(1, len(keys) - 1)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--bars", type=int, default=12)
    p.add_argument("--seed-bars", type=int, default=4)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--out", default="generated/eval")
    args = p.parse_args()

    velocity = VelocityModel.load()
    results = {}
    for model_name in args.models:
        model = load_model(model_name)
        tag = Path(model_name).name
        for style in STYLES:
            rows = []
            for seed in range(args.seeds):
                prompt, bpm = seed_bars(style, 10_000 + seed, args.seed_bars, None)
                events, _ = score_to_events(prompt)
                spb = 4 * 60 / bpm
                t0 = time.time()
                out = continue_events(model, events, args.seed_bars * spb, args.bars * spb,
                                      SamplingConfig(top_p=args.top_p), seed=seed)
                score = events_to_score(out, bpm, 0.0, velocity, random.Random(seed))
                path = Path(args.out) / tag / f"{style}_{seed}.mid"
                path.parent.mkdir(parents=True, exist_ok=True)
                score.dump_midi(path)
                m = measure(score, bpm, args.seed_bars)
                seed_end = args.seed_bars * 4 * score.ticks_per_quarter
                m["seed_hits_per_bar"] = sum(n.time < seed_end for n in score.tracks[0].notes) / args.seed_bars
                m["seconds"] = time.time() - t0
                rows.append(m)
            agg = {k: round(statistics.mean(r[k] for r in rows), 3) for k in rows[0]}
            results[f"{tag}/{style}"] = agg
            print(f"{tag:22s} {style:12s} " + "  ".join(f"{k} {v}" for k, v in agg.items()), flush=True)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    with open(Path(args.out) / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
