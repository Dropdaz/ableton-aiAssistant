"""Restore velocities after AMT generation (AMT's vocabulary has no velocity).

Velocity in drum grooves is mostly predictable from *what* is hit and *where*
in the bar (accented off-beat hats, ghost snares, soft shaker 16ths...). We
use per-(pitch, 16th position) mean and spread measured on the training data
by data/amt_dataset.py, and sample around the mean.
"""

import json
import random
from collections import defaultdict
from pathlib import Path

DEFAULT_STATS = Path(__file__).resolve().parent.parent / "data" / "processed" / "amt" / "velocity_stats.json"


class VelocityModel:
    def __init__(self, stats: dict[str, dict]):
        self.stats = {}
        per_pitch = defaultdict(list)
        for key, s in stats.items():
            pitch, pos = (int(x) for x in key.split(":"))
            self.stats[(pitch, pos)] = (s["mean"], s["std"])
            per_pitch[pitch].append((s["mean"], s["n"]))
        self.pitch_mean = {p: sum(m * n for m, n in v) / sum(n for _, n in v) for p, v in per_pitch.items()}

    @classmethod
    def load(cls, path: str | Path = DEFAULT_STATS) -> "VelocityModel":
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))

    def velocity(self, pitch: int, pos16: int, rng: random.Random, spread: float = 0.5) -> int:
        if (pitch, pos16) in self.stats:
            mean, std = self.stats[(pitch, pos16)]
        else:
            mean, std = self.pitch_mean.get(pitch, 90.0), 8.0
        return max(1, min(127, round(rng.gauss(mean, std * spread))))
