"""Key and scale detection from notes (Krumhansl-Schmuckler, no ML).

Notes are dicts in beats, the format the Remote Script and the .als parser
return: {"pitch", "start", "duration", "velocity", "mute"}.

The classic algorithm correlates the pitch-class histogram (weighted by
duration) with the 24 rotated Krumhansl-Kessler major/minor profiles. Techno
basslines and riffs are often modal, so for minor keys we then pick between
aeolian (natural minor), dorian and phrygian by looking at the degrees that
tell them apart (2 vs b2, 6 vs b6).
"""

from dataclasses import dataclass, field

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Krumhansl & Kessler (1982) probe-tone profiles, tonic first.
MAJOR_PROFILE = (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88)
MINOR_PROFILE = (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17)


@dataclass
class KeyEstimate:
    tonic: int                  # pitch class, 0 = C
    mode: str                   # "major" or "minor"
    scale: str                  # "major", "minor" (aeolian), "dorian" or "phrygian"
    confidence: float           # correlation of the best key, -1..1
    margin: float               # best minus second-best correlation
    ranking: list = field(default_factory=list)  # [(name, correlation)] top 5

    @property
    def name(self) -> str:
        return f"{NOTE_NAMES[self.tonic]} {self.scale}"

    def as_dict(self) -> dict:
        return {"key": self.name, "tonic": NOTE_NAMES[self.tonic], "mode": self.mode, "scale": self.scale,
                "confidence": round(self.confidence, 3), "margin": round(self.margin, 3),
                "ranking": [(n, round(c, 3)) for n, c in self.ranking]}


def pitch_class_histogram(notes, drums: bool = False) -> list[float]:
    """Duration-weighted pitch-class histogram (muted notes ignored).

    Very short notes count as at least a 16th, so staccato riffs still weigh.
    """
    hist = [0.0] * 12
    for n in notes:
        if n.get("mute") or drums:
            continue
        hist[int(n["pitch"]) % 12] += max(float(n["duration"]), 0.25)
    return hist


def _corr(x, y) -> float:
    mx, my = sum(x) / len(x), sum(y) / len(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sx = sum((a - mx) ** 2 for a in x) ** 0.5
    sy = sum((b - my) ** 2 for b in y) ** 0.5
    return sxy / (sx * sy) if sx and sy else 0.0


def _rotate(profile, tonic):
    return [profile[(pc - tonic) % 12] for pc in range(12)]


def detect_key(notes=None, histogram=None) -> KeyEstimate | None:
    """Best key for the notes (or a ready histogram). None if there is no pitched material."""
    hist = list(histogram) if histogram is not None else pitch_class_histogram(notes or [])
    if sum(hist) <= 0 or sum(1 for h in hist if h > 0) < 2:
        return None
    scores = []
    for tonic in range(12):
        scores.append((_corr(hist, _rotate(MAJOR_PROFILE, tonic)), tonic, "major"))
        scores.append((_corr(hist, _rotate(MINOR_PROFILE, tonic)), tonic, "minor"))
    scores.sort(reverse=True)
    best, second = scores[0], scores[1]
    corr, tonic, mode = best
    scale = mode if mode == "major" else minor_flavour(hist, tonic)
    ranking = [(f"{NOTE_NAMES[t]} {m}", c) for c, t, m in scores[:5]]
    return KeyEstimate(tonic, mode, scale, corr, corr - second[0], ranking)


def minor_flavour(hist, tonic: int) -> str:
    """Aeolian, dorian or phrygian, from the 2nd and 6th degrees actually used."""
    h = lambda interval: hist[(tonic + interval) % 12]  # noqa: E731
    if h(1) > h(2) and h(1) > 0:
        return "phrygian"
    if h(9) > h(8) and h(9) > 0:
        return "dorian"
    return "minor"


def detect_key_tracks(tracks: dict[str, list]) -> KeyEstimate | None:
    """Key of several parts together (e.g. bass + chords), each part normalized
    so a busy hi-hat-like riff does not outweigh a long pad."""
    total = [0.0] * 12
    for notes in tracks.values():
        h = pitch_class_histogram(notes)
        s = sum(h)
        if s:
            total = [a + b / s for a, b in zip(total, h)]
    return detect_key(histogram=total)
