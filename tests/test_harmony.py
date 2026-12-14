import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data"))

from analysis.harmony import habits, progression, split_chord  # noqa: E402
from analysis.notes import chords_per_bar  # noqa: E402
from techno_bass import SCALES  # noqa: E402
from techno_pad import pad  # noqa: E402


def block(pcs, bar, low=48):
    return [{"pitch": low + pc, "start": bar * 4.0, "duration": 4.0, "velocity": 80} for pc in pcs]


def chords_set():
    # A minor: Am7 | Fmaj7 | Am7 | G  (i, bVI, i, bVII) twice, plus a bass line on A
    bars = [(9, 0, 4, 7), (5, 9, 0, 4), (9, 0, 4, 7), (7, 11, 2)] * 2
    notes = [n for b, pcs in enumerate(bars) for n in block(pcs, b)]
    bass = [{"pitch": 33, "start": b * 4.0 + s, "duration": 0.5, "velocity": 100} for b in range(8) for s in (0, 2)]
    return {"tracks": [{"name": "Keys", "clips": [{"notes": notes, "length": 32.0}]},
                       {"name": "Bass", "clips": [{"notes": bass, "length": 32.0}]}]}


def test_split_chord():
    assert split_chord("C#m7") == (1, "m7") and split_chord("F") == (5, "")


def test_habits_and_progression():
    h = habits([chords_set()])
    assert h["clips"] == 1
    assert set(h["roots"]) == {"0", "8", "10"}               # i, bVI, bVII relative to A
    assert h["moves"]["0>8"] == 2 and h["qualities"]["seventh"] > 0.5
    prog = progression(h, SCALES["minor"], phrases=6, seed=1)
    assert prog[0] == 0 and set(prog) <= {0, 5, 6}           # degrees i, VI, VII of the minor scale
    s = pad("hypnotic", "F", 32, 128, seed=1, harmony=h)
    first = sorted(n.pitch % 12 for n in s.tracks[0].notes[:4])
    assert len(first) == 4 and 3 in first                    # F minor 7th: F Ab C Eb
