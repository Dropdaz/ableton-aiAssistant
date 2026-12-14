import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
from techno_pad import pad  # noqa: E402
from techno_stab import STAB_RANGE, stab  # noqa: E402


@pytest.mark.parametrize("style", ["hypnotic", "hard_groove", "industrial", "experimental"])
def test_stab_rests_then_plays_in_range(style):
    pads = pad(style, "F", 32, 130, seed=4)
    s = stab(style, "F", pads, 32, 130, seed=4)
    notes = s.tracks[0].notes
    bar = 4 * s.ticks_per_quarter
    assert notes and min(n.time for n in notes) >= 8 * bar and max(n.time for n in notes) < 32 * bar
    assert all(36 <= n.pitch <= STAB_RANGE[1] + 12 for n in notes)


def test_hypnotic_stabs_are_the_pads_chords():
    pads = pad("hypnotic", "F", 32, 130, seed=4)          # F minor chords; the third phrase on Db
    s = stab("hypnotic", "F", pads, 32, 130, seed=4)
    bar = 4 * s.ticks_per_quarter
    third = {n.pitch % 12 for n in s.tracks[0].notes if 16 * bar <= n.time < 24 * bar}
    first = {n.pitch % 12 for n in s.tracks[0].notes if 8 * bar <= n.time < 16 * bar}
    assert 1 in third and 1 not in first                  # Db only under the Db chord
    assert first <= {5, 8, 0, 7}                          # F minor (add9: G)
