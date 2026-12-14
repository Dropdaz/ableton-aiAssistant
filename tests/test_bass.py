import pytest
import torch
from anticipation.vocab import VOCAB_SIZE
from symusic import Note, Score, Tempo, Track
from transformers import GPT2Config, GPT2LMHeadModel

from generate_bass import generate_bass
from techno_bass import BASS_PROGRAM, BASS_RANGE, bassline, parse_key, scale_pitches


def test_parse_key_and_scale():
    assert parse_key("A") == 9 and parse_key("f#") == 6 and parse_key("Bb") == 10
    with pytest.raises(ValueError):
        parse_key("H")
    a_minor = scale_pitches(9, "minor")
    assert 33 in a_minor and 34 not in a_minor and all(BASS_RANGE[0] <= p <= BASS_RANGE[1] for p in a_minor)


@pytest.mark.parametrize("style", ["hypnotic", "hard_groove", "industrial", "experimental"])
def test_rule_bassline_in_key_and_range(style):
    score = bassline(style, "F", bars=4, bpm=130, seed=2)
    tr = score.tracks[0]
    assert tr.program == BASS_PROGRAM and not tr.is_drum and len(tr.notes) >= 8
    assert all(BASS_RANGE[0] <= n.pitch <= BASS_RANGE[1] + 12 for n in tr.notes)
    assert max(n.time for n in tr.notes) < 4 * 4 * 480


def test_generate_bass_is_monophonic_and_in_scale():
    torch.manual_seed(0)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=VOCAB_SIZE, n_embd=32, n_layer=1, n_head=2)).eval()
    drums = Score(480)
    drums.tempos.append(Tempo(0, 130.0))
    tr = Track("d", 0, True)
    tr.notes.extend(Note(b * 480, 120, 36, 110) for b in range(16))
    drums.tracks.append(tr)
    track, info = generate_bass(model, drums, "industrial", "E", seed_bars=1, seed=0)
    allowed = set(scale_pitches(parse_key("E"), "phrygian"))
    seed_end = 4 * 480
    gen = [n for n in track.notes if n.time >= seed_end]
    assert gen and all(n.pitch in allowed for n in gen)
    times = [n.time for n in gen]
    assert len(times) == len(set(times))                       # one note at a time
    assert info["bars"] == 4
