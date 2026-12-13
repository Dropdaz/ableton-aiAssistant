import random

import pytest
import torch
from anticipation.config import MAX_PITCH
from anticipation.vocab import DUR_OFFSET, NOTE_OFFSET, REST, TIME_OFFSET, VOCAB_SIZE
from symusic import Note, Score, Tempo, Track
from transformers import GPT2Config, GPT2LMHeadModel

from amt_dataset import score_to_events
from generate_techno import bar_repetition, events_to_score
from model.amt import SamplingConfig, _candidates, continue_events
from model.velocity import VelocityModel

DRUM = NOTE_OFFSET + 128 * MAX_PITCH


@pytest.fixture(scope="module")
def tiny_model():
    torch.manual_seed(0)
    cfg = GPT2Config(vocab_size=VOCAB_SIZE, n_positions=1024, n_embd=32, n_layer=1, n_head=2)
    return GPT2LMHeadModel(cfg).eval()


def drum_score(bpm=120, bars=2):
    tr = Track("d", 0, True)
    for beat in range(4 * bars):
        tr.notes.append(Note(beat * 480, 60, 36, 120))
        tr.notes.append(Note(beat * 480 + 240, 60, 42, 70))
    s = Score(480)
    s.tempos.append(Tempo(0, float(bpm)))
    s.tracks.append(tr)
    return s


def test_score_to_events_uses_seconds_and_drum_instrument():
    events, samples = score_to_events(drum_score(bpm=120))
    assert events[0] == TIME_OFFSET + 0 and events[2] == DRUM + 36
    # The first hat is half a beat in: 0.25 s at 120 BPM = 25 steps of 10 ms.
    assert events[3] == TIME_OFFSET + 25 and events[5] == DRUM + 42
    assert (42, 2, 70) in samples                       # hat on the 3rd 16th


def test_candidates_cover_only_the_slot():
    cfg = SamplingConfig()
    assert int(_candidates(0, 50, cfg)[0]) == TIME_OFFSET + 50
    assert int(_candidates(1, 0, cfg)[0]) == DUR_OFFSET
    notes = _candidates(2, 0, cfg)
    assert int(notes[0]) == DRUM and int(notes[-1]) == REST and len(notes) == MAX_PITCH + 1
    bass = _candidates(2, 0, SamplingConfig(instrument=38, allowed_pitches=(36, 43)))
    assert [int(t) for t in bass] == [NOTE_OFFSET + 38 * MAX_PITCH + 36, NOTE_OFFSET + 38 * MAX_PITCH + 43, REST]


def test_continuation_keeps_prompt_and_stays_in_range(tiny_model):
    events, _ = score_to_events(drum_score())
    out = continue_events(tiny_model, events, 2.0, 3.0, SamplingConfig(max_events=200), seed=0)
    times = out[0::3]
    assert out[:len(events) // 2] == events[:len(events) // 2]                      # prompt kept
    assert times == sorted(times)
    assert all(TIME_OFFSET <= t < TIME_OFFSET + 300 for t in times)
    assert all(DRUM <= n < DRUM + MAX_PITCH for n in out[2::3])                  # drums only, no REST


def test_continuation_is_reproducible(tiny_model):
    events, _ = score_to_events(drum_score())
    a = continue_events(tiny_model, events, 2.0, 2.5, SamplingConfig(max_events=50), seed=3)
    b = continue_events(tiny_model, events, 2.0, 2.5, SamplingConfig(max_events=50), seed=3)
    assert a == b


def test_events_to_score_round_trip_and_repetition():
    vm = VelocityModel({"36:0": {"mean": 120, "std": 0, "n": 10}})
    events, _ = score_to_events(drum_score(bpm=130, bars=4))
    score = events_to_score(events, 130, quantize=1.0, velocity=vm, rng=random.Random(0))
    starts = [n.time for n in score.tracks[0].notes if n.pitch == 36]
    assert starts == [i * 480 for i in range(16)]
    assert all(n.velocity == 120 for n in score.tracks[0].notes if n.pitch == 36 and n.time % 1920 == 0)
    assert bar_repetition(score) == 1.0


def test_ensure_kick_keeps_short_breakdowns_only():
    from generate_techno import ensure_kick
    tr = Track("d", 0, True)
    for bar in range(8):
        if bar not in (2, 3, 4, 5):                      # 4 kick-less bars
            tr.notes.extend(Note(bar * 1920 + b * 480, 120, 36, 110) for b in range(4))
        tr.notes.append(Note(bar * 1920 + 240, 60, 42, 70))
    s = Score(480)
    s.tracks.append(tr)
    assert ensure_kick(s, max_gap_bars=2) == 8               # bars 2-3 refilled, 4-5 stay a breakdown
    kick_bars = {n.time // 1920 for n in s.tracks[0].notes if n.pitch == 36}
    assert kick_bars == {0, 1, 2, 3, 6, 7}


def test_controls_are_kept_and_excluded_pitch_not_generated(tiny_model):
    events, _ = score_to_events(drum_score(bars=4))              # kicks every beat, 120 BPM = 0.5 s
    prompt = [t for i in range(0, len(events), 3) for t in events[i:i + 3] if events[i] < TIME_OFFSET + 200]
    kicks = [t for i in range(0, len(events), 3) for t in events[i:i + 3]
             if events[i + 2] == DRUM + 36 and events[i] > TIME_OFFSET + 200]
    out = continue_events(tiny_model, prompt, 2.0, 7.9, SamplingConfig(max_events=300, exclude_pitches=(36,)),
                          seed=0, controls=kicks)
    out_kicks = [out[i] for i in range(0, len(out), 3) if out[i + 2] == DRUM + 36 and out[i] > TIME_OFFSET + 200]
    assert out_kicks == kicks[0::3]                               # exactly the given kicks, none invented
    assert out[0::3] == sorted(out[0::3])


def test_structure_mode_keeps_rule_kicks(tiny_model):
    from generate_techno import generate
    vm = VelocityModel({})
    score, info = generate(tiny_model, vm, "industrial", bars=6, seed_bars_n=2, seed=4, quantize=1.0,
                           lock=("kick",))
    kick_bars = {n.time // 1920 for n in score.tracks[0].notes if n.pitch == 36}
    assert kick_bars and info["kicks_added"] == 0 and info["lock"] == ["kick"]
    with pytest.raises(ValueError):
        generate(tiny_model, vm, "industrial", bars=6, lock=("bass",))


def test_continue_loop_vary_and_continue(tiny_model):
    from continue_clip import continue_loop, notes_to_score
    notes = [{"pitch": 36, "start": b, "duration": 0.25, "velocity": 110} for b in range(4)] + \
            [{"pitch": 42, "start": b + 0.5, "duration": 0.25, "velocity": 70} for b in range(4)]
    loop = notes_to_score(notes, 128)
    vm = VelocityModel({})
    var = continue_loop(tiny_model, vm, loop, 4.0, "vary", bars=8, context_bars=2, lock_kick=True, seed=0,
                        quantize=1.0)
    kicks = sorted(n.time for n in var.tracks[0].notes if n.pitch == 36)
    assert kicks == [0, 480, 960, 1440]                             # the loop's kick, kept
    assert max(n.time for n in var.tracks[0].notes) < 4 * 480
    cont = continue_loop(tiny_model, vm, loop, 4.0, "continue", bars=2, context_bars=1, seed=1)
    assert all(n.time < 8 * 480 for n in cont.tracks[0].notes)
