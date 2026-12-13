"""Fast sampling from the pretrained Anticipatory Music Transformer (AMT).

The reference sampler in the `anticipation` package re-runs the whole context
(up to 1024 tokens) through the model for every new token. On a laptop CPU that
is ~3 minutes for 4 bars. This module produces the same kind of continuation
but keeps Hugging Face's key/value cache between tokens, so each new token
costs one position instead of a thousand.

How the reference sampler sees the context, and how we keep it cache friendly:
- The model reads at most 1017 history tokens (339 events of 3 tokens:
  time, duration, note), preceded by a mode token (AUTOREGRESS here).
- Times in that window are made relative to the earliest event in it.
  The reference sampler slides the window by one event per step, which
  changes every time token and so invalidates any cache. We instead keep the
  window fixed until it is full, then jump it forward by half and rebuild the
  cache once. Between jumps the offset is constant and the cache stays valid.

Anticipated controls are supported for "structure mode": fixed parts (say,
the kick) are revealed to the model 5 s ahead and it plays around them.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from anticipation import ops
from anticipation.config import DELTA, MAX_PITCH, TIME_RESOLUTION
from anticipation.vocab import (ANTICIPATE, ATIME_OFFSET, AUTOREGRESS, CONTROL_OFFSET, DUR_OFFSET, MAX_DUR,
                                MAX_TIME, NOTE_OFFSET, REST, TIME_OFFSET)

DRUM_INSTR = 128
MAX_HISTORY = 1017          # tokens of history the model sees (339 events)
KEEP_AFTER_JUMP = 510       # tokens kept when the window jumps forward (170 events)


@dataclass
class SamplingConfig:
    top_p: float = 0.95
    temperature: float = 1.0
    drums_only: bool = True       # forbid notes of any instrument other than drums
    max_events: int = 4000        # hard stop, in case the model never reaches end_time
    exclude_pitches: tuple = ()   # drum pitches the model may not play (e.g. given as controls)


def _candidates(slot: int, min_rel_time: int, drums_only: bool, exclude: tuple = ()) -> torch.Tensor:
    """Token ids valid for this slot of the (time, duration, note) triple.

    Only these rows of the output layer are computed: the full vocabulary has
    55k entries, but a slot never needs more than 10k of them.
    """
    if slot == 0:
        return torch.arange(TIME_OFFSET + max(min_rel_time, 0), TIME_OFFSET + MAX_TIME)
    if slot == 1:
        return torch.arange(DUR_OFFSET, DUR_OFFSET + MAX_DUR)
    if drums_only:
        lo = NOTE_OFFSET + DRUM_INSTR * MAX_PITCH
        notes = torch.tensor([lo + p for p in range(MAX_PITCH) if p not in exclude])
    else:
        notes = torch.arange(NOTE_OFFSET, REST)
    return torch.cat([notes, torch.tensor([REST])])


def _sample(logits: torch.Tensor, cfg: SamplingConfig, generator) -> int:
    logits = logits / max(cfg.temperature, 1e-5)
    if cfg.top_p < 1.0:
        sorted_logits, idx = torch.sort(logits, descending=True)
        cum = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        remove = cum > cfg.top_p
        remove[1:] = remove[:-1].clone()
        remove[0] = False
        logits = logits.clone()
        logits[idx[remove]] = -float("inf")
    probs = F.softmax(logits, dim=-1)
    return int(torch.multinomial(probs, 1, generator=generator))


def _cache(out):
    cache = getattr(out, "cache", None)
    return cache if cache is not None else out.past_key_values


class _Window:
    """The model's view of the sequence: a relativized slice plus its KV cache."""

    def __init__(self, model, tokens: list[int], flag: int = AUTOREGRESS):
        self.model = model
        self.flag = flag
        self.head = model.get_output_embeddings().weight      # (vocab, d), tied to the input embeddings
        self.rebuild(tokens)

    def _run(self, ids: list[int], cache=None) -> None:
        x = torch.tensor([ids], device=self.model.device)
        out = self.model.transformer(x, cache=cache, use_cache=True)
        self.past = _cache(out)
        self.hidden = out.last_hidden_state[0, -1]

    def rebuild(self, tokens: list[int]) -> None:
        start = max(0, len(tokens) - KEEP_AFTER_JUMP) if len(tokens) > MAX_HISTORY else 0
        start -= start % 3
        history = tokens[start:]
        self.offset = ops.min_time(history, seconds=False) if history else 0
        rel = [t - self.offset if i % 3 == 0 else t for i, t in enumerate(history)]
        self._run([self.flag] + rel)
        self.length = len(history)

    def logits(self, candidates: torch.Tensor) -> torch.Tensor:
        return (self.head[candidates.to(self.head.device)] @ self.hidden).float()

    def push(self, token_rel: int) -> None:
        self._run([token_rel], self.past)
        self.length += 1


@torch.no_grad()
def continue_events(model, events: list[int], start_time: float, end_time: float,
                    cfg: SamplingConfig | None = None, seed: int | None = None,
                    controls: list[int] | None = None) -> list[int]:
    """Continue `events` (AMT event tokens) from `start_time` to `end_time` seconds.

    Events after `start_time` in the input are dropped. `controls` are events
    (same encoding) the result must contain, e.g. a fixed kick part: they are
    shown to the model DELTA (5 s) ahead of time, as in AMT's anticipation
    training, and the model writes the rest around them. Returns all events
    (prompt + generated + controls) up to `end_time`, without REST tokens.
    """
    cfg = cfg or SamplingConfig()
    generator = torch.Generator().manual_seed(seed) if seed is not None else None
    start = int(TIME_RESOLUTION * start_time)
    end = int(TIME_RESOLUTION * end_time)
    delta = DELTA * TIME_RESOLUTION

    prompt = ops.pad(ops.clip(events, 0, start, clip_duration=False, seconds=False), start)
    future = ops.clip(controls or [], start + 1, end - 1, clip_duration=False, seconds=False)
    pending = [CONTROL_OFFSET + t for t in future]          # event tokens -> control tokens
    tokens, pending = ops.anticipate(prompt, pending)
    current = ops.max_time(prompt, seconds=False)
    window = _Window(model, tokens, ANTICIPATE if future else AUTOREGRESS)

    def next_control_time():
        return pending[0] - ATIME_OFFSET if pending else float("inf")

    for _ in range(cfg.max_events):
        while current >= next_control_time() - delta:       # reveal controls DELTA ahead
            if window.length + 3 > MAX_HISTORY:
                window.rebuild(tokens)
            triple, pending = pending[:3], pending[3:]
            for i, tok in enumerate(triple):
                window.push(tok - window.offset if i == 0 else tok)
            tokens.extend(triple)
        if window.length + 3 > MAX_HISTORY:
            window.rebuild(tokens)
        triple = []
        for slot in range(3):
            min_rel = max(start, current) - window.offset
            cand = _candidates(slot, min_rel, cfg.drums_only, cfg.exclude_pitches)
            tok = int(cand[_sample(window.logits(cand), cfg, generator)])
            triple.append(tok)
            window.push(tok)
        new_time = triple[0] + window.offset - TIME_OFFSET
        if new_time >= end:
            break
        triple[0] += window.offset
        tokens.extend(triple)
        current = new_time

    generated, _ = ops.split(tokens)
    return ops.sort(ops.unpad(generated) + future)


def load_model(name_or_path: str = "stanford-crfm/music-small-800k", device: str = "cpu"):
    from transformers import AutoModelForCausalLM
    from transformers.utils import logging
    logging.set_verbosity_error()        # the harmless "token_out_embeddings" load report
    logging.disable_progress_bar()
    model = AutoModelForCausalLM.from_pretrained(name_or_path)
    if device == "cpu":
        model = model.float()            # checkpoints may be stored in fp16, which is slow on CPU
    model = model.to(device)
    model.eval()
    return model
