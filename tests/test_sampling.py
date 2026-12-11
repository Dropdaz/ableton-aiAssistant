import math

import torch

from model.sampling import filter_logits, generate, sample_next
from model.transformer import GPT, GPTConfig


def probs_to_logits(probs: list[float]) -> torch.Tensor:
    return torch.tensor([[math.log(p) for p in probs]])


def kept(logits: torch.Tensor) -> list[int]:
    return torch.isfinite(logits[0]).nonzero().flatten().tolist()


def test_top_k_keeps_the_k_best():
    logits = probs_to_logits([0.1, 0.4, 0.2, 0.3])
    assert kept(filter_logits(logits, top_k=2)) == [1, 3]


def test_top_p_keeps_the_smallest_nucleus_reaching_p():
    logits = probs_to_logits([0.1, 0.4, 0.2, 0.3])
    assert kept(filter_logits(logits, top_p=0.6)) == [1, 3]        # 0.4 + 0.3 >= 0.6
    assert kept(filter_logits(logits, top_p=0.3)) == [1]           # the best token alone
    assert kept(filter_logits(logits, top_p=0.95)) == [0, 1, 2, 3]


def test_temperature_zero_is_greedy():
    logits = probs_to_logits([0.1, 0.4, 0.2, 0.3])
    assert sample_next(logits, temperature=0).item() == 1


def test_generate_stops_and_respects_context():
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=20, block_size=8, n_layer=1, n_head=2, n_embd=16, dropout=0.0))
    ids = generate(model, torch.tensor([[1]]), max_new_tokens=30)   # longer than block_size
    assert len(ids) == 31
    ids = generate(model, torch.tensor([[1]]), max_new_tokens=30, stop=lambda s: len(s) >= 5)
    assert len(ids) == 5
