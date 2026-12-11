"""Turning the model's next-token scores into actual tokens."""

from collections.abc import Callable

import torch
import torch.nn.functional as F

from model.transformer import GPT


def filter_logits(logits: torch.Tensor, top_k: int | None = None, top_p: float | None = None) -> torch.Tensor:
    """Set to -inf every logit outside the top-k and/or the top-p nucleus. logits: (B, V)."""
    logits = logits.clone()
    if top_k is not None and top_k < logits.size(-1):
        kth_best = torch.topk(logits, top_k, dim=-1).values[:, -1:]
        logits[logits < kth_best] = float("-inf")
    if top_p is not None and top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        cumulative = F.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
        # Drop a token if the tokens *before* it already reach top_p (so the first one is always kept).
        drop_sorted = (cumulative - F.softmax(sorted_logits, dim=-1)) >= top_p
        drop = drop_sorted.scatter(-1, sorted_idx, drop_sorted)
        logits[drop] = float("-inf")
    return logits


def sample_next(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """logits: (B, V) -> one sampled token id per row, shape (B, 1). temperature 0 = greedy."""
    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)
    logits = filter_logits(logits / temperature, top_k, top_p)
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator)


@torch.no_grad()
def generate(
    model: GPT,
    prompt: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    stop: Callable[[list[int]], bool] | None = None,
    generator: torch.Generator | None = None,
) -> list[int]:
    """Autoregressive generation for a single sequence.

    prompt: (1, T) token ids. Returns prompt + generated ids as a list.
    `stop(ids)` is called after every new token; generation ends when it returns True.
    """
    model.eval()
    idx = prompt
    for _ in range(max_new_tokens):
        context = idx[:, -model.config.block_size:]  # the model only sees its last block_size tokens
        logits, _ = model(context)
        next_id = sample_next(logits[:, -1, :], temperature, top_k, top_p, generator)
        idx = torch.cat([idx, next_id], dim=1)
        if stop is not None and stop(idx[0].tolist()):
            break
    return idx[0].tolist()
