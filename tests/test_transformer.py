import math

import torch
import torch.nn.functional as F

from model.transformer import GPT, CausalSelfAttention, GPTConfig

TINY = GPTConfig(vocab_size=223, block_size=32, n_layer=2, n_head=4, n_embd=64, dropout=0.0)


def test_output_shapes_and_loss():
    model = GPT(TINY)
    idx = torch.randint(0, TINY.vocab_size, (3, 20))
    logits, loss = model(idx, targets=idx)
    assert logits.shape == (3, 20, TINY.vocab_size)
    assert loss.ndim == 0


def test_initial_loss_is_close_to_uniform_guess():
    """An untrained model should spread probability evenly: loss ~ ln(vocab_size)."""
    torch.manual_seed(0)
    model = GPT(TINY)
    idx = torch.randint(0, TINY.vocab_size, (8, 32))
    _, loss = model(idx, targets=torch.randint(0, TINY.vocab_size, (8, 32)))
    assert abs(loss.item() - math.log(TINY.vocab_size)) < 0.3


def test_future_tokens_do_not_change_past_predictions():
    torch.manual_seed(0)
    model = GPT(TINY).eval()
    idx = torch.randint(0, TINY.vocab_size, (1, 16))
    changed = idx.clone()
    changed[0, 10:] = (changed[0, 10:] + 1) % TINY.vocab_size  # alter positions 10..15
    logits_a, _ = model(idx)
    logits_b, _ = model(changed)
    assert torch.allclose(logits_a[:, :10], logits_b[:, :10], atol=1e-6)
    assert not torch.allclose(logits_a[:, 10:], logits_b[:, 10:])


def test_hand_written_attention_matches_pytorch():
    torch.manual_seed(0)
    attn = CausalSelfAttention(TINY).eval()
    x = torch.randn(2, 12, TINY.n_embd)
    B, T, C = x.shape
    H, D = TINY.n_head, C // TINY.n_head
    q, k, v = attn.qkv(x).split(C, dim=2)
    q, k, v = (t.view(B, T, H, D).transpose(1, 2) for t in (q, k, v))
    reference = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    reference = attn.proj(reference.transpose(1, 2).reshape(B, T, C))
    assert torch.allclose(attn(x), reference, atol=1e-5)


def test_weights_are_tied():
    model = GPT(TINY)
    assert model.lm_head.weight is model.tok_emb.weight
