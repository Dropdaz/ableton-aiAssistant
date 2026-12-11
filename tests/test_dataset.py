import numpy as np
import torch

from model.dataset import BOS_ID, EOS_ID, TokenStream


def make_stream(tmp_path, pieces):
    ids = np.concatenate(pieces).astype(np.uint16)
    offsets = np.cumsum([0] + [len(p) for p in pieces])
    path = tmp_path / "split.npz"
    np.savez(path, ids=ids, offsets=offsets)
    return TokenStream(path)


def test_pieces_are_wrapped_in_bos_eos(tmp_path):
    stream = make_stream(tmp_path, [np.array([10, 11, 12]), np.array([20, 21])])
    assert stream.tokens.tolist() == [BOS_ID, 10, 11, 12, EOS_ID, BOS_ID, 20, 21, EOS_ID]
    assert stream.n_pieces == 2


def test_target_is_input_shifted_by_one(tmp_path):
    stream = make_stream(tmp_path, [np.arange(10, 60)])
    x, y = stream.random_batch(batch_size=4, block_size=8, generator=torch.Generator().manual_seed(0))
    assert x.shape == y.shape == (4, 8)
    assert torch.equal(x[:, 1:], y[:, :-1])


def test_eval_batches_cover_the_stream_without_overlap(tmp_path):
    stream = make_stream(tmp_path, [np.arange(10, 108)])  # 100 tokens with BOS/EOS
    xs = torch.cat([x for x, _ in stream.eval_batches(batch_size=3, block_size=10)])
    assert xs.shape == (9, 10)  # (100 - 1) // 10 windows
    assert torch.equal(xs.flatten(), stream.tokens[:90])
