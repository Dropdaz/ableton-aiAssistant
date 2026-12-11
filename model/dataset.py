"""Token stream for next-token training.

All pieces of a split are concatenated into one long 1-D tensor:

    BOS piece_1 EOS BOS piece_2 EOS ...

Training samples are windows of `block_size + 1` tokens cut at random
positions. From a window w:
    x = w[:-1]   (what the model sees)
    y = w[1:]    (what it must predict: the same tokens shifted by one)
so every position in the window is one next-token prediction exercise.
"""

from pathlib import Path

import numpy as np
import torch

# Special token ids in the MidiTok vocabulary (see data/processed/tokenizer.json).
PAD_ID, BOS_ID, EOS_ID = 0, 1, 2


class TokenStream:
    def __init__(self, npz_path: str | Path):
        data = np.load(npz_path)
        ids, offsets = data["ids"].astype(np.int64), data["offsets"]
        pieces = []
        for start, end in zip(offsets[:-1], offsets[1:]):
            pieces.append(np.concatenate(([BOS_ID], ids[start:end], [EOS_ID])))
        self.tokens = torch.from_numpy(np.concatenate(pieces))
        self.n_pieces = len(pieces)

    def __len__(self) -> int:
        return len(self.tokens)

    def random_batch(
        self, batch_size: int, block_size: int, generator: torch.Generator | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`batch_size` windows at random positions -> (x, y), each (batch_size, block_size)."""
        starts = torch.randint(0, len(self.tokens) - block_size - 1, (batch_size,), generator=generator)
        windows = torch.stack([self.tokens[s : s + block_size + 1] for s in starts.tolist()])
        return windows[:, :-1], windows[:, 1:]

    def eval_batches(self, batch_size: int, block_size: int):
        """Fixed, non-overlapping windows covering the whole stream, for a comparable validation loss."""
        n_windows = (len(self.tokens) - 1) // block_size
        for first in range(0, n_windows, batch_size):
            idx = range(first, min(first + batch_size, n_windows))
            windows = torch.stack([self.tokens[i * block_size : i * block_size + block_size + 1] for i in idx])
            yield windows[:, :-1], windows[:, 1:]
