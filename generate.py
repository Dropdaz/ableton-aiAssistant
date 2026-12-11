"""Generate drum patterns with a trained checkpoint and save them as .mid files.

Example:
    python generate.py --checkpoint checkpoints/tiny/best.pt --bars 8 --num-samples 4 --bpm 130

Output: generated/<name>_<i>.mid (one file per sample), ready to drag onto a Drum Rack in Ableton.
"""

import argparse
from collections import Counter
from pathlib import Path

import torch
from miditok import REMI

from data.tokenize_midi import decode
from model.dataset import BOS_ID, EOS_ID
from model.sampling import generate
from model.transformer import GPT, GPTConfig

DRUM_NAMES = {36: "kick", 37: "side stick", 38: "snare", 42: "hh closed", 44: "hh pedal",
              45: "tom", 46: "hh open", 49: "crash", 51: "ride"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--tokenizer", default="data/processed/tokenizer.json")
    p.add_argument("--out-dir", default="generated")
    p.add_argument("--name", default=None, help="file name prefix (default: checkpoint folder name)")
    p.add_argument("--num-samples", type=int, default=4)
    p.add_argument("--bars", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=2000, help="safety cap on generated tokens")
    p.add_argument("--bpm", type=float, default=130)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model = GPT(GPTConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    tokenizer = REMI(params=Path(args.tokenizer))
    bar_id = tokenizer["Bar_None"]

    def stop(ids: list[int]) -> bool:
        # Stop at EOS, or when the bar after the last requested one starts.
        return ids[-1] == EOS_ID or ids.count(bar_id) > args.bars

    name = args.name or Path(args.checkpoint).parent.name
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    generator = torch.Generator().manual_seed(args.seed)

    for i in range(args.num_samples):
        ids = generate(model, torch.tensor([[BOS_ID]]), args.max_tokens, args.temperature,
                       args.top_k, args.top_p, stop, generator)
        ids = ids[1:]                                  # drop BOS
        if ids and (ids[-1] == EOS_ID or ids[-1] == bar_id):
            ids = ids[:-1]                             # drop EOS / the extra bar's first token
        score = decode(tokenizer, ids, bpm=args.bpm)
        notes = score.tracks[0].notes if score.tracks else []
        path = out_dir / f"{name}_{i}.mid"
        score.dump_midi(path)
        counts = Counter(DRUM_NAMES.get(n.pitch, n.pitch) for n in notes)
        print(f"{path}   tokens {len(ids)}   bars {ids.count(bar_id)}   hits {len(notes)}   "
              + ", ".join(f"{k} {v}" for k, v in counts.most_common(5)))


if __name__ == "__main__":
    main()
