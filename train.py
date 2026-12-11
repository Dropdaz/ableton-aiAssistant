"""Train the drum Transformer with next-token prediction.

Examples:
    # Sanity check: overfit one fixed batch (the loss must go close to 0)
    python train.py --preset tiny --overfit-batch --max-iters 300 --lr 1e-3 --warmup-iters 0 --dropout 0

    # Short real run on CPU
    python train.py --preset tiny --max-iters 500 --out-dir checkpoints/tiny

    # Real run on Colab (resumes automatically if out-dir has a checkpoint)
    python train.py --preset small --out-dir /content/drive/MyDrive/music-ai/checkpoints/small

Every run writes to --out-dir:
    ckpt.pt    latest full state (model + optimizer + step), used to resume
    best.pt    model with the lowest validation loss so far
    log.csv    step, lr, train loss, validation loss
"""

import argparse
import csv
import math
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import torch

from model.dataset import TokenStream
from model.transformer import GPT, GPTConfig

PRESETS = {
    "tiny": dict(n_layer=2, n_head=4, n_embd=128, block_size=256),     # ~0.5M params, debugging
    "small": dict(n_layer=6, n_head=6, n_embd=384, block_size=512),    # ~11M params
    "default": dict(n_layer=8, n_head=8, n_embd=512, block_size=512),  # ~26M params
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", choices=PRESETS, default="tiny")
    p.add_argument("--data-dir", default="data/processed")
    p.add_argument("--out-dir", default="checkpoints/run")
    p.add_argument("--max-iters", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4, help="peak learning rate")
    p.add_argument("--min-lr", type=float, default=3e-5, help="learning rate at the end of the decay")
    p.add_argument("--warmup-iters", type=int, default=100)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--eval-interval", type=int, default=100)
    p.add_argument("--eval-max-batches", type=int, default=50, help="cap on validation batches per eval")
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--device", default="auto", help="auto, cpu or cuda")
    p.add_argument("--overfit-batch", action="store_true", help="train on one fixed batch (sanity check)")
    return p.parse_args()


def get_lr(step: int, args: argparse.Namespace) -> float:
    """Linear warmup, then cosine decay from lr down to min_lr."""
    if step < args.warmup_iters:
        return args.lr * (step + 1) / args.warmup_iters
    progress = (step - args.warmup_iters) / max(1, args.max_iters - args.warmup_iters)
    return args.min_lr + 0.5 * (1 + math.cos(math.pi * min(progress, 1.0))) * (args.lr - args.min_lr)


def make_optimizer(model: GPT, args: argparse.Namespace) -> torch.optim.AdamW:
    # Weight decay only on matrices (linear weights, embeddings), not on biases or LayerNorm.
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    groups = [
        {"params": decay, "weight_decay": args.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.95))


@torch.no_grad()
def evaluate(model: GPT, stream: TokenStream, args, block_size: int, device, autocast) -> float:
    model.eval()
    losses = []
    for i, (x, y) in enumerate(stream.eval_batches(args.batch_size, block_size)):
        if i >= args.eval_max_batches:
            break
        with autocast:
            _, loss = model(x.to(device), y.to(device))
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def save(path: Path, **state) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)  # atomic: a cut-off session never leaves a half-written checkpoint


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          ("cpu" if args.device == "auto" else args.device))
    use_amp = device.type == "cuda"
    autocast = torch.autocast("cuda", dtype=torch.float16) if use_amp else nullcontext()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    data_dir = Path(args.data_dir)
    train_stream = TokenStream(data_dir / "train.npz")
    val_stream = TokenStream(data_dir / "validation.npz")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "ckpt.pt"

    config = GPTConfig(**PRESETS[args.preset], dropout=args.dropout)
    model = GPT(config).to(device)
    optimizer = make_optimizer(model, args)
    start_step, best_val = 0, float("inf")

    if ckpt_path.exists() and not args.overfit_batch:
        ckpt = torch.load(ckpt_path, map_location=device)
        if ckpt["config"] != asdict(config):
            raise SystemExit(f"{ckpt_path} was trained with a different model config; use another --out-dir.")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        start_step, best_val = ckpt["step"] + 1, ckpt["best_val"]
        print(f"Resumed from {ckpt_path} at step {start_step} (best val loss {best_val:.4f})")

    print(f"Device: {device}   params: {model.num_params() / 1e6:.2f}M   "
          f"train tokens: {len(train_stream):,}   val tokens: {len(val_stream):,}")

    gen = torch.Generator().manual_seed(args.seed + start_step)
    fixed_batch = train_stream.random_batch(args.batch_size, config.block_size, gen) if args.overfit_batch else None

    log_file = open(out_dir / "log.csv", "a", newline="")
    log = csv.writer(log_file)
    if start_step == 0:
        log.writerow(["step", "lr", "train_loss", "val_loss"])

    def checkpoint(step: int) -> None:
        save(ckpt_path, model=model.state_dict(), optimizer=optimizer.state_dict(),
             scaler=scaler.state_dict(), step=step, best_val=best_val,
             config=asdict(config), args=vars(args))

    model.train()
    t0 = time.time()
    for step in range(start_step, args.max_iters):
        lr = get_lr(step, args)
        for group in optimizer.param_groups:
            group["lr"] = lr

        x, y = fixed_batch if fixed_batch else train_stream.random_batch(args.batch_size, config.block_size, gen)
        x, y = x.to(device), y.to(device)
        with autocast:
            _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)  # clip the real gradients, not the scaled ones
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()

        last_step = step == args.max_iters - 1
        val_loss = None
        if not args.overfit_batch and (step % args.eval_interval == 0 or last_step):
            val_loss = evaluate(model, val_stream, args, config.block_size, device, autocast)
            if val_loss < best_val:
                best_val = val_loss
                save(out_dir / "best.pt", model=model.state_dict(), config=asdict(config),
                     step=step, val_loss=val_loss)
            checkpoint(step)
            log_file.flush()

        if step % args.log_interval == 0 or last_step or val_loss is not None:
            elapsed = time.time() - t0
            val_txt = f"   val {val_loss:.4f}" if val_loss is not None else ""
            print(f"step {step:5d}   lr {lr:.2e}   train {loss.item():.4f}{val_txt}   ({elapsed:.0f}s)")
            log.writerow([step, f"{lr:.3e}", f"{loss.item():.4f}", "" if val_loss is None else f"{val_loss:.4f}"])

    log_file.close()
    if not args.overfit_batch:
        print(f"Done. Best validation loss: {best_val:.4f}   checkpoints in {out_dir}")


if __name__ == "__main__":
    main()
