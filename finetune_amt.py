"""Fine-tune the pretrained Anticipatory Music Transformer on techno + Groove data.

Reads data/processed/amt/{train,valid}.npy (from data/amt_dataset.py) and writes
a Hugging Face model folder that model/amt.py can load.

Meant for a GPU (Colab T4: fp16, ~1 h for the defaults). Runs on CPU too, but
only useful there for a smoke test (--max-steps 2).

Usage:
    python finetune_amt.py --out-dir checkpoints/amt-techno
"""

import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM


def batches(data: np.ndarray, batch_size: int, rng: np.random.Generator):
    while True:
        order = rng.permutation(len(data))
        for i in range(0, len(order) - batch_size + 1, batch_size):
            yield torch.from_numpy(data[order[i:i + batch_size]].astype(np.int64))


@torch.no_grad()
def evaluate(model, data: np.ndarray, batch_size: int, device: str, max_batches: int) -> float:
    model.eval()
    losses = []
    for i in range(0, min(len(data), batch_size * max_batches), batch_size):
        x = torch.from_numpy(data[i:i + batch_size].astype(np.int64)).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
            losses.append(model(x, labels=x).loss.item())
    model.train()
    return float(np.mean(losses))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", default="stanford-crfm/music-small-800k")
    p.add_argument("--data-dir", default="data/processed/amt")
    p.add_argument("--out-dir", default="checkpoints/amt-techno")
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--max-steps", type=int, default=0, help="override epochs (0 = use epochs)")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--eval-batches", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    data_dir = Path(args.data_dir)
    train = np.load(data_dir / "train.npy")
    valid = np.load(data_dir / "valid.npy")
    valid = valid[np.random.default_rng(1).permutation(len(valid))]   # mix sources in the eval subset
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    model = AutoModelForCausalLM.from_pretrained(args.base).to(device)
    model.train()
    steps_per_epoch = len(train) // (args.batch_size * args.grad_accum)
    total = args.max_steps or max(1, int(args.epochs * steps_per_epoch))
    print(f"device {device}, train {train.shape}, valid {valid.shape}, {total} optimizer steps")

    decay = [p_ for n, p_ in model.named_parameters() if p_.dim() >= 2]
    no_decay = [p_ for n, p_ in model.named_parameters() if p_.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=args.lr, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    scaler = torch.amp.GradScaler(enabled=device == "cuda")

    log = open(out / "log.csv", "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["step", "train_loss", "val_loss", "lr", "seconds"])
    best = evaluate(model, valid, args.batch_size, device, args.eval_batches)
    print(f"step 0: val loss {best:.4f} (pretrained model)")
    writer.writerow([0, "", f"{best:.4f}", 0, 0])
    model.save_pretrained(out)          # so a usable model exists even if training stops early
    best = float("inf")

    it = batches(train, args.batch_size, rng)
    t0 = time.time()
    running = []
    for step in range(1, total + 1):
        for _ in range(args.grad_accum):
            x = next(it).to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
                loss = model(x, labels=x).loss / args.grad_accum
            scaler.scale(loss).backward()
            running.append(loss.item() * args.grad_accum)
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        sched.step()

        if step % args.eval_every == 0 or step == total:
            val = evaluate(model, valid, args.batch_size, device, args.eval_batches)
            tr = float(np.mean(running))
            running = []
            lr = sched.get_last_lr()[0]
            print(f"step {step}/{total}: train {tr:.4f} val {val:.4f} lr {lr:.2e} {time.time() - t0:.0f}s", flush=True)
            writer.writerow([step, f"{tr:.4f}", f"{val:.4f}", f"{lr:.2e}", f"{time.time() - t0:.0f}"])
            log.flush()
            if val < best:
                best = val
                model.save_pretrained(out)
    log.close()
    print(f"best val loss {best:.4f}; model saved to {out}")


if __name__ == "__main__":
    main()
