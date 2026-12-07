"""Train the GPT on data made by prepare.py.

Usage:
    uv run train.py                    # default: ~10.7M parameters, 5000 steps
    uv run train.py --max_iters 200    # quick check that everything runs

Saves the best model (lowest validation loss) to out/ckpt.pt and logs losses to out/log.csv.
"""

import argparse
import csv
import math
import os
import time
from dataclasses import asdict

import torch

from model import GPT, GPTConfig
from tokenizer import CharTokenizer


def pick_device():
    if torch.backends.mps.is_available():  # Apple silicon GPU
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def get_batch(data, batch_size, block_size, device):
    """Random chunks of text. y is x shifted one token left: the 'next token' answers."""
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + 1 + block_size] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, splits, args, device):
    """Average loss over several batches, so the number isn't noisy."""
    model.eval()  # turns dropout off
    out = {}
    for name, data in splits.items():
        losses = torch.zeros(args.eval_iters)
        for k in range(args.eval_iters):
            x, y = get_batch(data, args.batch_size, args.block_size, device)
            losses[k] = model(x, y)[1].item()
        out[name] = losses.mean().item()
    model.train()
    return out


def lr_at(step, args):
    """Linear warmup, then cosine decay down to 10% of the peak learning rate."""
    if step < args.warmup_iters:
        return args.lr * (step + 1) / args.warmup_iters
    progress = (step - args.warmup_iters) / max(1, args.max_iters - args.warmup_iters)
    min_lr = args.lr * 0.1
    return min_lr + 0.5 * (args.lr - min_lr) * (1 + math.cos(math.pi * progress))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data")
    p.add_argument("--out_dir", default="out")
    # model size
    p.add_argument("--block_size", type=int, default=256)
    p.add_argument("--n_layer", type=int, default=6)
    p.add_argument("--n_head", type=int, default=6)
    p.add_argument("--n_embd", type=int, default=384)
    p.add_argument("--dropout", type=float, default=0.3)  # 0.3 beat 0.2 in v0.1.1 (see README)
    # training
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--max_iters", type=int, default=5000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--warmup_iters", type=int, default=100)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--eval_interval", type=int, default=250)
    p.add_argument("--eval_iters", type=int, default=50)
    p.add_argument("--patience", type=int, default=4, help="stop after this many evals without val improvement (0 = never)")
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device()
    os.makedirs(args.out_dir, exist_ok=True)

    train_data = torch.load(os.path.join(args.data_dir, "train.pt"))
    val_data = torch.load(os.path.join(args.data_dir, "val.pt"))
    tok = CharTokenizer.load(os.path.join(args.data_dir, "tokenizer.json"))

    cfg = GPTConfig(
        vocab_size=tok.vocab_size,
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
    )
    model = GPT(cfg).to(device)
    print(f"device: {device}, parameters: {model.num_params() / 1e6:.2f}M")

    # Weight decay only on matrices (2D+), not on biases or LayerNorm parameters.
    params = [p for p in model.parameters() if p.requires_grad]
    groups = [
        {"params": [p for p in params if p.dim() >= 2], "weight_decay": args.weight_decay},
        {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.99))

    log_path = os.path.join(args.out_dir, "log.csv")
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["iter", "train_loss", "val_loss", "lr", "seconds"])

    best_val = float("inf")
    evals_since_best = 0
    start = time.time()
    for step in range(args.max_iters + 1):
        lr = lr_at(step, args)
        for group in optimizer.param_groups:
            group["lr"] = lr

        if step % args.eval_interval == 0 or step == args.max_iters:
            losses = estimate_loss(model, {"train": train_data, "val": val_data}, args, device)
            elapsed = time.time() - start
            print(f"step {step:5d} | train {losses['train']:.4f} | val {losses['val']:.4f} | lr {lr:.2e} | {elapsed:.0f}s", flush=True)
            with open(log_path, "a", newline="") as f:
                csv.writer(f).writerow([step, f"{losses['train']:.4f}", f"{losses['val']:.4f}", f"{lr:.2e}", f"{elapsed:.0f}"])
            if losses["val"] < best_val:
                best_val = losses["val"]
                torch.save(
                    {"model": model.state_dict(), "config": asdict(cfg), "iter": step, "val_loss": best_val},
                    os.path.join(args.out_dir, "ckpt.pt"),
                )
                evals_since_best = 0
            else:
                evals_since_best += 1
                if args.patience and evals_since_best >= args.patience:
                    print(f"stopping early: val loss hasn't improved for {args.patience} evals", flush=True)
                    break
        if step == args.max_iters:
            break

        x, y = get_batch(train_data, args.batch_size, args.block_size, device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)  # stops rare huge updates
        optimizer.step()

    print(f"done. best val loss {best_val:.4f}, saved to {args.out_dir}/ckpt.pt")


if __name__ == "__main__":
    main()
