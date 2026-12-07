"""Generate text from a trained checkpoint.

Usage:
    uv run sample.py
    uv run sample.py --prompt "ROMEO:" --tokens 300 --temperature 0.8
"""

import argparse
import os

import torch

from model import GPT, GPTConfig
from tokenizer import CharTokenizer
from train import pick_device


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="out/ckpt.pt")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--prompt", default="\n")
    p.add_argument("--tokens", type=int, default=500)
    p.add_argument("--temperature", type=float, default=0.8, help="lower = safer, higher = wilder")
    p.add_argument("--top_k", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)
    device = pick_device()
    ckpt = torch.load(args.ckpt, map_location=device)
    model = GPT(GPTConfig(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    tok = CharTokenizer.load(os.path.join(args.data_dir, "tokenizer.json"))

    unknown = set(args.prompt) - set(tok.chars)
    if unknown:
        raise SystemExit(f"Prompt has characters the model never saw: {sorted(unknown)}")

    idx = torch.tensor([tok.encode(args.prompt)], dtype=torch.long, device=device)
    out = model.generate(idx, args.tokens, temperature=args.temperature, top_k=args.top_k)
    print(tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
