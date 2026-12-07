"""Turn a text file into training data.

Usage:
    uv run prepare.py                     # downloads Tiny Shakespeare (about 1 MB)
    uv run prepare.py --input my_text.txt # or use any UTF-8 text file you like

Writes data/train.pt, data/val.pt and data/tokenizer.json.
"""

import argparse
import os
import urllib.request

import torch

from tokenizer import CharTokenizer

SHAKESPEARE_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="data/input.txt", help="UTF-8 text file to train on")
    p.add_argument("--out_dir", default="data")
    p.add_argument("--val_fraction", type=float, default=0.1)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if not os.path.exists(args.input):
        if args.input != "data/input.txt":
            raise SystemExit(f"File not found: {args.input}")
        print(f"Downloading Tiny Shakespeare to {args.input}")
        urllib.request.urlretrieve(SHAKESPEARE_URL, args.input)

    with open(args.input, encoding="utf-8") as f:
        text = f.read()
    if len(text) < 10_000:
        raise SystemExit(f"Only {len(text)} characters: use a bigger text file.")

    tok = CharTokenizer(text)
    data = torch.tensor(tok.encode(text), dtype=torch.long)
    n_val = int(len(data) * args.val_fraction)
    # Validation is the END of the text, so the model is tested on text it never trained on.
    train, val = data[:-n_val], data[-n_val:]

    torch.save(train, os.path.join(args.out_dir, "train.pt"))
    torch.save(val, os.path.join(args.out_dir, "val.pt"))
    tok.save(os.path.join(args.out_dir, "tokenizer.json"))
    print(f"{len(text):,} characters, vocab size {tok.vocab_size}")
    print(f"train: {len(train):,} tokens, val: {len(val):,} tokens")


if __name__ == "__main__":
    main()
