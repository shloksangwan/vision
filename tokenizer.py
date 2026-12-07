"""Character-level tokenizer: every distinct character in the training text is one token.

This is the simplest tokenizer that works. Its weakness is that the model has to
spend capacity learning to spell. Replacing it with a byte-pair-encoding (BPE)
tokenizer is milestone v0.2 in the README.
"""

import json


class CharTokenizer:
    def __init__(self, chars):
        self.chars = sorted(set(chars))
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}  # string -> id
        self.itos = {i: ch for i, ch in enumerate(self.chars)}  # id -> string

    @property
    def vocab_size(self):
        return len(self.chars)

    def encode(self, text):
        return [self.stoi[ch] for ch in text]

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.chars, f, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))
