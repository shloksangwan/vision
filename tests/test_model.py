import math

import torch

from model import GPT, GPTConfig
from tokenizer import CharTokenizer

TINY = GPTConfig(vocab_size=20, block_size=16, n_layer=2, n_head=2, n_embd=32, dropout=0.0)


def test_tokenizer_round_trip(tmp_path):
    tok = CharTokenizer("hello world")
    assert tok.decode(tok.encode("hello")) == "hello"
    tok.save(tmp_path / "t.json")
    assert CharTokenizer.load(tmp_path / "t.json").encode("world") == tok.encode("world")


def test_shapes_and_initial_loss():
    torch.manual_seed(0)
    model = GPT(TINY)
    x = torch.randint(0, TINY.vocab_size, (4, TINY.block_size))
    logits, loss = model(x, x)
    assert logits.shape == (4, TINY.block_size, TINY.vocab_size)
    # An untrained model should guess roughly uniformly: loss close to ln(vocab).
    assert abs(loss.item() - math.log(TINY.vocab_size)) < 0.5


def test_causal_mask_hides_future():
    """Changing a later token must not change predictions at earlier positions."""
    torch.manual_seed(0)
    model = GPT(TINY).eval()
    x = torch.randint(0, TINY.vocab_size, (1, 10))
    x2 = x.clone()
    x2[0, -1] = (x[0, -1] + 1) % TINY.vocab_size
    a, _ = model(x)
    b, _ = model(x2)
    assert torch.allclose(a[:, :-1], b[:, :-1], atol=1e-6)
    assert not torch.allclose(a[:, -1], b[:, -1])


def test_can_memorize_one_batch():
    """If the model can't overfit a single batch, something in training is broken."""
    torch.manual_seed(0)
    model = GPT(TINY)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    x = torch.randint(0, TINY.vocab_size, (2, TINY.block_size + 1))
    inp, tgt = x[:, :-1], x[:, 1:]
    for _ in range(150):
        _, loss = model(inp, tgt)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1


def test_generate_length_and_context_crop():
    model = GPT(TINY).eval()
    out = model.generate(torch.zeros((1, 1), dtype=torch.long), max_new_tokens=TINY.block_size + 5)
    assert out.shape == (1, TINY.block_size + 6)
