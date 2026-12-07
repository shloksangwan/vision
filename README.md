# panda

A GPT-style language model built from scratch in PyTorch, trained on a MacBook Air (Apple M5, 16 GB).
No pretrained weights and no high-level model libraries: the tokenizer, the transformer,
the training loop and the sampler are all in this repo, in under 500 lines including tests.

The project grows in versions. Each version adds one idea, measures what it changed,
and records the result below.

## Quick start

```bash
uv sync                         # install PyTorch and friends
uv run pytest -q                # 5 tests: shapes, causal mask, memorization, generation
uv run prepare.py               # download Tiny Shakespeare and build data/
uv run train.py                 # ~1.5 hours on an M5; saves out/ckpt.pt
uv run sample.py --prompt "ROMEO:"
```

To train on your own text: `uv run prepare.py --input path/to/text.txt`.

## How it works

| File | What it does |
|---|---|
| `tokenizer.py` | Character-level tokenizer: each distinct character is one token. |
| `model.py` | The transformer: embeddings, multi-head causal self-attention, MLP, residual blocks, weight tying, sampling. |
| `prepare.py` | Encodes a text file and splits it 90/10 into train and validation sets. |
| `train.py` | AdamW, warmup + cosine learning rate, gradient clipping, periodic evaluation, best-checkpoint saving, CSV log. |
| `sample.py` | Generates text with temperature and top-k sampling. |
| `tests/` | Checks that the model can't see the future, starts at loss ln(vocab), and can memorize one batch. |

Default model: 6 layers, 6 heads, 384-dim embeddings, 256-token context, 10.77M parameters.

## Results

Loss is cross-entropy on held-out validation text (lower is better). Random guessing over
65 characters scores ln(65) = 4.17.

| Version | Change | Params | Steps | Val loss | Time (M5) |
|---|---|---|---|---|---|
| v0.1 | Baseline, 200-step smoke test | 10.77M | 200 | 2.35 | 3.5 min |
| v0.1 | Baseline, full run (best checkpoint at step 1500) | 10.77M | 5000 | 1.47 | 104 min |

Fill in the table only with numbers from your own runs (`out/log.csv` has them).

**What v0.1 showed: overfitting.** Validation loss bottomed out at 1.47 at step 1500, then climbed
to 1.72 by step 5000 while training loss kept falling to 0.60. The model started memorizing
the training text instead of generalizing. `train.py` keeps the best checkpoint, so the saved model
is the step-1500 one. Next experiments: more dropout, a smaller model, or more data.

| Step | Train loss | Val loss |
|---|---|---|
| 0 | 4.24 | 4.24 |
| 500 | 1.55 | 1.73 |
| 1000 | 1.28 | 1.53 |
| 1500 | 1.15 | **1.47** |
| 2000 | 1.05 | 1.48 |
| 3000 | 0.86 | 1.52 |
| 4000 | 0.69 | 1.63 |
| 5000 | 0.60 | 1.72 |

Sample from the best checkpoint (`uv run sample.py --prompt "ROMEO:" --seed 1`):

```
ROMEO:
I'll not be but so.

Nurse:
The labours of friends to the place:
As we say, then his grave is a Duke of His stay.

BENVOLIO:
It is, my lord: see, for let him be this child;
And go bate fly the war, or that he is left in a name
Than to peace in my country's hands
```

## Roadmap

Each step: change one thing, retrain, compare against the previous row, write down what happened.

- [x] **v0.1 Baseline.** Character-level GPT from scratch, trains on the Apple GPU (MPS).
- [ ] **v0.2 Your own BPE tokenizer.** Write byte-pair encoding yourself. Compare models fairly using bits per byte, since loss per token isn't comparable across tokenizers.
- [ ] **v0.3 Speed.** `F.scaled_dot_product_attention`, bfloat16 autocast, `torch.compile`. Measure tokens per second before and after.
- [ ] **v0.4 Modern architecture.** RMSNorm, rotary position embeddings (RoPE), SwiGLU, as used in Llama. One change at a time, with an ablation table.
- [ ] **v0.5 Real data and scale.** Resume-from-checkpoint, a larger dataset (TinyStories or a FineWeb-Edu sample), a 30-50M parameter model.
- [ ] **v0.6 Fast generation.** KV cache, measured speedup.
- [ ] **v0.7 Make it follow instructions.** Supervised fine-tuning on a small instruction dataset.
- [ ] **v0.8 Preference tuning.** DPO on a small preference dataset.
- [ ] **v0.9 Ship it.** Hugging Face Space demo and a write-up of everything above.
- [ ] **Side track.** LoRA fine-tune of a small open model (1-3B) for a task in your field, to compare against what you built.

## References

- Vaswani et al., *Attention Is All You Need* (2017)
- Radford et al., *Language Models are Unsupervised Multitask Learners* (GPT-2, 2019)
- Andrej Karpathy, *Let's build GPT: from scratch, in code, spelled out* (video) and nanoGPT
