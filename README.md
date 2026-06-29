# hello — tiny GPT, trained from scratch

A minimal decoder-only transformer (think: nanoGPT, ~50K parameters) trained on
characters. **Pure PyTorch** — no HuggingFace, no third-party transformer lib.
The whole model fits in one file.

## What's in here

- [model.py](model.py) — `TinyGPT`: token + positional embeddings, multi-head
  causal self-attention, GELU FFN, pre-norm transformer blocks, tied
  input/output embeddings, and a `generate` sampler.
- [data.py](data.py) — a char-level tokenizer over printable ASCII plus a tiny
  Shakespeare excerpt repeated a few times, with random window batching.
- [train.py](train.py) — trains for ~1500 steps, prints a generated sample,
  and saves weights to `checkpoints/tinygpt.pt`.
- [tests/](tests/) — pytest tests covering data round-trips, model shapes,
  finite gradients, and an end-to-end smoke test that loss actually decreases.

## Architecture

```
token_id -> Embedding + Position Embedding
        -> N x [ LayerNorm -> Causal Self-Attention -> + residual
                -> LayerNorm -> FFN(GELU) -> + residual ]
        -> LayerNorm -> Linear(vocab) -> cross-entropy
```

Pre-norm transformer with tied input/output embeddings.

## Run

```bash
pip install -r requirements.txt
python train.py
```

## Test

```bash
pytest
```

## Defaults

- vocab: 96 (printable ASCII)
- d_model: 64, n_heads: 4, d_ff: 128, n_layers: 2
- block_size: 32, batch_size: 16
- lr: 3e-3, Adam(β1=0.9, β2=0.95)
- ~50K parameters total

See [requirement.txt](requirement.txt) for the full spec.