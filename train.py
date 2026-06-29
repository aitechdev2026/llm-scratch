"""Training script: trains the tiny GPT on the default corpus and prints a
generated sample along the way.

Run with:
    python train.py

After training, the model weights and config are saved to:
    checkpoints/tinygpt.pt
"""

from __future__ import annotations

import time
from pathlib import Path

import torch

import data
import model

CHECKPOINT_PATH = Path("checkpoints/tinygpt.pt")


def save_checkpoint(path: Path, cfg: model.TransformerConfig, m: model.TinyGPT) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"config": cfg.__dict__, "state_dict": m.state_dict()},
        path,
    )
    print(f"saved checkpoint -> {path}  ({m.num_params():,} params)")


def main() -> None:
    torch.manual_seed(0)

    cfg = model.TransformerConfig(
        vocab_size=data.CharTokenizer().vocab_size,
        block_size=32,
        d_model=64,
        n_heads=4,
        d_ff=128,
        n_layers=2,
    )

    tokenizer, dataset = data.load_default_corpus()
    m = model.TinyGPT(cfg)
    optim = torch.optim.Adam(m.parameters(), lr=3e-3)

    print(f"vocab_size = {cfg.vocab_size}")
    print(f"corpus tokens = {len(dataset.tokens)}")
    print(f"total params = {m.num_params():,}")

    batch_size = 16
    steps = 1500
    print_every = 100

    losses: list[float] = []
    t0 = time.time()
    for step in range(1, steps + 1):
        x, y = dataset.get_batch(batch_size)
        _, loss = m(x, y)
        optim.zero_grad()
        loss.backward()
        optim.step()
        losses.append(float(loss))

        if step % print_every == 0 or step == 1:
            avg = sum(losses[-print_every:]) / min(print_every, len(losses))
            elapsed = time.time() - t0
            print(
                f"step {step:4d}/{steps}  loss={loss.item():.4f}  "
                f"avg{print_every}={avg:.4f}  ({elapsed:.1f}s)"
            )

    print("\n--- sample after training ---")
    prompt = "To be, "
    prompt_ids = tokenizer.encode(prompt)
    out_ids = m.generate(prompt_ids, n_new=200, temperature=0.8, top_k=20)
    print(tokenizer.decode(out_ids))
    print("--- end ---\n")

    save_checkpoint(CHECKPOINT_PATH, cfg, m)


if __name__ == "__main__":
    main()