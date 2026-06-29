"""End-to-end smoke tests: short training run lowers loss on real data."""

from __future__ import annotations

import torch

import data
import model


def test_short_training_run_lowers_loss() -> None:
    torch.manual_seed(0)
    cfg = model.TransformerConfig(
        vocab_size=data.CharTokenizer().vocab_size,
        block_size=16, d_model=32, n_heads=4, d_ff=64, n_layers=2,
    )
    tok, ds = data.load_default_corpus(block_size=cfg.block_size)
    m = model.TinyGPT(cfg)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)

    def avg_loss(n: int) -> float:
        m.eval()
        total = 0.0
        with torch.no_grad():
            for _ in range(n):
                x, y = ds.get_batch(8)
                _, loss = m(x, y)
                total += float(loss)
        m.train()
        return total / n

    start = avg_loss(5)
    for _ in range(60):
        x, y = ds.get_batch(8)
        _, loss = m(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    end = avg_loss(5)

    # Should improve noticeably on this tiny dataset.
    assert end < start * 0.95, (start, end)


def test_generate_produces_valid_tokens() -> None:
    cfg = model.TransformerConfig(
        vocab_size=data.CharTokenizer().vocab_size,
        block_size=16, d_model=32, n_heads=4, d_ff=64, n_layers=2,
    )
    tok, ds = data.load_default_corpus(block_size=cfg.block_size)
    m = model.TinyGPT(cfg)

    prompt = tok.encode("To be")
    out = m.generate(prompt, n_new=20)
    assert out.shape == (len(prompt) + 20,)
    text = tok.decode(out)
    assert len(text) == len(prompt) + 20