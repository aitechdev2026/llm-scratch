"""Correctness checks: gradients are finite, loss decreases on a synthetic
memorization task."""

from __future__ import annotations

import torch

import model


def test_loss_decreases_after_a_few_steps() -> None:
    """A trivial memorization task: token i should map to token i+1."""
    torch.manual_seed(0)
    cfg = model.TransformerConfig(
        vocab_size=24, block_size=12, d_model=16, n_heads=4, d_ff=32, n_layers=1,
    )
    m = model.TinyGPT(cfg)
    opt = torch.optim.Adam(m.parameters(), lr=5e-3)

    x = torch.arange(cfg.block_size, dtype=torch.long).unsqueeze(0).expand(4, -1).contiguous()
    y = (x + 1) % cfg.vocab_size

    losses = []
    for _ in range(40):
        _, loss = m(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss))
    assert losses[-1] < losses[0] * 0.95, (losses[0], losses[-1])


def test_gradients_finite_on_random_batch() -> None:
    """Smoke test: backward pass on a random batch should produce no NaN/Inf."""
    torch.manual_seed(123)
    cfg = model.TransformerConfig(
        vocab_size=20, block_size=8, d_model=16, n_heads=2, d_ff=32, n_layers=2,
    )
    m = model.TinyGPT(cfg)
    x = torch.randint(0, cfg.vocab_size, (3, cfg.block_size))
    y = torch.randint(0, cfg.vocab_size, (3, cfg.block_size))

    _, loss = m(x, y)
    loss.backward()

    for name, p in m.named_parameters():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name
        assert torch.isfinite(loss).item()