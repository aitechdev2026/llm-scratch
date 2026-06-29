"""Shape and dtype checks for the model."""

from __future__ import annotations

import torch

import model


def _tiny_cfg() -> model.TransformerConfig:
    return model.TransformerConfig(
        vocab_size=16, block_size=8, d_model=8, n_heads=2, d_ff=16, n_layers=1,
    )


def test_param_shapes() -> None:
    cfg = _tiny_cfg()
    m = model.TinyGPT(cfg)
    assert m.tok_emb.weight.shape == (cfg.vocab_size, cfg.d_model)
    assert m.pos_emb.weight.shape == (cfg.block_size, cfg.d_model)
    assert m.lm_head.weight.shape == (cfg.vocab_size, cfg.d_model)
    # Block internals
    block = m.blocks[0]
    assert block.attn.qkv.weight.shape == (3 * cfg.d_model, cfg.d_model)
    assert block.attn.proj.weight.shape == (cfg.d_model, cfg.d_model)
    assert block.ffn.net[0].weight.shape == (cfg.d_ff, cfg.d_model)
    assert block.ffn.net[2].weight.shape == (cfg.d_model, cfg.d_ff)


def test_tied_embeddings_share_storage() -> None:
    cfg = _tiny_cfg()
    m = model.TinyGPT(cfg)
    # The lm_head weight should be the *same tensor object* as tok_emb weight.
    assert m.lm_head.weight is m.tok_emb.weight


def test_forward_logits_shape() -> None:
    cfg = _tiny_cfg()
    m = model.TinyGPT(cfg)
    x = torch.randint(0, cfg.vocab_size, (3, cfg.block_size))
    logits, loss = m(x)
    assert logits.shape == (3, cfg.block_size, cfg.vocab_size)
    assert loss is None


def test_forward_loss_is_scalar() -> None:
    cfg = _tiny_cfg()
    m = model.TinyGPT(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, cfg.block_size))
    y = torch.randint(0, cfg.vocab_size, (2, cfg.block_size))
    _, loss = m(x, y)
    assert loss is not None
    assert loss.dim() == 0  # scalar tensor
    assert float(loss) > 0.0


def test_sequence_too_long_raises() -> None:
    cfg = _tiny_cfg()
    m = model.TinyGPT(cfg)
    x = torch.zeros((1, cfg.block_size + 1), dtype=torch.long)
    try:
        m(x)
    except ValueError:
        return
    raise AssertionError("expected ValueError for too-long sequence")


def test_generate_returns_prompt_plus_new() -> None:
    cfg = _tiny_cfg()
    m = model.TinyGPT(cfg)
    prompt = torch.tensor([1, 2, 3], dtype=torch.long)
    out = m.generate(prompt, n_new=5, temperature=1.0)
    assert out.shape == (8,)
    torch.testing.assert_close(out[:3], prompt)


def test_num_params_is_positive() -> None:
    cfg = _tiny_cfg()
    m = model.TinyGPT(cfg)
    assert m.num_params() > 0
    # Should be small.
    assert m.num_params() < 100_000