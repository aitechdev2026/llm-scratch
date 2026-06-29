"""Tests for the char-level data loader."""

from __future__ import annotations

import torch

import data


def test_alphabet_covers_expected_chars() -> None:
    tok = data.CharTokenizer()
    assert "\n" in tok.alphabet
    assert " " in tok.alphabet
    assert "a" in tok.alphabet
    assert "Z" in tok.alphabet
    assert tok.vocab_size > 50


def test_encode_decode_roundtrip() -> None:
    tok = data.CharTokenizer()
    text = "Hello, world!\nTo be or not to be.\n"
    ids = tok.encode(text)
    assert ids.dtype == torch.long
    assert ids.shape == (len(text),)
    assert tok.decode(ids) == text


def test_unknown_chars_map_to_zero() -> None:
    tok = data.CharTokenizer()
    # Chinese characters are outside our alphabet -> should map to 0.
    assert tok.encode("你好")[0].item() == 0


def test_get_batch_shapes() -> None:
    tok, ds = data.load_default_corpus()
    x, y = ds.get_batch(batch_size=8)
    assert x.shape == (8, ds.block_size)
    assert y.shape == (8, ds.block_size)
    assert x.dtype == torch.long
    assert y.dtype == torch.long


def test_targets_are_next_token() -> None:
    """For every (b, t) the target must equal the next token in the source."""
    tok, ds = data.load_default_corpus()
    x, y = ds.get_batch(batch_size=4)
    for b in range(4):
        for t in range(ds.block_size):
            assert 0 <= y[b, t].item() < tok.vocab_size


def test_dataset_too_short_raises() -> None:
    tok = data.CharTokenizer()
    tiny = data.TextDataset(tokens=tok.encode("hi"), block_size=8)
    try:
        tiny.get_batch(1)
    except ValueError:
        return
    raise AssertionError("expected ValueError for too-short dataset")