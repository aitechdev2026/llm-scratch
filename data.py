"""Char-level tokenizer and batch sampling for a tiny transformer.

A fixed ASCII alphabet, a deterministic encode/decode round-trip, and a
batcher that returns torch tensors directly so the model doesn't have to
convert anything.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import torch
from torch import Tensor


# A small, fixed alphabet. We deliberately use a tiny set so the vocab stays
# compact while still having enough variety for interesting patterns.
# Index 0 is reserved as the unknown-character fallback (newline lives there
# so the fallback is the least-surprising character).
ALPHABET: str = (
    "\n"
    + " "
    + "".join(chr(c) for c in range(ord("!"), ord("~") + 1))  # printable ASCII
)


@dataclass
class CharTokenizer:
    """Maps characters <-> integers using a fixed alphabet."""

    alphabet: str = ALPHABET

    def __post_init__(self) -> None:
        # Pre-compute lookup tables as tensor objects for fast batch decode.
        self._char_to_id: dict[str, int] = {ch: i for i, ch in enumerate(self.alphabet)}
        self._id_to_char: list[str] = list(self.alphabet)

    @property
    def vocab_size(self) -> int:
        return len(self.alphabet)

    def encode(self, text: str) -> Tensor:
        """Convert a string into an int64 tensor of token ids."""
        ids = [self._char_to_id.get(ch, 0) for ch in text]
        return torch.tensor(ids, dtype=torch.long)

    def decode(self, ids: Sequence[int] | Tensor) -> str:
        """Convert a sequence of token ids back into a string."""
        flat = torch.as_tensor(list(ids) if isinstance(ids, Sequence) else ids,
                               dtype=torch.long).reshape(-1)
        flat = flat.clamp(0, self.vocab_size - 1).tolist()
        return "".join(self._id_to_char[i] for i in flat)


@dataclass
class TextDataset:
    """Holds an encoded text and produces random training windows.

    A "window" is a contiguous slice of length `block_size + 1` from the
    encoded text. The input is the first `block_size` tokens and the target
    is the same slice shifted left by one — the standard autoregressive
    setup.
    """

    tokens: Tensor
    block_size: int

    def __len__(self) -> int:
        return max(0, len(self.tokens) - self.block_size - 1)

    def get_batch(self, batch_size: int, generator: torch.Generator | None = None) -> tuple[Tensor, Tensor]:
        """Sample a random batch.

        Returns
        -------
        x : (batch_size, block_size) int64 — input token ids
        y : (batch_size, block_size) int64 — next-token targets
        """
        if len(self.tokens) <= self.block_size + 1:
            raise ValueError(
                f"Dataset too short ({len(self.tokens)} tokens) for "
                f"block_size={self.block_size}"
            )

        max_start = len(self.tokens) - self.block_size - 1
        starts = torch.randint(0, max_start, (batch_size,), generator=generator)

        # Vectorized gather: build (batch_size, block_size + 1) windows.
        offsets = torch.arange(self.block_size + 1)
        idx = starts.unsqueeze(1) + offsets.unsqueeze(0)
        windows = self.tokens[idx]

        x = windows[:, :-1].contiguous()
        y = windows[:, 1:].contiguous()
        return x, y


# A small inline corpus. Using a deterministic snippet keeps the project
# self-contained — no external downloads needed. Repeated 4x so the tiny
# model has enough data to overfit.
DEFAULT_CORPUS: str = (
    "To be, or not to be, that is the question:\n"
    "Whether 'tis nobler in the mind to suffer\n"
    "The slings and arrows of outrageous fortune,\n"
    "Or to take arms against a sea of troubles\n"
    "And by opposing end them. To die, to sleep--\n"
    "No more--and by a sleep to say we end\n"
    "The heartache and the thousand natural shocks\n"
    "That flesh is heir to: 'tis a consummation\n"
    "Devoutly to be wished. To die, to sleep--\n"
    "To sleep, perchance to dream: ay, there's the rub,\n"
    "For in that sleep of death what dreams may come,\n"
    "When we have shuffled off this mortal coil,\n"
    "Must give us pause. There's the respect\n"
    "That makes calamity of so long life.\n"
) * 4


def load_default_corpus(
    block_size: int = 32,
) -> tuple[CharTokenizer, TextDataset]:
    """Build a tokenizer + dataset from the built-in default corpus."""
    tokenizer = CharTokenizer()
    tokens = tokenizer.encode(DEFAULT_CORPUS)
    return tokenizer, TextDataset(tokens=tokens, block_size=block_size)


def load_corpus_file(
    path: str | Path, block_size: int = 32,
) -> tuple[CharTokenizer, TextDataset]:
    """Build a tokenizer + dataset from a text file on disk."""
    text = Path(path).read_text(encoding="utf-8")
    tokenizer = CharTokenizer()
    tokens = tokenizer.encode(text)
    return tokenizer, TextDataset(tokens=tokens, block_size=block_size)


def iter_batches(
    dataset: TextDataset,
    batch_size: int,
    generator: torch.Generator | None = None,
) -> Iterator[tuple[Tensor, Tensor]]:
    """Convenience infinite iterator over random batches."""
    while True:
        yield dataset.get_batch(batch_size, generator=generator)