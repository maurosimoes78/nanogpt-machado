"""Character tokenizer and random mini-batch sampling over a token stream."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


class CharTokenizer:
    """Bijective map between the characters of a corpus and integer ids."""

    def __init__(self, alphabet: str) -> None:
        if len(set(alphabet)) != len(alphabet):
            raise ValueError("alphabet must not contain duplicate characters")
        self.alphabet = alphabet
        self._stoi = {ch: i for i, ch in enumerate(alphabet)}

    @classmethod
    def from_text(cls, text: str) -> CharTokenizer:
        return cls("".join(sorted(set(text))))

    @property
    def vocab_size(self) -> int:
        return len(self.alphabet)

    def encode(self, text: str) -> list[int]:
        try:
            return [self._stoi[ch] for ch in text]
        except KeyError as err:
            raise ValueError(f"character {err.args[0]!r} is not in the vocabulary") from None

    def decode(self, ids: list[int] | Tensor) -> str:
        if isinstance(ids, Tensor):
            ids = ids.tolist()
        return "".join(self.alphabet[i] for i in ids)


@dataclass(frozen=True)
class Batch:
    inputs: Tensor
    targets: Tensor


class TokenSplits:
    """Train/validation split of an encoded corpus with random (x, y) window sampling."""

    SPLITS = ("train", "val")

    def __init__(self, tokens: Tensor, val_fraction: float) -> None:
        cut = int(len(tokens) * (1.0 - val_fraction))
        self._data = {"train": tokens[:cut], "val": tokens[cut:]}

    @classmethod
    def from_text(cls, text: str, tokenizer: CharTokenizer, val_fraction: float) -> TokenSplits:
        return cls(torch.tensor(tokenizer.encode(text), dtype=torch.long), val_fraction)

    def __len__(self) -> int:
        return sum(len(d) for d in self._data.values())

    def split_size(self, split: str) -> int:
        return len(self._data[split])

    def get_batch(
        self,
        split: str,
        batch_size: int,
        block_size: int,
        generator: torch.Generator | None = None,
        device: str | torch.device = "cpu",
    ) -> Batch:
        data = self._data[split]
        if len(data) <= block_size:
            raise ValueError(f"{split} split has {len(data)} tokens; need more than {block_size}")
        starts = torch.randint(len(data) - block_size, (batch_size,), generator=generator)
        x = torch.stack([data[i : i + block_size] for i in starts])
        y = torch.stack([data[i + 1 : i + 1 + block_size] for i in starts])
        return Batch(x.to(device), y.to(device))
