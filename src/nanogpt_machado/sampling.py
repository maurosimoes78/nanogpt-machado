"""Autoregressive text generation with interchangeable decoding rules.

Pattern: **Strategy** — ``generate`` delegates the choice of the next token to a
``SamplingStrategy``; greedy, temperature and top-k decoding are drop-in replacements.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch import Tensor
from torch.nn import functional as F

from nanogpt_machado.model import GPT


class SamplingStrategy(ABC):
    @abstractmethod
    def next_token(self, logits: Tensor, generator: torch.Generator | None) -> Tensor:
        """Map logits of shape (B, V) to token ids of shape (B, 1)."""


class GreedySampling(SamplingStrategy):
    def next_token(self, logits: Tensor, generator: torch.Generator | None) -> Tensor:
        return logits.argmax(dim=-1, keepdim=True)


class TemperatureSampling(SamplingStrategy):
    """Sample from softmax(logits / T). Lower T is more conservative."""

    def __init__(self, temperature: float = 1.0) -> None:
        if temperature <= 0:
            raise ValueError("temperature must be > 0 (use GreedySampling for T -> 0)")
        self.temperature = temperature

    def filter_logits(self, logits: Tensor) -> Tensor:
        """Hook for subclasses that restrict the candidate set."""
        return logits

    def next_token(self, logits: Tensor, generator: torch.Generator | None) -> Tensor:
        probs = F.softmax(self.filter_logits(logits / self.temperature), dim=-1)
        return torch.multinomial(probs, num_samples=1, generator=generator)


class TopKSampling(TemperatureSampling):
    """Temperature sampling restricted to the ``k`` most likely tokens."""

    def __init__(self, k: int, temperature: float = 1.0) -> None:
        super().__init__(temperature)
        if k <= 0:
            raise ValueError("k must be positive")
        self.k = k

    def filter_logits(self, logits: Tensor) -> Tensor:
        k = min(self.k, logits.size(-1))
        top = torch.topk(logits, k, dim=-1)
        filtered = torch.full_like(logits, float("-inf"))
        return filtered.scatter(-1, top.indices, top.values)


def make_strategy(temperature: float, top_k: int | None) -> SamplingStrategy:
    """Pick the strategy that matches the CLI flags."""
    if temperature == 0:
        return GreedySampling()
    if top_k:
        return TopKSampling(top_k, temperature)
    return TemperatureSampling(temperature)


@torch.no_grad()
def generate(
    model: GPT,
    idx: Tensor,
    max_new_tokens: int,
    strategy: SamplingStrategy,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Extend ``idx`` (B, T) by ``max_new_tokens`` tokens, cropping context to block_size."""
    was_training = model.training
    model.eval()
    block_size = model.config.block_size
    for _ in range(max_new_tokens):
        logits, _ = model(idx[:, -block_size:])
        idx = torch.cat([idx, strategy.next_token(logits[:, -1, :], generator)], dim=1)
    model.train(was_training)
    return idx
