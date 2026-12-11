"""Training loop.

Patterns:
- **Template Method** — ``Trainer.fit`` fixes the order of the loop (schedule the learning
  rate, evaluate, notify, step); subclasses implement ``training_step`` and ``evaluate``.
- **Observer** — ``TrainingCallback`` objects receive the events (start, evaluation, end)
  without the loop knowing whether they log, sample or checkpoint.
"""

from __future__ import annotations

import math
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import torch

from nanogpt_machado.config import TrainConfig
from nanogpt_machado.data import TokenSplits
from nanogpt_machado.model import GPT


@dataclass(frozen=True)
class EvalResult:
    step: int
    train_loss: float
    val_loss: float
    learning_rate: float
    elapsed_s: float


@dataclass
class TrainingHistory:
    evaluations: list[EvalResult] = field(default_factory=list)
    step_losses: list[float] = field(default_factory=list)

    @property
    def best_val_loss(self) -> float:
        return min(e.val_loss for e in self.evaluations)


class TrainingCallback:
    """Observer interface; every hook is optional."""

    def on_train_start(self, trainer: Trainer) -> None: ...

    def on_evaluation(self, trainer: Trainer, result: EvalResult) -> None: ...

    def on_train_end(self, trainer: Trainer, history: TrainingHistory) -> None: ...


def cosine_learning_rate(step: int, config: TrainConfig) -> float:
    """Linear warm-up followed by cosine decay to ``min_lr`` at ``max_iters``."""
    if step < config.warmup_iters:
        return config.learning_rate * (step + 1) / config.warmup_iters
    span = max(1, config.max_iters - config.warmup_iters)
    progress = min(1.0, (step - config.warmup_iters) / span)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return config.min_lr + coeff * (config.learning_rate - config.min_lr)


class Trainer(ABC):
    """Template Method base class: owns the loop skeleton, delegates the steps."""

    def __init__(
        self, config: TrainConfig, callbacks: list[TrainingCallback] | None = None
    ) -> None:
        self.config = config
        self.callbacks = list(callbacks or [])
        self.step = 0

    def fit(self) -> TrainingHistory:
        history = TrainingHistory()
        started = time.perf_counter()
        self._notify("on_train_start", self)
        for step in range(self.config.max_iters + 1):
            self.step = step
            lr = cosine_learning_rate(step, self.config)
            self.set_learning_rate(lr)
            if step % self.config.eval_interval == 0 or step == self.config.max_iters:
                train_loss, val_loss = self.evaluate()
                result = EvalResult(step, train_loss, val_loss, lr, time.perf_counter() - started)
                history.evaluations.append(result)
                self._notify("on_evaluation", self, result)
            if step == self.config.max_iters:
                break
            history.step_losses.append(self.training_step())
        self._notify("on_train_end", self, history)
        return history

    def _notify(self, event: str, *args) -> None:
        for callback in self.callbacks:
            getattr(callback, event)(*args)

    @abstractmethod
    def set_learning_rate(self, lr: float) -> None: ...

    @abstractmethod
    def training_step(self) -> float:
        """Run one optimisation step and return its loss."""

    @abstractmethod
    def evaluate(self) -> tuple[float, float]:
        """Return the estimated (train_loss, val_loss)."""


class LanguageModelTrainer(Trainer):
    """Concrete trainer for next-character prediction with AdamW."""

    def __init__(
        self,
        model: GPT,
        splits: TokenSplits,
        config: TrainConfig,
        device: str | torch.device = "cpu",
        callbacks: list[TrainingCallback] | None = None,
    ) -> None:
        super().__init__(config, callbacks)
        self.model = model
        self.splits = splits
        self.device = torch.device(device)
        self.optimizer = model.configure_optimizer(config.learning_rate, config.weight_decay)
        # Separate generators keep evaluation from perturbing the training batch sequence.
        self._train_rng = torch.Generator().manual_seed(config.seed)
        self._eval_rng = torch.Generator().manual_seed(config.seed + 1)

    def _batch(self, split: str, generator: torch.Generator):
        return self.splits.get_batch(
            split, self.config.batch_size, self.model.config.block_size, generator, self.device
        )

    def set_learning_rate(self, lr: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def training_step(self) -> float:
        self.model.train()
        batch = self._batch("train", self._train_rng)
        _, loss = self.model(batch.inputs, batch.targets)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if self.config.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
        self.optimizer.step()
        return loss.item()

    @torch.no_grad()
    def evaluate(self) -> tuple[float, float]:
        self.model.eval()
        means = []
        for split in TokenSplits.SPLITS:
            total = 0.0
            for _ in range(self.config.eval_iters):
                batch = self._batch(split, self._eval_rng)
                total += self.model(batch.inputs, batch.targets)[1].item()
            means.append(total / self.config.eval_iters)
        self.model.train()
        return means[0], means[1]
