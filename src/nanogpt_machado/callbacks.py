"""Concrete training observers (pattern: **Observer**, see ``training.TrainingCallback``)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import torch

from nanogpt_machado.checkpoint import save_checkpoint
from nanogpt_machado.config import ExperimentConfig
from nanogpt_machado.data import CharTokenizer
from nanogpt_machado.sampling import SamplingStrategy, generate
from nanogpt_machado.training import (
    EvalResult,
    LanguageModelTrainer,
    TrainingCallback,
    TrainingHistory,
)

METRICS_FIELDS = ("step", "train_loss", "val_loss", "learning_rate", "elapsed_s")


class ConsoleLogger(TrainingCallback):
    def on_evaluation(self, trainer, result: EvalResult) -> None:
        print(
            f"step {result.step:>6} | train {result.train_loss:.4f} | val {result.val_loss:.4f}"
            f" | lr {result.learning_rate:.2e} | {result.elapsed_s:7.1f}s",
            flush=True,
        )


class CsvMetricsLogger(TrainingCallback):
    """Writes one CSV row per evaluation; the file is the source of the loss curve."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def on_train_start(self, trainer) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerow(METRICS_FIELDS)

    def on_evaluation(self, trainer, result: EvalResult) -> None:
        with self.path.open("a", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerow(
                [
                    result.step,
                    f"{result.train_loss:.5f}",
                    f"{result.val_loss:.5f}",
                    f"{result.learning_rate:.6g}",
                    f"{result.elapsed_s:.2f}",
                ]
            )


class SampleWriter(TrainingCallback):
    """Generates text from a fixed prompt and seed every ``interval`` steps (JSON lines)."""

    def __init__(
        self,
        path: Path,
        tokenizer: CharTokenizer,
        strategy: SamplingStrategy,
        prompt: str,
        num_tokens: int,
        interval: int,
        seed: int,
    ) -> None:
        self.path = path
        self.tokenizer = tokenizer
        self.strategy = strategy
        self.prompt = prompt
        self.num_tokens = num_tokens
        self.interval = interval
        self.seed = seed

    def on_train_start(self, trainer) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("", encoding="utf-8")

    def on_evaluation(self, trainer: LanguageModelTrainer, result: EvalResult) -> None:
        if result.step % self.interval and result.step != trainer.config.max_iters:
            return
        device = trainer.device
        generator = torch.Generator(device=device).manual_seed(self.seed)
        idx = torch.tensor([self.tokenizer.encode(self.prompt)], dtype=torch.long, device=device)
        out = generate(trainer.model, idx, self.num_tokens, self.strategy, generator)
        record = {
            "step": result.step,
            "val_loss": round(result.val_loss, 4),
            "text": self.tokenizer.decode(out[0]),
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


class BestCheckpointSaver(TrainingCallback):
    """Keeps the checkpoint with the lowest validation loss seen so far."""

    def __init__(self, path: Path, tokenizer: CharTokenizer, config: ExperimentConfig) -> None:
        self.path = path
        self.tokenizer = tokenizer
        self.config = config
        self.best = float("inf")

    def on_evaluation(self, trainer: LanguageModelTrainer, result: EvalResult) -> None:
        if result.val_loss < self.best:
            self.best = result.val_loss
            save_checkpoint(
                self.path, trainer.model, self.tokenizer, self.config, result.step, result.val_loss
            )


class SummaryWriter(TrainingCallback):
    """Writes a JSON summary (parameters, best/final losses, wall time) at the end."""

    def __init__(self, path: Path, config: ExperimentConfig, device: str) -> None:
        self.path = path
        self.config = config
        self.device = device

    def on_train_end(self, trainer: LanguageModelTrainer, history: TrainingHistory) -> None:
        final = history.evaluations[-1]
        summary = {
            "config": self.config.to_dict(),
            "device": self.device,
            "parameters": trainer.model.num_parameters(),
            "steps": final.step,
            "final_train_loss": round(final.train_loss, 4),
            "final_val_loss": round(final.val_loss, 4),
            "best_val_loss": round(history.best_val_loss, 4),
            "wall_time_s": round(final.elapsed_s, 1),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
