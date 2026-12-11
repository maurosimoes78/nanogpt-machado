"""Save and restore a trained model together with its tokenizer and configuration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from nanogpt_machado.config import ConfigFactory, ExperimentConfig
from nanogpt_machado.data import CharTokenizer
from nanogpt_machado.model import GPT, ModelFactory


@dataclass
class LoadedCheckpoint:
    model: GPT
    tokenizer: CharTokenizer
    config: ExperimentConfig
    step: int
    val_loss: float


def save_checkpoint(
    path: Path,
    model: GPT,
    tokenizer: CharTokenizer,
    config: ExperimentConfig,
    step: int,
    val_loss: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "alphabet": tokenizer.alphabet,
            "config": config.to_dict(),
            "step": step,
            "val_loss": val_loss,
        },
        path,
    )


def load_checkpoint(path: Path, device: str | torch.device = "cpu") -> LoadedCheckpoint:
    payload = torch.load(path, map_location=device, weights_only=True)
    config = ConfigFactory.from_dict(payload["config"])
    model = ModelFactory.create(config.model, device)
    model.load_state_dict(payload["model_state"])
    model.eval()
    return LoadedCheckpoint(
        model, CharTokenizer(payload["alphabet"]), config, payload["step"], payload["val_loss"]
    )
