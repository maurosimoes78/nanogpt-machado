"""Experiment configuration and the factory that builds it.

Pattern: **Factory** — ``ConfigFactory`` is the single place that turns a preset name,
a JSON file or a plain dict into a validated, immutable ``ExperimentConfig``.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, replace
from importlib import resources
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ModelConfig:
    """Architecture hyper-parameters. ``vocab_size`` is bound later from the tokenizer."""

    vocab_size: int = 0
    block_size: int = 128
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.1
    bias: bool = True

    def __post_init__(self) -> None:
        if self.n_embd % self.n_head != 0:
            raise ValueError(f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})")
        if min(self.block_size, self.n_layer, self.n_head, self.n_embd) <= 0:
            raise ValueError("block_size, n_layer, n_head and n_embd must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

    def with_vocab(self, vocab_size: int) -> ModelConfig:
        return replace(self, vocab_size=vocab_size)


@dataclass(frozen=True)
class TrainConfig:
    """Optimisation and logging hyper-parameters."""

    batch_size: int = 32
    max_iters: int = 3000
    learning_rate: float = 1e-3
    min_lr: float = 1e-4
    warmup_iters: int = 100
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_interval: int = 250
    eval_iters: int = 40
    sample_interval: int = 500
    sample_tokens: int = 300
    val_fraction: float = 0.1
    seed: int = 1337

    def __post_init__(self) -> None:
        positive = ("batch_size", "max_iters", "eval_interval", "eval_iters", "sample_interval")
        for name in positive:
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.warmup_iters < 0:
            raise ValueError("warmup_iters must not be negative")
        if self.sample_interval % self.eval_interval:
            raise ValueError("sample_interval must be a multiple of eval_interval")
        if not 0.0 < self.val_fraction < 1.0:
            raise ValueError("val_fraction must be in (0, 1)")
        if self.min_lr > self.learning_rate:
            raise ValueError("min_lr must not exceed learning_rate")


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def with_vocab(self, vocab_size: int) -> ExperimentConfig:
        return replace(self, model=self.model.with_vocab(vocab_size))


class ConfigFactory:
    """Factory: builds ``ExperimentConfig`` objects from presets, files or dicts."""

    PRESET_PACKAGE = "nanogpt_machado.presets"

    @classmethod
    def available_presets(cls) -> list[str]:
        root = resources.files(cls.PRESET_PACKAGE)
        return sorted(
            p.name.removesuffix(".json") for p in root.iterdir() if p.name.endswith(".json")
        )

    @classmethod
    def create(cls, spec: str) -> ExperimentConfig:
        """``spec`` is either a path to a JSON file or the name of a bundled preset."""
        path = Path(spec)
        if path.suffix == ".json" and path.is_file():
            return cls.from_file(path)
        return cls.from_preset(spec)

    @classmethod
    def from_preset(cls, name: str) -> ExperimentConfig:
        if name not in cls.available_presets():
            raise ValueError(f"unknown preset {name!r}; choose one of {cls.available_presets()}")
        text = resources.files(cls.PRESET_PACKAGE).joinpath(f"{name}.json").read_text("utf-8")
        return cls.from_dict(json.loads(text))

    @classmethod
    def from_file(cls, path: Path) -> ExperimentConfig:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExperimentConfig:
        return ExperimentConfig(
            name=str(data.get("name", "custom")),
            model=_build(ModelConfig, data.get("model", {})),
            train=_build(TrainConfig, data.get("train", {})),
        )


def _build(cls: type, values: dict[str, Any]):
    known = {f.name for f in fields(cls)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"unknown {cls.__name__} keys: {sorted(unknown)}")
    return cls(**values)
