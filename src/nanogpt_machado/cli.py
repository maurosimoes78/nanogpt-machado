"""Command-line interface and composition root: the only module that wires the parts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from nanogpt_machado.callbacks import (
    BestCheckpointSaver,
    ConsoleLogger,
    CsvMetricsLogger,
    SampleWriter,
    SummaryWriter,
)
from nanogpt_machado.checkpoint import load_checkpoint
from nanogpt_machado.config import ConfigFactory
from nanogpt_machado.corpus import build_corpus
from nanogpt_machado.data import CharTokenizer, TokenSplits
from nanogpt_machado.model import ModelFactory
from nanogpt_machado.report import plot_loss_curve, samples_to_markdown
from nanogpt_machado.sampling import generate, make_strategy
from nanogpt_machado.training import LanguageModelTrainer

DEFAULT_PROMPT = "CAPITULO I\n\n"


def resolve_device(name: str) -> str:
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


def cmd_download(args: argparse.Namespace) -> int:
    corpus = build_corpus(Path(args.out))
    text = corpus.read_text(encoding="utf-8")
    print(f"wrote {corpus} ({len(text):,} characters, {len(set(text))} distinct)")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    device = resolve_device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    text = Path(args.data).read_text(encoding="utf-8")
    tokenizer = CharTokenizer.from_text(text)
    config = ConfigFactory.create(args.config).with_vocab(tokenizer.vocab_size)
    splits = TokenSplits.from_text(text, tokenizer, config.train.val_fraction)
    model = ModelFactory.create(config.model, device, seed=config.train.seed)
    print(
        f"config={config.name} device={device} params={model.num_parameters():,} "
        f"vocab={tokenizer.vocab_size} train_chars={splits.split_size('train'):,} "
        f"val_chars={splits.split_size('val'):,}"
    )

    out = Path(args.out)
    callbacks = [
        ConsoleLogger(),
        CsvMetricsLogger(out / "metrics.csv"),
        SampleWriter(
            out / "samples.jsonl",
            tokenizer,
            make_strategy(0.8, 40),
            args.prompt,
            config.train.sample_tokens,
            config.train.sample_interval,
            config.train.seed,
        ),
        BestCheckpointSaver(out / "ckpt.pt", tokenizer, config),
        SummaryWriter(out / "summary.json", config, device),
    ]
    trainer = LanguageModelTrainer(model, splits, config.train, device, callbacks)
    history = trainer.fit()
    print(f"best val loss {history.best_val_loss:.4f}; artifacts in {out}")

    del trainer, model
    if device == "cuda":
        torch.cuda.empty_cache()
    return 0


def cmd_sample(args: argparse.Namespace) -> int:
    device = resolve_device(args.device)
    ckpt = load_checkpoint(Path(args.checkpoint), device)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    idx = torch.tensor([ckpt.tokenizer.encode(args.prompt)], dtype=torch.long, device=device)
    out = generate(
        ckpt.model, idx, args.tokens, make_strategy(args.temperature, args.top_k), generator
    )
    print(ckpt.tokenizer.decode(out[0]))
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    run = Path(args.run)
    out = Path(args.out)
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    title = (
        f"nanogpt-machado · {summary['config']['name']} config · "
        f"{summary['parameters'] / 1e6:.2f}M params"
    )
    plot_loss_curve(run / "metrics.csv", out / "loss_curve.png", title)
    samples_to_markdown(
        run / "samples.jsonl",
        out / "samples.md",
        "Samples during training (temperature 0.8, top-k 40, fixed seed)",
    )
    for name in ("metrics.csv", "summary.json"):
        (out / name).write_text((run / name).read_text(encoding="utf-8"), encoding="utf-8")
    print(f"report written to {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="nanogpt-machado", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("download", help="download and clean the corpus")
    p.add_argument("--out", default="data")
    p.set_defaults(func=cmd_download)

    p = sub.add_parser("train", help="train a model")
    p.add_argument(
        "--config",
        default="cpu",
        help=f"preset ({', '.join(ConfigFactory.available_presets())}) or JSON path",
    )
    p.add_argument("--data", default="data/machado.txt")
    p.add_argument("--out", default="runs/latest")
    p.add_argument("--device", default="auto")
    p.add_argument("--prompt", default=DEFAULT_PROMPT)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("sample", help="generate text from a checkpoint")
    p.add_argument("--checkpoint", default="runs/latest/ckpt.pt")
    p.add_argument("--prompt", default=DEFAULT_PROMPT)
    p.add_argument("--tokens", type=int, default=500)
    p.add_argument("--temperature", type=float, default=0.8, help="0 means greedy decoding")
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.set_defaults(func=cmd_sample)

    p = sub.add_parser("report", help="plot the loss curve and render samples as markdown")
    p.add_argument("--run", default="runs/latest")
    p.add_argument("--out", default="results")
    p.set_defaults(func=cmd_report)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)
