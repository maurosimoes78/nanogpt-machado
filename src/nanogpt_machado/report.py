"""Turn a run's metrics and samples into the artifacts shown in the README."""

from __future__ import annotations

import csv
import json
from pathlib import Path


def read_metrics(path: Path) -> list[dict[str, float]]:
    with path.open(encoding="utf-8") as handle:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(handle)]


def plot_loss_curve(metrics_csv: Path, out_png: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = read_metrics(metrics_csv)
    steps = [r["step"] for r in rows]
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=120)
    ax.plot(steps, [r["train_loss"] for r in rows], label="train", linewidth=2)
    ax.plot(steps, [r["val_loss"] for r in rows], label="validation", linewidth=2)
    ax.set_xlabel("training step")
    ax.set_ylabel("cross-entropy loss (nats / char)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def samples_to_markdown(samples_jsonl: Path, out_md: Path, header: str) -> None:
    lines = [f"# {header}", ""]
    for raw in samples_jsonl.read_text(encoding="utf-8").splitlines():
        record = json.loads(raw)
        lines += [
            f"## Step {record['step']} (val loss {record['val_loss']:.3f})",
            "",
            "```text",
            record["text"],
            "```",
            "",
        ]
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")
