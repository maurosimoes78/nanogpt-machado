import json

import pytest
import torch

from nanogpt_machado.checkpoint import load_checkpoint
from nanogpt_machado.cli import main


def test_train_sample_and_report_end_to_end(tmp_path, text, capsys):
    data = tmp_path / "corpus.txt"
    data.write_text(text, encoding="utf-8")
    run = tmp_path / "run"
    args = [
        "train",
        "--config",
        "tiny",
        "--data",
        str(data),
        "--out",
        str(run),
        "--device",
        "cpu",
        "--prompt",
        "Uma ",
    ]
    assert main(args) == 0

    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    assert summary["steps"] == 50
    lines = (run / "samples.jsonl").read_text(encoding="utf-8").splitlines()
    samples = [json.loads(line) for line in lines]
    assert [s["step"] for s in samples] == [0, 25, 50]
    assert all(s["text"].startswith("Uma ") for s in samples)

    ckpt = load_checkpoint(run / "ckpt.pt")
    assert ckpt.val_loss == pytest.approx(summary["best_val_loss"], abs=1e-3)
    probe = torch.tensor([ckpt.tokenizer.encode("Uma noite")])
    reloaded = load_checkpoint(run / "ckpt.pt")
    assert torch.equal(ckpt.model(probe)[0], reloaded.model(probe)[0])

    capsys.readouterr()
    assert (
        main(
            [
                "sample",
                "--checkpoint",
                str(run / "ckpt.pt"),
                "--prompt",
                "Uma ",
                "--tokens",
                "20",
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    assert capsys.readouterr().out.startswith("Uma ")

    pytest.importorskip("matplotlib")
    out = tmp_path / "results"
    assert main(["report", "--run", str(run), "--out", str(out)]) == 0
    assert (out / "loss_curve.png").stat().st_size > 0
    assert "## Step 50" in (out / "samples.md").read_text(encoding="utf-8")
