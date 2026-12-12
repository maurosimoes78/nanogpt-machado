import dataclasses

import pytest
import torch

from nanogpt_machado.config import TrainConfig
from nanogpt_machado.model import ModelFactory
from nanogpt_machado.sampling import TopKSampling, generate
from nanogpt_machado.training import LanguageModelTrainer, TrainingCallback, cosine_learning_rate


def test_overfits_a_single_mini_batch(model, splits):
    batch = splits.get_batch("train", 4, 32, torch.Generator().manual_seed(0))
    optimizer = model.configure_optimizer(3e-3, 0.0)
    initial = model(batch.inputs, batch.targets)[1].item()
    for _ in range(300):
        _, loss = model(batch.inputs, batch.targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.05 * initial


def test_learning_rate_schedule():
    cfg = TrainConfig(max_iters=100, warmup_iters=10, learning_rate=1e-3, min_lr=1e-4)
    assert cosine_learning_rate(0, cfg) == pytest.approx(1e-4)
    assert cosine_learning_rate(9, cfg) == pytest.approx(1e-3)
    assert cosine_learning_rate(100, cfg) == pytest.approx(1e-4)
    rates = [cosine_learning_rate(s, cfg) for s in range(10, 101)]
    assert all(a >= b for a, b in zip(rates, rates[1:], strict=False))


class Recorder(TrainingCallback):
    def __init__(self):
        self.events = []

    def on_train_start(self, trainer):
        self.events.append("start")

    def on_evaluation(self, trainer, result):
        self.events.append(result.step)

    def on_train_end(self, trainer, history):
        self.events.append("end")


def _train(config, tokenizer, splits, callbacks=()):
    model = ModelFactory.create(config.model.with_vocab(tokenizer.vocab_size), seed=7)
    trainer = LanguageModelTrainer(model, splits, config.train, callbacks=list(callbacks))
    return model, trainer.fit()


def test_template_method_order_and_loss_decreases(tiny_config, tokenizer, splits):
    recorder = Recorder()
    _, history = _train(tiny_config, tokenizer, splits, [recorder])
    assert recorder.events == ["start", 0, 25, 50, "end"]
    assert len(history.step_losses) == tiny_config.train.max_iters
    assert history.evaluations[-1].train_loss < 0.8 * history.evaluations[0].train_loss


def test_training_is_deterministic_with_a_seed(tiny_config, tokenizer, splits):
    model_a, history_a = _train(tiny_config, tokenizer, splits)
    model_b, history_b = _train(tiny_config, tokenizer, splits)
    assert history_a.step_losses == history_b.step_losses
    for pa, pb in zip(model_a.parameters(), model_b.parameters(), strict=True):
        assert torch.equal(pa, pb)

    start = torch.tensor([tokenizer.encode("Uma ")])
    outputs = [
        generate(m, start, 30, TopKSampling(5, 1.0), torch.Generator().manual_seed(3))
        for m in (model_a, model_b)
    ]
    assert torch.equal(outputs[0], outputs[1])


def test_different_seed_changes_the_run(tiny_config, tokenizer, splits):
    _, history_a = _train(tiny_config, tokenizer, splits)
    other = dataclasses.replace(tiny_config, train=dataclasses.replace(tiny_config.train, seed=1))
    _, history_b = _train(other, tokenizer, splits)
    assert history_a.step_losses != history_b.step_losses
