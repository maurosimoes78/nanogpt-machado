import pytest
import torch

from nanogpt_machado.sampling import (
    GreedySampling,
    TemperatureSampling,
    TopKSampling,
    generate,
    make_strategy,
)


def test_greedy_picks_argmax():
    logits = torch.tensor([[0.1, 3.0, -1.0], [5.0, 0.0, 0.0]])
    assert GreedySampling().next_token(logits, None).tolist() == [[1], [0]]


def test_top_k_never_leaves_the_top_k():
    logits = torch.tensor([[4.0, 3.0, 2.0, 1.0, 0.0]]).repeat(500, 1)
    gen = torch.Generator().manual_seed(0)
    picks = TopKSampling(k=2, temperature=5.0).next_token(logits, gen)
    assert set(picks.flatten().tolist()) == {0, 1}


def test_top_k_keeps_exactly_k_tokens_on_ties():
    logits = torch.zeros((300, 6))
    picks = TopKSampling(k=2).next_token(logits, torch.Generator().manual_seed(0))
    assert len(set(picks.flatten().tolist())) == 2


def test_low_temperature_approaches_greedy():
    logits = torch.tensor([[1.0, 2.0, 1.5]]).repeat(200, 1)
    gen = torch.Generator().manual_seed(0)
    picks = TemperatureSampling(0.01).next_token(logits, gen)
    assert (picks == 1).all()


def test_strategy_factory():
    assert isinstance(make_strategy(0, 40), GreedySampling)
    assert isinstance(make_strategy(0.8, 40), TopKSampling)
    assert type(make_strategy(0.8, None)) is TemperatureSampling
    with pytest.raises(ValueError):
        TemperatureSampling(-1)


def test_generate_extends_and_crops_context(model):
    start = torch.zeros((2, 1), dtype=torch.long)
    out = generate(model, start, model.config.block_size + 5, GreedySampling())
    assert out.shape == (2, model.config.block_size + 6)
    assert model.training  # generate restores the previous mode
