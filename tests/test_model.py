import math

import pytest
import torch

from nanogpt_machado.config import ModelConfig
from nanogpt_machado.model import GPT


def test_forward_shapes(model, tokenizer):
    idx = torch.randint(tokenizer.vocab_size, (3, 20))
    logits, loss = model(idx)
    assert logits.shape == (3, 20, tokenizer.vocab_size)
    assert loss is None
    _, loss = model(idx, idx)
    assert loss.shape == ()


def test_initial_loss_is_close_to_uniform(model, tokenizer):
    torch.manual_seed(0)
    idx = torch.randint(tokenizer.vocab_size, (8, 32))
    targets = torch.randint(tokenizer.vocab_size, (8, 32))
    _, loss = model(idx, targets)
    assert loss.item() == pytest.approx(math.log(tokenizer.vocab_size), rel=0.05)


def test_attention_is_causal(model, tokenizer):
    """Changing the tokens from position t on must not change the logits before t."""
    model.eval()
    torch.manual_seed(1)
    idx = torch.randint(tokenizer.vocab_size, (1, 24))
    changed = idx.clone()
    changed[0, 15:] = (changed[0, 15:] + 1) % tokenizer.vocab_size
    with torch.no_grad():
        before, _ = model(idx)
        after, _ = model(changed)
    assert torch.allclose(before[0, :15], after[0, :15], atol=1e-6)
    assert not torch.allclose(before[0, 15:], after[0, 15:])


def test_causal_mask_buffer_is_lower_triangular(model):
    mask = model.blocks[0].attn.causal_mask[0, 0]
    assert torch.equal(mask, torch.tril(torch.ones_like(mask)))


def test_sequence_longer_than_block_size_is_rejected(model):
    with pytest.raises(ValueError, match="exceeds block_size"):
        model(torch.zeros((1, model.config.block_size + 1), dtype=torch.long))


def test_vocab_size_must_be_bound():
    with pytest.raises(ValueError, match="vocab_size"):
        GPT(ModelConfig())


def test_weights_are_tied(model):
    assert model.lm_head.weight is model.token_embedding.weight
