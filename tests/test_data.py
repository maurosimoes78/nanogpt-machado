import pytest
import torch

from nanogpt_machado.data import CharTokenizer, TokenSplits


def test_tokenizer_round_trip(tokenizer, text):
    ids = tokenizer.encode(text)
    assert tokenizer.decode(ids) == text
    assert tokenizer.decode(torch.tensor(ids)) == text
    assert tokenizer.vocab_size == len(set(text))


def test_tokenizer_rejects_unknown_characters(tokenizer):
    with pytest.raises(ValueError, match="not in the vocabulary"):
        tokenizer.encode("€")


def test_tokenizer_rejects_duplicate_alphabet():
    with pytest.raises(ValueError):
        CharTokenizer("abca")


def test_batches_are_shifted_by_one(splits):
    gen = torch.Generator().manual_seed(0)
    batch = splits.get_batch("train", batch_size=4, block_size=16, generator=gen)
    assert batch.inputs.shape == batch.targets.shape == (4, 16)
    assert torch.equal(batch.inputs[:, 1:], batch.targets[:, :-1])


def test_split_sizes(splits, text):
    assert splits.split_size("train") + splits.split_size("val") == len(text) == len(splits)
    assert splits.split_size("val") == pytest.approx(0.1 * len(text), abs=1)


def test_batch_requires_enough_tokens():
    small = TokenSplits.from_text("abcdefghij" * 2, CharTokenizer.from_text("abcdefghij"), 0.5)
    with pytest.raises(ValueError, match="need more than"):
        small.get_batch("val", 1, block_size=10)
