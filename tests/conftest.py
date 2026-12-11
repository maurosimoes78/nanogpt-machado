import pytest
import torch

from nanogpt_machado.config import ConfigFactory
from nanogpt_machado.data import CharTokenizer, TokenSplits
from nanogpt_machado.model import GPT, ModelFactory

TEXT = (
    "Uma noite destas, vindo da cidade para o Engenho Novo, encontrei no trem da Central "
    "um rapaz aqui do bairro, que eu conheço de vista e de chapéu.\n"
) * 20


@pytest.fixture
def text() -> str:
    return TEXT


@pytest.fixture
def tokenizer() -> CharTokenizer:
    return CharTokenizer.from_text(TEXT)


@pytest.fixture
def tiny_config():
    return ConfigFactory.from_preset("tiny")


@pytest.fixture
def splits(tokenizer, tiny_config) -> TokenSplits:
    return TokenSplits.from_text(TEXT, tokenizer, tiny_config.train.val_fraction)


@pytest.fixture
def model(tokenizer, tiny_config) -> GPT:
    torch.set_num_threads(1)
    return ModelFactory.create(tiny_config.model.with_vocab(tokenizer.vocab_size), seed=0)
