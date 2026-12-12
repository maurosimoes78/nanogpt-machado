import json

import pytest

from nanogpt_machado.config import ConfigFactory, ModelConfig, TrainConfig


def test_bundled_presets_are_valid():
    presets = ConfigFactory.available_presets()
    assert {"tiny", "cpu", "gpu"} <= set(presets)
    for name in presets:
        assert ConfigFactory.from_preset(name).name == name


def test_create_accepts_a_json_file(tmp_path):
    path = tmp_path / "mine.json"
    path.write_text(json.dumps({"name": "mine", "model": {"n_layer": 1, "n_head": 2, "n_embd": 8}}))
    config = ConfigFactory.create(str(path))
    assert (config.name, config.model.n_layer, config.model.n_embd) == ("mine", 1, 8)
    assert config.train == TrainConfig()


def test_unknown_preset_and_keys_are_rejected():
    with pytest.raises(ValueError, match="unknown preset"):
        ConfigFactory.from_preset("huge")
    with pytest.raises(ValueError, match="unknown ModelConfig keys"):
        ConfigFactory.from_dict({"model": {"n_layers": 3}})


@pytest.mark.parametrize("kwargs", [{"n_embd": 30, "n_head": 4}, {"dropout": 1.0}, {"n_layer": 0}])
def test_invalid_model_config(kwargs):
    with pytest.raises(ValueError):
        ModelConfig(**kwargs)


@pytest.mark.parametrize(
    "kwargs", [{"eval_interval": 0}, {"warmup_iters": -1}, {"sample_interval": 30}]
)
def test_invalid_train_config(kwargs):
    with pytest.raises(ValueError):
        TrainConfig(**kwargs)


def test_round_trip_through_dict():
    config = ConfigFactory.from_preset("gpu")
    assert ConfigFactory.from_dict(config.to_dict()) == config
