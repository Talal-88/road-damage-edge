from pathlib import Path

import pytest
from pydantic import ValidationError

from road_damage_edge.config import load_config

DEFAULT_CONFIG = Path(__file__).parents[1] / "configs" / "default.yaml"


def write(tmp_path, text):
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_default_config_is_valid():
    config = load_config(DEFAULT_CONFIG)
    assert config.model.weights == Path("weights/road-damage-robust.pt")
    assert config.model.image_size == 640


def test_missing_values_use_defaults(tmp_path):
    config = load_config(write(tmp_path, "model:\n  weights: a.pt\n"))
    assert config.model.confidence == 0.25


@pytest.mark.parametrize(
    "line",
    ["confidence: 1.5", "iou: -0.1", "image_size: 641", "confidance: 0.3"],
)
def test_bad_settings_are_rejected(tmp_path, line):
    path = write(tmp_path, f"model:\n  weights: a.pt\n  {line}\n")
    with pytest.raises(ValidationError):
        load_config(path)


def test_empty_file_is_rejected(tmp_path):
    with pytest.raises(ValidationError):
        load_config(write(tmp_path, ""))


def test_country_cannot_be_seen_and_unseen(tmp_path):
    text = "model:\n  weights: a.pt\ndata:\n  seen_countries: [India]\n"
    with pytest.raises(ValidationError, match="India"):
        load_config(write(tmp_path, text))
