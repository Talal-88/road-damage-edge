import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ultralytics import YOLO

from road_damage_edge import cli, explain_score
from road_damage_edge.config import ModelConfig
from road_damage_edge.detect import read_image, write_image
from road_damage_edge.explain import Explainer, _fit, draw_heat
from road_damage_edge.explain_score import blur, hide


@pytest.fixture(scope="module")
def model():
    # With random weights, about one model in twelve gives an empty heatmap.
    torch.manual_seed(0)
    return YOLO("yolo11n.yaml")


@pytest.fixture
def image():
    return np.random.default_rng(0).integers(0, 255, (120, 200, 3), dtype=np.uint8)


@pytest.mark.parametrize("confidence", [0.0, 1.0])
def test_heatmap_fits_the_photo_even_without_a_detection(model, image, confidence):
    config = ModelConfig(weights="unused.pt", image_size=64, confidence=confidence)
    heat = Explainer(model, config).explain(image)
    assert heat.values.shape == image.shape[:2]
    assert heat.values.min() >= 0
    assert 0 < heat.values.max() <= 1
    assert heat.label in model.names.values()
    assert 0 < heat.confidence < 1


@pytest.mark.parametrize("shape", [(100, 200), (200, 100)])
def test_heat_stays_in_place_when_the_border_is_removed(shape):
    # The network sees 64 x 64 pixels, and half of them are border. Heat one corner of the photo.
    padded = np.zeros((64, 64), dtype=np.float32)
    top, left = (16, 0) if shape[0] < shape[1] else (0, 16)
    padded[top : top + 8, left : left + 8] = 5
    heat = _fit(padded, (64, 64), shape)
    assert heat.shape == shape
    assert heat[5, 5] == pytest.approx(1)
    assert heat[60:, 60:].max() == 0


def test_drawing_leaves_cold_areas_and_the_original_alone(image):
    before = image.copy()
    heat = np.zeros(image.shape[:2], dtype=np.float32)
    heat[:50] = 1
    drawn = draw_heat(image, heat)
    np.testing.assert_array_equal(image, before)
    np.testing.assert_array_equal(drawn[50:], image[50:])
    assert (drawn[:50] != image[:50]).any()


def test_hiding_changes_only_the_hottest_tenth(image):
    heat = np.zeros(image.shape[:2], dtype=np.float32)
    heat[:12] = 1
    hidden = hide(image, blur(image), heat)
    np.testing.assert_array_equal(hidden[12:], image[12:])
    assert (hidden[:12] != image[:12]).any(axis=(1, 2)).all()


def test_onnx_models_are_refused():
    model = SimpleNamespace(model="model.onnx")
    with pytest.raises(ValueError, match="needs a PyTorch model"):
        Explainer(model, ModelConfig(weights="model.onnx"))


def test_cli_saves_a_heatmap(tmp_path, image):
    YOLO("yolo11n.yaml").save(tmp_path / "model.pt")
    config = tmp_path / "config.yaml"
    weights = (tmp_path / "model.pt").as_posix()
    config.write_text(f"model:\n  weights: {weights}\n  image_size: 64\n", encoding="utf-8")
    photo, output = tmp_path / "in.png", tmp_path / "heat.png"
    write_image(photo, image)
    assert cli.main(["detect", str(photo), "--config", str(config), "--heatmap", str(output)]) == 0
    assert read_image(output).shape == image.shape


def test_cli_scores_the_heatmaps(tmp_path, config, monkeypatch, capsys):
    settings = config.model_copy(
        update={"model": config.model.model_copy(update={"confidence": 0.0})}
    )
    file = tmp_path / "config.yaml"
    file.write_text(settings.model_dump_json(), encoding="utf-8")
    output = tmp_path / "scores.json"
    # An untrained model finds only very weak boxes, so accept those too.
    monkeypatch.setattr(explain_score, "WEAKEST_BOX", 0.0)

    assert cli.main(["test-heatmap", str(output), "--photos", "3", "--config", str(file)]) == 0

    report = json.loads(output.read_text())
    assert report["photos"] == 1  # the test split has two photos, and the first only lends its map
    assert set(report["mean_drop"]) == {"heatmap", "grad_cam", "other_photo"}
    assert "Plain Grad-CAM" in capsys.readouterr().out
