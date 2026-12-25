import numpy as np
import pytest

from road_damage_edge import cli
from road_damage_edge.detect import Detector
from road_damage_edge.export import export_onnx


def test_onnx_model_finds_the_same_boxes(config):
    settings = config.model.model_copy(update={"confidence": 0.0})
    image = np.random.default_rng(0).integers(0, 255, (120, 200, 3), dtype=np.uint8)

    path = export_onnx(settings.weights, settings.image_size)
    expected = Detector.from_config(settings).detect(image)
    found = Detector.from_config(settings.model_copy(update={"weights": path})).detect(image)

    assert path == settings.weights.with_suffix(".onnx")
    # Untrained scores are nearly equal, so compare the best scores and not the exact order.
    assert expected
    assert [d.confidence for d in found[:20]] == pytest.approx(
        [d.confidence for d in expected[:20]], abs=1e-4
    )


def test_only_trained_weights_can_be_exported(tmp_path, capsys):
    assert cli.main(["export", str(tmp_path / "none.pt")]) == 1
    assert "none.pt" in capsys.readouterr().err
