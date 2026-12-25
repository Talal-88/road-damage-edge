import numpy as np
import onnx
import pytest

from road_damage_edge import cli
from road_damage_edge.detect import Detector
from road_damage_edge.export import export_onnx
from road_damage_edge.quantize import pick_photos, quantize, to_input


@pytest.fixture
def exported(config):
    return export_onnx(config.model.weights, config.model.image_size)


def test_int8_model_is_smaller_and_still_runs(config, exported, tmp_path, capsys):
    settings = tmp_path / "config.yaml"
    settings.write_text(
        f"model:\n  weights: {exported.as_posix()}\n"
        f"data:\n  root: {config.data.root.as_posix()}\nquantize:\n  photos: 4\n",
        encoding="utf-8",
    )
    output = tmp_path / "int8.onnx"

    assert cli.main(["quantize", str(exported), str(output), "--config", str(settings)]) == 0

    assert "4 photos" in capsys.readouterr().out
    assert output.stat().st_size < exported.stat().st_size / 2
    model = config.model.model_copy(update={"weights": output, "confidence": 0.0})
    image = np.random.default_rng(0).integers(0, 255, (120, 200, 3), dtype=np.uint8)
    assert Detector.from_config(model).detect(image)


def test_box_math_and_scores_stay_in_float(config, exported, tmp_path):
    photos = pick_photos(config.data.root / "splits" / "train.txt", 2, seed=0)
    quantize(exported, tmp_path / "int8.onnx", photos)
    graph = onnx.load(tmp_path / "int8.onnx").graph

    # A quantized layer takes its input from a DequantizeLinear node.
    dequantized = {
        name for node in graph.node if node.op_type == "DequantizeLinear" for name in node.output
    }
    float_layers = [
        node.name
        for node in graph.node
        if node.op_type == "Conv" and not set(node.input[1:2]) & dequantized
    ]
    assert len(float_layers) == 7  # three box outputs, three score outputs, and the box decoder
    assert all(name.startswith("/model.23/") for name in float_layers)


def test_other_architectures_are_rejected(config, exported, tmp_path):
    model = onnx.load(exported)
    for node in model.graph.node:
        node.name = node.name.replace("model.23", "model.99")
    onnx.save(model, tmp_path / "other.onnx")
    photos = pick_photos(config.data.root / "splits" / "train.txt", 2, seed=0)
    with pytest.raises(ValueError, match="YOLO11"):
        quantize(tmp_path / "other.onnx", tmp_path / "int8.onnx", photos)


def test_network_input_is_rgb_from_zero_to_one():
    blue = np.zeros((10, 20, 3), dtype=np.uint8)
    blue[:, :, 0] = 255
    batch = to_input(blue, 32)
    assert batch.shape == (1, 3, 32, 32)
    assert batch.dtype == np.float32
    np.testing.assert_array_equal(batch[0, :, 0, 0], [0, 0, 1])


def test_photo_choice_is_repeatable(tmp_path):
    names = tmp_path / "train.txt"
    names.write_text("\n".join(f"{i}.jpg" for i in range(50)), encoding="utf-8")
    assert pick_photos(names, 5, seed=0) == pick_photos(names, 5, seed=0)
    assert len(set(pick_photos(names, 80, seed=0))) == 50
