"""Export a trained model to ONNX."""

from pathlib import Path

import onnx
from ultralytics import YOLO

from road_damage_edge.detect import FEATURE_LAYER
from road_damage_edge.weights import ensure_weights


def export_onnx(weights: Path, image_size: int) -> Path:
    """Write the model next to its weights as a .onnx file with a fixed input size."""
    ensure_weights(weights)
    if weights.suffix != ".pt" or not weights.exists():
        raise FileNotFoundError(f"{weights} is not an existing .pt file")
    path = Path(YOLO(weights).export(format="onnx", imgsz=image_size, simplify=False, device="cpu"))
    add_features_output(path)
    return path


def add_features_output(path: Path) -> None:
    """Make the model also return the features that show whether a photo is unfamiliar."""
    model = onnx.load(path)
    graph = model.graph
    layer = [node for node in graph.node if node.name.startswith(f"/model.{FEATURE_LAYER}/")][-1]
    graph.node.append(
        onnx.helper.make_node("GlobalAveragePool", layer.output, ["features"], "/features/pool")
    )
    graph.output.append(
        onnx.helper.make_tensor_value_info("features", onnx.TensorProto.FLOAT, [1, None, 1, 1])
    )
    onnx.checker.check_model(model)
    onnx.save(model, path)
