"""Export a trained model to ONNX."""

from pathlib import Path

from ultralytics import YOLO

from road_damage_edge.weights import ensure_weights


def export_onnx(weights: Path, image_size: int) -> Path:
    """Write the model next to its weights as a .onnx file with a fixed input size."""
    ensure_weights(weights)
    if weights.suffix != ".pt" or not weights.exists():
        raise FileNotFoundError(f"{weights} is not an existing .pt file")
    return Path(YOLO(weights).export(format="onnx", imgsz=image_size, simplify=False, device="cpu"))
