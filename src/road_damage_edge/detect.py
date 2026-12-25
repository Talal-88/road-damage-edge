"""Run the detector on a single image."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from road_damage_edge.config import ModelConfig
from road_damage_edge.weights import ensure_weights


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels


def read_image(path: Path) -> np.ndarray:
    """Read an image as a BGR array."""
    # cv2.imread cannot open non-ASCII paths on Windows, so decode the bytes instead.
    data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise ValueError(f"not a readable image: {path}")
    return image


def write_image(path: Path, image: np.ndarray) -> None:
    ok, data = cv2.imencode(path.suffix or ".jpg", image)
    if not ok:
        raise ValueError(f"could not encode image: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.tobytes())


class Detector:
    def __init__(self, model: YOLO, config: ModelConfig):
        self.model = model
        self.config = config

    @classmethod
    def from_config(cls, config: ModelConfig) -> "Detector":
        ensure_weights(config.weights)
        # For its own models, such as yolo11n.pt, Ultralytics does the download.
        config.weights.parent.mkdir(parents=True, exist_ok=True)
        # An ONNX file does not say what it is for, so name the task.
        return cls(YOLO(config.weights, task="detect"), config)

    def detect(self, image: np.ndarray) -> list[Detection]:
        """Return the detections in a BGR image, most confident first."""
        result = self.model.predict(
            image,
            imgsz=self.config.image_size,
            conf=self.config.confidence,
            iou=self.config.iou,
            device="cpu",
            verbose=False,
        )[0]
        boxes = result.boxes
        detections = [
            Detection(result.names[int(label)], float(confidence), tuple(box))
            for label, confidence, box in zip(
                boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist(), strict=True
            )
        ]
        return sorted(detections, key=lambda d: d.confidence, reverse=True)


def draw(image: np.ndarray, detections: list[Detection]) -> np.ndarray:
    """Return a copy of the image with labelled boxes."""
    canvas = image.copy()
    for detection in detections:
        x1, y1, x2, y2 = (round(value) for value in detection.box)
        text = f"{detection.label} {detection.confidence:.2f}"
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 165, 255), 2)
        cv2.putText(
            canvas, text, (x1, max(y1 - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2
        )
    return canvas
