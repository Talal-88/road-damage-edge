"""Run the detector on a single image."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from road_damage_edge.config import ModelConfig
from road_damage_edge.weights import ensure_weights

# The last layer before the network starts to look for boxes. Its average describes the whole photo.
FEATURE_LAYER = 10


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels


@dataclass(frozen=True)
class View:
    """What the network makes of one photo."""

    detections: list[Detection]
    features: np.ndarray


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
        self._features: torch.Tensor | None = None
        if isinstance(model.model, torch.nn.Module):
            # Ultralytics copies the model. A bound method would be copied with it, and the features
            # would end up in the copy. A lambda is not copied.
            model.model.model[FEATURE_LAYER].register_forward_hook(
                lambda module, inputs, output: self._keep(output.mean((2, 3)))
            )
        else:
            model.add_callback("on_predict_start", self._watch_onnx)

    def _keep(self, features: torch.Tensor | None) -> None:
        self._features = features

    def _watch_onnx(self, predictor) -> None:
        # Ultralytics opens the file on the first photo and then keeps it open.
        if not predictor.model._forward_hooks:
            # "rde export" adds the features as a second output.
            predictor.model.register_forward_hook(
                lambda module, inputs, outputs: self._keep(
                    outputs[1] if isinstance(outputs, list | tuple) else None
                )
            )

    @classmethod
    def from_config(cls, config: ModelConfig) -> "Detector":
        ensure_weights(config.weights)
        # For its own models, such as yolo11n.pt, Ultralytics does the download.
        config.weights.parent.mkdir(parents=True, exist_ok=True)
        # An ONNX file does not say what it is for, so name the task.
        return cls(YOLO(config.weights, task="detect"), config)

    def detect(self, image: np.ndarray) -> list[Detection]:
        """Return the detections in a BGR image, most confident first."""
        return self._run(image)

    def look(self, image: np.ndarray) -> View:
        """Return the detections and the features.

        A square photo needs one run of the network, others need a second one. All training photos
        are square, so the grey border that Ultralytics adds makes other photos look unfamiliar.
        """
        detections = self._run(image)
        if image.shape[0] != image.shape[1]:
            self._run(mirror_to_square(image))
        if self._features is None:
            raise ValueError(
                f"{self.config.weights} has no features output, export it again with 'rde export'"
            )
        return View(detections, self._features.flatten().cpu().numpy().copy())

    def _run(self, image: np.ndarray) -> list[Detection]:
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


def mirror_to_square(image: np.ndarray) -> np.ndarray:
    """Fill the missing area with a mirror image of the photo."""
    height, width = image.shape[:2]
    down, right = max(width - height, 0), max(height - width, 0)
    return cv2.copyMakeBorder(
        image, down // 2, down - down // 2, right // 2, right - right // 2, cv2.BORDER_REFLECT_101
    )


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
