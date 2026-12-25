"""Measure accuracy on clean and corrupted photos."""

import json
from functools import partial
from pathlib import Path

import numpy as np
from ultralytics import YOLO
from ultralytics.data.dataset import YOLODataset
from ultralytics.models.yolo.detect import DetectionValidator

from road_damage_edge.config import Config
from road_damage_edge.corrupt import CORRUPTIONS, LEVELS, corrupt
from road_damage_edge.data.labels import CLASS_NAMES
from road_damage_edge.data.splits import DATASET_FILE
from road_damage_edge.weights import ensure_weights

CONDITIONS = [None, *((kind, level) for kind in CORRUPTIONS for level in LEVELS)]


class Corrupted(YOLODataset):
    """Corrupts every photo in the same way."""

    kind: str
    level: int

    def _load_source(self, i: int) -> np.ndarray:
        # The photo's name decides the details, so every model sees exactly the same pictures.
        name = Path(self.im_files[i]).stem
        return corrupt(super()._load_source(i), self.kind, self.level, name)


class CorruptedValidator(DetectionValidator):
    def __init__(self, *args, kind: str, level: int, **kwargs):
        self.kind, self.level = kind, level
        super().__init__(*args, **kwargs)

    def build_dataset(self, img_path, mode="val", batch=None):
        dataset = super().build_dataset(img_path, mode, batch)
        dataset.__class__ = Corrupted
        dataset.kind, dataset.level = self.kind, self.level
        return dataset


def condition_name(condition: tuple[str, int] | None) -> str:
    return "clean" if condition is None else f"{condition[0]}_{condition[1]}"


def measure(
    model: YOLO,
    dataset: Path,
    split: str,
    config: Config,
    device: str = "cpu",
    condition: tuple[str, int] | None = None,
    **overrides,
) -> dict:
    """Score a model on one split under one condition."""
    validator = None  # the standard one
    if condition:
        validator = partial(CorruptedValidator, kind=condition[0], level=condition[1])
    metrics = model.val(
        validator=validator,
        data=str(dataset),
        split=split,
        imgsz=config.model.image_size,
        # By default Ultralytics adds a border and scores .pt files at 672 pixels, not 640.
        # ONNX files cannot do that, so the two would not be comparable.
        rect=False,
        batch=config.train.batch,
        device=device,
        plots=False,
        verbose=False,
        **overrides,
    )
    box = metrics.box
    return {
        "map50": round(float(box.map50), 4),
        "map50_95": round(float(box.map), 4),
        "precision": round(float(box.mp), 4),
        "recall": round(float(box.mr), 4),
        "ap50_per_class": {
            CLASS_NAMES[int(index)]: round(float(ap), 4)
            for index, ap in zip(box.ap_class_index, box.ap50, strict=True)
        },
    }


def evaluate(
    config: Config, weights: Path, split: str = "val", device: str = "cpu", **overrides
) -> dict:
    """Score one model on a split, clean and under every corruption."""
    ensure_weights(weights)
    if not weights.exists():
        raise FileNotFoundError(f"{weights} is missing")
    model = YOLO(weights, task="detect")
    dataset = config.data.root / DATASET_FILE
    return {
        "weights": weights.name,
        "split": split,
        "photos": len((config.data.root / "splits" / f"{split}.txt").read_text().splitlines()),
        "image_size": config.model.image_size,
        "scores": {
            condition_name(condition): measure(
                model, dataset, split, config, device, condition, **overrides
            )
            for condition in CONDITIONS
        },
    }


def save_result(result: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")


def print_result(result: dict) -> None:
    print(f"{result['split']} split, {result['photos']} photos")
    print(f"{'condition':<16}{'mAP50':>8}{'mAP50-95':>10}{'precision':>11}{'recall':>8}")
    for name, score in result["scores"].items():
        print(
            f"{name:<16}{score['map50']:>8.3f}{score['map50_95']:>10.3f}"
            f"{score['precision']:>11.3f}{score['recall']:>8.3f}"
        )
