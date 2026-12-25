"""Pick the photos that are most worth labelling and put them in a folder."""

import csv
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from road_damage_edge.config import Config
from road_damage_edge.data.check import read_label_file
from road_damage_edge.data.labels import CLASS_NAMES, Box
from road_damage_edge.detect import Detection, Detector, read_image
from road_damage_edge.unfamiliar import Memory

IMAGE_TYPES = {".jpg", ".jpeg", ".png"}
LIST_FILE = "queue.csv"
# Weak boxes show what the detector almost saw, so keep them while choosing.
WEAKEST_BOX = 0.01


@dataclass(frozen=True)
class Looks:
    """What the detector makes of many photos. Every list has one entry per photo."""

    photos: list[Path]
    detections: list[list[Detection]]
    directions: np.ndarray  # scaled features, see Memory
    distances: np.ndarray
    limit: float

    @property
    def unfamiliar(self) -> np.ndarray:
        return self.distances > self.limit

    @property
    def doubts(self) -> np.ndarray:
        """1 when the strongest box has a confidence of 0.5, and 0 when the detector is certain."""
        strongest = np.array(
            [max((box.confidence for box in boxes), default=0.0) for boxes in self.detections]
        )
        return 2 * np.minimum(strongest, 1 - strongest)


def find_images(folder: Path) -> list[Path]:
    found = sorted(path for path in folder.rglob("*") if path.suffix.lower() in IMAGE_TYPES)
    if not found:
        raise FileNotFoundError(f"no photos in {folder}")
    return found


def look_at(config: Config, photos: list[Path]) -> Looks:
    if not config.unfamiliar.memory:
        raise ValueError("set unfamiliar.memory in the config, the review queue needs it")
    detector = Detector.from_config(config.model.model_copy(update={"confidence": WEAKEST_BOX}))
    memory = Memory.fetch(config.unfamiliar.memory, config.model.weights)
    readable, views = [], []
    for photo in photos:
        try:
            image = read_image(photo)
        except ValueError as error:
            # One broken file should not stop a folder of thousands.
            print(f"skipped, {error}")
            continue
        readable.append(photo)
        views.append(detector.look(image))
    if not views:
        raise ValueError("none of the photos could be read")
    features = np.stack([view.features for view in views])
    return Looks(
        readable,
        [view.detections for view in views],
        memory.directions(features),
        memory.distance(features),
        memory.limit,
    )


def choose(looks: Looks, count: int, among: Sequence[int] | None = None) -> list[int]:
    """Choose photos that the detector doubts and that differ from each other.

    Unfamiliar photos go first. Familiar ones are only used when there are too few.
    """
    among = np.arange(len(looks.photos)) if among is None else np.asarray(among)
    unfamiliar = looks.unfamiliar[among]
    chosen: list[int] = []
    for candidates in (among[unfamiliar], among[~unfamiliar]):
        chosen += _spread_out(looks, candidates, count - len(chosen), chosen)
    return chosen


def _spread_out(
    looks: Looks, candidates: np.ndarray, count: int, chosen: Sequence[int]
) -> list[int]:
    """Repeatedly take the photo with the best mix of doubt and distance to the chosen ones."""
    # The small extra lets variety decide between photos without any box.
    doubts = looks.doubts[candidates] + 0.01
    directions = looks.directions[candidates]
    nearest = np.ones(len(candidates))
    for index in chosen:
        nearest = np.minimum(nearest, 1 - directions @ looks.directions[index])
    free = np.ones(len(candidates), dtype=bool)
    picked = []
    for _ in range(min(count, len(candidates))):
        best = int(np.argmax(np.where(free, doubts * nearest, -np.inf)))
        free[best] = False
        nearest = np.minimum(nearest, 1 - directions @ directions[best])
        picked.append(int(candidates[best]))
    return picked


def write_queue(looks: Looks, chosen: Sequence[int], folder: Path, confidence: float) -> None:
    """Copy the chosen photos, with the detector's boxes as suggestions."""
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"{folder} is not empty, choose a new folder")
    for name in ("images", "suggestions", "labels"):
        (folder / name).mkdir(parents=True, exist_ok=True)
    (folder / "classes.txt").write_text(
        "\n".join(CLASS_NAMES) + "\n", encoding="utf-8", newline="\n"
    )

    with (folder / LIST_FILE).open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["image", "source", "unfamiliar", "distance", "doubt"])
        for rank, index in enumerate(chosen, start=1):
            source = looks.photos[index]
            # The number keeps photos with the same name in different folders apart.
            name = f"{rank:04}_{source.stem}"
            shutil.copyfile(source, folder / "images" / f"{name}{source.suffix}")
            height, width = read_image(source).shape[:2]
            lines = [
                _to_box(detection, width, height).to_line() + "\n"
                for detection in looks.detections[index]
                if detection.confidence >= confidence
            ]
            (folder / "suggestions" / f"{name}.txt").write_text(
                "".join(lines), encoding="utf-8", newline="\n"
            )
            writer.writerow(
                [
                    f"{name}{source.suffix}",
                    source,
                    "yes" if looks.unfamiliar[index] else "no",
                    f"{looks.distances[index]:.3f}",
                    f"{looks.doubts[index]:.3f}",
                ]
            )


def _to_box(detection: Detection, width: int, height: int) -> Box:
    x1, y1, x2, y2 = detection.box
    return Box(
        CLASS_NAMES.index(detection.label),
        (x1 + x2) / 2 / width,
        (y1 + y2) / 2 / height,
        (x2 - x1) / width,
        (y2 - y1) / height,
    )


def read_labelled(folder: Path) -> tuple[list[Path], int]:
    """The photos of a queue that a person has checked, and how many are still open.

    A photo counts as checked when it has a label file. An empty file means "no damage".
    """
    if not (folder / LIST_FILE).exists():
        raise FileNotFoundError(f"{folder} is not a review queue")
    done, open_photos = [], 0
    for image in sorted((folder / "images").iterdir()):
        labels = folder / "labels" / f"{image.stem}.txt"
        if not labels.exists():
            open_photos += 1
            continue
        try:
            read_label_file(labels)
        except ValueError as error:
            raise ValueError(f"{labels}: {error}") from error
        done.append(image.resolve())
    return done, open_photos
