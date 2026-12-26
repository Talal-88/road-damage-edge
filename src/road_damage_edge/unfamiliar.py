"""Tell whether a photo looks like the training photos."""

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from road_damage_edge.detect import Detector, read_image
from road_damage_edge.weights import ensure_weights


@dataclass(frozen=True)
class Memory:
    """Features of training photos, and how far from them a normal photo can be."""

    photos: np.ndarray  # one row per training photo, scaled to length 1
    mean: np.ndarray
    spread: np.ndarray
    neighbours: int
    limit: float
    model: str  # SHA-256 of the weights file that made the features

    @classmethod
    def build(
        cls,
        training: np.ndarray,
        validation: np.ndarray,
        neighbours: int,
        false_alarms: float,
        model: str,
    ) -> "Memory":
        """Set the limit so that the given share of validation photos is flagged by mistake."""
        if len(training) < neighbours:
            raise ValueError(f"{len(training)} photos are too few for {neighbours} neighbours")
        mean, spread = training.mean(axis=0), training.std(axis=0) + 1e-6
        photos = _unit((training - mean) / spread).astype(np.float32)
        memory = cls(photos, mean, spread, neighbours, 0.0, model)
        limit = float(np.quantile(memory.distance(validation), 1 - false_alarms))
        return cls(photos, mean, spread, neighbours, limit, model)

    def distance(self, features: np.ndarray) -> np.ndarray:
        """Cosine distance to the nearest training photos, for one row of features per photo.

        This uses the last of the nearest photos, so one odd training photo cannot hide a new one.
        """
        similarity = self.directions(features) @ self.photos.T
        return 1 - np.partition(similarity, -self.neighbours, axis=1)[:, -self.neighbours]

    def directions(self, features: np.ndarray) -> np.ndarray:
        """Scale features so that the product of two rows is their cosine similarity."""
        return _unit((features - self.mean) / self.spread)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as file:
            np.savez_compressed(
                file,
                photos=self.photos.astype(np.float16),
                mean=self.mean,
                spread=self.spread,
                neighbours=self.neighbours,
                limit=self.limit,
                model=self.model,
            )

    @classmethod
    def fetch(cls, path: Path, weights: Path) -> "Memory":
        """Like load, but download a published file first if it is missing."""
        ensure_weights(path)
        return cls.load(path, weights)

    @classmethod
    def load(cls, path: Path, weights: Path) -> "Memory":
        """Read a memory file and check that it was made with these weights."""
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing, run 'rde learn-familiar' first")
        with np.load(path, allow_pickle=False) as data:
            memory = cls(
                data["photos"].astype(np.float32),
                data["mean"],
                data["spread"],
                int(data["neighbours"]),
                float(data["limit"]),
                str(data["model"]),
            )
        if memory.model != fingerprint(weights):
            raise ValueError(
                f"{path} was made with a different model than {weights}. Set unfamiliar.memory to "
                "the file for this model, or leave it empty to skip the check"
            )
        return memory


def _unit(rows: np.ndarray) -> np.ndarray:
    return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-12)


def fingerprint(weights: Path) -> str:
    return hashlib.sha256(weights.read_bytes()).hexdigest()


def collect_features(detector: Detector, photos: Iterable[Path]) -> np.ndarray:
    return np.stack([detector.look(read_image(path)).features for path in photos])
