"""Project settings, loaded from a YAML file."""

from pathlib import Path
from typing import Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Section(BaseModel):
    # Reject unknown keys, so a typo in the YAML fails instead of being ignored.
    model_config = ConfigDict(extra="forbid", frozen=True)


class ModelConfig(_Section):
    weights: Path
    image_size: int = Field(default=640, gt=0, multiple_of=32)
    confidence: float = Field(default=0.25, ge=0, le=1)
    iou: float = Field(default=0.7, ge=0, le=1)


class DataConfig(_Section):
    root: Path = Path("data")
    # Used for training, validation and the normal test.
    seen_countries: tuple[str, ...] = ("Japan", "United_States", "Czech", "China_MotorBike")
    # Never trained on, only used to test unfamiliar roads.
    unseen_countries: tuple[str, ...] = ("India", "China_Drone")
    # Share of each seen country used for validation, and again for the test.
    holdout: float = Field(default=0.1, gt=0, lt=0.5)
    seed: int = 0

    @model_validator(mode="after")
    def countries_do_not_overlap(self) -> Self:
        if both := set(self.seen_countries) & set(self.unseen_countries):
            raise ValueError(f"countries are both seen and unseen: {', '.join(sorted(both))}")
        return self


class TrainConfig(_Section):
    base_weights: Path = Path("weights/yolo11n.pt")
    epochs: int = Field(default=100, gt=0)
    # Stop when validation has not improved for this many epochs.
    patience: int = Field(default=20, gt=0)
    batch: int = Field(default=32, gt=0)
    seed: int = 0
    # Share of the training photos that get blur, glare or low light. Used by robust runs only.
    corrupted_share: float = Field(default=0.5, gt=0, le=1)


class QuantizeConfig(_Section):
    # Training photos used to measure the range of values in every layer.
    photos: int = Field(default=64, gt=0)
    seed: int = 0


class UnfamiliarConfig(_Section):
    # Made by "rde learn-familiar". Leave empty to skip the check.
    memory: Path | None = None
    # Training photos to remember.
    photos: int = Field(default=3000, gt=0)
    neighbours: int = Field(default=10, gt=0)
    # Share of normal photos that may be flagged by mistake.
    false_alarms: float = Field(default=0.05, gt=0, lt=1)
    seed: int = 0


class RetrainConfig(_Section):
    # Old training photos that are mixed in, so the model forgets less of them.
    old_photos: int = Field(default=1000, ge=0)
    epochs: int = Field(default=30, gt=0)
    seed: int = 0


class DemoConfig(_Section):
    # Shown next to the model above, to compare the two.
    compressed: Path = Path("weights/road-damage-robust-int8.onnx")
    # The memory file of that model. Only the online demo needs it.
    compressed_memory: Path = Path("weights/road-damage-robust-int8-memory.npz")


class Config(_Section):
    model: ModelConfig
    data: DataConfig = DataConfig()
    train: TrainConfig = TrainConfig()
    quantize: QuantizeConfig = QuantizeConfig()
    unfamiliar: UnfamiliarConfig = UnfamiliarConfig()
    retrain: RetrainConfig = RetrainConfig()
    demo: DemoConfig = DemoConfig()


def load_config(path: Path) -> Config:
    """Read and validate a YAML config file."""
    with path.open(encoding="utf-8") as file:
        return Config.model_validate(yaml.safe_load(file))
