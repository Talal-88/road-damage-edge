"""Project settings, loaded from a YAML file."""

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field


class _Section(BaseModel):
    # Reject unknown keys, so a typo in the YAML fails instead of being ignored.
    model_config = ConfigDict(extra="forbid", frozen=True)


class ModelConfig(_Section):
    weights: Path
    image_size: int = Field(default=640, gt=0, multiple_of=32)
    confidence: float = Field(default=0.25, ge=0, le=1)
    iou: float = Field(default=0.7, ge=0, le=1)


class Config(_Section):
    model: ModelConfig


def load_config(path: Path) -> Config:
    """Read and validate a YAML config file."""
    with path.open(encoding="utf-8") as file:
        return Config.model_validate(yaml.safe_load(file))
