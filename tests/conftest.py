import cv2
import numpy as np
import pytest
import torch
from ultralytics import YOLO

from road_damage_edge.config import Config, DataConfig, ModelConfig, TrainConfig
from road_damage_edge.data.prepare import prepare


@pytest.fixture
def dataset(tmp_path):
    """Two tiny countries on disk, prepared with the real pipeline."""
    rng = np.random.default_rng(0)
    for country in ("Japan", "India"):
        for folder in ("images", "labels_xml"):
            (tmp_path / "raw" / country / folder).mkdir(parents=True)
        for i in range(20):
            small = rng.integers(0, 255, (12, 12, 3), dtype=np.uint8)
            image = cv2.resize(small, (128, 128), interpolation=cv2.INTER_CUBIC)
            name = f"{country}_{i:04}"
            cv2.imwrite(str(tmp_path / "raw" / country / "images" / f"{name}.jpg"), image)
            code = "D40" if i == 0 else "D00"
            (tmp_path / "raw" / country / "labels_xml" / f"{name}.xml").write_text(
                "<annotation><size><width>128</width><height>128</height></size><object>"
                f"<name>{code}</name><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>50</xmax>"
                "<ymax>50</ymax></bndbox></object></annotation>"
            )
    config = DataConfig(root=tmp_path, seen_countries=("Japan",), unseen_countries=("India",))
    prepare(config)
    return config


@pytest.fixture
def config(dataset, tmp_path):
    """Two epochs on the tiny generated dataset, starting from an untrained model."""
    weights = tmp_path / "untrained.pt"
    torch.manual_seed(0)  # the same untrained model every time
    YOLO("yolo11n.yaml").save(weights)
    return Config(
        model=ModelConfig(weights=weights, image_size=64),
        data=dataset,
        train=TrainConfig(base_weights=weights, epochs=2, batch=8),
    )
