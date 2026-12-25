import numpy as np
import pytest

from road_damage_edge import corrupted_data
from road_damage_edge.corrupted_data import RobustTrainer


@pytest.fixture
def build(config, dataset):
    """Build a dataset the way a training run does."""
    overrides = {
        "model": str(config.train.base_weights),
        "data": str(dataset.root / "dataset.yaml"),
        "imgsz": 64,
        "device": "cpu",
        "project": str(dataset.root / "runs"),
    }

    def build(split, share):
        trainer = RobustTrainer(overrides=overrides, share=share)
        trainer.setup_model()
        return trainer.build_dataset(trainer.data[split], split, batch=4)

    return build


def test_only_the_chosen_share_is_corrupted(build, monkeypatch):
    calls = []

    def record(image, kind, level, name):
        calls.append((kind, level))
        return image

    monkeypatch.setattr(corrupted_data, "corrupt", record)
    np.random.seed(0)
    data = build("train", share=0.5)
    for _ in range(20):
        for i in range(len(data)):
            data._load_source(i)

    assert len(calls) / (20 * len(data)) == pytest.approx(0.5, abs=0.1)
    assert {kind for kind, _ in calls} == {"motion_blur", "glare", "low_light"}
    assert {level for _, level in calls} == {1, 2}


def test_training_photos_change_and_validation_photos_do_not(build):
    train, val = build("train", share=1.0), build("val", share=1.0)
    assert (train._load_source(0) != train._load_source(0)).any()
    np.testing.assert_array_equal(val._load_source(0), val._load_source(0))
    assert train[0]["img"].shape == (3, 64, 64)
