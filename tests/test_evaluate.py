import json
from pathlib import Path

import numpy as np
import pytest
from ultralytics.models.yolo.detect import DetectionValidator

from road_damage_edge import evaluate as module
from road_damage_edge.corrupt import corrupt
from road_damage_edge.detect import read_image
from road_damage_edge.evaluate import CorruptedValidator, evaluate, print_result, save_result


def test_every_condition_is_scored(config, tmp_path, capsys, monkeypatch):
    # Three of the ten conditions keep the test short.
    monkeypatch.setattr(module, "CONDITIONS", [None, ("glare", 1), ("low_light", 3)])
    result = evaluate(config, config.model.weights, "test", workers=0)

    assert result["photos"] == 2
    assert list(result["scores"]) == ["clean", "glare_1", "low_light_3"]
    assert all(0 <= score["map50"] <= 1 for score in result["scores"].values())

    save_result(result, tmp_path / "results" / "a.json")
    assert json.loads((tmp_path / "results" / "a.json").read_text()) == result
    print_result(result)
    assert "low_light_3" in capsys.readouterr().out


def test_models_are_scored_at_the_configured_size(config, monkeypatch):
    monkeypatch.setattr(module, "CONDITIONS", [None, ("glare", 1)])
    sizes = set()
    preprocess = DetectionValidator.preprocess

    def spy(self, batch):
        sizes.add(tuple(batch["img"].shape[2:]))
        return preprocess(self, batch)

    monkeypatch.setattr(DetectionValidator, "preprocess", spy)
    evaluate(config, config.model.weights, "test", workers=0)
    assert sizes == {(64, 64)}


def test_all_kinds_and_levels_are_covered():
    names = [module.condition_name(condition) for condition in module.CONDITIONS]
    assert len(set(names)) == 10
    assert names[0] == "clean"


def test_photo_is_corrupted_by_its_own_name(config, dataset):
    validator = CorruptedValidator(
        args={"model": str(config.model.weights), "imgsz": 64, "split": "test"},
        kind="motion_blur",
        level=2,
    )
    validator.stride = 32
    validator.data = {"names": {0: "a", 1: "b", 2: "c"}, "nc": 3, "channels": 3}
    data = validator.build_dataset(str(dataset.root / "splits" / "test.txt"), batch=2)
    path = Path(data.im_files[0])

    original = read_image(path)
    expected = corrupt(original, "motion_blur", 2, path.stem)
    np.testing.assert_array_equal(data._load_source(0), expected)


def test_missing_weights_are_reported(config, tmp_path):
    with pytest.raises(FileNotFoundError, match="best.pt"):
        evaluate(config, tmp_path / "best.pt")
