from dataclasses import replace

import numpy as np
import pytest

from road_damage_edge import cli
from road_damage_edge.data.splits import read_split
from road_damage_edge.detect import Detector, read_image
from road_damage_edge.export import export_onnx
from road_damage_edge.quantize import quantize
from road_damage_edge.unfamiliar import Memory


def build(training, validation, neighbours=3, false_alarms=0.1):
    return Memory.build(training, validation, neighbours, false_alarms, "model")


@pytest.fixture
def normal():
    """Points that lie in one direction from the origin, with some noise."""
    rng = np.random.default_rng(0)
    return lambda count: rng.normal([5, 5, 0, 0], [1, 1, 0.1, 0.1], (count, 4))


def test_limit_gives_the_chosen_share_of_false_alarms(normal):
    validation = normal(200)
    memory = build(normal(300), validation)
    assert (memory.distance(validation) > memory.limit).mean() == pytest.approx(0.1, abs=0.01)


def test_new_kinds_of_photos_are_further_away():
    rng = np.random.default_rng(0)
    # Known photos come in two kinds, so the average photo is not a good example of either.
    kinds = np.array([[4, 0, 0, 0], [0, 4, 0, 0]])[rng.integers(0, 2, 300)]
    known = kinds + rng.normal(0, 0.3, (300, 4))
    memory = build(known[:200], known[200:])
    new = np.array([[4, 4, 0, 0], [0, 0, 4, 4]]) + rng.normal(0, 0.3, (2, 4))
    assert (memory.distance(new) > memory.limit).all()


def test_one_odd_training_photo_does_not_hide_a_new_one(normal):
    odd = np.array([[-5.0, 5.0, 3.0, -3.0]])
    memory = build(np.vstack([normal(200), odd]), normal(100))
    assert memory.distance(odd)[0] > memory.limit


def test_too_few_photos_are_rejected(normal):
    with pytest.raises(ValueError, match="too few"):
        build(normal(2), normal(5))


def test_memory_belongs_to_one_model(tmp_path, normal):
    weights, path = tmp_path / "model.pt", tmp_path / "memory.npz"
    weights.write_bytes(b"model")
    build(normal(20), normal(10)).save(path)
    with pytest.raises(ValueError, match="different model"):
        Memory.load(path, weights)
    with pytest.raises(FileNotFoundError, match="learn-familiar"):
        Memory.load(tmp_path / "none.npz", weights)


def test_all_formats_give_the_same_features(config, tmp_path):
    exported = export_onnx(config.model.weights, config.model.image_size)
    quantize(exported, tmp_path / "int8.onnx", read_split(config.data.root, "train")[:4])
    image = read_image(read_split(config.data.root, "test")[0])

    def features(weights):
        settings = config.model.model_copy(update={"weights": weights})
        detector = Detector.from_config(settings)
        detector.look(image[:, ::-1])  # the features must come from the latest photo
        return detector.look(image).features

    expected = features(config.model.weights)
    assert expected.shape == (256,)
    np.testing.assert_allclose(features(exported), expected, atol=1e-4)
    similarity = np.corrcoef(features(tmp_path / "int8.onnx"), expected)[0, 1]
    assert similarity > 0.9


def test_learned_memory_is_used_by_detect(config, tmp_path, capsys):
    settings, path = tmp_path / "config.yaml", tmp_path / "memory.npz"
    text = (
        f"model:\n  weights: {config.model.weights.as_posix()}\n  image_size: 64\n"
        f"data:\n  root: {config.data.root.as_posix()}\n"
        "unfamiliar:\n  neighbours: 2\n"
    )
    settings.write_text(text, encoding="utf-8")
    assert cli.main(["learn-familiar", str(path), "--config", str(settings)]) == 0
    settings.write_text(f"{text}  memory: {path.as_posix()}\n", encoding="utf-8")

    photo = str(read_split(config.data.root, "test")[0])
    learned = Memory.load(path, config.model.weights)
    for limit, verdict in ((2.0, "photo: familiar"), (-1.0, "photo: unfamiliar")):
        replace(learned, limit=limit).save(path)
        capsys.readouterr()
        assert cli.main(["detect", photo, "--config", str(settings)]) == 0
        assert verdict in capsys.readouterr().out
