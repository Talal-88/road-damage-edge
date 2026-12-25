import numpy as np
import pytest
from ultralytics import YOLO

from road_damage_edge import cli
from road_damage_edge.config import ModelConfig
from road_damage_edge.detect import (
    Detection,
    Detector,
    draw,
    mirror_to_square,
    read_image,
    write_image,
)


@pytest.fixture(scope="module")
def untrained_model():
    # Built from the architecture file, so tests need no download.
    return YOLO("yolo11n.yaml")


@pytest.fixture
def image():
    return np.random.default_rng(0).integers(0, 255, (120, 200, 3), dtype=np.uint8)


def make_detector(model, confidence):
    return Detector(model, ModelConfig(weights="unused.pt", image_size=64, confidence=confidence))


def test_detections_are_sorted_and_inside_the_image(untrained_model, image):
    detections = make_detector(untrained_model, confidence=0.0).detect(image)

    assert detections
    scores = [d.confidence for d in detections]
    assert scores == sorted(scores, reverse=True)
    for detection in detections:
        x1, y1, x2, y2 = detection.box
        assert 0 <= x1 <= x2 <= 200
        assert 0 <= y1 <= y2 <= 120


def test_confidence_threshold_removes_weak_boxes(untrained_model, image):
    assert make_detector(untrained_model, confidence=1.0).detect(image) == []


def test_wide_and_tall_photos_are_mirrored_to_a_square(image):
    wide = mirror_to_square(image)
    assert wide.shape == (200, 200, 3)
    np.testing.assert_array_equal(wide[40:160], image)
    np.testing.assert_array_equal(wide[39], image[1])

    tall = mirror_to_square(image[:, :35])
    assert tall.shape == (120, 120, 3)
    np.testing.assert_array_equal(tall[:, 42:77], image[:, :35])


def test_features_ignore_the_border_but_boxes_do_not_change(image):
    detector = make_detector(YOLO("yolo11n.yaml"), confidence=0.0)
    view = detector.look(image)
    assert view.detections == detector.detect(image)
    np.testing.assert_array_equal(view.features, detector.look(mirror_to_square(image)).features)


def test_image_round_trip_with_non_ascii_path(tmp_path, image):
    path = tmp_path / "طريق" / "road.png"
    write_image(path, image)
    np.testing.assert_array_equal(read_image(path), image)


@pytest.mark.parametrize("content", [b"", b"not an image"])
def test_unreadable_image_is_rejected(tmp_path, content):
    path = tmp_path / "broken.jpg"
    path.write_bytes(content)
    with pytest.raises(ValueError, match="not a readable image"):
        read_image(path)


def test_draw_leaves_the_original_untouched(image):
    before = image.copy()
    drawn = draw(image, [Detection("pothole", 0.9, (10, 20, 80, 90))])
    np.testing.assert_array_equal(image, before)
    assert (drawn != image).any()


def test_cli_saves_an_annotated_image(tmp_path, monkeypatch, capsys, image, untrained_model):
    monkeypatch.setattr(
        Detector, "from_config", classmethod(lambda cls, config: cls(untrained_model, config))
    )
    config = tmp_path / "config.yaml"
    config.write_text("model:\n  weights: unused.pt\n  image_size: 64\n", encoding="utf-8")
    source, output = tmp_path / "in.png", tmp_path / "out" / "boxes.png"
    write_image(source, image)

    code = cli.main(["detect", str(source), "--config", str(config), "--output", str(output)])

    assert code == 0
    assert "detection(s)" in capsys.readouterr().out
    assert read_image(output).shape == image.shape


def test_cli_reports_a_missing_file(tmp_path, capsys):
    config = tmp_path / "config.yaml"
    config.write_text("model:\n  weights: unused.pt\n", encoding="utf-8")
    assert cli.main(["detect", str(tmp_path / "none.jpg"), "--config", str(config)]) == 1
    assert "error:" in capsys.readouterr().err


def test_cli_reports_a_bad_config(tmp_path, capsys):
    config = tmp_path / "config.yaml"
    config.write_text("model:\n  weights: a.pt\n  confidence: 7\n", encoding="utf-8")
    assert cli.main(["detect", "unused.jpg", "--config", str(config)]) == 1
    assert "confidence" in capsys.readouterr().err
