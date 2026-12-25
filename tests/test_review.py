import csv

import cv2
import numpy as np
import pytest
from ultralytics import YOLO

from road_damage_edge import cli
from road_damage_edge.data.labels import CLASS_NAMES
from road_damage_edge.data.splits import read_split
from road_damage_edge.detect import Detection
from road_damage_edge.review import Looks, choose, read_labelled, write_queue

BOX = (10.0, 20.0, 50.0, 60.0)


@pytest.fixture
def looks(tmp_path):
    """Six photos. The first two show the same spot."""

    def make(confidences, distances):
        photos = []
        for index in range(6):
            photos.append(tmp_path / "in" / str(index % 2) / f"photo{index // 2}.jpg")
            photos[-1].parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(photos[-1]), np.zeros((100, 200, 3), np.uint8))
        directions = np.eye(6)
        directions[1] = directions[0]
        boxes = [
            [Detection("alligator_crack", value, BOX)] if value else [] for value in confidences
        ]
        return Looks(photos, boxes, directions, np.array(distances), 0.5)

    return make


def test_doubtful_photos_are_chosen_but_not_the_same_spot_twice(looks):
    unfamiliar = looks([0.5, 0.49, 0.4, 0.99, 0, 0.3], [0.9] * 6)
    assert choose(unfamiliar, 3) == [0, 2, 5]


def test_unfamiliar_photos_go_first(looks):
    mixed = looks([0.5, 0, 0.5, 0.5, 0.1, 0], [0.1, 0.1, 0.2, 0.3, 0.9, 0.8])
    assert choose(mixed, 4)[:2] == [4, 5]
    # Of the familiar photos, the one without a box and its twin come last.
    assert choose(mixed, 6)[-1] == 1
    assert sorted(choose(mixed, 100)) == list(range(6))
    assert set(choose(mixed, 10, among=[1, 4])) == {1, 4}


def test_queue_holds_copies_and_suggestions(looks, tmp_path):
    queue = tmp_path / "queue"
    write_queue(looks([0.6, 0.1, 0, 0, 0, 0], [0.9] * 6), [0, 1], queue, confidence=0.25)

    # Both photos are called photo0.jpg.
    names = ["0001_photo0.jpg", "0002_photo0.jpg"]
    assert sorted(path.name for path in (queue / "images").iterdir()) == names
    with (queue / "queue.csv").open(newline="") as file:
        assert [row["image"] for row in csv.DictReader(file)] == names
    suggestions = queue / "suggestions"
    # Centre and size as shares of a photo of 200 x 100 pixels.
    expected = "2 0.150000 0.400000 0.200000 0.400000\n"
    assert (suggestions / "0001_photo0.txt").read_text() == expected
    assert (suggestions / "0002_photo0.txt").read_text() == ""  # too weak to suggest

    with pytest.raises(FileExistsError, match="not empty"):
        write_queue(looks([0] * 6, [0.9] * 6), [0], queue, confidence=0.25)


def test_only_checked_photos_are_used(looks, tmp_path):
    queue = tmp_path / "queue"
    write_queue(looks([0.6] * 6, [0.9] * 6), [0, 2, 3], queue, confidence=0.25)
    assert read_labelled(queue) == ([], 3)  # suggestions are not labels

    (queue / "labels" / "0001_photo0.txt").write_text("3 0.5 0.5 0.2 0.2\n")
    (queue / "labels" / "0002_photo1.txt").write_text("")  # checked, no damage
    done, open_photos = read_labelled(queue)
    assert ([path.name for path in done], open_photos) == (
        ["0001_photo0.jpg", "0002_photo1.jpg"],
        1,
    )

    (queue / "labels" / "0003_photo1.txt").write_text("7 0.5 0.5 0.2 0.2\n")
    with pytest.raises(ValueError, match="0003_photo1.txt: unknown class"):
        read_labelled(queue)
    with pytest.raises(FileNotFoundError, match="not a review queue"):
        read_labelled(tmp_path)


def test_from_folder_to_retrained_model(config, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    memory, settings = tmp_path / "memory.npz", tmp_path / "config.yaml"
    settings.write_text(
        f"model:\n  weights: {config.model.weights.as_posix()}\n  image_size: 64\n"
        f"data:\n  root: {config.data.root.as_posix()}\n"
        f"unfamiliar:\n  neighbours: 2\n  memory: {memory.as_posix()}\n"
        "train:\n  batch: 4\nretrain:\n  epochs: 1\n  old_photos: 4\n",
        encoding="utf-8",
    )
    option = ["--config", str(settings)]
    assert cli.main(["learn-familiar", str(memory), *option]) == 0

    photos = tmp_path / "new"
    photos.mkdir()
    for path in read_split(config.data.root, "new_place_india")[:5]:
        (photos / path.name).write_bytes(path.read_bytes())
    (photos / "broken.jpg").write_bytes(b"not a photo")
    assert cli.main(["review", str(photos), "queue", "--count", "3", *option]) == 0
    output = capsys.readouterr().out
    assert "skipped, not a readable image" in output
    assert "saved 3 photos" in output

    assert cli.main(["retrain", "next", "queue", *option]) == 1
    assert "no labelled photos" in capsys.readouterr().err
    first = sorted((tmp_path / "queue" / "images").iterdir())[0]
    (tmp_path / "queue" / "labels" / f"{first.stem}.txt").write_text("3 0.5 0.5 0.2 0.2\n")
    assert cli.main(["retrain", "next", "queue", *option]) == 0
    assert "1 labelled, 2 without" in capsys.readouterr().out

    trained = YOLO(tmp_path / "runs" / "next" / "weights" / "last.pt")
    assert tuple(trained.names.values()) == CLASS_NAMES
    used = (tmp_path / "runs" / "next" / "data" / "train.txt").read_text().splitlines()
    assert used[0] == first.resolve().as_posix()
    assert len(used) == 1 + 4
