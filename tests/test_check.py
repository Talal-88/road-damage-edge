import pytest

from road_damage_edge import cli
from road_damage_edge.data.check import check_splits
from road_damage_edge.data.splits import read_manifest


def test_prepared_data_has_no_problems(dataset):
    assert check_splits(dataset).problems == []


def first_image(config, split):
    return next(row.image for row in read_manifest(config.root) if row.split == split)


def label_path(config, image):
    return config.root / image.replace("images", "labels").replace(".jpg", ".txt")


def edit_manifest(config, old, new):
    path = config.root / "splits.csv"
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new, 1))


def test_check_finds_a_pothole_in_training(dataset):
    label_path(dataset, first_image(dataset, "train")).write_text("3 0.5 0.5 0.1 0.1\n")
    assert "pothole label does not fit split train" in check_splits(dataset).problems[0]


@pytest.mark.parametrize(
    "line", ["0 0.5 0.5 0 0.1", "0 0.95 0.5 0.2 0.1", "9 0.5 0.5 0.1 0.1", "0"]
)
def test_check_finds_broken_labels(dataset, line):
    label_path(dataset, first_image(dataset, "train")).write_text(line)
    assert len(check_splits(dataset).problems) == 1


def test_check_finds_missing_files(dataset):
    image = first_image(dataset, "train")
    (dataset.root / image).unlink()
    label_path(dataset, image).unlink()
    problems = check_splits(dataset).problems
    assert [p.partition(": ")[2] for p in problems] == ["image is missing", "label is missing"]


def test_check_finds_a_group_in_two_splits(dataset):
    rows = read_manifest(dataset.root)
    train = next(row for row in rows if row.split == "train")
    test = next(row for row in rows if row.split == "test")
    edit_manifest(dataset, f"{test.group},test", f"{train.group},test")
    assert any("in several splits: test, train" in p for p in check_splits(dataset).problems)


def test_check_finds_an_unseen_country_in_training(dataset):
    edit_manifest(dataset, "new_place_india", "train")
    problems = check_splits(dataset).problems
    assert any("unseen country in train" in p for p in problems)
    assert any("train.txt does not match" in p for p in problems)


def test_check_command_fails_when_there_are_problems(dataset, tmp_path, capsys):
    config = tmp_path / "config.yaml"
    config.write_text(
        f"model:\n  weights: a.pt\ndata:\n  root: {tmp_path.as_posix()}\n"
        "  seen_countries: [Japan]\n  unseen_countries: [India]\n"
    )
    assert cli.main(["check-data", "--config", str(config)]) == 0
    label_path(dataset, first_image(dataset, "val")).unlink()
    assert cli.main(["check-data", "--config", str(config)]) == 1
    assert "label is missing" in capsys.readouterr().out
