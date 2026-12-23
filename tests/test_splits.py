from collections import Counter, defaultdict

import yaml

from road_damage_edge.data.labels import POTHOLE, Box, Photo
from road_damage_edge.data.splits import read_manifest, split_seen_country, split_unseen_country

CRACK_BOX = Box(0, 0.5, 0.5, 0.1, 0.1)
POTHOLE_BOX = Box(POTHOLE, 0.5, 0.5, 0.1, 0.1)


def photos(count, potholes=(), country="Japan"):
    return [
        Photo(country, f"{i:04}", (POTHOLE_BOX if i in potholes else CRACK_BOX,))
        for i in range(count)
    ]


def test_groups_stay_together_and_sizes_are_close_to_the_target():
    groups = [i // 3 for i in range(300)]
    rows = split_seen_country(photos(300), groups, holdout=0.1, seed=0)

    splits = defaultdict(set)
    for row in rows:
        splits[row.group].add(row.split)
    assert all(len(found) == 1 for found in splits.values())
    counts = Counter(row.split for row in rows)
    assert counts == {"train": 240, "val": 30, "test": 30}


def test_split_depends_only_on_the_seed():
    def run(seed):
        return split_seen_country(photos(50), list(range(50)), holdout=0.2, seed=seed)

    assert run(0) == run(0)
    assert run(0) != run(1)


def test_photos_that_look_like_a_pothole_photo_are_excluded():
    rows = split_seen_country(
        photos(20, potholes={4}), [0, 0, *range(2, 4), 4, 4, *range(6, 20)], holdout=0.1, seed=0
    )
    by_image = {row.image[-8:-4]: row.split for row in rows}
    assert by_image["0004"] == "new_damage"
    assert by_image["0005"] == "excluded"
    assert by_image["0000"] in {"train", "val", "test"}


def test_unseen_country_split_has_no_potholes():
    rows = split_unseen_country(photos(3, potholes={1}, country="India"))
    assert [row.split for row in rows] == ["new_place_india", "excluded", "new_place_india"]


def test_prepare_writes_the_splits(dataset):
    counts = Counter(row.split for row in read_manifest(dataset.root))
    assert counts == {
        "train": 15,
        "val": 2,
        "test": 2,
        "new_damage": 1,
        "new_place_india": 19,
        "excluded": 1,
    }
    listed = (dataset.root / "splits" / "val.txt").read_text().splitlines()
    assert len(listed) == counts["val"]
    training = yaml.safe_load((dataset.root / "dataset.yaml").read_text())
    assert list(training["names"].values()) == [
        "longitudinal_crack",
        "transverse_crack",
        "alligator_crack",
    ]
