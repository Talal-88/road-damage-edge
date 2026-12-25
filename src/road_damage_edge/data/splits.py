"""Assign photos to splits and write the files that training and evaluation read."""

import csv
import random
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import yaml

from road_damage_edge.data.labels import CLASS_NAMES, POTHOLE, Photo

# The model is trained, tuned and tested on these. They never contain potholes.
KNOWN_SPLITS = ("train", "val", "test")
# Same countries, but with the damage type the model has never seen.
NEW_DAMAGE = "new_damage"
# Look like a pothole photo, so they fit neither side.
EXCLUDED = "excluded"

MANIFEST = "splits.csv"
DATASET_FILE = "dataset.yaml"


def new_place(country: str) -> str:
    return f"new_place_{country.lower()}"


@dataclass(frozen=True)
class Row:
    image: str
    country: str
    group: str
    split: str


def split_seen_country(
    photos: list[Photo], groups: list[int], holdout: float, seed: int
) -> list[Row]:
    """Split one country, keeping every group together."""
    members: dict[int, list[Photo]] = defaultdict(list)
    for photo, group in zip(photos, groups, strict=True):
        members[group].append(photo)

    rows, clean = [], []
    for group, group_photos in members.items():
        if any(photo.has_pothole for photo in group_photos):
            for photo in group_photos:
                split = NEW_DAMAGE if photo.has_pothole else EXCLUDED
                rows.append(_row(photo, group, split))
        else:
            clean.append(group)

    # Seeding with the country name keeps a split stable when other countries change.
    random.Random(f"{seed}-{photos[0].country}").shuffle(clean)
    target = holdout * sum(len(members[group]) for group in clean)
    counts = {"test": 0, "val": 0}
    for group in clean:
        split = next((name for name, count in counts.items() if count < target), "train")
        if split in counts:
            counts[split] += len(members[group])
        rows.extend(_row(photo, group, split) for photo in members[group])
    return rows


def split_unseen_country(photos: Iterable[Photo]) -> list[Row]:
    """Pothole photos are excluded, so this split changes only the place, not the damage type."""
    return [
        _row(photo, index, EXCLUDED if photo.has_pothole else new_place(photo.country))
        for index, photo in enumerate(photos)
    ]


def _row(photo: Photo, group: int, split: str) -> Row:
    return Row(photo.image, photo.country, f"{photo.country}-{group}", split)


def write_splits(root: Path, rows: Iterable[Row]) -> None:
    """Write a manifest, one image list per split, and the dataset file for Ultralytics."""
    rows = sorted(rows, key=lambda row: row.image)
    with (root / MANIFEST).open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["image", "country", "group", "split"])
        writer.writerows([row.image, row.country, row.group, row.split] for row in rows)

    images: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        images[row.split].append(row.image)
    absolute = root.resolve().as_posix()
    lists = root / "splits"
    lists.mkdir(exist_ok=True)
    for old in lists.glob("*.txt"):
        old.unlink()
    for split, names in images.items():
        # Ultralytics needs absolute paths here, or paths relative to the list file.
        text = "".join(f"{absolute}/{name}\n" for name in names)
        (lists / f"{split}.txt").write_text(text, encoding="utf-8", newline="\n")

    dataset = {
        "path": absolute,
        **{split: f"splits/{split}.txt" for split in KNOWN_SPLITS},
        "names": {i: name for i, name in enumerate(CLASS_NAMES) if i != POTHOLE},
    }
    text = yaml.safe_dump(dataset, sort_keys=False)
    (root / DATASET_FILE).write_text(text, encoding="utf-8", newline="\n")


def read_manifest(root: Path) -> list[Row]:
    path = root / MANIFEST
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing, run 'rde prepare' first")
    with path.open(encoding="utf-8", newline="") as file:
        return [Row(**row) for row in csv.DictReader(file)]


def read_split(root: Path, split: str) -> list[Path]:
    """The photos of one split."""
    path = root / "splits" / f"{split}.txt"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing, run 'rde prepare' first")
    return [Path(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def pick_photos(photos: list[Path], count: int, seed: int) -> list[Path]:
    return random.Random(seed).sample(photos, min(count, len(photos)))
