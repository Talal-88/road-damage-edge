"""Check the finished splits for leaks and broken labels.

This reads the files on disk instead of trusting the code that wrote them.
"""

import hashlib
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from road_damage_edge.config import DataConfig
from road_damage_edge.data.labels import CLASS_NAMES, POTHOLE
from road_damage_edge.data.splits import (
    EXCLUDED,
    KNOWN_SPLITS,
    MANIFEST,
    NEW_DAMAGE,
    new_place,
    read_manifest,
)


@dataclass
class Report:
    images: Counter = field(default_factory=Counter)  # by split
    without_damage: Counter = field(default_factory=Counter)  # by split
    boxes: dict[str, Counter] = field(default_factory=lambda: defaultdict(Counter))
    problems: list[str] = field(default_factory=list)
    fingerprint: str = ""


def read_label_file(path: Path) -> list[int]:
    """Return the class ids in a YOLO label file. Raises ValueError if a line is invalid."""
    class_ids = []
    for line in path.read_text(encoding="utf-8").splitlines():
        class_text, *numbers = line.split()
        x, y, width, height = map(float, numbers)
        edges = (x - width / 2, y - height / 2, x + width / 2, y + height / 2)
        # Coordinates are rounded to six decimals, so allow a tiny overshoot.
        if width <= 0 or height <= 0 or min(edges) < -1e-5 or max(edges) > 1 + 1e-5:
            raise ValueError(f"box outside the image: {line}")
        if int(class_text) not in range(len(CLASS_NAMES)):
            raise ValueError(f"unknown class: {line}")
        class_ids.append(int(class_text))
    return class_ids


def list_images(root: Path) -> set[str]:
    """All images on disk. Listing folders is much faster than asking about each file."""
    return {
        f"raw/{country.name}/images/{entry.name}"
        for country in (root / "raw").iterdir()
        if (country / "images").is_dir()
        for entry in os.scandir(country / "images")
    }


def try_read_labels(path: Path) -> list[int] | str:
    """Return the class ids, or a description of what is wrong with the file."""
    try:
        return read_label_file(path)
    except FileNotFoundError:
        return "label is missing"
    except ValueError as error:
        return str(error)


def check_splits(config: DataConfig) -> Report:
    root = config.root.resolve()
    report = Report()
    report.fingerprint = hashlib.sha256((root / MANIFEST).read_bytes()).hexdigest()[:12]
    rows = read_manifest(root)
    problems = report.problems

    if duplicates := [name for name, n in Counter(r.image for r in rows).items() if n > 1]:
        problems.append(f"{len(duplicates)} photos are listed twice, e.g. {duplicates[0]}")

    label_paths = [
        root / row.image.replace("/images/", "/labels/").replace(".jpg", ".txt") for row in rows
    ]
    with ThreadPoolExecutor(max_workers=16) as pool:
        labels = list(pool.map(try_read_labels, label_paths))
    images_on_disk = list_images(root)

    splits_of_group = defaultdict(set)
    listed = defaultdict(set)
    for row, class_ids in zip(rows, labels, strict=True):
        splits_of_group[row.group].add(row.split)
        listed[row.split].add(f"{root.as_posix()}/{row.image}")
        report.images[row.split] += 1

        if row.country in config.unseen_countries and row.split in (*KNOWN_SPLITS, NEW_DAMAGE):
            problems.append(f"{row.image}: unseen country in {row.split}")
        if row.image not in images_on_disk:
            problems.append(f"{row.image}: image is missing")
        if isinstance(class_ids, str):
            problems.append(f"{row.image}: {class_ids}")
            continue
        report.boxes[row.split].update(class_ids)
        report.without_damage[row.split] += not class_ids
        if (POTHOLE in class_ids) != (row.split == NEW_DAMAGE) and row.split != EXCLUDED:
            problems.append(f"{row.image}: pothole label does not fit split {row.split}")

    for group, splits in splits_of_group.items():
        if len(splits & {*KNOWN_SPLITS, NEW_DAMAGE}) > 1:
            problems.append(f"group {group} is in several splits: {', '.join(sorted(splits))}")

    for split in (*KNOWN_SPLITS, NEW_DAMAGE, *map(new_place, config.unseen_countries)):
        if not listed[split]:
            problems.append(f"split {split} is empty")
            continue
        path = root / "splits" / f"{split}.txt"
        on_disk = set(path.read_text(encoding="utf-8").splitlines()) if path.exists() else set()
        if on_disk != listed[split]:
            problems.append(f"{path.name} does not match {MANIFEST}")
    return report


def print_report(report: Report) -> None:
    print(f"{'split':<24}{'photos':>8}{'no damage':>11}", end="")
    print("".join(f"{name:>20}" for name in CLASS_NAMES))
    for split, images in sorted(report.images.items()):
        print(f"{split:<24}{images:>8}{report.without_damage[split]:>11}", end="")
        print("".join(f"{report.boxes[split][i]:>20}" for i in range(len(CLASS_NAMES))))
    print(f"split fingerprint: {report.fingerprint}")
    for problem in report.problems[:20]:
        print(f"PROBLEM {problem}")
    print(f"{len(report.problems)} problem(s) found")
