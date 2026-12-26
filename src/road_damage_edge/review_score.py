"""Test whether the review queue picks better photos than chance.

India plays a new city. Half of its photos are a pool to choose from, the other half is the test.
All labels already exist, so "labelling" a photo only means using its label file.
"""

import json
import random
import statistics
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from road_damage_edge.config import Config
from road_damage_edge.data.groups import fingerprint_files, group_similar
from road_damage_edge.data.labels import CLASS_NAMES
from road_damage_edge.data.splits import read_manifest, read_split
from road_damage_edge.evaluate import measure, save_result
from road_damage_edge.retrain import retrain, write_dataset
from road_damage_edge.review import Looks, choose, look_at
from road_damage_edge.weights import ensure_weights

COUNTRY = "India"
# The limit used for the splits chains 2,431 unrelated photos together here. At 40, linked photos
# show the same spot.
SAME_SPOT = 40
# Photos that arrive before a person labels some of them. Every repeat gets other photos.
ARRIVING = 2000
COUNTS = (100, 300)
REPEATS = 3
# India has too few transverse cracks for a reliable score, see docs/data.md.
SCORED = ("longitudinal_crack", "alligator_crack", "pothole")


def split_in_half(photos: list[Path], seed: int = 0) -> tuple[list[Path], list[Path]]:
    """Split into pool and test. Photos of the same spot stay on one side."""
    members = defaultdict(list)
    groups = group_similar(fingerprint_files(photos), SAME_SPOT)
    for photo, group in zip(photos, groups, strict=True):
        members[group].append(photo)
    order = sorted(members)
    random.Random(seed).shuffle(order)
    pool, test = [], []
    for group in order:
        side = pool if len(pool) < len(photos) / 2 else test
        side.extend(members[group])
    return pool, test


def pick_randomly(looks: Looks, count: int, among: np.ndarray) -> list[int]:
    return among[:count].tolist()  # already in random order


def pick_unfamiliar(looks: Looks, count: int, among: np.ndarray) -> list[int]:
    return among[np.argsort(-looks.distances[among], kind="stable")[:count]].tolist()


METHODS: dict[str, Callable[[Looks, int, np.ndarray], list[int]]] = {
    "random": pick_randomly,
    "unfamiliar": pick_unfamiliar,
    "queue": choose,
}


def compare_methods(
    config: Config,
    output: Path,
    device: str = "cpu",
    runs: Path = Path("runs"),
    counts: tuple[int, ...] = COUNTS,
    repeats: int = REPEATS,
    **overrides,
) -> dict:
    """Retrain with photos from every method and score each model. Finished runs are kept."""
    ensure_weights(config.model.weights)
    root = config.data.root
    pool, test = split_in_half(
        [root / row.image for row in read_manifest(root) if row.country == COUNTRY]
    )
    datasets = {
        name: write_dataset(runs / "review" / name, train=photos, val=photos)
        for name, photos in (("new_place", test), ("old_places", read_split(root, "test")))
    }

    def scores(weights: Path) -> dict:
        model = YOLO(weights)
        return {
            name: measure(model, dataset, "val", config, device, **overrides)["ap50_per_class"]
            for name, dataset in datasets.items()
        }

    report = json.loads(output.read_text(encoding="utf-8")) if output.exists() else {}
    if not report:
        report = {"pool": len(pool), "test": len(test), "before": scores(config.model.weights)}
        report["runs"] = {}
        save_result(report, output)

    looks = look_at(config, pool)
    if len(looks.photos) != len(pool):
        raise ValueError("some photos of the pool could not be read")
    for repeat in range(repeats):
        arrived = np.random.default_rng(repeat).permutation(len(pool))[:ARRIVING]
        for count in counts:
            for method, pick in METHODS.items():
                name = f"{method}-{count}-{repeat}"
                if name in report["runs"]:
                    continue
                photos = [pool[index] for index in pick(looks, count, arrived)]
                weights = retrain(
                    config, f"review/{name}", photos, device, repeat, runs, **overrides
                )
                report["runs"][name] = {"labels": count_labels(photos), **scores(weights)}
                save_result(report, output)
    return report


def count_labels(photos: list[Path]) -> dict[str, int]:
    """How many of the photos show each damage type, and how many show any."""
    shown = [
        {
            line.split()[0]
            for line in (photo.parents[1] / "labels" / f"{photo.stem}.txt").read_text().splitlines()
        }
        for photo in photos
    ]
    counts = {name: sum(str(i) in ids for ids in shown) for i, name in enumerate(CLASS_NAMES)}
    return {"any": sum(map(bool, shown)), **counts}


def average(scores: dict[str, float], names: tuple[str, ...]) -> float:
    return statistics.mean(scores.get(name, 0.0) for name in names)


def table(report: dict) -> str:
    """Mean over the repeats, with the lowest and highest in brackets."""

    def cells(entries: list[dict]) -> str:
        values = [
            [average(entry["new_place"], SCORED) for entry in entries],
            [average(entry["new_place"], ("pothole",)) for entry in entries],
            [average(entry["old_places"], CLASS_NAMES[:3]) for entry in entries],
        ]
        return " | ".join(
            f"{statistics.mean(v):.3f}" + (f" ({min(v):.3f}-{max(v):.3f})" if len(v) > 1 else "")
            for v in values
        )

    lines = [
        "| Photos added | New place, mAP50 | Potholes | Old places, mAP50 |",
        "|---|---|---|---|",
        f"| none | {cells([report['before']])} |",
    ]
    groups = defaultdict(list)
    for name, entry in report["runs"].items():
        method, count, _ = name.split("-")
        groups[int(count), method].append(entry)
    for (count, method), entries in groups.items():
        lines.append(f"| {count}, {method} | {cells(entries)} |")
    return "\n".join(lines)
