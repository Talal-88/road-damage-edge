"""Measure how well unfamiliar photos are found."""

import hashlib
from collections import defaultdict

import numpy as np

from road_damage_edge.config import Config
from road_damage_edge.data.splits import NEW_DAMAGE, Row, new_place, read_manifest
from road_damage_edge.detect import Detector, read_image
from road_damage_edge.unfamiliar import Memory


def is_final_half(row: Row) -> bool:
    """The method was chosen on the other half, so only this half gives a fair score."""
    return hashlib.sha256(row.group.encode()).digest()[0] % 2 == 1


def separation(normal: np.ndarray, unfamiliar: np.ndarray) -> float:
    """AUROC: how often an unfamiliar photo scores higher than a normal one. 0.5 is guessing."""
    ordered = np.sort(normal)
    below = np.searchsorted(ordered, unfamiliar, side="left")
    ties = np.searchsorted(ordered, unfamiliar, side="right") - below
    return float((below + ties / 2).mean() / len(normal))


def summarize(rows: list[Row], distances: np.ndarray, doubts: np.ndarray, limit: float) -> dict:
    """Compare every unfamiliar split with the normal test photos."""
    groups: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row.split].append(index)
        groups[f"{row.split}/{row.country}"].append(index)

    result = {}
    for name, members in groups.items():
        split, _, country = name.partition("/")
        if country and split.startswith("new_place"):
            continue
        entry = {
            "photos": len(members),
            "flagged": round(float((distances[members] > limit).mean()), 3),
        }
        # Compare within one country where possible, so that only the damage is new.
        normal = groups.get(f"test/{country}" if country else "test")
        if split != "test" and normal:
            entry["auroc"] = round(separation(distances[normal], distances[members]), 3)
            entry["auroc_low_confidence"] = round(separation(doubts[normal], doubts[members]), 3)
        result[name] = entry
    return result


def score(config: Config, memory: Memory) -> dict:
    splits = {NEW_DAMAGE, *(new_place(country) for country in config.data.unseen_countries)}
    rows = [
        row
        for row in read_manifest(config.data.root)
        if row.split == "test" or (row.split in splits and is_final_half(row))
    ]
    # Keep weak boxes too, because the best score is the confidence of the whole photo.
    detector = Detector.from_config(config.model.model_copy(update={"confidence": 0.001}))
    features, doubts = [], []
    for row in rows:
        view = detector.look(read_image(config.data.root / row.image))
        features.append(view.features)
        doubts.append(1 - max((d.confidence for d in view.detections), default=0.0))
    return {
        "weights": config.model.weights.name,
        "limit": round(memory.limit, 4),
        "photos": summarize(
            rows, memory.distance(np.stack(features)), np.array(doubts), memory.limit
        ),
    }


def table(report: dict) -> str:
    lines = ["| Photos | Count | Flagged | AUROC | Low confidence |", "|---|---|---|---|---|"]
    for name, entry in sorted(report["photos"].items()):
        scores = [
            f"{entry[key]:.3f}" if key in entry else "-"
            for key in ("auroc", "auroc_low_confidence")
        ]
        label = name.replace("_", " ").replace("/", ", ")
        lines.append(
            f"| {label} | {entry['photos']} | {entry['flagged']:.1%} | {' | '.join(scores)} |"
        )
    return "\n".join(lines)
