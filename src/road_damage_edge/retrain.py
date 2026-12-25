"""Teach the current model newly labelled photos without forgetting the old ones."""

from pathlib import Path

import yaml

from road_damage_edge.config import Config
from road_damage_edge.data.labels import CLASS_NAMES
from road_damage_edge.data.splits import pick_photos, read_split
from road_damage_edge.train import train
from road_damage_edge.weights import ensure_weights


def write_dataset(folder: Path, **splits: list[Path]) -> Path:
    """Write a dataset file with all four damage types, because new labels may include potholes."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, photos in splits.items():
        text = "".join(f"{photo.resolve().as_posix()}\n" for photo in photos)
        (folder / f"{name}.txt").write_text(text, encoding="utf-8", newline="\n")
    path = folder / "dataset.yaml"
    dataset = {
        "path": folder.resolve().as_posix(),
        **{name: f"{name}.txt" for name in splits},
        "names": dict(enumerate(CLASS_NAMES)),
    }
    path.write_text(yaml.safe_dump(dataset, sort_keys=False), encoding="utf-8", newline="\n")
    return path


def retrain(
    config: Config,
    name: str,
    labelled: list[Path],
    device: str = "cpu",
    seed: int | None = None,
    runs: Path = Path("runs"),
    **overrides,
) -> Path:
    """Continue from the current model on the new photos and a sample of the old ones."""
    if not labelled:
        raise ValueError("there are no labelled photos yet")
    weights = config.model.weights
    if weights.suffix != ".pt":
        raise ValueError(f"{weights} cannot be trained, set model.weights to the .pt file")
    ensure_weights(weights)
    settings = config.retrain
    seed = settings.seed if seed is None else seed
    old = pick_photos(read_split(config.data.root, "train"), settings.old_photos, seed)
    dataset = write_dataset(
        runs / name / "data", train=[*labelled, *old], val=read_split(config.data.root, "val")
    )
    changes = {"base_weights": weights, "epochs": settings.epochs, "seed": seed}
    config = config.model_copy(update={"train": config.train.model_copy(update=changes)})
    # The validation photos contain nothing new, so they would favour the epoch that learned least.
    # Use the last epoch instead and skip the scores in between.
    best = train(
        config, name, robust=True, device=device, runs=runs, dataset=dataset, val=False, **overrides
    )
    return best.with_name("last.pt")
