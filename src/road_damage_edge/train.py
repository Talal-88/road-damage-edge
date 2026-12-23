"""Fine-tune YOLO11n on the prepared road damage data."""

import time
from pathlib import Path

from ultralytics import YOLO

from road_damage_edge.config import Config
from road_damage_edge.data.splits import DATASET_FILE


class OutOfTime(Exception):
    """Training stopped early on purpose and can be continued."""


class TimeLimit:
    """Stop after a checkpoint if the next epoch would not fit in the time left.

    Ultralytics has its own time limit, but it treats the run as finished and removes the optimizer
    state, so the run could not be continued in the next session.
    """

    def __init__(self, hours: float, clock=time.monotonic):
        self.clock = clock
        self.deadline = clock() + hours * 3600
        self.epoch_started = clock()

    def on_train_epoch_start(self, trainer) -> None:
        self.epoch_started = self.clock()

    def on_model_save(self, trainer) -> None:
        finished = trainer.stop or trainer.epoch + 1 >= trainer.epochs
        now = self.clock()
        if not finished and now + (now - self.epoch_started) > self.deadline:
            raise OutOfTime


def train(
    config: Config,
    name: str,
    device: str = "cpu",
    max_hours: float | None = None,
    runs: Path = Path("runs"),
    **overrides,
) -> Path | None:
    """Train, or continue an unfinished run with the same name.

    Returns the best weights, or None if the time ran out first.
    """
    dataset = config.data.root / DATASET_FILE
    if not dataset.exists():
        raise FileNotFoundError(f"{dataset} is missing, run 'rde prepare' first")

    folder = runs.resolve() / name
    best, last = folder / "weights" / "best.pt", folder / "weights" / "last.pt"
    settings = {"data": str(dataset), "device": device}
    if last.exists():
        model = YOLO(last)
        if model.ckpt.get("optimizer") is None:
            print(f"{name} is already finished")
            return best
        print(f"continuing {name} after epoch {model.ckpt['epoch'] + 1}", flush=True)
        settings |= {"resume": True, "save_dir": str(folder)}
    else:
        config.train.base_weights.parent.mkdir(parents=True, exist_ok=True)
        model = YOLO(config.train.base_weights)
        settings |= {
            "project": str(folder.parent),
            "name": name,
            "exist_ok": True,
            "imgsz": config.model.image_size,
            "epochs": config.train.epochs,
            "patience": config.train.patience,
            "batch": config.train.batch,
            "seed": config.train.seed,
            **overrides,
        }

    if max_hours is not None:
        limit = TimeLimit(max_hours)
        model.add_callback("on_train_epoch_start", limit.on_train_epoch_start)
        model.add_callback("on_model_save", limit.on_model_save)
    try:
        model.train(**settings)
    except OutOfTime:
        print(f"time is up, run the same command again to continue {name}")
        return None
    return best
