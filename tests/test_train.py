from types import SimpleNamespace

import pytest
from ultralytics import YOLO

from road_damage_edge.config import Config
from road_damage_edge.corrupted_data import RobustTrainer
from road_damage_edge.train import OutOfTime, TimeLimit, train


def test_robust_run_can_be_stopped_and_continued(config, tmp_path, capsys, monkeypatch):
    shares = []
    real = RobustTrainer.__init__
    monkeypatch.setattr(
        RobustTrainer,
        "__init__",
        lambda self, *args, share, **kw: (
            shares.append(share) or real(self, *args, share=share, **kw)
        ),
    )
    runs = tmp_path / "runs"
    options = {"runs": runs, "workers": 0, "plots": False}

    assert train(config, "tiny", robust=True, max_hours=0, **options) is None
    epochs = (runs / "tiny" / "results.csv").read_text().splitlines()[1:]
    assert len(epochs) <= 1

    best = train(config, "tiny", **options)
    assert best == runs / "tiny" / "weights" / "best.pt"
    assert shares == [0.5, 0.5]  # still robust, although the second call did not ask for it
    assert "continuing tiny after epoch 1" in capsys.readouterr().out
    assert len((runs / "tiny" / "results.csv").read_text().splitlines()) == 1 + 2
    assert list(YOLO(best).names.values()) == [
        "longitudinal_crack",
        "transverse_crack",
        "alligator_crack",
    ]

    train(config, "tiny", **options)
    assert "already finished" in capsys.readouterr().out


def test_missing_data_says_what_to_do(tmp_path):
    config = Config.model_validate(
        {"model": {"weights": "a.pt"}, "data": {"root": str(tmp_path / "none")}}
    )
    with pytest.raises(FileNotFoundError, match="rde prepare"):
        train(config, "tiny")


def test_time_limit_leaves_room_for_the_next_epoch():
    now = 0.0
    limit = TimeLimit(hours=1, clock=lambda: now)
    trainer = SimpleNamespace(epoch=0, epochs=10, stop=False)

    limit.on_train_epoch_start(trainer)
    now = 1500
    limit.on_model_save(trainer)  # 1500 s left over after the next epoch

    limit.on_train_epoch_start(trainer)
    now = 3000
    with pytest.raises(OutOfTime):
        limit.on_model_save(trainer)

    trainer.epoch = 9
    limit.on_model_save(trainer)  # the last epoch may finish normally
