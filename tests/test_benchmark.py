import json

import pytest

from road_damage_edge import benchmark as module
from road_damage_edge import cli
from road_damage_edge.benchmark import benchmark, time_model
from road_damage_edge.export import export_onnx


def test_pytorch_and_onnx_models_can_be_timed(config):
    size = config.model.image_size
    for path in (config.model.weights, export_onnx(config.model.weights, size)):
        times = time_model(path, size, threads=1)
        assert len(times) == module.RUNS_PER_ROUND
        assert min(times) > 0


def test_models_take_turns_and_results_are_saved(tmp_path, monkeypatch, capsys):
    calls = []

    def fake_timing(path, image_size, threads):
        calls.append((path.name, threads))
        return [10.0, 20.0, 60.0] if path.name == "a.onnx" else [5.0, 5.0, 5.0]

    monkeypatch.setattr(module, "time_in_new_process", fake_timing)
    monkeypatch.setattr(module, "ROUNDS", 2)
    models = [tmp_path / "a.onnx", tmp_path / "b.onnx"]
    for path in models:
        path.write_bytes(b"x" * 2_000_000)
    settings, output = tmp_path / "config.yaml", tmp_path / "out" / "speed.json"
    settings.write_text("model:\n  weights: unused.pt\n", encoding="utf-8")

    arguments = ["benchmark", *map(str, models), "--threads", "1", "4"]
    assert cli.main([*arguments, "--config", str(settings), "--output", str(output)]) == 0

    turns = [("a.onnx", 1), ("b.onnx", 1)] * 2 + [("a.onnx", 4), ("b.onnx", 4)] * 2
    assert calls == turns
    first = json.loads(output.read_text(encoding="utf-8"))["results"][0]
    assert (first["model"], first["size_mb"], first["median_ms"], first["runs"]) == (
        "a.onnx",
        2.0,
        20.0,
        6,
    )
    assert "| a.onnx | 2.0 | 1 | 20.0 |" in capsys.readouterr().out


def test_unreadable_model_is_reported(tmp_path):
    (tmp_path / "broken.onnx").write_bytes(b"not a model")
    with pytest.raises(ValueError, match="broken.onnx"):
        benchmark([tmp_path / "broken.onnx"], 64, [1])


def test_missing_model_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match="none.onnx"):
        benchmark([tmp_path / "none.onnx"], 64, [1])
