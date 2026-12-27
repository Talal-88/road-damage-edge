from pathlib import Path

import gradio as gr
import numpy as np
import pytest
import torch

from road_damage_edge import demo as page
from road_damage_edge.cli import main
from road_damage_edge.config import Config, DemoConfig, ModelConfig, UnfamiliarConfig
from road_damage_edge.demo import NO_CHANGE, Demo, build_page, shrink
from road_damage_edge.detect import Detector, write_image
from road_damage_edge.export import export_onnx
from road_damage_edge.unfamiliar import Memory, fingerprint


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    return tmp_path_factory.mktemp("demo")


@pytest.fixture(scope="module")
def settings(folder):
    """An untrained model, the same model as ONNX, and a memory of random photos."""
    from ultralytics import YOLO

    weights = folder / "model.pt"
    torch.manual_seed(0)
    YOLO("yolo11n.yaml").save(weights)
    compressed = export_onnx(weights, 64)
    model = ModelConfig(weights=weights, image_size=64, confidence=0.001)
    detector = Detector.from_config(model)
    rng = np.random.default_rng(0)
    features = np.stack(
        [
            detector.look(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)).features
            for _ in range(6)
        ]
    )
    Memory.build(features, features, 2, 0.05, fingerprint(weights)).save(folder / "memory.npz")
    return Config(
        model=model,
        unfamiliar=UnfamiliarConfig(memory=folder / "memory.npz"),
        demo=DemoConfig(compressed=compressed),
    )


@pytest.fixture(scope="module")
def demo(settings):
    return Demo(settings)


@pytest.fixture
def photo():
    return np.random.default_rng(1).integers(0, 255, (90, 120, 3), dtype=np.uint8)


@pytest.mark.parametrize("condition", [NO_CHANGE, "Low light"])
def test_one_photo_gives_three_pictures_and_the_texts(demo, photo, condition):
    first, second, heat, summary, note = demo.inspect(photo, condition, 2)
    assert first.shape == second.shape == heat.shape == photo.shape
    assert "amiliar photo**" in summary
    assert "| PyTorch |" in summary
    assert "| MODEL |" in summary
    assert note


def test_the_condition_changes_the_photo_and_colours_stay_in_order(demo):
    red = np.zeros((90, 120, 3), dtype=np.uint8)
    red[:, :, 0] = 200
    normal = demo.inspect(red, NO_CHANGE, 1)[2]
    dark = demo.inspect(red, "Low light", 3)[2]
    assert normal[:, :, 0].mean() > normal[:, :, 2].mean() + 50
    assert dark.mean() < normal.mean()


def test_without_a_photo_nothing_changes(demo, monkeypatch):
    messages = []
    monkeypatch.setattr(gr, "Warning", messages.append)
    assert len(demo.inspect(None, NO_CHANGE, 1)) == 5
    demo.rank(None, 3)
    assert len(messages) == 2


def test_no_memory_turns_the_check_off(settings, photo):
    demo = Demo(settings.model_copy(update={"unfamiliar": UnfamiliarConfig()}))
    assert "turned off" in demo.inspect(photo, NO_CHANGE, 1)[3]


def test_photos_are_ranked_for_labelling(demo, folder, photo):
    files = []
    for i in range(3):
        files.append(str(folder / f"road_{i}.png"))
        write_image(Path(files[-1]), np.roll(photo, i * 20, axis=1))
    broken = folder / "broken.png"
    broken.write_bytes(b"nothing")

    gallery = demo.rank([*files, str(broken)], 2)

    assert len(gallery) == 2
    assert gallery[0][0].shape == photo.shape
    assert gallery[0][1].startswith("1. road_")
    with pytest.raises(gr.Error, match="could be read"):
        demo.rank([str(broken)], 2)
    with pytest.raises(gr.Error, match="at most"):
        demo.rank(files * 20, 2)


def test_loading_the_models_does_not_slow_pytorch_down(settings):
    before = torch.get_num_threads()
    torch.set_num_threads(3)
    try:
        Demo(settings)
        assert torch.get_num_threads() == 3
    finally:
        torch.set_num_threads(before)


def test_large_photos_are_made_smaller():
    assert shrink(np.zeros((3000, 4000, 3), dtype=np.uint8)).shape == (960, 1280, 3)
    assert shrink(np.zeros((50, 60, 3), dtype=np.uint8)).shape == (50, 60, 3)


@pytest.mark.parametrize("with_examples", [True, False])
def test_the_page_can_be_built(demo, monkeypatch, folder, with_examples):
    if not with_examples:
        monkeypatch.setattr(page, "EXAMPLES", folder / "none")
    blocks = build_page(demo)
    assert blocks.analytics_enabled is False
    assert blocks.delete_cache == page.DELETE_UPLOADS


def test_page_is_only_open_to_this_computer_by_default(monkeypatch):
    calls = []
    monkeypatch.setattr(page, "launch", lambda config, host, port: calls.append((host, port)))
    main(["demo"])
    main(["demo", "--host", "0.0.0.0", "--port", "9000"])
    assert calls == [("127.0.0.1", 7860), ("0.0.0.0", 9000)]
