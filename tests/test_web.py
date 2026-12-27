import base64
import hashlib
import io
import json
import re
import shutil
import subprocess
import tarfile
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from ultralytics.data.augment import LetterBox
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.ops import scale_boxes

from road_damage_edge import web
from road_damage_edge.config import DemoConfig
from road_damage_edge.detect import mirror_to_square
from road_damage_edge.export import export_onnx
from road_damage_edge.unfamiliar import Memory, fingerprint

LABELS = ["longitudinal crack", "transverse crack", "alligator crack"]
SIZE = 64
CONFIDENCE, IOU = 0.25, 0.7


@pytest.fixture(scope="module")
def inputs():
    """Photos of several shapes, a made-up output of the network, and a small memory."""
    rng = np.random.default_rng(0)
    shapes = ((60, 60), (90, 61), (37, 80), (64, 64), (128, 96))
    photos = [rng.integers(0, 256, (*shape, 3), dtype=np.uint8) for shape in shapes]
    corners = rng.uniform(0, 40, (2, 60))
    sizes = rng.uniform(5, 40, (2, 60))
    # Every box a second time, slightly moved, so that there are duplicates to remove.
    boxes = np.concatenate([corners + sizes / 2, sizes])
    boxes = np.concatenate([boxes, boxes + rng.uniform(-2, 2, boxes.shape)], axis=1)
    output = np.concatenate([boxes, rng.uniform(0, 1, (3, 120))]).astype(np.float32)
    features = rng.normal(size=(30, 8)).astype(np.float32)
    memory = Memory.build(features[:20], features[20:], 3, 0.05, "test")
    return photos, output, memory, features[25]


@pytest.fixture(scope="module")
def browser(inputs, tmp_path_factory):
    """What the browser code makes of the same inputs."""
    if shutil.which("node") is None:
        pytest.skip("needs Node.js to run the browser code")
    photos, output, memory, features = inputs
    file = tmp_path_factory.mktemp("web") / "memory.bin"
    web.write_memory(memory, file)
    given = {
        "photos": [
            {
                "data": cv2.cvtColor(photo, cv2.COLOR_RGB2RGBA).ravel().tolist(),
                "width": photo.shape[1],
                "height": photo.shape[0],
            }
            for photo in photos
        ],
        "output": output.ravel().tolist(),
        "features": features.tolist(),
        "memory": np.fromfile(file, "<f4").tolist(),
        "settings": {
            "labels": LABELS,
            "confidence": CONFIDENCE,
            "iou": IOU,
            "imageSize": SIZE,
            "neighbours": 3,
        },
    }
    script = Path(__file__).with_name("run_steps.mjs")
    done = subprocess.run(
        ["node", str(script)], input=json.dumps(given), capture_output=True, text=True, check=True
    )
    return json.loads(done.stdout)


def pixels(photo):
    data = np.array(photo["data"], dtype=np.uint8)
    return data.reshape(photo["height"], photo["width"], 4)[..., :3]


def test_browser_resizes_exactly_like_opencv(inputs, browser):
    for photo, resized in zip(inputs[0], browser["resized"], strict=True):
        np.testing.assert_array_equal(pixels(resized), cv2.resize(photo, (64, 48)))


def test_browser_prepares_photos_exactly_like_python(inputs, browser):
    for photo, given in zip(inputs[0], browser["inputs"], strict=True):
        expected = LetterBox((SIZE, SIZE), auto=False)(image=photo).transpose(2, 0, 1)
        levels = np.array(given).reshape(3, SIZE, SIZE) * 255
        np.testing.assert_allclose(levels, expected, atol=1e-4)
    for photo, square in zip(inputs[0], browser["squares"], strict=True):
        np.testing.assert_array_equal(pixels(square), mirror_to_square(photo))


def test_browser_finds_the_same_boxes(inputs, browser):
    photos, output, _, _ = inputs
    for photo, found in zip(photos, browser["boxes"], strict=True):
        rows = non_max_suppression(torch.from_numpy(output[None].copy()), CONFIDENCE, IOU)[0]
        expected = scale_boxes((SIZE, SIZE), rows[:, :4].clone(), photo.shape[:2]).numpy()
        assert 60 < len(expected) < 120  # some duplicates were removed
        assert [box["label"] for box in found] == [LABELS[int(row[5])] for row in rows]
        np.testing.assert_allclose([box["score"] for box in found], rows[:, 4], atol=1e-6)
        np.testing.assert_allclose([box["box"] for box in found], expected, atol=1e-3)


def test_browser_measures_the_same_distance(inputs, browser):
    _, _, memory, features = inputs
    assert browser["distance"] == pytest.approx(memory.distance(features[None])[0], abs=1e-6)


def test_browser_conditions_repeat_and_get_stronger(inputs, browser):
    photo = inputs[0][-1].astype(int)
    for kind, results in browser["conditions"].items():
        weak, strong, again = (pixels(result).astype(int) for result in results)
        assert (strong == again).all(), kind
        assert 0 < np.abs(weak - photo).mean() < np.abs(strong - photo).mean(), kind


def package(files):
    """A made-up npm package and its hash."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, content in files.items():
            info = tarfile.TarInfo(f"package/dist/{name}")
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))
    content = buffer.getvalue()
    return content, base64.b64encode(hashlib.sha512(content).digest()).decode()


def test_engine_is_checked_before_use(tmp_path):
    files = {name: name.encode() for name in web.ENGINE_FILES}
    content, sha512 = package(files)
    (tmp_path / "engine.tgz").write_bytes(content)
    url = (tmp_path / "engine.tgz").as_uri()
    assert web.fetch_engine(url, sha512) == files
    with pytest.raises(OSError, match="not the expected version"):
        web.fetch_engine(url)
    with pytest.raises(OSError, match="could not download"):
        web.fetch_engine((tmp_path / "missing.tgz").as_uri())


def test_site_has_every_file_that_the_page_asks_for(config, tmp_path, monkeypatch):
    weights = export_onnx(config.model.weights, 64)
    features = np.random.default_rng(0).normal(size=(6, 256)).astype(np.float32)
    memory = tmp_path / "memory.npz"
    Memory.build(features, features, 2, 0.05, fingerprint(weights)).save(memory)
    config = config.model_copy(
        update={"demo": DemoConfig(compressed=weights, compressed_memory=memory)}
    )
    monkeypatch.setattr(web, "fetch_engine", lambda: dict.fromkeys(web.ENGINE_FILES, b"x"))
    site = tmp_path / "site"
    web.build_site(config, site)

    asked = set()
    for source in ("index.html", "app.js", "worker.js", "steps.js", "conditions.js"):
        text = (site / source).read_text(encoding="utf-8")
        asked |= set(re.findall(r"""["'](?:\./)?([\w/.-]+\.(?:\w{2,5}))["']""", text))
    asked = {name for name in asked if not name.startswith("//")}
    assert {"model.onnx", "memory.bin", "settings.json", "examples/India_001996.jpg"} <= asked
    assert [name for name in sorted(asked) if not (site / name).is_file()] == []

    settings = json.loads((site / "settings.json").read_text(encoding="utf-8"))
    assert settings["neighbours"] == 2
    assert settings["imageSize"] == 64
    assert settings["labels"][0]
    assert (site / "memory.bin").stat().st_size == (6 + 2) * 256 * 4
    with pytest.raises(FileExistsError, match="not empty"):
        web.build_site(config, site)
