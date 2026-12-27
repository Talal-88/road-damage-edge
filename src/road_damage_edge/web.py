"""Build the online demo: a folder of files that any web server can show."""

import ast
import base64
import hashlib
import io
import json
import shutil
import tarfile
import urllib.request
from http.client import HTTPException
from pathlib import Path

import numpy as np
import onnx

from road_damage_edge.config import Config
from road_damage_edge.unfamiliar import Memory
from road_damage_edge.weights import ensure_weights

PAGE = Path("web")
EXAMPLES = Path("examples")
# The engine that runs the model in the browser. The hash is the one that npm publishes.
ENGINE_URL = "https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-1.31.1.tgz"
ENGINE_SHA512 = (
    "5GeH+bWQ+HxM10z7erGlsWqryrwMbSvm/1tkIsKTT48g0fI19VXVVC435t4t7VsPdSQeS7NmuZPXrQ73k82URw=="
)
ENGINE_FILES = ("ort.wasm.bundle.min.mjs", "ort-wasm-simd-threaded.wasm")


def build_site(config: Config, output: Path) -> None:
    """Put the page, the INT8 model and everything they need in a new folder."""
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"{output} is not empty, choose a new folder")
    weights = config.demo.compressed
    ensure_weights(weights)
    memory = Memory.fetch(config.demo.compressed_memory, weights)
    engine = fetch_engine()

    shutil.copytree(PAGE, output, dirs_exist_ok=True)
    shutil.copytree(EXAMPLES, output / "examples")
    shutil.copyfile(weights, output / "model.onnx")
    write_memory(memory, output / "memory.bin")
    settings = {
        "labels": read_labels(weights),
        "confidence": config.model.confidence,
        "iou": config.model.iou,
        "imageSize": config.model.image_size,
        "neighbours": memory.neighbours,
        "limit": memory.limit,
    }
    (output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    (output / "vendor").mkdir()
    for name, content in engine.items():
        (output / "vendor" / name).write_bytes(content)


def write_memory(memory: Memory, path: Path) -> None:
    """Plain 32-bit numbers: the mean, the spread, then one row per training photo."""
    parts = (memory.mean, memory.spread, memory.photos)
    path.write_bytes(np.concatenate([part.ravel() for part in parts]).astype("<f4").tobytes())


def read_labels(weights: Path) -> list[str]:
    """The damage types that the model knows, in its own order and without underscores."""
    details = {item.key: item.value for item in onnx.load(weights).metadata_props}
    if "names" not in details:
        raise ValueError(f"{weights} does not say what it can find")
    names = ast.literal_eval(details["names"])
    return [names[number].replace("_", " ") for number in sorted(names)]


def fetch_engine(url: str = ENGINE_URL, sha512: str = ENGINE_SHA512) -> dict[str, bytes]:
    """Download ONNX Runtime Web and check it, because visitors run this code."""
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            package = response.read()
    except (OSError, HTTPException) as error:
        raise OSError(f"could not download ONNX Runtime Web: {error}") from error
    if base64.b64encode(hashlib.sha512(package).digest()).decode() != sha512:
        raise OSError("ONNX Runtime Web is not the expected version, so it was not used")
    files = {}
    with tarfile.open(fileobj=io.BytesIO(package)) as archive:
        for name in ENGINE_FILES:
            files[name] = archive.extractfile(f"package/dist/{name}").read()
    return files
