"""Fetch the published models and memory files."""

import hashlib
import shutil
import urllib.request
from http.client import HTTPException
from pathlib import Path

RELEASE_URL = "https://github.com/Talal-88/road-damage-edge/releases/download/v0.5.0"
# Loading a .pt file can run code, so only accept the exact files that were published.
PUBLISHED = {
    "road-damage-baseline.pt": "9159c33f78f00c86022ce849db4bc73ed1e6594e5ccfc46e4c16529cc686cda0",
    "road-damage-robust.pt": "acc018414a98384071af822c9408cb681d552bb217523751fa3de8456c4b35c1",
    "road-damage-robust.onnx": "23cd296f9abef3a048c7f6ad0d0b2eb3c83309123a69f206cfc71a23d6177220",
    "road-damage-robust-int8.onnx": (
        "f0a1249de0f270b4b40225aae32995723d212ecacdf85653374422fd43ef571a"
    ),
    "road-damage-robust-memory.npz": (
        "b2da3f9f95df59dbd6d93c36d67da4b6d9352354f6c37b851baea9b1c0b6e33b"
    ),
    "road-damage-robust-int8-memory.npz": (
        "724ca0155d828e4296db45f829886d770262cc3165c5b7fae8028ff1493904ea"
    ),
}


def ensure_weights(path: Path, url: str = RELEASE_URL) -> None:
    """Download the weights if they are one of ours and missing. Leave other files alone."""
    if path.exists() or path.name not in PUBLISHED:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    try:
        with (
            urllib.request.urlopen(f"{url}/{path.name}", timeout=60) as response,
            part.open("wb") as file,
        ):
            shutil.copyfileobj(response, file)
    except (OSError, HTTPException) as error:
        part.unlink(missing_ok=True)
        raise OSError(f"could not download {path.name}: {error}") from error
    if hashlib.sha256(part.read_bytes()).hexdigest() != PUBLISHED[path.name]:
        part.unlink()
        raise OSError(f"{path.name} is not the published file, so it was deleted")
    part.replace(path)
