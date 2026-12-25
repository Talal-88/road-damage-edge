"""Fetch the published road damage models."""

import hashlib
import shutil
import urllib.request
from http.client import HTTPException
from pathlib import Path

RELEASE_URL = "https://github.com/Talal-88/road-damage-edge/releases/download/v0.4.0"
# Loading a .pt file can run code, so only accept the exact files that were published.
PUBLISHED = {
    "road-damage-baseline.pt": "9159c33f78f00c86022ce849db4bc73ed1e6594e5ccfc46e4c16529cc686cda0",
    "road-damage-robust.pt": "acc018414a98384071af822c9408cb681d552bb217523751fa3de8456c4b35c1",
    "road-damage-robust.onnx": "0fe7e7fa6fbff1ea1dea5360a9779b5272732fb61229edbefca7a87a59b9fce6",
    "road-damage-robust-int8.onnx": (
        "1c38e2296cadaf0f87c2e19230d57ddc13d566ac88ee5f09ee5766c495f6f595"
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
