import hashlib

import pytest

from road_damage_edge import weights
from road_damage_edge.weights import ensure_weights

CONTENT = b"model" * 1000


@pytest.fixture
def release(tmp_path, monkeypatch):
    """A folder that stands in for the GitHub release."""
    folder = tmp_path / "release"
    folder.mkdir()
    (folder / "ours.pt").write_bytes(CONTENT)
    monkeypatch.setattr(weights, "PUBLISHED", {"ours.pt": hashlib.sha256(CONTENT).hexdigest()})
    return folder


def test_missing_weights_are_downloaded_once(release, tmp_path):
    path = tmp_path / "weights" / "ours.pt"
    ensure_weights(path, release.as_uri())
    assert path.read_bytes() == CONTENT

    (release / "ours.pt").unlink()
    ensure_weights(path, release.as_uri())  # no second download


def test_changed_file_is_rejected(release, tmp_path):
    (release / "ours.pt").write_bytes(b"something else")
    with pytest.raises(OSError, match="not the published file"):
        ensure_weights(tmp_path / "weights" / "ours.pt", release.as_uri())
    assert list((tmp_path / "weights").iterdir()) == []


def test_failed_download_is_reported(release, tmp_path):
    (release / "ours.pt").unlink()
    with pytest.raises(OSError, match="could not download ours.pt"):
        ensure_weights(tmp_path / "weights" / "ours.pt", release.as_uri())
    assert list((tmp_path / "weights").iterdir()) == []


def test_other_weights_are_left_to_ultralytics(release, tmp_path):
    ensure_weights(tmp_path / "weights" / "yolo11n.pt", release.as_uri())
    assert not (tmp_path / "weights").exists()
