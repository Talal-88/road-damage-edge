import functools
import io
import re
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from road_damage_edge.data.download import (
    RemoteFile,
    download_countries,
    fetch,
    list_members,
)


# Cached because zip files store the time they were made.
@functools.cache
def make_country(name):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(f"{name}/train/images/{name}_000001.jpg", b"image" * 5000)
        archive.writestr(f"{name}/train/annotations/xmls/{name}_000001.xml", b"<annotation/>")
        archive.writestr(f"{name}/test/images/{name}_000002.jpg", b"unlabelled")
    return buffer.getvalue()


@pytest.fixture
def server():
    """Serve a small copy of the nested archive, with range support."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name in ("Japan", "Norway"):
            archive.writestr(f"RDD2022/{name}.zip", make_country(name))
    content = buffer.getvalue()

    class Handler(BaseHTTPRequestHandler):
        cut_at = None  # set to drop the connection early
        ranges = True

        def do_GET(self):
            start, end = map(int, re.findall(r"\d+", self.headers["Range"]))
            body = content[start : end + 1]
            self.send_response(206 if self.ranges else 200)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(content)}")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body[: self.cut_at])

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}/", Handler
    httpd.shutdown()
    httpd.server_close()


def test_downloads_only_the_labelled_part_of_one_country(server, tmp_path):
    download_countries(["Japan"], tmp_path, server[0])

    files = [p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file()]
    assert sorted(files) == [
        "raw/Japan/images/Japan_000001.jpg",
        "raw/Japan/labels_xml/Japan_000001.xml",
    ]
    assert (tmp_path / "raw/Japan/images/Japan_000001.jpg").read_bytes() == b"image" * 5000


def test_finished_country_is_not_downloaded_again(tmp_path):
    (tmp_path / "raw" / "Japan").mkdir(parents=True)
    download_countries(["Japan"], tmp_path, "http://127.0.0.1:1/")


def test_interrupted_download_resumes(server, tmp_path):
    url, handler = server
    remote = RemoteFile(url)
    member = list_members(remote)["Japan"]
    target = tmp_path / "Japan.zip"

    handler.cut_at = 4000
    with pytest.raises(OSError, match="did not finish"):
        fetch(remote, member, target, attempts=2)
    assert (tmp_path / "Japan.zip.part").stat().st_size == 8000

    handler.cut_at = None
    fetch(remote, member, target)
    assert target.read_bytes() == make_country("Japan")


def test_damaged_download_is_rejected(server, tmp_path):
    remote = RemoteFile(server[0])
    member = list_members(remote)["Japan"]
    (tmp_path / "Japan.zip.part").write_bytes(b"x" * member.size)

    with pytest.raises(OSError, match="damaged"):
        fetch(remote, member, tmp_path / "Japan.zip")
    assert list(tmp_path.iterdir()) == []


def test_unknown_country_is_reported(server, tmp_path):
    with pytest.raises(ValueError, match="Atlantis"):
        download_countries(["Atlantis"], tmp_path, server[0])


def test_server_without_ranges_is_rejected(server):
    url, handler = server
    handler.ranges = False
    with pytest.raises(OSError, match="partial"):
        RemoteFile(url)
