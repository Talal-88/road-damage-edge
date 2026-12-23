"""Download single countries of RDD2022 from the 13 GB archive on Figshare.

The archive holds one uncompressed zip per country, so each one can be fetched with HTTP range
requests without downloading the rest.
"""

import io
import shutil
import urllib.request
import zipfile
import zlib
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path, PurePosixPath

RDD2022_URL = "https://ndownloader.figshare.com/files/38030910"
CHUNK = 1 << 20
LOCAL_HEADER_SIZE = 30


class RemoteFile(io.RawIOBase):
    """Read-only, seekable view of a file on a server that supports range requests."""

    def __init__(self, url: str):
        self.url = url
        self.position = 0
        self.cached_from, self.cache = 0, b""
        with self.open_range(0, 1) as response:
            self.size = int(response.headers["Content-Range"].rpartition("/")[2])

    def open_range(self, start: int, length: int):
        headers = {"Range": f"bytes={start}-{start + length - 1}"}
        request = urllib.request.Request(self.url, headers=headers)
        response = urllib.request.urlopen(request, timeout=60)
        if response.status != 206:
            response.close()
            raise OSError(f"server does not support partial downloads: {self.url}")
        return response

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        self.position = max(0, base + offset)
        return self.position

    def read(self, size: int = -1) -> bytes:
        remaining = max(0, self.size - self.position)
        size = remaining if size < 0 else min(size, remaining)
        if size == 0:
            return b""
        offset = self.position - self.cached_from
        if offset < 0 or offset + size > len(self.cache):
            # zipfile makes many tiny reads, so fetch at least 64 KB at a time.
            length = min(max(size, 1 << 16), remaining)
            with self.open_range(self.position, length) as response:
                self.cached_from, self.cache = self.position, response.read()
            offset = 0
        self.position += size
        return self.cache[offset : offset + size]


@dataclass(frozen=True)
class Member:
    """Where one country's zip sits inside the big archive."""

    offset: int
    size: int
    crc: int


def list_members(remote: RemoteFile) -> dict[str, Member]:
    """Map country names to their position in the archive."""
    members = {}
    with zipfile.ZipFile(remote) as archive:
        for info in archive.infolist():
            path = PurePosixPath(info.filename)
            if path.suffix != ".zip":
                continue
            if info.compress_type != zipfile.ZIP_STORED:
                raise ValueError(f"{info.filename} is compressed, cannot fetch it directly")
            remote.seek(info.header_offset)
            header = remote.read(LOCAL_HEADER_SIZE)
            name_length = int.from_bytes(header[26:28], "little")
            extra_length = int.from_bytes(header[28:30], "little")
            offset = info.header_offset + LOCAL_HEADER_SIZE + name_length + extra_length
            members[path.stem] = Member(offset, info.file_size, info.CRC)
    return members


def file_crc(path: Path) -> int:
    crc = 0
    with path.open("rb") as file:
        while chunk := file.read(CHUNK):
            crc = zlib.crc32(chunk, crc)
    return crc


def fetch(remote: RemoteFile, member: Member, target: Path, attempts: int = 5) -> None:
    """Download one member. An interrupted download continues where it stopped."""
    part = target.with_name(target.name + ".part")
    error: Exception | None = None
    for _ in range(attempts):
        done = part.stat().st_size if part.exists() else 0
        if done >= member.size:
            break
        try:
            with (
                remote.open_range(member.offset + done, member.size - done) as response,
                part.open("ab") as file,
            ):
                shutil.copyfileobj(response, file, CHUNK)
        except (OSError, HTTPException) as caught:
            error = caught

    if not part.exists() or part.stat().st_size < member.size:
        raise OSError(f"download of {target.name} did not finish, run it again") from error
    if part.stat().st_size != member.size or file_crc(part) != member.crc:
        part.unlink()
        raise OSError(f"{target.name} was damaged during download, run it again")
    part.replace(target)


def extract_labelled(archive_path: Path, target: Path) -> None:
    """Extract the labelled images. The official test images have no labels, so skip them."""
    partial = target.with_name(target.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)
    for folder in ("images", "labels_xml"):
        (partial / folder).mkdir(parents=True)

    with zipfile.ZipFile(archive_path) as archive:
        for info in archive.infolist():
            path = PurePosixPath(info.filename)
            if "train" not in path.parts or path.name.startswith("."):
                continue
            folder = {".jpg": "images", ".xml": "labels_xml"}.get(path.suffix.lower())
            if folder:
                with archive.open(info) as source, (partial / folder / path.name).open("wb") as out:
                    shutil.copyfileobj(source, out)
    partial.rename(target)


def download_countries(countries: list[str], root: Path, url: str = RDD2022_URL) -> None:
    """Download and extract the given countries into root/raw, skipping finished ones."""
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    missing = [country for country in countries if not (raw / country).exists()]
    if not missing:
        print("all countries are already downloaded")
        return

    remote = RemoteFile(url)
    members = list_members(remote)
    unknown = sorted(set(missing) - set(members))
    if unknown:
        raise ValueError(f"not in the archive: {', '.join(unknown)}")

    for country in missing:
        archive_path = raw / f"{country}.zip"
        if not archive_path.exists():
            print(f"downloading {country} ({members[country].size / 1e6:.0f} MB)", flush=True)
            fetch(remote, members[country], archive_path)
        print(f"extracting {country}", flush=True)
        extract_labelled(archive_path, raw / country)
        archive_path.unlink()
