"""Convert RDD2022 XML annotations to YOLO label files."""

import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

# RDD2022 also labels things like faded road markings and manhole covers. Those are ignored.
CLASS_CODES = {
    "D00": "longitudinal_crack",
    "D10": "transverse_crack",
    "D20": "alligator_crack",
    "D40": "pothole",
}
CLASS_NAMES = tuple(CLASS_CODES.values())
CLASS_IDS = {code: index for index, code in enumerate(CLASS_CODES)}
POTHOLE = CLASS_NAMES.index("pothole")


@dataclass(frozen=True)
class Box:
    """One damage box in YOLO format: centre and size as fractions of the image."""

    class_id: int
    x: float
    y: float
    width: float
    height: float

    def to_line(self) -> str:
        return f"{self.class_id} {self.x:.6f} {self.y:.6f} {self.width:.6f} {self.height:.6f}"


@dataclass(frozen=True)
class Photo:
    country: str
    name: str
    boxes: tuple[Box, ...]

    @property
    def image(self) -> str:
        """Image path relative to the data folder."""
        return f"raw/{self.country}/images/{self.name}.jpg"

    @property
    def has_pothole(self) -> bool:
        return any(box.class_id == POTHOLE for box in self.boxes)


def read_annotation(path: Path) -> tuple[tuple[Box, ...], Counter]:
    """Read one XML file. Also returns how many objects were skipped, and why."""
    root = ET.parse(path).getroot()
    image_width = int(root.findtext("size/width"))
    image_height = int(root.findtext("size/height"))

    boxes, skipped = [], Counter()
    for item in root.iter("object"):
        code = item.findtext("name")
        if code not in CLASS_IDS:
            skipped[code] += 1
            continue
        corners = item.find("bndbox")
        left, right = (
            min(max(float(corners.findtext(key)) / image_width, 0), 1) for key in ("xmin", "xmax")
        )
        top, bottom = (
            min(max(float(corners.findtext(key)) / image_height, 0), 1) for key in ("ymin", "ymax")
        )
        if right <= left or bottom <= top:
            skipped["empty box"] += 1
            continue
        boxes.append(
            Box(
                CLASS_IDS[code],
                (left + right) / 2,
                (top + bottom) / 2,
                right - left,
                bottom - top,
            )
        )
    return tuple(boxes), skipped


def convert_country(root: Path, country: str) -> tuple[list[Photo], Counter]:
    """Write YOLO labels for one country, next to its images folder."""
    source = root / "raw" / country
    if not source.is_dir():
        raise FileNotFoundError(f"{source} is missing, run 'rde download' first")

    target = source / "labels"
    if target.exists():
        shutil.rmtree(target)
    target.mkdir()

    photos, skipped = [], Counter()
    for path in sorted((source / "labels_xml").glob("*.xml")):
        boxes, skipped_here = read_annotation(path)
        skipped += skipped_here
        photos.append(Photo(country, path.stem, boxes))
        text = "".join(f"{box.to_line()}\n" for box in boxes)
        (target / f"{path.stem}.txt").write_text(text, encoding="utf-8", newline="\n")
    return photos, skipped
