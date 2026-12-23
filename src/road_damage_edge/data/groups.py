"""Find photos of the same spot, so they never end up in different splits.

RDD2022 contains many near-identical photos, taken moments apart from a moving vehicle. Their file
numbers are shuffled, so the pictures themselves have to be compared.
"""

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

# Fingerprints have 256 bits. Unrelated photos usually differ in about 110 to 125 of them.
# Chosen by looking at pairs: below this, most show the same place.
SAME_PLACE_DISTANCE = 56


def fingerprint(image: np.ndarray) -> np.ndarray:
    """Difference hash: for a 16x16 grid, is each cell brighter than its left neighbour?"""
    small = cv2.resize(image, (17, 16), interpolation=cv2.INTER_AREA)
    return np.packbits(small[:, 1:] > small[:, :-1])


def fingerprint_file(path: Path) -> np.ndarray:
    data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    # Decoding at a quarter of the size is faster and keeps more than enough detail.
    image = cv2.imdecode(data, cv2.IMREAD_REDUCED_GRAYSCALE_4) if data.size else None
    if image is None:
        raise ValueError(f"not a readable image: {path}")
    return fingerprint(image)


def fingerprint_files(paths: Sequence[Path]) -> np.ndarray:
    with ThreadPoolExecutor(max_workers=8) as pool:
        return np.stack(list(pool.map(fingerprint_file, paths)))


def group_similar(
    fingerprints: np.ndarray, max_distance: int = SAME_PLACE_DISTANCE, block: int = 256
) -> list[int]:
    """Give each photo a group number. Photos linked by a chain of matches share a group.

    The number is the index of the first photo in the group.
    """
    parents = list(range(len(fingerprints)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    words = np.ascontiguousarray(fingerprints).view(np.uint64)
    for start in range(0, len(words), block):
        rest = words[start:]
        different = rest[:block, None] ^ rest[None]
        distances = np.bitwise_count(different).sum(axis=-1, dtype=np.uint16)
        for first, second in np.argwhere(distances <= max_distance):
            if first < second:
                a, b = find(start + int(first)), find(start + int(second))
                parents[max(a, b)] = min(a, b)
    return [find(index) for index in range(len(parents))]
