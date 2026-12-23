"""Simulate poor camera conditions: motion blur, glare and low light.

Each corruption has three levels. The same photo name always gives the same result, and only the
strength changes between levels, so scores at different levels can be compared.
"""

import functools
import zlib

import cv2
import numpy as np

LEVELS = (1, 2, 3)

# Blur length as a share of the longer image side.
BLUR_LENGTH = {1: 0.01, 2: 0.02, 3: 0.04}
# Peak brightness added by the glare, and its radius as a share of the longer side.
GLARE = {1: (0.5, 0.15), 2: (0.8, 0.25), 3: (1.0, 0.4)}
# Remaining light, and how many photons a white pixel collects. Fewer photons mean more noise.
LOW_LIGHT = {1: (0.35, 400), 2: (0.15, 150), 3: (0.06, 60)}


def motion_blur(image: np.ndarray, level: int, rng: np.random.Generator) -> np.ndarray:
    """Average each pixel along a line, as if the camera moved during the exposure."""
    angle = rng.uniform(0, np.pi)
    length = max(3, BLUR_LENGTH[level] * max(image.shape[:2]))
    size = int(np.ceil(length)) | 1  # odd, so the kernel has a centre and boxes stay in place
    centre = size // 2
    kernel = np.zeros((size, size), dtype=np.float32)
    for step in np.linspace(-length / 2, length / 2, size * 4):
        x = round(centre + step * np.cos(angle))
        y = round(centre + step * np.sin(angle))
        if 0 <= x < size and 0 <= y < size:
            kernel[y, x] = 1
    return cv2.filter2D(image, -1, kernel / kernel.sum(), borderType=cv2.BORDER_REFLECT)


def glare(image: np.ndarray, level: int, rng: np.random.Generator) -> np.ndarray:
    """Add a bright spot, like low sun or a reflection on the windscreen."""
    height, width = image.shape[:2]
    centre_x, centre_y = rng.uniform(0.2, 0.8) * width, rng.uniform(0.2, 0.8) * height
    strength, spread = GLARE[level]
    radius = spread * max(height, width)
    # A round Gaussian is the product of one along x and one along y.
    along_x = np.exp(-((np.arange(width, dtype=np.float32) - centre_x) ** 2) / (2 * radius**2))
    along_y = np.exp(-((np.arange(height, dtype=np.float32) - centre_y) ** 2) / (2 * radius**2))
    light = (strength * np.outer(along_y, along_x)).astype(np.float32)[..., None]
    # Move each pixel towards white, so bright areas saturate instead of overflowing.
    return to_uint8(image + (255 - image.astype(np.float32)) * light)


@functools.cache
def noisy_values(level: int) -> np.ndarray:
    """For each of the 256 pixel values, 4096 random results of taking the photo in low light.

    Drawing a photon count for every pixel is slow. Picking from this table looks the same.
    """
    light, photons = LOW_LIGHT[level]
    # Light adds up linearly, but image files are gamma encoded, so convert there and back.
    linear = (np.arange(256) / 255) ** 2.2 * light
    counts = np.random.default_rng(level).poisson(linear[:, None] * photons, (256, 4096))
    return to_uint8(255 * np.clip(counts / photons, 0, 1) ** (1 / 2.2))


def low_light(image: np.ndarray, level: int, rng: np.random.Generator) -> np.ndarray:
    """Darken the scene and add the noise a sensor shows when it collects little light."""
    table = noisy_values(level)
    picks = rng.integers(0, table.shape[1], image.shape, dtype=np.uint16)
    return table[image, picks]


def to_uint8(image: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


CORRUPTIONS = {"motion_blur": motion_blur, "glare": glare, "low_light": low_light}


def corrupt(image: np.ndarray, kind: str, level: int, name: str) -> np.ndarray:
    """Return a corrupted copy of a BGR image. The photo's name decides the random details."""
    if kind not in CORRUPTIONS:
        raise ValueError(f"unknown corruption: {kind}")
    if level not in LEVELS:
        raise ValueError(f"level must be 1, 2 or 3, not {level}")
    # hash() changes between runs, so use a checksum as the seed.
    rng = np.random.default_rng(zlib.crc32(f"{kind}/{name}".encode()))
    return CORRUPTIONS[kind](image, level, rng)
