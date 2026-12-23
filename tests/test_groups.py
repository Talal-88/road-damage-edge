import cv2
import numpy as np

from road_damage_edge.data.groups import fingerprint, group_similar


def scene(seed):
    small = np.random.default_rng(seed).integers(0, 255, (12, 12), dtype=np.uint8)
    return cv2.resize(small, (300, 300), interpolation=cv2.INTER_CUBIC)


def bits(count):
    """A fingerprint with the first `count` of 256 bits set."""
    return np.packbits(np.arange(256) < count)


def test_brightness_and_noise_do_not_separate_a_photo_from_its_copy():
    original = scene(0)
    noise = np.random.default_rng(1).normal(0, 4, original.shape)
    copy = np.clip(original * 0.8 + 10 + noise, 0, 255).astype(np.uint8)
    prints = np.stack([fingerprint(image) for image in (original, scene(5), copy)])
    assert group_similar(prints) == [0, 1, 0]


def test_threshold_is_inclusive():
    prints = np.stack([bits(0), bits(10)])
    assert group_similar(prints, max_distance=10) == [0, 0]
    assert group_similar(prints, max_distance=9) == [0, 1]


def test_chains_share_a_group_across_blocks():
    # 0-10-20-30 are linked step by step, although 0 and 30 are far apart.
    prints = np.stack([bits(30), bits(200), bits(0), bits(20), bits(10)])
    for block in (1, 2, 256):
        assert group_similar(prints, max_distance=10, block=block) == [0, 1, 0, 0, 0]
