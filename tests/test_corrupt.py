import cv2
import numpy as np
import pytest

from road_damage_edge import cli
from road_damage_edge.corrupt import CORRUPTIONS, LEVELS, corrupt
from road_damage_edge.detect import read_image, write_image

each_kind = pytest.mark.parametrize("kind", CORRUPTIONS)


@pytest.fixture
def image():
    small = np.random.default_rng(0).integers(40, 200, (30, 40, 3), dtype=np.uint8)
    return cv2.resize(small, (320, 240), interpolation=cv2.INTER_CUBIC)


@each_kind
def test_shape_is_kept_and_the_input_is_not_changed(image, kind):
    before = image.copy()
    result = corrupt(image, kind, 2, "a")
    assert result.shape == image.shape
    assert result.dtype == np.uint8
    np.testing.assert_array_equal(image, before)


@each_kind
def test_same_name_gives_the_same_result(image, kind):
    np.testing.assert_array_equal(corrupt(image, kind, 2, "a"), corrupt(image, kind, 2, "a"))
    assert (corrupt(image, kind, 2, "a") != corrupt(image, kind, 2, "b")).any()


@each_kind
@pytest.mark.parametrize("name", ["a", "b", "c"])
def test_higher_levels_change_the_image_more(image, kind, name):
    errors = [
        np.abs(corrupt(image, kind, level, name).astype(int) - image).mean() for level in LEVELS
    ]
    assert 0 < errors[0] < errors[1] < errors[2]


@pytest.mark.parametrize("name", [str(i) for i in range(8)])
def test_blur_does_not_move_objects(name):
    # Otherwise the boxes would no longer fit the blurred photo.
    image = np.zeros((201, 201, 3), dtype=np.uint8)
    image[90:111, 90:111] = 255
    blurred = corrupt(image, "motion_blur", 3, name)[..., 0].astype(float)
    ys, xs = np.indices(blurred.shape)
    assert (xs * blurred).sum() / blurred.sum() == pytest.approx(100, abs=0.5)
    assert (ys * blurred).sum() / blurred.sum() == pytest.approx(100, abs=0.5)


def test_glare_never_darkens_and_low_light_does(image):
    assert (corrupt(image, "glare", 3, "a") >= image).all()
    assert corrupt(image, "low_light", 1, "a").mean() < image.mean()


def test_unknown_kind_and_level_are_rejected(image):
    with pytest.raises(ValueError, match="fog"):
        corrupt(image, "fog", 1, "a")
    with pytest.raises(ValueError, match="level"):
        corrupt(image, "glare", 4, "a")


def test_corrupt_command_matches_the_function(tmp_path, image):
    source, output = tmp_path / "in.png", tmp_path / "out.png"
    write_image(source, image)
    assert cli.main(["corrupt", str(source), str(output), "--kind", "glare", "--level", "3"]) == 0
    np.testing.assert_array_equal(read_image(output), corrupt(image, "glare", 3, "in"))
