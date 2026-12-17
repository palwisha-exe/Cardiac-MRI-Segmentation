import numpy as np
import pytest

from cardiac_mri_seg.demo import make_synthetic_scene


def test_synthetic_scene_is_deterministic_and_uses_known_labels():
    image1, labels1 = make_synthetic_scene(1, 128)
    image2, labels2 = make_synthetic_scene(1, 128)
    assert image1.shape == labels1.shape == (128, 128)
    assert image1.dtype == np.float32
    assert labels1.dtype == np.uint8
    np.testing.assert_array_equal(image1, image2)
    np.testing.assert_array_equal(labels1, labels2)
    assert set(np.unique(labels1)) == {0, 1, 2, 3}
    assert np.isfinite(image1).all() and image1.min() >= 0 and image1.max() <= 1


def test_synthetic_scene_rejects_invalid_controls():
    with pytest.raises(ValueError):
        make_synthetic_scene(4)
    with pytest.raises(ValueError):
        make_synthetic_scene(0, 32)
