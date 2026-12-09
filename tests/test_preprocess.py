import cv2  # reference implementations only
import numpy as np

from pets.preprocess import (
    PreprocConfig,
    contrast_stretching,
    equalize_channel,
    gaussian_filter,
    gaussian_kernel1d,
    histogram,
    intensity_normalisation,
    mean_filter,
    median_filter,
    preprocess,
)


def _img(seed=0, shape=(40, 48, 3)):
    return np.random.default_rng(seed).integers(0, 256, shape, dtype=np.uint8)


def test_histogram_counts_every_value():
    x = np.array([[0, 0, 255], [7, 7, 7]], dtype=np.uint8)
    h = histogram(x, 256)
    assert h.sum() == 6 and h[0] == 2 and h[7] == 3 and h[255] == 1
    assert histogram(x, 4, (0, 256)).tolist() == [5, 0, 0, 1]


def test_mean_filter_matches_box_filter():
    img = _img()
    ref = cv2.blur(img, (3, 3), borderType=cv2.BORDER_REFLECT_101)
    assert np.abs(mean_filter(img, 3).astype(int) - ref.astype(int)).max() <= 1


def test_gaussian_filter_matches_reference():
    img = _img(1)
    k = gaussian_kernel1d(1.0)
    assert len(k) == 7 and np.isclose(k.sum(), 1.0)
    ref = cv2.GaussianBlur(img, (7, 7), 1.0, borderType=cv2.BORDER_REFLECT_101)
    assert np.abs(gaussian_filter(img, 1.0).astype(int) - ref.astype(int)).max() <= 1


def test_median_filter_matches_reference_inside_border():
    img = _img(2)
    ref = cv2.medianBlur(img, 3)
    np.testing.assert_array_equal(median_filter(img, 3)[1:-1, 1:-1], ref[1:-1, 1:-1])


def test_median_removes_salt_noise():
    img = np.full((20, 20, 3), 100, np.uint8)
    img[10, 10] = 255
    assert median_filter(img, 3)[10, 10, 0] == 100


def test_equalisation_matches_reference_and_flattens_histogram():
    ch = np.clip(np.random.default_rng(3).normal(100, 15, (64, 64)), 0, 255).astype(np.uint8)
    ours = equalize_channel(ch)
    ref = cv2.equalizeHist(ch)
    assert np.abs(ours.astype(int) - ref.astype(int)).max() <= 1
    assert ours.min() == 0 and ours.max() == 255


def test_contrast_stretching_expands_range():
    img = np.clip(np.random.default_rng(4).normal(120, 10, (32, 32, 3)), 0, 255).astype(np.uint8)
    out = contrast_stretching(img)
    v_in = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)[..., 2]
    v_out = cv2.cvtColor(out, cv2.COLOR_RGB2HSV)[..., 2]
    assert np.ptp(v_out) > np.ptp(v_in)


def test_intensity_normalisation_sets_mean_and_std():
    img = np.clip(np.random.default_rng(5).normal(60, 10, (32, 32, 3)), 0, 255).astype(np.uint8)
    out = intensity_normalisation(img).astype(float)
    assert abs(out.mean() - 128) < 2 and abs(out.std() - 48) < 2


def test_pipeline_output_shape_and_type():
    img = _img(6, (300, 200, 3))
    for cfg in [PreprocConfig(64), PreprocConfig(96, "median", "histeq", True), PreprocConfig(128, "gaussian", "stretch")]:
        out = preprocess(img, cfg)
        assert out.shape == (cfg.resolution, cfg.resolution, 3) and out.dtype == np.uint8
