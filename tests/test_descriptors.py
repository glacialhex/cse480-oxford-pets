import numpy as np
import pytest
from scipy import stats
from skimage.feature import graycomatrix, graycoprops, hog as sk_hog, local_binary_pattern  # references only

from pets import descriptors as D


def _img(seed=0, size=128):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 256, (size // 8, size // 8, 3)).astype(np.uint8)
    img = np.kron(base, np.ones((8, 8, 1), dtype=np.uint8))  # blocky image with real structure
    noise = rng.integers(-20, 21, img.shape)
    return np.clip(img.astype(int) + noise, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- dimensions and names


@pytest.mark.parametrize("res", [64, 96, 128])
def test_every_family_matches_its_names(res):
    img = _img(1, res)
    feats = D.handcrafted_features(img)
    names = D.handcrafted_names(res)
    for fam in D.FAMILIES:
        assert feats[fam].ndim == 1 and feats[fam].dtype == np.float32
        assert len(feats[fam]) == len(names[fam]), fam
        assert np.all(np.isfinite(feats[fam])), fam


# ---------------------------------------------------------------- colour


def test_colour_moments_and_histograms():
    img = _img(2)
    f = D.colour_features(img)
    r = img[..., 0].ravel() / 255.0
    np.testing.assert_allclose(f[:4], [r.mean(), r.std(), stats.skew(r), stats.kurtosis(r)], rtol=1e-4, atol=1e-5)
    rgb_hist = f[24 : 24 + 3 * D.COLOUR_RGB_BINS].reshape(3, -1)
    np.testing.assert_allclose(rgb_hist.sum(axis=1), 1.0, atol=1e-5)
    assert f[24 + 3 * D.COLOUR_RGB_BINS :].sum() == pytest.approx(1.0, abs=1e-5)


def test_constant_image_has_zero_spread():
    f = D.colour_features(np.full((32, 32, 3), 90, np.uint8))
    assert f[1] == 0 and f[2] == 0 and f[3] == 0


# ---------------------------------------------------------------- LBP


def test_lbp_codes_match_reference():
    grey = _img(3)[..., 0]
    ours = D.lbp_codes(grey, 8, 1.0)
    ref = local_binary_pattern(grey, 8, 1, method="uniform").astype(int)
    inner = (slice(2, -2), slice(2, -2))
    assert np.mean(ours[inner] == ref[inner]) > 0.99


def test_lbp_flat_image_is_all_ones_code():
    codes = D.lbp_codes(np.full((10, 10), 50, np.uint8))
    assert np.all(codes == 8)  # every neighbour >= centre -> 8 ones, uniform


def test_lbp_histograms_are_normalised():
    f = D.lbp_features(_img(4)[..., 1])
    hists = f.reshape(1 + D.LBP_GRID**2, D.LBP_P + 2)
    np.testing.assert_allclose(hists.sum(axis=1), 1.0, atol=1e-5)


# ---------------------------------------------------------------- GLCM


@pytest.mark.parametrize("d", [1, 2, 4])
@pytest.mark.parametrize("a", [0, 45, 90, 135])
def test_glcm_and_props_match_reference(d, a):
    grey = _img(5)[..., 2]
    q = D.quantise(grey, 16)
    ours = D.glcm(q, d, a, 16)
    ref = graycomatrix(q.astype(np.uint8), [d], [np.deg2rad(a)], levels=16, symmetric=True, normed=True)[:, :, 0, 0]
    np.testing.assert_allclose(ours, ref, atol=1e-12)
    props = D.glcm_props(ours)
    ref4 = graycomatrix(q.astype(np.uint8), [d], [np.deg2rad(a)], levels=16, symmetric=True, normed=True)
    for k, name in enumerate(D.GLCM_PROPS):
        if name == "entropy":
            nz = ref[ref > 0]
            expected = -np.sum(nz * np.log2(nz))
        else:
            expected = graycoprops(ref4, name)[0, 0]
        assert props[k] == pytest.approx(expected, rel=1e-6, abs=1e-9), name


# ---------------------------------------------------------------- HOG


def test_hog_orientation_of_simple_ramps():
    x = np.tile(np.arange(64, dtype=np.uint8) * 3, (64, 1))  # brightness grows along x
    cells = D.hog_cells(x, 16, 9)
    inner = cells[1:-1, 1:-1].sum(axis=(0, 1))
    # gradient angle 0 deg sits halfway between bin centres 10 deg (bin 0) and 170 deg (bin 8)
    assert inner[0] == pytest.approx(inner[8]) and inner[1:8].sum() == pytest.approx(0)
    cells_v = D.hog_cells(x.T.copy(), 16, 9)
    assert np.argmax(cells_v[1:-1, 1:-1].sum(axis=(0, 1))) == 4  # 90 deg -> centre bin 4


def test_hog_dimensions_and_block_norm():
    grey = _img(6)[..., 0]
    f = D.hog_features(grey)
    assert f.size == 7 * 7 * 4 * 9
    blocks = f.reshape(-1, 36)
    np.testing.assert_allclose(np.linalg.norm(blocks, axis=1), 1.0, atol=1e-3)
    assert D.hog_pooled_features(grey).size == 4 * 4 * 9


def test_hog_correlates_with_reference_implementation():
    grey = _img(7)[..., 1]
    ours = D.hog_features(grey)
    ref = sk_hog(grey, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), block_norm="L2-Hys",
                 feature_vector=True)
    assert ours.size == ref.size
    assert np.corrcoef(ours, ref)[0, 1] > 0.9
