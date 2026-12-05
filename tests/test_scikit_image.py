"""Run the scikit-image SKILL.md snippets on built-in sample data. pytest tests/test_scikit_image.py"""
import warnings

import numpy as np
import pytest
import skimage as ski
from scipy import ndimage as ndi


def test_version():
    major, minor = (int(x) for x in ski.__version__.split(".")[:2])
    assert (major, minor) >= (0, 26)


def test_count_and_measure(tmp_path):
    img = ski.util.img_as_float(ski.data.coins())
    smooth = ski.filters.gaussian(img, sigma=1)
    bw = smooth > ski.filters.threshold_otsu(smooth)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        bw = ski.morphology.opening(bw, ski.morphology.disk(2))
        bw = ski.morphology.remove_small_objects(bw, max_size=50)
        bw = ski.morphology.remove_small_holes(bw, max_size=50)
        ski.morphology.footprint_rectangle((5, 5))
    bw = ski.segmentation.clear_border(bw)
    labels = ski.measure.label(bw, connectivity=2)
    props = ski.measure.regionprops_table(
        labels, intensity_image=img,
        properties=("label", "area", "centroid", "bbox", "eccentricity", "solidity",
                    "axis_major_length", "intensity_mean", "intensity_median"))
    assert labels.max() > 5 and "centroid-0" in props
    overlay = ski.color.label2rgb(labels, image=img, bg_label=0, alpha=0.3)
    ski.io.imsave(tmp_path / "overlay.png", ski.util.img_as_ubyte(overlay))

    dist = ndi.distance_transform_edt(bw)
    coords = ski.feature.peak_local_max(dist, min_distance=7, labels=ski.measure.label(bw))
    markers = np.zeros(dist.shape, dtype=int); markers[tuple(coords.T)] = np.arange(1, len(coords) + 1)
    assert ski.segmentation.watershed(-dist, markers, mask=bw).max() >= labels.max()


def test_segmentation_filters_color():
    rgb = ski.data.astronaut()[::4, ::4]
    segs = ski.segmentation.slic(rgb, n_segments=100, compactness=10, start_label=1)
    ski.segmentation.mark_boundaries(rgb, segs)
    ski.segmentation.felzenszwalb(rgb, scale=100, sigma=0.5, min_size=50)
    gray = ski.color.rgb2gray(rgb)
    assert ski.feature.canny(gray, sigma=2).dtype == bool
    ski.exposure.equalize_adapthist(gray, clip_limit=0.03)
    sigma = ski.restoration.estimate_sigma(rgb, channel_axis=-1, average_sigmas=True)
    ski.restoration.denoise_tv_chambolle(rgb, weight=0.1, channel_axis=-1)
    ski.restoration.denoise_nl_means(rgb, h=0.8 * sigma, sigma=sigma, fast_mode=True, channel_axis=-1)
    ski.color.rgb2lab(rgb); ski.transform.rotate(rgb, 30, resize=True)


def test_from_estimate_and_registration():
    src = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], float)
    tf = ski.transform.ProjectiveTransform.from_estimate(src, src * 2 + 5)
    assert tf and np.allclose(tf(src), src * 2 + 5)
    bad = ski.transform.AffineTransform.from_estimate(np.zeros((3, 2)), np.zeros((3, 2)))
    assert not bad and bad.message
    t = np.linspace(0, 2 * np.pi, 50)
    cm = ski.measure.CircleModel.from_estimate(np.c_[10 + 5 * np.cos(t), 20 + 5 * np.sin(t)])
    assert np.allclose(cm.center, (10, 20)) and np.isclose(cm.radius, 5)
    ref = ski.util.img_as_float(ski.data.camera())
    shift, _, _ = ski.registration.phase_cross_correlation(ref, ndi.shift(ref, (3, -2)))
    assert np.allclose(shift, (-3, 2))


def test_features_metrics_draw():
    gray = ski.util.img_as_float(ski.data.camera())[::2, ::2]
    ski.feature.blob_log(gray, max_sigma=30, num_sigma=10, threshold=0.1)
    ski.feature.corner_peaks(ski.feature.corner_harris(gray), min_distance=5)
    orb = ski.feature.ORB(n_keypoints=100); orb.detect_and_extract(gray)
    ski.feature.match_descriptors(orb.descriptors, orb.descriptors, cross_check=True)
    ski.feature.hog(gray, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), visualize=True)
    assert ski.metrics.structural_similarity(gray, gray, data_range=1.0) == pytest.approx(1.0)
    img = np.zeros((50, 50)); rr, cc = ski.draw.disk((25, 25), 10, shape=img.shape); img[rr, cc] = 1
    assert img.sum() > 250
