---
name: scikit-image
description: Scientific image analysis in Python with scikit-image (skimage) 0.26 — thresholding, segmentation (watershed, SLIC, labeling), measuring regions (area, centroid, intensity via regionprops), morphology, filters and edges, denoising/restoration, exposure/contrast, color spaces, geometric transforms and registration, feature detection (blobs, corners, ORB/SIFT, HOG), and image quality metrics (SSIM/PSNR). Use when the user wants to count or measure objects (cells, coins, particles, grains), segment microscopy/scientific images, compute image statistics, or do NumPy-native image processing without OpenCV.
---

# scikit-image (`skimage`) — 0.26

Grounded in the official docs at https://scikit-image.org/docs/stable/ (0.26.0, released
2025-12-20; still current on PyPI 2026-12-05) and verified by running the snippets against
`scikit-image==0.26.0`. See `references/sources.md`.

## Install / import
```bash
pip install scikit-image          # imports as skimage; needs numpy, scipy, imageio, pillow, networkx
pip install PyWavelets pooch      # optional: restoration.estimate_sigma / denoise_wavelet need pywt; pooch for ski.data extras
```
```python
import skimage as ski              # the docs' style: ski.filters.sobel(...), lazy-loads submodules
import numpy as np
```

## Core conventions (from the user guide — get these right)

- Images are NumPy arrays. Coordinates are **`(row, col)`** — not `(x, y)`. Origin top-left.
  2D gray `(row, col)`, RGB `(row, col, ch)`, volume `(pln, row, col)`. Color is **RGB** (OpenCV is BGR: flip with `img[..., ::-1]`).
- Color/multichannel functions take **`channel_axis`** (default `-1` where channels are required; `None` = no channel axis). The old `multichannel=` argument is gone.
- Dtype ranges: `uint8` 0–255, `uint16` 0–65535, **float −1–1 or 0–1**. **Never `astype` an image** — use
  `ski.util.img_as_float`, `img_as_ubyte`, `img_as_uint`, `img_as_int`, which rescale properly.
- Functions may return a different dtype than they got (many return float64 in 0–1). Convert at the end:
  `ski.util.img_as_ubyte(out)` before saving 8-bit or passing to OpenCV.
- Some functions (e.g. `transform.resize/rescale/rotate/warp`) rescale ints to float 0–1 unless `preserve_range=True` — use it for measurements/physical units and label images (with `order=0, anti_aliasing=False` for labels).
- 10/12/14-bit camera data in uint16: `ski.exposure.rescale_intensity(img, in_range="uint12")`.

## 0.26 API changes — use the new names (old ones warn or are gone)

| Don't write | Write (0.26) |
|---|---|
| `morphology.binary_erosion/dilation/opening/closing` | `morphology.erosion/dilation/opening/closing` (work on bool; binary_* removed in 0.28) |
| `remove_small_objects(bw, min_size=64)` | `remove_small_objects(bw, max_size=64)` (removes objects **≤** max_size) |
| `remove_small_holes(bw, area_threshold=64)` | `remove_small_holes(bw, max_size=64)` |
| `morphology.square(5)`, `rectangle(h, w)`, `cube(n)` (deprecated 0.25, removed 0.27) | `morphology.footprint_rectangle((5, 5))`, `footprint_rectangle((n, n, n))` |
| `tf = AffineTransform(); tf.estimate(src, dst)` | `tf = AffineTransform.from_estimate(src, dst)`; check `if not tf:` (failure returns a falsy `FailedEstimation` with `.message`) |
| `AffineTransform(np.eye(3), scale=2)` positional args | keyword-only: `AffineTransform(scale=2, rotation=0.1, translation=(5, 0))` (or `matrix=`) |
| `CircleModel(); cm.estimate(pts); cm.params` | `cm = CircleModel.from_estimate(pts)`; `cm.center`, `cm.radius` (Ellipse: `center, ax_lens, theta`; Line: `origin, direction`) |
| regionprops `filled_area`, `bbox_area`, `convex_area`, `major_axis_length`, `mean_intensity`, `equivalent_diameter`… | `area_filled`, `area_bbox`, `area_convex`, `axis_major_length`, `intensity_mean`, `equivalent_diameter_area` (0.26 adds `intensity_median`) |
| `rolling_ball(..., num_threads=)`, `cycle_spin(..., num_workers=)` | `workers=` |
| `io.imread(path, plugin=...)` | `io.imread(path)` (plugin system deprecated; imageio is used) |
| `multichannel=True` | `channel_axis=-1` |

## Canonical snippets

### Threshold → clean → label → measure (count & size objects)
```python
img = ski.io.imread("cells.png", as_gray=True)          # float 0–1 when as_gray=True
smooth = ski.filters.gaussian(img, sigma=1)
t = ski.filters.threshold_otsu(smooth)                    # or threshold_li / threshold_yen / threshold_local
bw = smooth > t                                           # invert (<) for dark objects on bright bg
bw = ski.morphology.opening(bw, ski.morphology.disk(2))
bw = ski.morphology.remove_small_objects(bw, max_size=50)
bw = ski.morphology.remove_small_holes(bw, max_size=50)
bw = ski.segmentation.clear_border(bw)                    # drop objects touching the edge
labels = ski.measure.label(bw, connectivity=2)
props = ski.measure.regionprops_table(
    labels, intensity_image=img,
    properties=("label", "area", "centroid", "bbox", "eccentricity", "solidity",
                "axis_major_length", "intensity_mean"))
print("count:", labels.max())
# import pandas as pd; df = pd.DataFrame(props)   # columns: centroid-0 (row), centroid-1 (col), bbox-0..3
overlay = ski.color.label2rgb(labels, image=img, bg_label=0, alpha=0.3)
ski.io.imsave("overlay.png", ski.util.img_as_ubyte(overlay))
```
Physical units: `regionprops(labels, spacing=(um_per_px, um_per_px))`.

### Separate touching objects — distance-transform watershed
```python
from scipy import ndimage as ndi
dist = ndi.distance_transform_edt(bw)
coords = ski.feature.peak_local_max(dist, min_distance=7, labels=ski.measure.label(bw))
markers = np.zeros(dist.shape, dtype=int); markers[tuple(coords.T)] = np.arange(1, len(coords) + 1)
labels = ski.segmentation.watershed(-dist, markers, mask=bw)
```

### Superpixels / unsupervised segmentation
```python
rgb = ski.io.imread("photo.jpg")
segs = ski.segmentation.slic(rgb, n_segments=250, compactness=10, start_label=1)   # channel_axis=-1 default
boundaries = ski.segmentation.mark_boundaries(rgb, segs)                            # float RGB 0–1
fz = ski.segmentation.felzenszwalb(rgb, scale=100, sigma=0.5, min_size=50)
```

### Filters, edges, contrast, denoise
```python
edges = ski.feature.canny(gray, sigma=2)                  # bool
sob = ski.filters.sobel(gray)
eq = ski.exposure.equalize_adapthist(gray, clip_limit=0.03)   # CLAHE, float out
p2, p98 = np.percentile(gray, (2, 98)); stretched = ski.exposure.rescale_intensity(gray, in_range=(p2, p98))
sigma = ski.restoration.estimate_sigma(rgb, channel_axis=-1, average_sigmas=True)
den = ski.restoration.denoise_nl_means(rgb, h=0.8 * sigma, sigma=sigma, fast_mode=True, channel_axis=-1)
den_tv = ski.restoration.denoise_tv_chambolle(rgb, weight=0.1, channel_axis=-1)
bg = ski.restoration.rolling_ball(gray, radius=50); flat = gray - bg
```

### Color, geometry, registration
```python
gray = ski.color.rgb2gray(rgb)                            # float 0–1; drop alpha first: ski.color.rgba2rgb
hsv = ski.color.rgb2hsv(rgb); lab = ski.color.rgb2lab(rgb)
small = ski.transform.resize(rgb, (rgb.shape[0] // 2, rgb.shape[1] // 2), anti_aliasing=True)
rot = ski.transform.rotate(rgb, 30, resize=True)
tf = ski.transform.ProjectiveTransform.from_estimate(src_xy, dst_xy)    # points are (x, y) = (col, row)!
if not tf: raise RuntimeError(tf.message)
warped = ski.transform.warp(img, tf.inverse, output_shape=out_shape)
shift, error, _ = ski.registration.phase_cross_correlation(ref, moving)  # sub-pixel with upsample_factor=10
```
Note: transforms, `ProjectiveTransform`, `warp` and feature keypoint matching use **(x, y) = (col, row)**
point order, while `regionprops` centroids and `peak_local_max` return **(row, col)**. Swap with `pts[:, ::-1]`.

### Features and matching
```python
blobs = ski.feature.blob_log(gray, max_sigma=30, num_sigma=10, threshold=0.1)  # rows: (r, c, sigma); radius ≈ sigma*sqrt(2)
corners = ski.feature.corner_peaks(ski.feature.corner_harris(gray), min_distance=5)
orb = ski.feature.ORB(n_keypoints=300); orb.detect_and_extract(gray)
kp1, d1 = orb.keypoints, orb.descriptors      # keypoints are (row, col)
matches = ski.feature.match_descriptors(d1, d2, cross_check=True)
hog_vec, hog_img = ski.feature.hog(gray, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), visualize=True)
result = ski.feature.match_template(gray, template); r, c = np.unravel_index(np.argmax(result), result.shape)
```

### Quality metrics
```python
ssim = ski.metrics.structural_similarity(a, b, data_range=b.max() - b.min(), channel_axis=-1)  # data_range required for float
psnr = ski.metrics.peak_signal_noise_ratio(ref, test, data_range=1.0)
```

### Drawing (returns coordinates, you assign pixels)
```python
rr, cc = ski.draw.disk((row, col), radius, shape=img.shape); img[rr, cc] = 1
rr, cc = ski.draw.rectangle_perimeter(start=(r0, c0), end=(r1, c1), shape=img.shape); img[rr, cc] = 1
```

## When to use which library
- scikit-image: measurement, segmentation, scientific/microscopy pipelines, 3-D volumes, readable NumPy code.
- OpenCV: speed, video/camera I/O, DNN inference, real-time loops. Combine freely — convert BGR↔RGB and dtypes.
- Pillow: file formats, simple edits, thumbnails, text/drawing for display.

## Workflow rules for Claude
1. `import skimage as ski`; confirm `ski.__version__` ≥ 0.26 if using `from_estimate`/`max_size`.
2. Track dtype and range at each step; convert with `img_as_*` before saving or handing to other libraries.
3. Report measurements as a table (CSV/DataFrame) and save a labeled overlay image for visual checking.
4. For 3-D or anisotropic data pass `spacing=`; for color pass `channel_axis=-1`.
5. Run with warnings visible (`python -W default`) and fix any DeprecationWarning with the table above.

## References in this skill
- `references/api-map.md` — task → function table across all submodules.
- `references/release-0.26.md` — official 0.26 release notes (API changes, deprecations).
- `references/sources.md` — URLs scraped and verification log.
