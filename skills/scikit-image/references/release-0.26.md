# scikit-image 0.26.0 (2025-12-20) — official release notes (condensed)

Source: https://scikit-image.org/docs/stable/release_notes/release_0.26.html

## New features
- `skimage.graph.MCP.find_costs` gains `max_step_cost` (limit per-step cost).
- `skimage.measure.regionprops` gains `intensity_median`.

## API changes / deprecations
- `skimage.morphology`: `binary_erosion`, `binary_dilation`, `binary_opening`, `binary_closing` deprecated → use
  `erosion`, `dilation`, `opening`, `closing` (binary versions were not faster). Removal planned for 0.28.
- `MCP.find_costs`: `max_cost` (did nothing) deprecated → `max_step_cost`; `max_cumulative_cost` deprecated.
- `remove_small_holes`: `area_threshold` deprecated → `max_size` (removes holes **≤** value).
- `remove_small_objects`: `min_size` deprecated → `max_size` (removes objects **≤** value). Default `max_size=64`.
- `skimage.transform`: scalar `scale` with `dimensionality=3` in constructors deprecated; all constructor
  params except `matrix` are **keyword-only**.
- `restoration.rolling_ball(num_threads=)` → `workers=`; `restoration.cycle_spin(num_workers=)` → `workers=`.
- Old `regionprops` property names (e.g. `filled_area`, `bbox_area`) now emit deprecation warnings.
- New `from_estimate` class constructors for `LineModelND`, `CircleModel`, `EllipseModel` and for
  `AffineTransform`, `EssentialMatrixTransform`, `EuclideanTransform`, `FundamentalMatrixTransform`,
  `PiecewiseAffineTransform`, `PolynomialTransform`, `ProjectiveTransform`, `SimilarityTransform`,
  `ThinPlateSplineTransform`; the `.estimate()` method is deprecated. On failure `from_estimate`
  returns a falsy `FailedEstimation` object with a `.message` (verified in 0.26.0).
- `skimage.measure.fit.BaseModel` deprecated.
- Model `.params` deprecated → attributes: `LineModelND.origin/.direction`, `CircleModel.center/.radius`,
  `EllipseModel.center/.ax_lens/.theta`. No-arg constructors (`CircleModel()`) and `params=` in `predict*` deprecated.

## Earlier changes still relevant (verified in 0.26.0 by warnings)
- `morphology.square`, `rectangle`, `cube` deprecated since 0.25, removal in 0.27 → `morphology.footprint_rectangle(shape)`.
- `io.imread(..., plugin=)` plugin argument deprecated.

## Old → new regionprops names
| Old | New |
|---|---|
| `bbox_area` | `area_bbox` |
| `convex_area` | `area_convex` |
| `filled_area` | `area_filled` |
| `equivalent_diameter` | `equivalent_diameter_area` |
| `major_axis_length` / `minor_axis_length` | `axis_major_length` / `axis_minor_length` |
| `max_intensity` / `mean_intensity` / `min_intensity` | `intensity_max` / `intensity_mean` / `intensity_min` |
| `convex_image` / `filled_image` / `intensity_image` | `image_convex` / `image_filled` / `image_intensity` |
| `local_centroid` / `weighted_centroid` | `centroid_local` / `centroid_weighted` |
| `moments_hu` etc. unchanged | |

## Future: scikit-image 1.0 / `skimage2`
SKIP 3 (https://scikit-image.org/docs/stable/skips/3-transition-to-v1.html) describes a breaking
transition to a cleaned-up API. Until it ships on PyPI, write code against `skimage` 0.26.
