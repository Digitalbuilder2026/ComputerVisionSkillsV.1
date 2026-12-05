# Sources (scraped with Firecrawl, 2026-12-05)

- Docs (0.26 stable): https://scikit-image.org/docs/stable/
- User guide — image data types: https://scikit-image.org/docs/stable/user_guide/data_types.html
- User guide — NumPy for images / coordinate conventions: https://scikit-image.org/docs/stable/user_guide/numpy_images.html
- Release notes 0.26.0: https://scikit-image.org/docs/stable/release_notes/release_0.26.html
- API reference: https://scikit-image.org/docs/stable/api/api.html
- Examples gallery: https://scikit-image.org/docs/stable/auto_examples/index.html
- SKIP 3 (transition to 1.0): https://scikit-image.org/docs/stable/skips/3-transition-to-v1.html
- PyPI: https://pypi.org/project/scikit-image/ (0.26.0 latest at time of writing)

## Verification (scikit-image 0.26.0, NumPy 2.x, Python 3.13)
- All function names in `api-map.md` checked with `hasattr`.
- Deprecation warnings confirmed for `min_size=`, `binary_opening`, `square`, old regionprops names; `plugin=` shows as `<DEPRECATED>` in the `io.imread` signature.
- `AffineTransform.from_estimate` and `CircleModel.from_estimate` work; degenerate input returns a falsy `FailedEstimation` with `.message`.
- The SKILL.md snippets run in `tests/test_scikit_image.py`.
