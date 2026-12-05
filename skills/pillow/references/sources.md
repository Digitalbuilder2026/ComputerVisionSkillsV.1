# Sources and verification — Pillow skill

Scraped with Firecrawl on 2026-12-05:
- https://pillow.readthedocs.io/en/stable/releasenotes/13.0.0.html — 13.0.0 release notes (2026-10-16)
- https://pillow.readthedocs.io/en/stable/deprecations.html — deprecated and removed features
- https://pillow.readthedocs.io/en/stable/handbook/tutorial.html — handbook tutorial
- https://pillow.readthedocs.io/en/stable/reference/ImageOps.html — ImageOps reference
- https://pillow.readthedocs.io/en/stable/reference/ (Image, ImageDraw, ImageFont, ImageFilter) — API reference
- https://pypi.org/project/pillow/ — current version check (13.0.0)

Verification (pillow 13.0.0, Python 3.11+, Linux): `tests/test_pillow.py` runs every SKILL.md snippet
on synthetic images. Confirmed: `getdata()` emits a DeprecationWarning; `load_default(size=18)`
returns a `FreeTypeFont`; `Image.MAX_IMAGE_PIXELS == 89478485`; saving mode `I` as PNG raises;
`Resampling.MKS2013/MKS2021` exist; WebP, AVIF, FreeType and Raqm are compiled into the wheel;
HEIC is not (needs `pillow-heif`).
