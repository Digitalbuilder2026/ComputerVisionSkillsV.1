---
name: pillow
description: Open, convert, resize, crop, rotate, annotate and save images in Python with Pillow (PIL) 13 — thumbnails, EXIF-correct orientation, format conversion (JPEG/PNG/WebP/AVIF/GIF/TIFF/PDF), drawing boxes and text with ImageDraw/ImageFont, filters and enhancement, compositing/alpha, animated GIFs, and converting to/from NumPy for OpenCV, scikit-image, YOLO or ML models. Use whenever the user asks for PIL/Pillow code or light image cleanup/preparation tasks (batch resize, watermark, make thumbnails, convert formats, fix rotated phone photos, draw detection results).
---

# Pillow (`PIL`) — 13.0

Grounded in the official docs at https://pillow.readthedocs.io/en/stable/ (Pillow 13.0.0,
released 2026-10-16) and verified against `pillow==13.0.0`. See `references/sources.md`.

## Install / version notes
```bash
pip install --upgrade "pillow>=13"      # import name is PIL
```
- Pillow 13.0.0 fixes many security issues (critical JPEG decoder overflow, decompression-bomb
  bypasses, TIFF/PDF bugs). **Upgrade before processing untrusted uploads.** Requires Python ≥ 3.11.
- Wheels include WebP, AVIF, FreeType and Raqm (complex text layout) support (HEIC/HEIF needs the separate `pillow-heif` plugin); check with
  `from PIL import features; features.check("avif")`.

## Gotchas (old code that breaks or warns)

| Don't write | Write |
|---|---|
| `Image.ANTIALIAS`, `Image.LINEAR`, `Image.CUBIC` (removed in 10) | `Image.Resampling.LANCZOS`, `.BILINEAR`, `.BICUBIC` (13 adds `MKS2013`, `MKS2021`) |
| `Image.FLIP_LEFT_RIGHT` style constants | `Image.Transpose.FLIP_LEFT_RIGHT`, `ROTATE_90`, … |
| `draw.textsize(text, font)`, `font.getsize(text)` (removed) | `draw.textbbox((x, y), text, font=font)` → `(l, t, r, b)`; `draw.textlength(text, font=font)` |
| `im.getdata()` (deprecated 12.1, removed in 14) | `im.get_flattened_data()` (tuple) — or better `np.asarray(im)` |
| `ImageMath.eval(...)` (removed 12) | `ImageMath.lambda_eval(...)` (or `unsafe_eval`) |
| `Image.fromarray(arr, mode="RGB")` to change dtype | `Image.fromarray(arr)` (mode inferred from shape/dtype); convert dtype in NumPy first |
| Saving mode `"I"` (32-bit) to PNG (now an error) | `im.convert("I;16").save("out.png")` |
| `ExifTags.IFD.Makernote` | `ExifTags.IFD.MakerNote` |
| `im.get_child_images()` on a plain Image | `ImageFile.ImageFile.get_child_images()` |

## Core conventions
- `Image.open()` is **lazy**: it reads the header; pixels load on first access or `im.load()`.
  Use `with Image.open(p) as im:` and `.copy()`/`.load()` anything you keep after the block.
- `im.size` is **`(width, height)`**; NumPy `np.asarray(im).shape` is `(height, width, channels)`.
- Boxes are `(left, upper, right, lower)` with right/lower exclusive.
- Modes: `"1"`, `"L"` (8-bit gray), `"P"` (palette), `"RGB"`, `"RGBA"`, `"CMYK"`, `"YCbCr"`, `"LAB"`, `"HSV"`, `"I"`, `"F"`, `"I;16"`.
  `im.convert("RGB")` before saving JPEG (no alpha/palette), before ML models, and before NumPy math.
- Colors are **RGB** — OpenCV is BGR.
- Phone photos carry EXIF orientation: always `ImageOps.exif_transpose(im)` before processing or the image may be sideways.
- Large images: `Image.MAX_IMAGE_PIXELS` (≈89.5 MP) triggers `DecompressionBombWarning`, 2× that raises `DecompressionBombError`. Raise it deliberately only for trusted inputs.

## Canonical snippets

### Open safely, fix orientation, resize, save
```python
from PIL import Image, ImageOps

with Image.open("photo.jpg") as im:
    im = ImageOps.exif_transpose(im)              # rotate per EXIF; returns a new image
    im = im.convert("RGB")
    im.thumbnail((1024, 1024), Image.Resampling.LANCZOS)   # in place, keeps aspect, only shrinks
    im.save("photo_1024.jpg", quality=85, optimize=True, progressive=True)
```
Exact sizes (all keep aspect ratio):
```python
ImageOps.contain(im, (800, 600))                 # fit inside, no crop
ImageOps.cover(im, (800, 600))                   # cover, no crop (may exceed)
ImageOps.fit(im, (800, 600), centering=(0.5, 0.5))   # crop to exact size (center-crop)
ImageOps.pad(im, (640, 640), color=(114, 114, 114))  # letterbox to exact size
im.resize((w, h), Image.Resampling.BICUBIC)      # exact size, may distort
```

### Crop, rotate, paste, composite
```python
crop = im.crop((x0, y0, x1, y1))
rot = im.rotate(30, expand=True, resample=Image.Resampling.BICUBIC, fillcolor="white")  # counter-clockwise degrees
flipped = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
canvas = Image.new("RGB", (1200, 800), "white"); canvas.paste(crop, (50, 50))
logo = Image.open("logo.png").convert("RGBA"); base = im.convert("RGBA")
base.alpha_composite(logo, dest=(base.width - logo.width - 10, 10))   # watermark
blend = Image.blend(a.convert("RGB"), b.convert("RGB"), alpha=0.5)    # same size & mode
```

### Draw boxes and labels (e.g. detection results)
```python
from PIL import ImageDraw, ImageFont
im = im.convert("RGB"); draw = ImageDraw.Draw(im)
try:
    font = ImageFont.truetype("DejaVuSans.ttf", 18)   # any .ttf/.otf path
except OSError:
    font = ImageFont.load_default(size=18)            # built-in scalable font
for (x1, y1, x2, y2), label in detections:
    draw.rectangle((x1, y1, x2, y2), outline=(0, 255, 0), width=3)
    l, t, r, b = draw.textbbox((x1, y1), label, font=font, anchor="lb")   # anchor: left-baseline at box corner
    draw.rectangle((l - 2, t - 2, r + 2, b + 2), fill=(0, 255, 0))
    draw.text((x1, y1), label, fill="black", font=font, anchor="lb")
im.save("annotated.png")
```
Semi-transparent overlays: draw on `Image.new("RGBA", im.size, (0, 0, 0, 0))` then
`Image.alpha_composite(im.convert("RGBA"), overlay)`. Other primitives: `line`, `ellipse`,
`polygon`, `rounded_rectangle`, `arc`, `pieslice`, `point`, `multiline_text`.

### Filters and enhancement
```python
from PIL import ImageFilter, ImageEnhance
blur = im.filter(ImageFilter.GaussianBlur(radius=2))
sharp = im.filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=3))
edges = im.convert("L").filter(ImageFilter.FIND_EDGES)
med = im.filter(ImageFilter.MedianFilter(size=3))
brighter = ImageEnhance.Brightness(im).enhance(1.2)       # also Contrast, Color (saturation), Sharpness
auto = ImageOps.autocontrast(im, cutoff=1); eq = ImageOps.equalize(im)
gray = ImageOps.grayscale(im); inv = ImageOps.invert(im.convert("RGB"))
bw = im.convert("L").point(lambda p: 255 if p > 128 else 0, mode="1")   # threshold
```

### NumPy / OpenCV / ML interop
```python
import numpy as np
arr = np.asarray(im)                     # read-only view-like array (H, W, C) uint8; np.array(im) for a writable copy
im2 = Image.fromarray(arr)               # uint8 (H,W)->L, (H,W,3)->RGB, (H,W,4)->RGBA; bool->"1"; float32->"F"
# OpenCV BGR <-> Pillow RGB
bgr = np.array(im.convert("RGB"))[:, :, ::-1].copy()
im_from_cv = Image.fromarray(bgr[:, :, ::-1])
# float model output 0..1 -> image
Image.fromarray((np.clip(x, 0, 1) * 255).astype(np.uint8))
```
YOLO (`ultralytics`) accepts PIL images directly; `r.plot(pil=True)` returns a PIL image.

### Bytes in/out (web apps, APIs)
```python
import io
im = Image.open(io.BytesIO(upload_bytes)); im.load()
buf = io.BytesIO(); im.save(buf, format="WEBP", quality=80); data = buf.getvalue()
Image.open(path).verify()                # quick integrity check (then reopen to use)
```

### Formats and options
```python
im.save("out.png", optimize=True)                                    # lossless
im.save("out.webp", quality=80, method=6)                            # or lossless=True
im.save("out.avif", quality=60)
im.convert("RGB").save("out.jpg", quality=90, subsampling=0, exif=im.getexif())
frames[0].save("anim.gif", save_all=True, append_images=frames[1:], duration=100, loop=0)
pages[0].save("doc.pdf", save_all=True, append_images=pages[1:])     # multi-page PDF
from PIL import ImageSequence
for frame in ImageSequence.Iterator(Image.open("anim.gif")): ...     # read frames
```
Metadata: `exif = im.getexif()`; GPS etc. via `exif.get_ifd(ExifTags.IFD.GPSInfo)`; `im.info` holds
format-specific info (dpi, icc_profile, duration…). Strip metadata by saving without `exif=`.

### Batch processing pattern
```python
from pathlib import Path
src, dst = Path("in"), Path("out"); dst.mkdir(exist_ok=True)
for p in sorted(src.glob("*")):
    if p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".avif", ".tif", ".tiff"}:
        continue
    try:
        with Image.open(p) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((512, 512))
            im.save(dst / f"{p.stem}.jpg", quality=85)
    except (OSError, Image.DecompressionBombError) as e:
        print("skip", p.name, e)
```

## Workflow rules for Claude
1. `exif_transpose` first, `convert("RGB")` before JPEG/ML, `with` blocks for files.
2. Use `Image.Resampling.*` / `Image.Transpose.*` enums and `textbbox/textlength` — never removed names.
3. When combining with OpenCV, swap channels (`[:, :, ::-1]`) — Pillow is RGB.
4. For untrusted input: Pillow ≥ 13, keep the decompression-bomb limit, catch `OSError`.
5. Save outputs to files and return their paths; never rely on `im.show()` in headless environments.

## References in this skill
- `references/api-cheatsheet.md` — modules, modes, resampling, ImageOps/ImageDraw/ImageFilter signatures.
- `references/release-13-and-deprecations.md` — 13.0 changes and the full removed/deprecated list.
- `references/sources.md` — URLs scraped and verification log.
