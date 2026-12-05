# Pillow 13 API cheat-sheet

Condensed from https://pillow.readthedocs.io/en/stable/reference/ (Image, ImageOps, ImageDraw,
ImageFont, ImageFilter, ImageEnhance, ImageChops, ImageSequence, ExifTags) and the handbook.
Every name below was checked present in `pillow==13.0.0`.

## Modules
| Module | Use |
|---|---|
| `Image` | open/new/save, convert, resize, crop, rotate, transpose, paste, split/merge, point, filter, composite |
| `ImageOps` | `exif_transpose`, `contain`, `cover`, `fit`, `pad`, `scale`, `expand`, `crop`, `autocontrast`, `equalize`, `grayscale`, `invert`, `mirror`, `flip`, `posterize`, `solarize`, `colorize` |
| `ImageDraw` | `Draw(im)` → `rectangle`, `rounded_rectangle`, `ellipse`, `line`, `polygon`, `regular_polygon`, `arc`, `chord`, `pieslice`, `point`, `text`, `multiline_text`, `textbbox`, `textlength`, `multiline_textbbox`; `floodfill` |
| `ImageFont` | `truetype(path, size)`, `load_default(size=None)` |
| `ImageFilter` | `GaussianBlur(r)`, `BoxBlur(r)`, `UnsharpMask`, `MedianFilter(size)`, `MinFilter`, `MaxFilter`, `ModeFilter`, `RankFilter`, `Kernel`, built-ins `BLUR`, `CONTOUR`, `DETAIL`, `EDGE_ENHANCE(_MORE)`, `EMBOSS`, `FIND_EDGES`, `SHARPEN`, `SMOOTH(_MORE)` |
| `ImageEnhance` | `Brightness`, `Contrast`, `Color`, `Sharpness` → `.enhance(factor)` (1.0 = unchanged) |
| `ImageChops` | `difference`, `add`, `subtract`, `multiply`, `screen`, `lighter`, `darker`, `logical_and/or/xor`, `offset` |
| `ImageStat` | `Stat(im)` → `.mean`, `.median`, `.stddev`, `.extrema`, `.count` per band |
| `ImageSequence` | `Iterator(im)` / `all_frames(im, func)` for GIF/TIFF/WebP/APNG frames |
| `ImageGrab`, `ImageTk`, `ImageQt` | screen capture / GUI toolkits (not for headless servers) |
| `ExifTags` | `Base`, `GPS`, `IFD`, `TAGS`, `GPSTAGS` enums/dicts |
| `features` | `check("webp"|"avif"|"raqm"|"freetype2"|"libjpeg_turbo")`, `pilinfo()` |

## Image methods (most used)
```
Image.open(fp, mode="r", formats=None)       Image.new(mode, size, color=0)
Image.fromarray(arr)                         Image.frombytes(mode, size, data)
im.save(fp, format=None, **params)           im.copy() / im.load() / im.close()
im.convert(mode, matrix=None, dither=..., palette=..., colors=256)
im.resize(size, resample=None, box=None, reducing_gap=None)
im.reduce(factor)                            im.thumbnail(size, resample=BICUBIC, reducing_gap=2.0)  # in place
im.crop(box)  im.paste(im2, box=None, mask=None)  im.alpha_composite(im2, dest=(0,0))
im.rotate(angle, resample=NEAREST, expand=False, center=None, translate=None, fillcolor=None)
im.transpose(Image.Transpose.X)              im.transform(size, method, data, resample)
im.split() / Image.merge(mode, bands)        im.getchannel("A") / im.putalpha(a)
im.point(lut_or_fn, mode=None)               im.filter(f)
im.getbbox()  im.getextrema()  im.histogram()  im.getcolors(maxcolors)
im.getpixel((x, y)) / im.putpixel((x, y), v)   # slow; use NumPy for bulk work
im.quantize(colors=256, method=None)         im.getexif()  im.info
Image.blend(a, b, alpha)  Image.composite(a, b, mask)  Image.alpha_composite(a, b)
```
Attributes: `size` (w, h), `width`, `height`, `mode`, `format`, `info`, `n_frames`, `is_animated`.

## Resampling (`Image.Resampling`)
`NEAREST` (labels/masks/pixel art) · `BOX` · `BILINEAR` · `HAMMING` · `BICUBIC` (default for
`resize`/`thumbnail` on most modes) · `LANCZOS` (best downscale) · `MKS2013`, `MKS2021` (new in 13,
Magic Kernel Sharp).

## Transpose (`Image.Transpose`)
`FLIP_LEFT_RIGHT`, `FLIP_TOP_BOTTOM`, `ROTATE_90`, `ROTATE_180`, `ROTATE_270`, `TRANSPOSE`, `TRANSVERSE`.

## Modes
| Mode | Bits/px | Notes |
|---|---|---|
| `1` | 1 | bilevel, stored as one byte per pixel (0/255) |
| `L` | 8 | grayscale |
| `LA` | 16 | gray + alpha |
| `P` / `PA` | 8 | palette (GIF, some PNG) — convert to RGB(A) before processing |
| `RGB` / `RGBA` | 24 / 32 | standard |
| `CMYK` | 32 | print JPEG/TIFF |
| `YCbCr`, `LAB`, `HSV` | 24 | color spaces (`HSV` cannot be saved directly) |
| `I` | 32 signed int | cannot save to PNG in 13 → `convert("I;16")` |
| `I;16` | 16 unsigned | 16-bit PNG/TIFF scientific data |
| `F` | 32 float | float math; `fromarray(float32)` |

`np.asarray(im)` shapes: L → (H, W); RGB → (H, W, 3); RGBA → (H, W, 4); mode `1` → bool.

## ImageOps signatures
```
exif_transpose(image, *, in_place=False)
contain(image, size, method=BICUBIC)           cover(image, size, method=BICUBIC)
fit(image, size, method=BICUBIC, bleed=0.0, centering=(0.5, 0.5))
pad(image, size, method=BICUBIC, color=None, centering=(0.5, 0.5))
scale(image, factor, resample=BICUBIC)         expand(image, border=0, fill=0)
autocontrast(image, cutoff=0, ignore=None, mask=None, preserve_tone=False)
equalize(image, mask=None)  grayscale(image)  invert(image)  posterize(image, bits)
colorize(image, black, white, mid=None, ...)   solarize(image, threshold=128)
```

## ImageDraw text anchors
Two letters: horizontal `l` `m` `r` + vertical `a` (ascender) `t` (top) `m` `s` (baseline) `b`
`d` (descender). Default `la`. E.g. `anchor="mm"` centers text on the point; `"lb"` puts the
text's bottom-left at the point (labels above a box corner). `textbbox` accepts the same anchor.

## Save options by format
| Format | Useful params |
|---|---|
| JPEG | `quality` (0–95, default 75), `optimize`, `progressive`, `subsampling` (0 = 4:4:4), `exif`, `icc_profile`, `dpi` |
| PNG | `optimize`, `compress_level` (0–9), `pnginfo`, `transparency`, `bits` |
| WebP | `quality`, `lossless`, `method` (0–6), `exact`, `save_all`/`duration`/`loop` for animation |
| AVIF | `quality` (0–100), `speed`, `subsampling`, `save_all` |
| GIF | `save_all`, `append_images`, `duration` (ms), `loop` (0 = forever), `disposal`, `optimize` |
| TIFF | `compression` (`"tiff_lzw"`, `"tiff_deflate"`, `"jpeg"`…), `save_all` |
| PDF | `save_all`, `append_images`, `resolution` |

## Safety
`Image.MAX_IMAGE_PIXELS = 89478485` → `DecompressionBombWarning` above, `DecompressionBombError`
above 2×. `Image.open(..., formats=["JPEG", "PNG"])` limits which decoders may run on untrusted
data. `im.verify()` checks integrity without decoding (reopen afterwards).
