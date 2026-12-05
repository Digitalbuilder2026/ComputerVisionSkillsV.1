# Pillow 13.0.0 release notes and deprecations (official, condensed)

Sources: https://pillow.readthedocs.io/en/stable/releasenotes/13.0.0.html and https://pillow.readthedocs.io/en/stable/deprecations.html (scraped 2026-12-05)

## Backwards incompatible changes
### Python 3.10
Pillow has dropped support for Python 3.10,
which reached end-of-life in October 2026.
### Saving I mode images as PNG
In order to fit the 32 bits of I mode images into PNG, when PNG images can only contain
at most 16 bits for a channel, Pillow has been clipping the values. Rather than quietly
changing the data, this is now removed. Instead, the image can be converted to another
mode before saving:
```
from PIL import Image
im = Image.new("I", (1, 1))
im.convert("I;16").save("out.png")
```
### Image.fromarray mode parameter
Using the `mode` parameter in [`fromarray()`] was deprecated in
Pillow 11.3.0. In Pillow 12.0.0, this was partially reverted, and now the only
functionality removed is when the mode changes data types. Since pixel values do not
contain information about palettes or color spaces, the parameter can still be used to
place grayscale L mode data within a P mode image, or read RGB data as YCbCr for
example. If omitted, the mode will be automatically determined from the object’s shape
and type.
### Image.Image.get\_child\_images()
`Image.Image.get_child_images()` has been moved to
`ImageFile.ImageFile.get_child_images()`. The method uses an image’s file pointer,
and so child images could only be retrieved from an [`PIL.ImageFile.ImageFile`]
instance.
### Image.\_show
`Image._show` has been removed. Use [`show()`] instead.
### ImageCms.ImageCmsProfile.product\_name and .product\_info
`ImageCms.ImageCmsProfile.product_name` and the corresponding
`.product_info` attributes have been removed. They were set to `None` since Pillow
2.3.0.
### ExifTags.IFD.Makernote
`ExifTags.IFD.Makernote` has been removed. Instead, use `ExifTags.IFD.MakerNote`.
## Deprecations
### IM image format
The IM image format has been deprecated and removal is planned in Pillow 15.0.0
(2028-10-15). If you are using this format and would like to continue doing so,
open an issue about what other software uses it.
### JpegImageFile.load\_djpeg
`JpegImageFile.load_djpeg` has been deprecated, and will be removed in Pillow 14
(2027-10-15).
Use the built-in JPEG decoder instead, or call `djpeg` directly and decode the
resulting image with Pillow.
### ImageQt align8to32()
`ImageQt.align8to32()` has been deprecated. This was an undocumented helper function
intended for internal use, so there is no replacement.
## API changes
### ImageColor.getcolor() with premultiplied alpha modes
When `mode` is `RGBa` or `La`, [`getcolor()`] now returns
color values premultiplied by the alpha channel, matching how pixels are stored in
those modes. Previously, the unmultiplied values were returned.
### Duplicate TIFF tags
If a TIFF IFD contains the same tag more than once, the first value is now kept.
Previously, the last value overwrote the earlier ones.
### Saving small ICO images
When saving an image smaller than 16x16 pixels as an ICO without a `sizes`
argument, the image’s own size is now used. Previously, none of the default sizes
matched, and an ICO containing no images was written. If no size in `sizes` fits
within the image, a [`ValueError`]") is now raised.
## API additions
### New resizing filters
Two new filters are available for [`resize()`] and
[`thumbnail()`]: `Image.Resampling.MKS2013` and
`Image.Resampling.MKS2021`. These are versions of the Magic Kernel Sharp filter.
### Added `strip_namespaces` argument to `Image.getxmp()`
[`getxmp()`] now accepts an optional keyword argument of
`strip_namespaces`. It is set to `True` by default, stripping each tag’s XML
namespace URI prefix as before. If set to `False`, each tag’s full
`{namespace-uri}local-name` form is kept instead, avoiding collisions between tags
that share a local name across different namespaces.
### Added `escape` argument to `PSDraw.text()`
[`text()`] now accepts a keyword-only boolean argument,
`escape`. Set it to `True` to escape backslashes, for example in Windows paths.
The default, `False`, preserves the existing handling of backslashes and PostScript
escape sequences.
### ImageOps invert, posterize and solarize of P images
[`invert()`], [`posterize()`] and
[`solarize()`] now support P mode images. The operation is applied
to the palette colors, leaving any alpha values in the palette unchanged. Previously,
these functions raised [`NotImplementedError`]") for P mode.
### Path-like objects for font files
[`load()`], [`load_path()`] and
[`save()`] now accept [`os.PathLike`]") objects,
such as [`pathlib.Path`]"), in addition to strings.

## Security
13.0.0 fixes 2 critical, ~13 high, ~20 medium and 3 low advisories (JPEG/TIFF/PDF/WMF decoders, decompression-bomb bypasses via seek(), EPS Ghostscript injection). Upgrade for any untrusted input.

## Currently deprecated (still works, warns)
Below are features which are considered deprecated. Where appropriate,
a [`DeprecationWarning`]") is issued.
### Image getdata()
Deprecated since version 12.1.0.
[`getdata()`] has been deprecated.
[`get_flattened_data()`] can be used instead. This new method is
identical, except that it returns a tuple of pixel values, instead of an internal
Pillow data type.
### IM image format
Deprecated since version 13.0.0.
The IM image format has been deprecated and removal is planned in Pillow 15.0.0
(2028-10-15). If you are using this format and would like to continue doing so,
open an issue about what other software uses it.
### ImageQt align8to32()
Deprecated since version 13.0.0.
`ImageQt.align8to32()` has been deprecated. This was an undocumented helper function
intended for internal use, so there is no replacement.
### JpegImageFile.load\_djpeg
Deprecated since version 13.0.0.
`JpegImageFile.load_djpeg` has been deprecated, and will be removed in Pillow 14
(2027-10-15).
Use the built-in JPEG decoder instead, or call `djpeg` directly and decode the
resulting image with Pillow.

## Removed constants and font-size methods (removed in 10.0)

| Removed | Use instead |
| --- | --- |
| `Image.LINEAR` | `Image.BILINEAR` or `Image.Resampling.BILINEAR` |
| `Image.CUBIC` | `Image.BICUBIC` or `Image.Resampling.BICUBIC` |
| `Image.ANTIALIAS` | `Image.LANCZOS` or `Image.Resampling.LANCZOS` |
| `ImageCms.INTENT_PERCEPTUAL` | `ImageCms.Intent.PERCEPTUAL` |
| `ImageCms.INTENT_RELATIVE_COLORMETRIC` | `ImageCms.Intent.RELATIVE_COLORMETRIC` |
| `ImageCms.INTENT_SATURATION` | `ImageCms.Intent.SATURATION` |
| `ImageCms.INTENT_ABSOLUTE_COLORIMETRIC` | `ImageCms.Intent.ABSOLUTE_COLORIMETRIC` |
| `ImageCms.DIRECTION_INPUT` | `ImageCms.Direction.INPUT` |
| `ImageCms.DIRECTION_OUTPUT` | `ImageCms.Direction.OUTPUT` |
| `ImageCms.DIRECTION_PROOF` | `ImageCms.Direction.PROOF` |
| `ImageFont.LAYOUT_BASIC` | `ImageFont.Layout.BASIC` |
| `ImageFont.LAYOUT_RAQM` | `ImageFont.Layout.RAQM` |
| `BlpImagePlugin.BLP_FORMAT_JPEG` | `BlpImagePlugin.Format.JPEG` |
| `BlpImagePlugin.BLP_ENCODING_UNCOMPRESSED` | `BlpImagePlugin.Encoding.UNCOMPRESSED` |
| `BlpImagePlugin.BLP_ENCODING_DXT` | `BlpImagePlugin.Encoding.DXT` |
| `BlpImagePlugin.BLP_ENCODING_UNCOMPRESSED_RAW_RGBA` | `BlpImagePlugin.Encoding.UNCOMPRESSED_RAW_RGBA` |
| `BlpImagePlugin.BLP_ALPHA_ENCODING_DXT1` | `BlpImagePlugin.AlphaEncoding.DXT1` |
| `BlpImagePlugin.BLP_ALPHA_ENCODING_DXT3` | `BlpImagePlugin.AlphaEncoding.DXT3` |
| `BlpImagePlugin.BLP_ALPHA_ENCODING_DXT5` | `BlpImagePlugin.AlphaEncoding.DXT5` |
| `FtexImagePlugin.FORMAT_DXT1` | `FtexImagePlugin.Format.DXT1` |
| `FtexImagePlugin.FORMAT_UNCOMPRESSED` | `FtexImagePlugin.Format.UNCOMPRESSED` |
| `PngImagePlugin.APNG_DISPOSE_OP_NONE` | `PngImagePlugin.Disposal.OP_NONE` |
| `PngImagePlugin.APNG_DISPOSE_OP_BACKGROUND` | `PngImagePlugin.Disposal.OP_BACKGROUND` |
| `PngImagePlugin.APNG_DISPOSE_OP_PREVIOUS` | `PngImagePlugin.Disposal.OP_PREVIOUS` |
| `PngImagePlugin.APNG_BLEND_OP_SOURCE` | `PngImagePlugin.Blend.OP_SOURCE` |
| `PngImagePlugin.APNG_BLEND_OP_OVER` | `PngImagePlugin.Blend.OP_OVER` |

| Removed | Use instead |
| --- | --- |
| `FreeTypeFont.getsize()` and `FreeTypeFont.getoffset()` | [`FreeTypeFont.getbbox()`] and [`FreeTypeFont.getlength()`] |
| `FreeTypeFont.getsize_multiline()` | [`ImageDraw.multiline_textbbox()`] |
| `ImageFont.getsize()` | [`ImageFont.getbbox()`] and [`ImageFont.getlength()`] |
| `TransposedFont.getsize()` | [`TransposedFont.getbbox()`] and [`TransposedFont.getlength()`] |
| `ImageDraw.textsize()` and `ImageDraw.multiline_textsize()` | [`ImageDraw.textbbox()`], [`ImageDraw.textlength()`] and [`ImageDraw.multiline_textbbox()`] |
| `ImageDraw2.Draw.textsize()` | [`ImageDraw2.Draw.textbbox()`] and [`ImageDraw2.Draw.textlength()`] |
