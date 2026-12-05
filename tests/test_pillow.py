"""Run the Pillow SKILL.md snippets on synthetic images. pytest tests/test_pillow.py"""
import io
import warnings

import numpy as np
import pytest
from PIL import (ExifTags, Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont,
                 ImageOps, ImageSequence, features)


@pytest.fixture
def im():
    a = np.zeros((300, 400, 3), np.uint8)
    a[50:150, 60:200] = (255, 0, 0)
    a[180:260, 250:360] = (0, 200, 0)
    return Image.fromarray(a)


def test_version_and_features():
    import PIL
    assert int(PIL.__version__.split(".")[0]) >= 13
    assert Image.MAX_IMAGE_PIXELS == 89478485
    for f in ("webp", "avif", "freetype2"):
        assert features.check(f), f
    assert hasattr(Image.Resampling, "MKS2013") and hasattr(Image.Resampling, "MKS2021")


def test_resize_family(im, tmp_path):
    t = im.copy(); t.thumbnail((100, 100), Image.Resampling.LANCZOS)
    assert t.size == (100, 75)
    assert ImageOps.contain(im, (200, 200)).size == (200, 150)
    assert ImageOps.fit(im, (200, 200)).size == (200, 200)
    assert ImageOps.pad(im, (640, 640), color=(114, 114, 114)).size == (640, 640)
    assert ImageOps.cover(im, (200, 200)).size == (267, 200)
    out = tmp_path / "x.jpg"
    ImageOps.exif_transpose(im).convert("RGB").save(out, quality=85, optimize=True, progressive=True)
    assert Image.open(out).format == "JPEG"


def test_edit_and_composite(im):
    crop = im.crop((60, 50, 200, 150)); assert crop.size == (140, 100)
    rot = im.rotate(30, expand=True, resample=Image.Resampling.BICUBIC, fillcolor="white")
    assert rot.width > im.width
    im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    base = im.convert("RGBA"); logo = Image.new("RGBA", (40, 20), (255, 255, 255, 128))
    base.alpha_composite(logo, dest=(base.width - 50, 10))
    Image.blend(im, im.transpose(Image.Transpose.FLIP_TOP_BOTTOM), 0.5)


def test_draw_labels(im):
    draw = ImageDraw.Draw(im)
    font = ImageFont.load_default(size=18)
    assert isinstance(font, ImageFont.FreeTypeFont)
    l, t, r, b = draw.textbbox((60, 50), "person 0.91", font=font, anchor="lb")
    assert r > l and b <= 51
    draw.rectangle((60, 50, 200, 150), outline=(0, 255, 0), width=3)
    draw.text((60, 50), "person 0.91", fill="black", font=font, anchor="lb")
    assert draw.textlength("abc", font=font) > 0
    overlay = Image.new("RGBA", im.size, (0, 0, 0, 0))
    ImageDraw.Draw(overlay).rounded_rectangle((10, 10, 100, 100), 8, fill=(255, 0, 0, 80))
    Image.alpha_composite(im.convert("RGBA"), overlay)


def test_filters(im):
    im.filter(ImageFilter.GaussianBlur(radius=2))
    im.filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=3))
    im.convert("L").filter(ImageFilter.FIND_EDGES)
    im.filter(ImageFilter.MedianFilter(size=3))
    ImageEnhance.Brightness(im).enhance(1.2)
    ImageOps.autocontrast(im, cutoff=1); ImageOps.equalize(im)
    ImageOps.grayscale(im); ImageOps.invert(im.convert("RGB"))
    bw = im.convert("L").point(lambda p: 255 if p > 128 else 0, mode="1")
    assert bw.mode == "1"


def test_numpy_interop(im):
    arr = np.asarray(im); assert arr.shape == (300, 400, 3)
    assert Image.fromarray(arr).mode == "RGB"
    assert Image.fromarray(arr[..., 0]).mode == "L"
    assert Image.fromarray(np.zeros((4, 4), bool)).mode == "1"
    assert Image.fromarray(np.zeros((4, 4), np.float32)).mode == "F"
    bgr = np.array(im.convert("RGB"))[:, :, ::-1].copy()
    assert bgr[100, 100, 2] == 255
    assert np.array_equal(np.asarray(Image.fromarray(bgr[:, :, ::-1])), arr)


def test_formats_and_bytes(im, tmp_path):
    buf = io.BytesIO(); im.save(buf, format="WEBP", quality=80)
    again = Image.open(io.BytesIO(buf.getvalue())); again.load(); assert again.format == "WEBP"
    im.save(tmp_path / "o.avif", quality=60)
    frames = [im, im.rotate(90), im.rotate(180)]
    frames[0].save(tmp_path / "a.gif", save_all=True, append_images=frames[1:], duration=100, loop=0)
    assert sum(1 for _ in ImageSequence.Iterator(Image.open(tmp_path / "a.gif"))) == 3
    frames[0].save(tmp_path / "d.pdf", save_all=True, append_images=frames[1:])
    im.convert("RGB").save(tmp_path / "e.jpg", quality=90, subsampling=0, exif=im.getexif())
    Image.open(tmp_path / "e.jpg").verify()


def test_breaking_changes(tmp_path):
    with pytest.raises(Exception):
        Image.new("I", (2, 2)).save(tmp_path / "i.png")
    Image.new("I", (2, 2)).convert("I;16").save(tmp_path / "i16.png")
    assert hasattr(ExifTags.IFD, "MakerNote") and not hasattr(ExifTags.IFD, "Makernote")
    assert not hasattr(Image, "ANTIALIAS")
    assert not hasattr(ImageDraw.ImageDraw, "textsize")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        Image.new("L", (2, 2)).getdata()
    assert any(issubclass(x.category, DeprecationWarning) for x in w)
    assert len(Image.new("L", (2, 2)).get_flattened_data()) == 4
