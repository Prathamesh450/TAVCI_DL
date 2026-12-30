"""DIP operators, image loading and image-quality indicators."""
from __future__ import annotations

import io
import math

import cv2
import numpy as np
import pytest
from PIL import Image

from config import EnhancementParams
from src import image_enhancement as ie
from src import image_quality as iq


# --------------------------------------------------------------------------- #
# Enhancement operators
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("fn,kwargs", [
    (ie.gaussian_denoise, {}), (ie.nlm_denoise, {}), (ie.unsharp_mask, {}),
    (ie.laplacian_sharpen, {}), (ie.alpha_beta_adjust, {}), (ie.gamma_correct, {}),
])
def test_operators_preserve_shape_dtype_and_input(fn, kwargs, noisy_rgb):
    before = noisy_rgb.copy()
    out = fn(noisy_rgb, **kwargs)
    assert out.shape == noisy_rgb.shape and out.dtype == np.uint8
    assert np.array_equal(noisy_rgb, before), "operator mutated its input"


def test_identity_parameters_leave_image_unchanged(noisy_rgb):
    assert np.array_equal(ie.alpha_beta_adjust(noisy_rgb, alpha=1.0, beta=0.0), noisy_rgb)
    assert np.array_equal(ie.gamma_correct(noisy_rgb, gamma=1.0), noisy_rgb)
    assert np.array_equal(ie.unsharp_mask(noisy_rgb, amount=0.0), noisy_rgb)
    assert np.array_equal(ie.laplacian_sharpen(noisy_rgb, strength=0.0), noisy_rgb)


def test_gamma_direction(scene_rgb):
    mean = lambda a: float(a.mean())  # noqa: E731
    assert mean(ie.gamma_correct(scene_rgb, 0.5)) > mean(scene_rgb) > mean(ie.gamma_correct(scene_rgb, 2.0))


def test_alpha_increases_contrast_and_beta_brightness(scene_rgb):
    assert ie.alpha_beta_adjust(scene_rgb, 1.5, 0).std() > scene_rgb.std()
    assert ie.alpha_beta_adjust(scene_rgb, 1.0, 30).mean() > scene_rgb.mean()
    sat = ie.alpha_beta_adjust(np.full((8, 8, 3), 250, np.uint8), 1.0, 50)
    assert sat.max() == 255, "values must saturate, not wrap around"


def test_denoisers_reduce_estimated_noise(noisy_rgb):
    base = iq.compute_quality(noisy_rgb).noise_sigma
    assert iq.compute_quality(ie.gaussian_denoise(noisy_rgb)).noise_sigma < base
    assert iq.compute_quality(ie.nlm_denoise(noisy_rgb)).noise_sigma < base


def test_sharpening_increases_sharpness(scene_rgb):
    soft = cv2.GaussianBlur(scene_rgb, (0, 0), 2.0)
    base = iq.compute_quality(soft).sharpness
    assert iq.compute_quality(ie.unsharp_mask(soft, sigma=2.0, amount=1.5)).sharpness > base
    assert iq.compute_quality(ie.laplacian_sharpen(soft, strength=0.8)).sharpness > base


def test_gaussian_even_kernel_is_made_odd(noisy_rgb):
    assert ie.gaussian_denoise(noisy_rgb, ksize=4).shape == noisy_rgb.shape


def test_apply_enhancements_returns_four_variants_with_metadata(noisy_rgb):
    before = noisy_rgb.copy()
    res = ie.apply_enhancements(noisy_rgb, EnhancementParams())
    assert set(res) == {"denoised", "sharpened", "brightness_contrast", "gamma"}
    for r in res.values():
        assert r.image.shape == noisy_rgb.shape and r.time_ms >= 0 and r.method and r.params
    assert np.array_equal(noisy_rgb, before)


def test_apply_enhancements_method_switches(noisy_rgb):
    res = ie.apply_enhancements(noisy_rgb, EnhancementParams(denoise_method="gaussian",
                                                              sharpen_method="laplacian"))
    assert res["denoised"].method == "gaussian" and res["sharpened"].method == "laplacian"


def test_apply_enhancements_rejects_bad_input():
    with pytest.raises(ValueError):
        ie.apply_enhancements(np.zeros((10, 10), np.uint8))
    with pytest.raises(ValueError):
        ie.apply_enhancements(np.zeros((10, 10, 3), np.float32))


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def _png_bytes(mode: str, size=(32, 24)) -> bytes:
    buf = io.BytesIO()
    Image.new(mode, size).save(buf, format="PNG")
    return buf.getvalue()


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L", "P", "LA"])
def test_load_image_converts_all_modes_to_rgb(mode):
    assert ie.load_image(_png_bytes(mode)).mode == "RGB"


def test_rgba_is_composited_on_white():
    buf = io.BytesIO()
    Image.new("RGBA", (16, 16), (0, 0, 0, 0)).save(buf, format="PNG")
    assert np.asarray(ie.load_image(buf.getvalue())).min() == 255


def test_load_image_errors(tmp_path):
    with pytest.raises(ie.ImageLoadError):
        ie.load_image(tmp_path / "missing.jpg")
    bad = tmp_path / "x.txt"
    bad.write_text("hi")
    with pytest.raises(ie.ImageLoadError):
        ie.load_image(bad)
    with pytest.raises(ie.ImageLoadError):
        ie.load_image(b"this is not an image")
    with pytest.raises(ie.ImageLoadError):
        ie.load_image(_png_bytes("RGB", (4, 4)))
    unsupported = tmp_path / "unsupported.gif"
    Image.new("RGB", (12, 12)).save(unsupported, format="GIF")
    with pytest.raises(ie.ImageLoadError, match="Unsupported image format"):
        ie.load_image(unsupported)


def test_load_image_rejects_oversized_encoded_input_before_decode(monkeypatch):
    monkeypatch.setattr(ie, "MAX_ENCODED_IMAGE_BYTES", 8)
    with pytest.raises(ie.ImageLoadError, match="upload limit"):
        ie.load_image(b"x" * 9)


def test_load_image_rejects_oversized_dimensions_before_raster_conversion(monkeypatch):
    monkeypatch.setattr(ie, "MAX_IMAGE_PIXELS", 100)
    image_bytes = _png_bytes("RGB", (11, 10))
    with pytest.raises(ie.ImageLoadError, match="pixel safety limit"):
        ie.load_image(image_bytes)


def test_load_image_rejects_oversized_path_before_decode(tmp_path, monkeypatch):
    path = tmp_path / "large.bin"
    path.write_bytes(b"x" * 9)
    monkeypatch.setattr(ie, "MAX_ENCODED_IMAGE_BYTES", 8)
    with pytest.raises(ie.ImageLoadError, match="upload limit"):
        ie.load_image(path)


class _SeekableReader:
    def __init__(self, data):
        self.buffer = io.BytesIO(data)
    def read(self, size=-1): return self.buffer.read(size)
    def seek(self, offset, whence=io.SEEK_SET): return self.buffer.seek(offset, whence)
    def tell(self): return self.buffer.tell()
    def seekable(self): return True


class _NonSeekableReader:
    def __init__(self, data):
        self.data = data
        self.position = 0
        self.bytes_returned = 0
    def read(self, size=-1):
        if size < 0:
            raise AssertionError("unbounded read attempted")
        chunk = self.data[self.position:self.position + size]
        self.position += len(chunk)
        self.bytes_returned += len(chunk)
        return chunk
    def seekable(self): return False


def test_file_like_streams_obey_encoded_limit_and_keep_seekable_position(monkeypatch):
    monkeypatch.setattr(ie, "MAX_ENCODED_IMAGE_BYTES", 8)
    oversized = b"x" * 12
    bytes_io = io.BytesIO(oversized)
    with pytest.raises(ie.ImageLoadError, match="upload limit"):
        ie.load_image(bytes_io)
    assert bytes_io.tell() == 0
    generic = _SeekableReader(oversized)
    generic.seek(2)
    with pytest.raises(ie.ImageLoadError, match="upload limit"):
        ie.load_image(generic)
    assert generic.tell() == 2
    offset_stream = io.BytesIO(oversized)
    offset_stream.seek(10)
    with pytest.raises(ie.ImageLoadError, match="upload limit"):
        ie.load_image(offset_stream)
    assert offset_stream.tell() == 10


def test_nonseekable_input_uses_bounded_reads_and_rejects_oversize(monkeypatch):
    monkeypatch.setattr(ie, "MAX_ENCODED_IMAGE_BYTES", 8)
    source = _NonSeekableReader(b"x" * 100)
    with pytest.raises(ie.ImageLoadError, match="upload limit"):
        ie.load_image(source)
    assert source.bytes_returned == 9


@pytest.mark.parametrize("make_stream", [io.BytesIO, _SeekableReader])
def test_valid_file_like_image_is_decoded_and_seekable_position_restored(make_stream):
    encoded = _png_bytes("RGB", (24, 16))
    source = make_stream(encoded)
    if hasattr(source, "seek"):
        source.seek(0)
    image = ie.load_image(source)
    assert image.size == (24, 16) and image.mode == "RGB"
    assert source.tell() == 0


def test_input_safety_limits_remain_unchanged():
    assert ie.MAX_ENCODED_IMAGE_BYTES == 50 * 1024 * 1024
    assert ie.MAX_IMAGE_PIXELS == 40_000_000


def test_load_image_resizes_working_copy_only(tmp_path):
    p = tmp_path / "big.png"
    Image.new("RGB", (2000, 1000), (10, 20, 30)).save(p)
    small = ie.load_image(p, max_side=500)
    assert max(small.size) == 500 and small.size == (500, 250)
    assert Image.open(p).size == (2000, 1000), "file on disk must be untouched"


# --------------------------------------------------------------------------- #
# Quality indicators
# --------------------------------------------------------------------------- #
def test_quality_basic_values():
    flat = np.full((50, 50, 3), 128, np.uint8)
    q = iq.compute_quality(flat)
    assert q.mean_brightness == pytest.approx(128, abs=1) and q.contrast == pytest.approx(0, abs=1e-6)
    assert q.sharpness == pytest.approx(0, abs=1e-6) and q.noise_sigma == pytest.approx(0, abs=1e-6)
    assert iq.compute_quality(np.zeros((20, 20, 3), np.uint8)).clipped_fraction == 1.0


def test_noise_estimator_tracks_true_sigma():
    rng = np.random.default_rng(1)
    for sigma in (5.0, 10.0, 20.0):
        img = np.clip(128 + rng.normal(0, sigma, (200, 200)), 0, 255).astype(np.uint8)
        est = iq.estimate_noise_sigma(img)
        assert est == pytest.approx(sigma, rel=0.15)


def test_severity_properties(noisy_rgb):
    assert iq.enhancement_severity(noisy_rgb, noisy_rgb) == pytest.approx(0.0, abs=1e-9)
    mild = iq.enhancement_severity(noisy_rgb, ie.alpha_beta_adjust(noisy_rgb, 1.05, 2))
    harsh = iq.enhancement_severity(noisy_rgb, ie.alpha_beta_adjust(noisy_rgb, 2.0, 60))
    assert 0.0 <= mild < harsh <= 1.0
    with pytest.raises(ValueError):
        iq.enhancement_severity(noisy_rgb, noisy_rgb[:10])


def test_psnr(noisy_rgb):
    assert math.isinf(iq.psnr(noisy_rgb, noisy_rgb))
    assert iq.psnr(noisy_rgb, ie.gaussian_denoise(noisy_rgb)) > 10
