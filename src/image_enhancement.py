"""Classical Digital Image Processing (DIP) enhancement operators.

All functions take and return ``uint8`` RGB arrays of shape (H, W, 3) and
never modify their input. OpenCV works in BGR, so colour conversion is handled
inside the functions that need it.
"""
from __future__ import annotations

import io
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Union

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from config import EnhancementParams

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
MAX_IMAGE_PIXELS = 40_000_000
MAX_ENCODED_IMAGE_BYTES = 50 * 1024 * 1024

ImageSource = Union[str, Path, bytes, io.BytesIO, Image.Image, np.ndarray]


class ImageLoadError(ValueError):
    """Raised when an input cannot be decoded as an image."""


@contextmanager
def _bounded_file_source(source):
    """Yield a file-like image source after a bounded size check.

    Seekable streams are measured across their full contents and restored
    after decoding. Non-seekable streams are copied in bounded chunks to a
    spooled temporary file, which rolls to disk above 1 MiB.
    """
    original_position = None
    spool = None
    try:
        seekable = False
        try:
            seekable = bool(source.seekable())
        except (AttributeError, OSError, ValueError):
            pass
        if not seekable:
            # Some file-like wrappers omit seekable() but still support tell/seek.
            try:
                probe_position = source.tell()
                source.seek(probe_position)
                seekable = True
            except (AttributeError, OSError, ValueError):
                pass
        if seekable:
            try:
                original_position = source.tell()
                source.seek(0, io.SEEK_END)
                # Pillow seeks to the start while opening, so enforce the
                # limit against the full stream, not only its remaining bytes.
                encoded_size = source.tell()
                source.seek(original_position)
            except (AttributeError, OSError, ValueError):
                if original_position is not None:
                    try:
                        source.seek(original_position)
                    except (AttributeError, OSError, ValueError):
                        original_position = None
            else:
                if encoded_size > MAX_ENCODED_IMAGE_BYTES:
                    raise ImageLoadError(
                        f"Image file exceeds the {MAX_ENCODED_IMAGE_BYTES // (1024 * 1024)} MiB upload limit.")
                yield source
                return

        spool = tempfile.SpooledTemporaryFile(max_size=1024 * 1024, mode="w+b")
        copied = 0
        while True:
            chunk = source.read(min(1024 * 1024, MAX_ENCODED_IMAGE_BYTES - copied + 1))
            if not chunk:
                break
            if not isinstance(chunk, (bytes, bytearray, memoryview)):
                raise ImageLoadError("Image stream must return bytes.")
            copied += len(chunk)
            if copied > MAX_ENCODED_IMAGE_BYTES:
                raise ImageLoadError(
                    f"Image file exceeds the {MAX_ENCODED_IMAGE_BYTES // (1024 * 1024)} MiB upload limit.")
            spool.write(chunk)
        spool.seek(0)
        yield spool
    finally:
        if original_position is not None:
            try:
                source.seek(original_position)
            except (AttributeError, OSError, ValueError):
                pass
        if spool is not None:
            spool.close()


# --------------------------------------------------------------------------- #
# Loading / conversion helpers
# --------------------------------------------------------------------------- #
def load_image(source: ImageSource, max_side: Optional[int] = None) -> Image.Image:
    """Load any supported input as an RGB ``PIL.Image``.

    * Applies EXIF orientation, converts RGBA / palette / grayscale to RGB
      (transparent pixels are composited on white).
    * Optionally down-scales so the longest side is ``<= max_side`` (a working
      copy; the file on disk is untouched).
    """
    try:
        if isinstance(source, (bytes, bytearray)) and len(source) > MAX_ENCODED_IMAGE_BYTES:
            raise ImageLoadError(f"Image file exceeds the {MAX_ENCODED_IMAGE_BYTES // (1024 * 1024)} MiB upload limit.")
        if isinstance(source, (str, Path)):
            path = Path(source)
            if path.exists() and path.stat().st_size > MAX_ENCODED_IMAGE_BYTES:
                raise ImageLoadError(f"Image file exceeds the {MAX_ENCODED_IMAGE_BYTES // (1024 * 1024)} MiB upload limit.")
        if isinstance(source, np.ndarray):
            if source.ndim < 2 or source.shape[0] * source.shape[1] > MAX_IMAGE_PIXELS:
                raise ImageLoadError(f"Image dimensions exceed the {MAX_IMAGE_PIXELS:,}-pixel safety limit.")
        if isinstance(source, Image.Image):
            if source.width * source.height > MAX_IMAGE_PIXELS:
                raise ImageLoadError(f"Image dimensions exceed the {MAX_IMAGE_PIXELS:,}-pixel safety limit.")
            img = source.copy()
        elif isinstance(source, np.ndarray):
            arr = source
            if arr.dtype != np.uint8:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
            if arr.ndim == 2:
                arr = np.stack([arr] * 3, axis=-1)
            img = Image.fromarray(arr)
        elif isinstance(source, (bytes, bytearray)):
            img = Image.open(io.BytesIO(source))
        elif isinstance(source, io.BytesIO) or hasattr(source, "read"):
            with _bounded_file_source(source) as bounded_source:
                img = Image.open(bounded_source)  # type: ignore[arg-type]
                if img.width * img.height > MAX_IMAGE_PIXELS:
                    img.close()
                    raise ImageLoadError(f"Image dimensions exceed the {MAX_IMAGE_PIXELS:,}-pixel safety limit.")
                img.load()
        else:
            path = Path(source)
            if not path.exists():
                raise ImageLoadError(f"Image file not found: {path}")
            if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                raise ImageLoadError(
                    f"Unsupported image format '{path.suffix}'. "
                    f"Supported: {sorted(SUPPORTED_EXTENSIONS)}"
                )
            with path.open("rb") as image_file:
                with _bounded_file_source(image_file) as bounded_source:
                    img = Image.open(bounded_source)
                    if img.width * img.height > MAX_IMAGE_PIXELS:
                        img.close()
                        raise ImageLoadError(f"Image dimensions exceed the {MAX_IMAGE_PIXELS:,}-pixel safety limit.")
                    img.load()
        # Pillow opens lazily: inspect dimensions before EXIF conversion, RGB
        # materialization, or any other operation that allocates a full raster.
        if img.width * img.height > MAX_IMAGE_PIXELS:
            img.close()
            raise ImageLoadError(f"Image dimensions exceed the {MAX_IMAGE_PIXELS:,}-pixel safety limit.")
        img = ImageOps.exif_transpose(img)
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            img = Image.alpha_composite(background, rgba).convert("RGB")
        else:
            img = img.convert("RGB")
    except ImageLoadError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError,
            Image.DecompressionBombWarning) as exc:
        raise ImageLoadError(f"Could not decode image: {exc}") from exc

    if img.width < 8 or img.height < 8:
        raise ImageLoadError("Image is too small (minimum 8x8 pixels).")
    if max_side and max(img.size) > max_side:
        scale = max_side / float(max(img.size))
        new_size = (max(1, round(img.width * scale)), max(1, round(img.height * scale)))
        img = img.resize(new_size, Image.LANCZOS)
    return img


def pil_to_rgb_array(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("RGB"), dtype=np.uint8).copy()


def array_to_pil(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


def to_gray(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


# --------------------------------------------------------------------------- #
# 1. Denoising
# --------------------------------------------------------------------------- #
def gaussian_denoise(rgb: np.ndarray, ksize: int = 5, sigma: float = 0.8) -> np.ndarray:
    """Gaussian low-pass filtering (suppresses noise, also blurs edges)."""
    ksize = int(ksize)
    if ksize % 2 == 0:
        ksize += 1  # kernel must be odd
    ksize = max(ksize, 1)
    return cv2.GaussianBlur(rgb, (ksize, ksize), sigmaX=float(sigma))


def nlm_denoise(
    rgb: np.ndarray, h: float = 6.0, h_color: float = 6.0,
    template: int = 7, search: int = 21,
) -> np.ndarray:
    """Non-local means denoising (Buades et al., 2005) via OpenCV."""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    out = cv2.fastNlMeansDenoisingColored(bgr, None, float(h), float(h_color),
                                          int(template), int(search))
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


# --------------------------------------------------------------------------- #
# 2. Sharpening
# --------------------------------------------------------------------------- #
def unsharp_mask(rgb: np.ndarray, sigma: float = 1.5, amount: float = 0.8) -> np.ndarray:
    """Unsharp masking: out = img + amount * (img - GaussianBlur(img))."""
    f = rgb.astype(np.float32)
    blurred = cv2.GaussianBlur(f, (0, 0), sigmaX=float(sigma))
    out = f + float(amount) * (f - blurred)
    return np.clip(out, 0, 255).astype(np.uint8)


def laplacian_sharpen(rgb: np.ndarray, strength: float = 0.1) -> np.ndarray:
    """Laplacian sharpening: out = img - strength * Laplacian(img).

    The (negative-centre) Laplacian is subtracted so that edges are boosted.
    """
    f = rgb.astype(np.float32)
    lap = cv2.Laplacian(f, ddepth=cv2.CV_32F, ksize=3)
    out = f - float(strength) * lap
    return np.clip(out, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- #
# 3. Brightness / contrast and gamma
# --------------------------------------------------------------------------- #
def alpha_beta_adjust(rgb: np.ndarray, alpha: float = 1.15, beta: float = 8.0) -> np.ndarray:
    """Linear transform g(x) = alpha * f(x) + beta (alpha: contrast, beta: brightness)."""
    return cv2.convertScaleAbs(rgb, alpha=float(alpha), beta=float(beta))


def gamma_correct(rgb: np.ndarray, gamma: float = 0.8) -> np.ndarray:
    """Power-law transform via a lookup table: out = 255 * (in/255) ** gamma."""
    gamma = max(float(gamma), 1e-3)
    lut = np.array([((i / 255.0) ** gamma) * 255.0 for i in range(256)])
    lut = np.clip(lut, 0, 255).astype(np.uint8)
    return cv2.LUT(rgb, lut)


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
@dataclass
class EnhancementResult:
    key: str                       # "denoised", "sharpened", ...
    method: str                    # e.g. "nlm", "unsharp"
    image: np.ndarray              # uint8 RGB
    params: Dict[str, Any] = field(default_factory=dict)
    time_ms: float = 0.0

    @property
    def pil(self) -> Image.Image:
        return array_to_pil(self.image)


def apply_enhancements(
    rgb: np.ndarray, params: Optional[EnhancementParams] = None
) -> Dict[str, EnhancementResult]:
    """Produce the four enhanced variants (denoised, sharpened, brightness/contrast, gamma).

    The input array is never modified. Each result records the method, its
    parameters and its wall-clock processing time.
    """
    p = params or EnhancementParams()
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("apply_enhancements expects a uint8 RGB array of shape (H, W, 3)")
    src = rgb.copy()
    results: Dict[str, EnhancementResult] = {}

    def timed(key: str, method: str, fn, args: Dict[str, Any]) -> None:
        t0 = time.perf_counter()
        out = fn(src, **args)
        results[key] = EnhancementResult(
            key=key, method=method, image=out, params=args,
            time_ms=(time.perf_counter() - t0) * 1000.0,
        )

    if p.denoise_method == "gaussian":
        timed("denoised", "gaussian", gaussian_denoise,
              {"ksize": p.gaussian_ksize, "sigma": p.gaussian_sigma})
    else:
        timed("denoised", "nlm", nlm_denoise,
              {"h": p.nlm_h, "h_color": p.nlm_h_color,
               "template": p.nlm_template, "search": p.nlm_search})

    if p.sharpen_method == "laplacian":
        timed("sharpened", "laplacian", laplacian_sharpen, {"strength": p.laplacian_strength})
    else:
        timed("sharpened", "unsharp", unsharp_mask,
              {"sigma": p.unsharp_sigma, "amount": p.unsharp_amount})

    timed("brightness_contrast", "alpha_beta", alpha_beta_adjust,
          {"alpha": p.alpha, "beta": p.beta})
    timed("gamma", "gamma", gamma_correct, {"gamma": p.gamma})
    return results
