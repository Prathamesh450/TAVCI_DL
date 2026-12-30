"""Consent gate and egress log for remote (hosted) vision providers.

A user image is **never** sent by legacy hosted adapters unless their caller explicitly
grants consent through this policy. The active Visual Understanding app and registry are
local-only and do not expose or configure these adapters.

Every transmission is recorded (provider, model, number of images, bytes, purpose,
timestamp) in an in-memory egress log that the UI displays. Image *content* is never logged.
Images are re-encoded before upload, which drops EXIF/GPS/other metadata, and are downscaled
to a configurable maximum side.
"""
from __future__ import annotations

import io
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from PIL import Image


class ConsentError(PermissionError):
    """Raised when an image would be sent to a remote provider without consent."""


@dataclass
class EgressEvent:
    timestamp: float
    provider: str
    model: str
    n_images: int
    bytes_sent: int
    purpose: str

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass
class ConsentPolicy:
    allow_remote: bool = False
    providers: Set[str] = field(default_factory=set)      # empty set = any provider (when allow_remote)
    max_image_side: int = 1568
    log: List[EgressEvent] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def permits(self, provider: str) -> bool:
        return self.allow_remote and (not self.providers or provider.lower() in self.providers)

    def require(self, provider: str, model: str, n_images: int, nbytes: int, purpose: str = "") -> None:
        """Gate + log. Call immediately before every network transmission containing image data."""
        if not self.permits(provider):
            raise ConsentError(
                f"Sending images to the remote provider '{provider}' is not permitted. "
                "Explicit consent is required: set EAIC_ALLOW_REMOTE_IMAGES=1 (and optionally "
                "EAIC_REMOTE_PROVIDERS=<comma list>) or tick the consent box in the app. "
                "Use Local or Baseline mode to keep images on this machine.")
        with self._lock:
            self.log.append(EgressEvent(time.time(), provider, model, n_images, nbytes, purpose))

    def summary(self) -> Dict[str, object]:
        by: Dict[str, int] = {}
        for e in self.log:
            by[e.provider] = by.get(e.provider, 0) + e.n_images
        return {"allow_remote": self.allow_remote, "providers": sorted(self.providers),
                "images_sent": sum(e.n_images for e in self.log),
                "bytes_sent": sum(e.bytes_sent for e in self.log), "images_by_provider": by}


def _env_policy() -> ConsentPolicy:
    allow = os.environ.get("EAIC_ALLOW_REMOTE_IMAGES", "").strip().lower() in ("1", "true", "yes")
    provs = {p.strip().lower() for p in os.environ.get("EAIC_REMOTE_PROVIDERS", "").split(",") if p.strip()}
    side = int(os.environ.get("EAIC_REMOTE_MAX_SIDE", "1568") or 1568)
    return ConsentPolicy(allow_remote=allow, providers=provs, max_image_side=side)


_POLICY: Optional[ConsentPolicy] = None


def get_policy() -> ConsentPolicy:
    global _POLICY
    if _POLICY is None:
        _POLICY = _env_policy()
    return _POLICY


def set_consent(allow: bool, providers: Optional[Set[str]] = None) -> ConsentPolicy:
    """Set explicit permission for a caller using a legacy hosted adapter."""
    p = get_policy()
    p.allow_remote = bool(allow)
    p.providers = {x.lower() for x in (providers or set())}
    return p


def reset_policy() -> None:
    """Re-read the environment (used by tests)."""
    global _POLICY
    _POLICY = None


# --------------------------------------------------------------------------- #
# Upload encoding
# --------------------------------------------------------------------------- #
def _few_colours(img: Image.Image) -> bool:
    """Screenshots / diagrams / documents have few distinct colours: PNG keeps text crisp."""
    small = img.convert("RGB").resize((64, 64), Image.NEAREST)      # 4096 pixels: getcolors never overflows
    return len(small.getcolors(maxcolors=4096) or []) < 400


def encode_for_upload(img: Image.Image, max_side: int = 1568, quality: int = 92,
                      fmt: str = "auto") -> Tuple[bytes, str]:
    """Re-encode an image for a remote API: metadata stripped, longest side <= ``max_side``.

    ``fmt``: "JPEG", "PNG" or "auto" (PNG for flat-colour content such as screenshots).
    Returns ``(bytes, mime_type)``.
    """
    im = img.convert("RGB")
    if max(im.size) > max_side:
        s = max_side / float(max(im.size))
        im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
    use_png = fmt.upper() == "PNG" or (fmt == "auto" and _few_colours(im))
    buf = io.BytesIO()
    if use_png:
        im.save(buf, format="PNG", optimize=True)
        return buf.getvalue(), "image/png"
    im.save(buf, format="JPEG", quality=quality, optimize=True)   # no exif= argument: metadata dropped
    return buf.getvalue(), "image/jpeg"
