"""Caption generation with pretrained Hugging Face models (no training involved).

* ``BlipCaptioner``      - primary model, ``Salesforce/blip-image-captioning-base``.
* ``VitGpt2Captioner``   - optional secondary model, ``nlpconnect/vit-gpt2-image-captioning``.

Models are loaded lazily, once per process (see :func:`get_captioner`), run on
CUDA when available and on CPU otherwise. Inference is deterministic beam search.
"""
from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image

from config import (MODEL_CACHE_DIR, PRIMARY_CAPTIONER, SECONDARY_CAPTIONER,
                    CaptionConfig)


class ModelLoadError(RuntimeError):
    """Raised when a pretrained model cannot be loaded (offline, missing dependency, ...)."""


@dataclass
class CaptionResult:
    text: str
    model_name: str
    time_ms: float


def detect_device() -> str:
    """Return ``"cuda"`` when a GPU is usable, else ``"cpu"``."""
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:  # torch missing or broken -> let model loading report it
        return "cpu"


def _clean(text: str) -> str:
    return " ".join(text.strip().split())


class BaseCaptioner(ABC):
    """Common interface so the pipeline can use any captioner (or a test double)."""

    name: str = "base"

    @abstractmethod
    def caption_batch(self, images: Sequence[Image.Image]) -> List[CaptionResult]:
        ...

    def caption(self, image: Image.Image) -> CaptionResult:
        return self.caption_batch([image])[0]

    def load(self) -> None:
        """Eagerly load weights (raises ModelLoadError). No-op for models without weights."""
        loader = getattr(self, "_load", None)
        if callable(loader):
            loader()


# --------------------------------------------------------------------------- #
# BLIP
# --------------------------------------------------------------------------- #
class BlipCaptioner(BaseCaptioner):
    """BLIP (Li et al., 2022) unconditional image captioning."""

    def __init__(self, model_name: str = PRIMARY_CAPTIONER, device: Optional[str] = None,
                 config: Optional[CaptionConfig] = None, cache_dir: Optional[str] = MODEL_CACHE_DIR,
                 model: Any = None, processor: Any = None, local_files_only: bool = True) -> None:
        self.name = model_name
        self.device = device or detect_device()
        self.config = config or CaptionConfig()
        self._cache_dir = cache_dir
        self._local_files_only = bool(local_files_only)
        self._model = model          # injectable for tests / pre-loaded models
        self._processor = processor
        if model is not None:
            self._model.to(self.device).eval()

    def unload(self) -> None:
        self._model = None
        self._processor = None

    def _load(self) -> None:
        if self._model is not None and self._processor is not None:
            return
        try:
            from transformers import BlipForConditionalGeneration, BlipProcessor
            self._processor = BlipProcessor.from_pretrained(self.name, cache_dir=self._cache_dir,
                                                             local_files_only=self._local_files_only)
            self._model = BlipForConditionalGeneration.from_pretrained(
                self.name, cache_dir=self._cache_dir,
                local_files_only=self._local_files_only).to(self.device).eval()
        except Exception as exc:  # network, disk, version problems ...
            raise ModelLoadError(
                f"Could not load captioning model '{self.name}': {exc}\n"
                "Hints: check your internet connection and that huggingface.co is "
                "reachable; or pre-download the weights with "
                "`python scripts/prepare_dataset.py --download-models` on a machine "
                "with access and copy the Hugging Face cache (HF_HOME) here."
            ) from exc

    def caption_batch(self, images: Sequence[Image.Image]) -> List[CaptionResult]:
        import torch
        self._load()
        t0 = time.perf_counter()
        rgb = [im.convert("RGB") for im in images]
        inputs = self._processor(images=rgb, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            out = self._model.generate(**inputs, num_beams=self.config.num_beams,
                                       max_new_tokens=self.config.max_new_tokens)
        texts = self._processor.batch_decode(out, skip_special_tokens=True)
        per_ms = (time.perf_counter() - t0) * 1000.0 / max(len(rgb), 1)
        return [CaptionResult(_clean(t), self.name, per_ms) for t in texts]


# --------------------------------------------------------------------------- #
# ViT-GPT2 (optional secondary model)
# --------------------------------------------------------------------------- #
class VitGpt2Captioner(BaseCaptioner):
    """ViT encoder + GPT-2 decoder captioner (used only for uncertain cases)."""

    def __init__(self, model_name: str = SECONDARY_CAPTIONER, device: Optional[str] = None,
                 config: Optional[CaptionConfig] = None, cache_dir: Optional[str] = MODEL_CACHE_DIR,
                 model: Any = None, image_processor: Any = None, tokenizer: Any = None) -> None:
        self.name = model_name
        self.device = device or detect_device()
        self.config = config or CaptionConfig()
        self._cache_dir = cache_dir
        self._model, self._image_processor, self._tokenizer = model, image_processor, tokenizer
        if model is not None:
            self._model.to(self.device).eval()

    def _load(self) -> None:
        if None not in (self._model, self._image_processor, self._tokenizer):
            return
        try:
            from transformers import AutoImageProcessor, AutoTokenizer, VisionEncoderDecoderModel
            self._image_processor = AutoImageProcessor.from_pretrained(self.name, cache_dir=self._cache_dir)
            self._tokenizer = AutoTokenizer.from_pretrained(self.name, cache_dir=self._cache_dir)
            self._model = VisionEncoderDecoderModel.from_pretrained(
                self.name, cache_dir=self._cache_dir).to(self.device).eval()
        except Exception as exc:
            raise ModelLoadError(f"Could not load secondary model '{self.name}': {exc}") from exc

    def caption_batch(self, images: Sequence[Image.Image]) -> List[CaptionResult]:
        import torch
        self._load()
        t0 = time.perf_counter()
        rgb = [im.convert("RGB") for im in images]
        pixel_values = self._image_processor(images=rgb, return_tensors="pt").pixel_values.to(self.device)
        with torch.inference_mode():
            out = self._model.generate(pixel_values=pixel_values, num_beams=self.config.num_beams,
                                       max_new_tokens=self.config.max_new_tokens)
        texts = self._tokenizer.batch_decode(out, skip_special_tokens=True)
        per_ms = (time.perf_counter() - t0) * 1000.0 / max(len(rgb), 1)
        return [CaptionResult(_clean(t), self.name, per_ms) for t in texts]


# --------------------------------------------------------------------------- #
# Process-wide cache so models are initialised only once
# --------------------------------------------------------------------------- #
_CACHE: Dict[Tuple[str, str, bool], BaseCaptioner] = {}
_LOCK = threading.Lock()


def get_captioner(kind: str = "blip", device: Optional[str] = None,
                  config: Optional[CaptionConfig] = None, *, local_files_only: bool = True) -> BaseCaptioner:
    """Return a cached captioner. ``kind`` is ``"blip"`` or ``"vit-gpt2"``.

    Weights are loaded lazily from the local cache; local-only is the default.
    """
    dev = device or detect_device()
    key = (kind, dev, bool(local_files_only))
    with _LOCK:
        if key not in _CACHE:
            if kind == "blip":
                _CACHE[key] = BlipCaptioner(device=dev, config=config, local_files_only=local_files_only)
            elif kind in ("vit-gpt2", "vit_gpt2", "secondary"):
                _CACHE[key] = VitGpt2Captioner(device=dev, config=config)
            else:
                raise ValueError(f"Unknown captioner kind: {kind!r}")
        return _CACHE[key]
