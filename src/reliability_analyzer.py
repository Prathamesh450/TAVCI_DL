"""Caption-reliability signals.

For every candidate caption (original image + each enhanced image) this module
computes *evidence* that the selector later turns into an estimated reliability
score. None of these numbers is a probability that a caption is correct.

Signals
-------
1. **CLIP alignment** - cosine similarity between the *original* image and the
   candidate caption (the original is always the reference, so a caption that
   describes an enhancement artefact is not rewarded).
2. **Agreement** - mean pairwise similarity of a caption to all other candidates
   (a consensus measure).
3. **Sensitivity** - 1 - similarity between the candidate caption and the
   original-image caption (how strongly the enhancement changed the output).
4. **Word support** - for words that an enhancement *added*, how well a CLIP
   prompt ("a photo of <word>") matches the original image compared with the
   words of the original caption (heuristic hallucination check).
5. Image-quality indicators and pixel-level severity (passed in by the pipeline).

Caption-caption similarity is a blend of an embedding cosine and the Jaccard
overlap of content words:  sim = lam * cos + (1 - lam) * jaccard.
Embedding cosines from CLIP's text tower are compressed into a narrow band,
so the lexical term restores dynamic range.
"""
from __future__ import annotations

import re
import time
import zlib
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Protocol, Sequence, Set

import numpy as np
from PIL import Image

from config import CLIP_MODEL, MODEL_CACHE_DIR, SENTENCE_MODEL
from .caption_generator import ModelLoadError, detect_device

# --------------------------------------------------------------------------- #
# Text helpers
# --------------------------------------------------------------------------- #
STOPWORDS: Set[str] = set("""
a an the of in on at to for with and or but is are was were be been being it its this that
these those there here by from as up down out over under into onto near next some very
two three four one while his her their his hers them they he she we you i my our your
has have had do does did not no than then so just also very can could would should will
""".split())

_TOKEN_RE = re.compile(r"[a-z]+")


def tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


def _stem(w: str) -> str:
    """Very light plural normalisation so 'dogs' and 'dog' are the same word."""
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def content_words(text: str) -> Set[str]:
    """Lower-cased, de-pluralised, stop-word-free tokens (no POS tagging)."""
    return {_stem(t) for t in tokenize(text) if t not in STOPWORDS and len(t) > 2}


def jaccard_similarity(a: Set[str], b: Set[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / float(len(a | b))


def _norm_text(text: str) -> str:
    return " ".join(tokenize(text))


# --------------------------------------------------------------------------- #
# Interfaces (so CLIP / embedders can be swapped or stubbed in tests)
# --------------------------------------------------------------------------- #
class ImageTextScorer(Protocol):
    def embed_image(self, image: Image.Image) -> np.ndarray: ...
    def text_cosines(self, image_embedding: np.ndarray, texts: Sequence[str]) -> np.ndarray: ...


class TextEmbedder(Protocol):
    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return L2-normalised embeddings, shape (n, d)."""
        ...


def _as_tensor(x: Any):
    """transformers 4.x returns a tensor from get_*_features; 5.x returns an
    output object whose ``pooler_output`` holds the projected embedding."""
    import torch
    if torch.is_tensor(x):
        return x
    for attr in ("pooler_output", "image_embeds", "text_embeds"):
        val = getattr(x, attr, None)
        if val is not None:
            return val
    raise TypeError(f"Unexpected CLIP feature output type: {type(x).__name__}")


def _l2(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.clip(n, 1e-12, None)


class ClipScorer:
    """CLIP image-text similarity (``openai/clip-vit-base-patch32`` by default)."""

    def __init__(self, model_name: str = CLIP_MODEL, device: Optional[str] = None,
                 cache_dir: Optional[str] = MODEL_CACHE_DIR,
                 model: Any = None, processor: Any = None,
                 local_files_only: bool = False, revision: Optional[str] = None) -> None:
        self.name = model_name
        self.device = device or detect_device()
        self._cache_dir = cache_dir
        self.local_files_only = bool(local_files_only)
        self.revision = revision
        self._model, self._processor = model, processor
        if model is not None:
            self._model.to(self.device).eval()

    local = True

    def estimate_vram_gb(self) -> float:
        return 0.7                                    # CLIP ViT-B/32 (~0.15B params, fp32) + overhead; an estimate

    @property
    def device_hint(self) -> str:
        return "cuda" if self.device == "cuda" else "cpu"

    @device_hint.setter
    def device_hint(self, value: str) -> None:
        self.device = value

    def unload(self) -> None:
        self._model = None
        self._processor = None

    def _load(self) -> None:
        if self._model is not None and self._processor is not None:
            return
        try:
            from transformers import CLIPModel, CLIPProcessor
            model_name = self.name
            if self.local_files_only:
                from .vision_models import resolve_cached_hf_snapshot
                model_name = resolve_cached_hf_snapshot(self.name, cache_dir=self._cache_dir,
                                                        revision=self.revision)
            load_options = {"cache_dir": self._cache_dir, "local_files_only": self.local_files_only}
            if self.revision and not self.local_files_only:
                load_options["revision"] = self.revision
            self._processor = CLIPProcessor.from_pretrained(model_name, **load_options)
            self._model = CLIPModel.from_pretrained(model_name, **load_options).to(self.device).eval()
        except Exception as exc:
            raise ModelLoadError(
                f"Could not load CLIP model '{self.name}': {exc}\n"
                "Reliability analysis needs CLIP; check network access to huggingface.co "
                "or use a pre-populated Hugging Face cache (HF_HOME).") from exc

    def load(self) -> None:
        """Eagerly load CLIP (raises ModelLoadError)."""
        self._load()

    def embed_image(self, image: Image.Image) -> np.ndarray:
        import torch
        self._load()
        px = self._processor(images=image.convert("RGB"), return_tensors="pt")["pixel_values"]
        with torch.inference_mode():
            feats = _as_tensor(self._model.get_image_features(pixel_values=px.to(self.device)))
        return _l2(feats[0].float().cpu().numpy())

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        import torch
        self._load()
        tok = self._processor(text=list(texts), return_tensors="pt", padding=True,
                              truncation=True, max_length=77)
        with torch.inference_mode():
            feats = _as_tensor(self._model.get_text_features(
                input_ids=tok["input_ids"].to(self.device),
                attention_mask=tok["attention_mask"].to(self.device)))
        return _l2(feats.float().cpu().numpy())

    def text_cosines(self, image_embedding: np.ndarray, texts: Sequence[str]) -> np.ndarray:
        if len(texts) == 0:
            return np.zeros(0, dtype=np.float32)
        return self.embed_texts(texts) @ image_embedding


class ClipTextEmbedder:
    """Caption-caption embeddings from CLIP's text tower (no extra model needed)."""

    def __init__(self, scorer: ClipScorer) -> None:
        self.scorer = scorer

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        return self.scorer.embed_texts(texts)


class SentenceTransformerEmbedder:
    """Optional sentence-transformers backend (``pip install sentence-transformers``)."""

    def __init__(self, model_name: str = SENTENCE_MODEL, device: Optional[str] = None) -> None:
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(model_name, device=device or detect_device())
        except Exception as exc:
            raise ModelLoadError(f"Could not load sentence embedder '{model_name}': {exc}") from exc

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        return _l2(np.asarray(self._model.encode(list(texts)), dtype=np.float32))


class LexicalEmbedder:
    """Dependency-free hashed bag-of-words embedding (fallback / tests)."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in content_words(t):
                out[i, zlib.crc32(w.encode()) % self.dim] += 1.0
        return _l2(out)


# --------------------------------------------------------------------------- #
# Signals container
# --------------------------------------------------------------------------- #
@dataclass
class CandidateSignals:
    key: str
    caption: str
    clip_cosine: Optional[float] = None        # cos(original image, caption); None if CLIP unavailable
    agreement: float = 1.0                     # mean similarity to the other candidates
    sensitivity: float = 0.0                   # 1 - similarity to the original caption
    embedding_cosine_to_original: float = 1.0
    lexical_similarity_to_original: float = 1.0
    severity: float = 0.0                      # pixel-level change (0 for the original)
    added_words: List[str] = field(default_factory=list)
    removed_words: List[str] = field(default_factory=list)
    added_word_support: Dict[str, float] = field(default_factory=dict)  # word -> CLIP cosine of prompt
    reference_support_mean: Optional[float] = None  # mean prompt cosine of the original caption's words
    quality: Dict[str, float] = field(default_factory=dict)
    enhancement_time_ms: float = 0.0
    caption_time_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "CandidateSignals":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in d.items() if k in known})


# --------------------------------------------------------------------------- #
# Analyzer
# --------------------------------------------------------------------------- #
class ReliabilityAnalyzer:
    """Computes :class:`CandidateSignals` for a set of candidate captions.

    ``scorer`` may be ``None`` (CLIP unavailable): CLIP-based fields are then
    ``None`` and the selector reports the reduced evidence.
    """

    def __init__(self, scorer: Optional[ImageTextScorer] = None,
                 embedder: Optional[TextEmbedder] = None, lam: float = 0.5,
                 prompt_template: str = "a photo of {}") -> None:
        self.scorer = scorer
        self.embedder = embedder or LexicalEmbedder()
        self.lam = float(lam)
        self.prompt_template = prompt_template

    # -- pairwise caption similarity ------------------------------------- #
    def pairwise_similarity(self, texts: Sequence[str]) -> np.ndarray:
        """Matrix of blended similarities in [0, 1]; identical captions score exactly 1."""
        n = len(texts)
        emb = self.embedder.embed(list(texts))
        cos = np.clip(emb @ emb.T, 0.0, 1.0)
        words = [content_words(t) for t in texts]
        norm = [_norm_text(t) for t in texts]
        sim = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            for j in range(n):
                if norm[i] == norm[j]:
                    sim[i, j] = 1.0
                else:
                    sim[i, j] = self.lam * cos[i, j] + (1 - self.lam) * jaccard_similarity(words[i], words[j])
        return sim

    # -- main entry point -------------------------------------------------- #
    def analyze(self, original_image: Image.Image, captions: Mapping[str, str],
                severity: Optional[Mapping[str, float]] = None,
                quality: Optional[Mapping[str, Mapping[str, float]]] = None,
                enhancement_time_ms: Optional[Mapping[str, float]] = None,
                caption_time_ms: Optional[Mapping[str, float]] = None,
                reference_key: str = "original") -> Dict[str, CandidateSignals]:
        if reference_key not in captions:
            raise KeyError(f"reference candidate '{reference_key}' missing from captions")
        keys = list(captions.keys())
        texts = [captions[k] for k in keys]
        n = len(keys)
        ref_idx = keys.index(reference_key)

        sim = self.pairwise_similarity(texts)
        emb = self.embedder.embed(texts)
        emb_cos = np.clip(emb @ emb.T, 0.0, 1.0)

        # CLIP alignment against the ORIGINAL image
        clip_cos: Optional[np.ndarray] = None
        img_emb = None
        if self.scorer is not None:
            img_emb = self.scorer.embed_image(original_image)
            clip_cos = np.asarray(self.scorer.text_cosines(img_emb, texts), dtype=np.float64)

        words = {k: content_words(captions[k]) for k in keys}
        ref_words = words[reference_key]

        # Support of added words (one batched CLIP text call for all prompts)
        support: Dict[str, float] = {}
        ref_support_mean: Optional[float] = None
        if self.scorer is not None and img_emb is not None:
            vocab: Set[str] = set(ref_words)
            for k in keys:
                vocab |= (words[k] - ref_words)
            vocab_list = sorted(vocab)
            if vocab_list:
                cs = self.scorer.text_cosines(img_emb, [self.prompt_template.format(w) for w in vocab_list])
                support = {w: float(c) for w, c in zip(vocab_list, cs)}
            if ref_words:
                ref_support_mean = float(np.mean([support[w] for w in ref_words]))

        out: Dict[str, CandidateSignals] = {}
        for i, k in enumerate(keys):
            others = [j for j in range(n) if j != i]
            agreement = float(np.mean([sim[i, j] for j in others])) if others else 1.0
            added = sorted(words[k] - ref_words) if k != reference_key else []
            removed = sorted(ref_words - words[k]) if k != reference_key else []
            out[k] = CandidateSignals(
                key=k, caption=captions[k],
                clip_cosine=None if clip_cos is None else float(clip_cos[i]),
                agreement=agreement,
                sensitivity=float(1.0 - sim[i, ref_idx]) if k != reference_key else 0.0,
                embedding_cosine_to_original=float(emb_cos[i, ref_idx]),
                lexical_similarity_to_original=float(jaccard_similarity(words[k], ref_words)),
                severity=float((severity or {}).get(k, 0.0)),
                added_words=added, removed_words=removed,
                added_word_support={w: support[w] for w in added if w in support},
                reference_support_mean=ref_support_mean,
                quality=dict((quality or {}).get(k, {})),
                enhancement_time_ms=float((enhancement_time_ms or {}).get(k, 0.0)),
                caption_time_ms=float((caption_time_ms or {}).get(k, 0.0)),
            )
        return out
