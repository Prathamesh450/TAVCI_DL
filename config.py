"""Central configuration for the Enhancement-Aware Image Captioning project.

Everything tunable lives here as plain dataclasses so that the Streamlit app,
the evaluation scripts and the tests all share a single source of truth.
No absolute paths are used: all paths are derived from this file's location.
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Optional

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT: Path = Path(__file__).resolve().parent
DATA_DIR: Path = PROJECT_ROOT / "data"
IMAGES_DIR: Path = DATA_DIR / "images"
CAPTIONS_DIR: Path = DATA_DIR / "captions"
RESULTS_DIR: Path = PROJECT_ROOT / "results"
# Hugging Face cache; override with the standard HF_HOME env var if you wish.
MODEL_CACHE_DIR: Optional[str] = os.environ.get("EAIC_MODEL_CACHE") or None

# --------------------------------------------------------------------------- #
# Model identifiers
# --------------------------------------------------------------------------- #
PRIMARY_CAPTIONER = "Salesforce/blip-image-captioning-base"
SECONDARY_CAPTIONER = "nlpconnect/vit-gpt2-image-captioning"
CLIP_MODEL = "openai/clip-vit-base-patch32"
# Optional (needs `pip install sentence-transformers`); CLIP's text tower is
# used for caption-caption similarity by default so no extra model is needed.
SENTENCE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass
class CaptionConfig:
    """Decoding settings shared by all captioners (deterministic beam search)."""
    num_beams: int = 3
    max_new_tokens: int = 30
    # Working copy of every image is shrunk so that its longest side is at most
    # this many pixels (keeps CPU inference and Non-Local-Means tractable).
    # The user's original file is never modified.
    max_image_side: int = 768


@dataclass
class EnhancementParams:
    """Default DIP parameters. All are exposed in the Streamlit sidebar.

    Defaults are deliberately moderate: the aim is realistic photographic
    enhancement, not aggressive distortion.
    """
    # Denoising
    denoise_method: str = "nlm"          # "nlm" | "gaussian"
    gaussian_ksize: int = 5              # odd kernel size
    gaussian_sigma: float = 0.8          # calibrated on the Flickr8k DEV split: PSNR ~27 dB, like unsharp
    nlm_h: float = 6.0                   # luminance filter strength
    nlm_h_color: float = 6.0             # chroma filter strength
    nlm_template: int = 7
    nlm_search: int = 21
    # Sharpening
    sharpen_method: str = "unsharp"      # "unsharp" | "laplacian"
    unsharp_sigma: float = 1.5
    unsharp_amount: float = 0.8
    laplacian_strength: float = 0.1      # calibrated on DEV (0.4 gave PSNR 17.5 dB: far too harsh)
    # Brightness / contrast (g(x) = alpha * f(x) + beta)
    alpha: float = 1.15
    beta: float = 8.0
    # Gamma correction (out = 255 * (in/255) ** gamma); <1 brightens, >1 darkens
    gamma: float = 0.8


@dataclass
class SelectorConfig:
    """Weights and thresholds of the adaptive selection mechanism.

    Weights are re-normalised to sum to one at scoring time, so only their
    ratios matter.  Thresholds are tuned on a *validation* split by
    ``scripts/run_evaluation.py`` (never on the test split).
    """
    # --- reliability-score weights -------------------------------------- #
    w_clip: float = 0.50        # CLIP alignment with the ORIGINAL image
    w_agreement: float = 0.25   # consensus with the other candidate captions
    w_stability: float = 0.15   # 1 - enhancement sensitivity (caption change)
    w_quality: float = 0.10     # 1 - enhancement severity (pixel-level change)
    # --- decision thresholds -------------------------------------------- #
    # An enhanced caption must beat the original's score by this margin.
    switch_margin: float = 0.03
    # An enhancement is flagged "potentially harmful" when its caption changed
    # a lot (sensitivity above this) AND image-text alignment dropped by more
    # than `harm_clip_drop` relative to the original caption.
    harm_sensitivity: float = 0.30
    harm_clip_drop: float = 0.02
    # Uncertainty: best-vs-runner-up gap, minimum alignment, minimum agreement.
    uncertainty_gap: float = 0.01
    min_alignment: float = 0.55
    min_agreement: float = 0.55
    # CLIPScore-style rescaling: score = clip(w * cosine, 0, 1)  (Hessel et al.)
    clip_rescale_w: float = 2.5
    # Heuristic hallucination check: an *added* content word is "weakly
    # supported" when its CLIP prompt similarity is this far below the mean of
    # the original caption's words.
    unsupported_margin: float = 0.02
    # Use the secondary captioner for uncertain cases (if available).
    use_secondary_on_uncertain: bool = False
    # Switches used by the ablation study.
    enable_harm_check: bool = True   # flag/reject potentially harmful enhancements
    ignore_clip: bool = False        # treat CLIP evidence as unavailable

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


@dataclass
class AppConfig:
    caption: CaptionConfig = field(default_factory=CaptionConfig)
    enhancement: EnhancementParams = field(default_factory=EnhancementParams)
    selector: SelectorConfig = field(default_factory=SelectorConfig)


# Display names for the candidate keys used throughout the code base.
CANDIDATE_ORDER = ["original", "denoised", "sharpened", "brightness_contrast", "gamma"]
CANDIDATE_LABELS: Dict[str, str] = {
    "original": "Original",
    "denoised": "Denoised",
    "sharpened": "Sharpened",
    "brightness_contrast": "Brightness/Contrast",
    "gamma": "Gamma-corrected",
    "secondary": "Secondary model (original image)",
}
EXPERIMENT_LABELS: Dict[str, str] = {
    "A": "A: Original + BLIP",
    "B": "B: Denoised + BLIP",
    "C": "C: Sharpened + BLIP",
    "D": "D: Brightness/Contrast + BLIP",
    "E": "E: Gamma + BLIP",
    "F": "F: Proposed adaptive selection",
}
EXPERIMENT_TO_CANDIDATE: Dict[str, str] = {
    "A": "original",
    "B": "denoised",
    "C": "sharpened",
    "D": "brightness_contrast",
    "E": "gamma",
}


def ensure_dirs() -> None:
    """Create the standard directories if they do not exist yet."""
    for d in (IMAGES_DIR, CAPTIONS_DIR, RESULTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
