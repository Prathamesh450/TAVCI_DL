"""Typed verification-strategy configuration and stable model identity helpers.

Verification predictions are supplemental model outputs. This module deliberately
does not know about TAVCI selectors or human annotation labels.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional


VERIFICATION_STRATEGIES = ("self", "cross_model")
VERIFICATION_PROMPT_VERSION = "original-atomic-claim-verification-v2.0.0"


@dataclass(frozen=True)
class VerificationConfiguration:
    enabled: bool = True
    strategy: str = "self"
    verifier_model_id: Optional[str] = None
    prompt_version: str = VERIFICATION_PROMPT_VERSION
    sequential_model_loading: bool = True

    @classmethod
    def from_mapping(cls, value: Optional[Mapping[str, Any]]) -> "VerificationConfiguration":
        raw = dict(value or {})
        result = cls(
            enabled=bool(raw.get("enabled", True)),
            strategy=str(raw.get("strategy", "self")),
            verifier_model_id=(str(raw["verifier_model_id"]).strip()
                               if raw.get("verifier_model_id") not in (None, "") else None),
            prompt_version=str(raw.get("prompt_version", VERIFICATION_PROMPT_VERSION)),
            sequential_model_loading=bool(raw.get("sequential_model_loading", True)),
        )
        result.validate_shape()
        return result

    def validate_shape(self) -> None:
        if not self.enabled:
            if self.verifier_model_id:
                raise ValueError("disabled verification must not select a verifier model")
            return
        if self.strategy not in VERIFICATION_STRATEGIES:
            raise ValueError(f"verification.strategy must be one of {VERIFICATION_STRATEGIES}")
        if not self.prompt_version.strip():
            raise ValueError("verification.prompt_version must be nonempty")
        if self.strategy == "self" and self.verifier_model_id is not None:
            raise ValueError("self verification must not select a second verifier model")
        if self.strategy == "cross_model" and not self.verifier_model_id:
            raise ValueError("cross_model verification requires verifier_model_id")

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "strategy": self.strategy,
            "verifier_model_id": self.verifier_model_id,
            "prompt_version": self.prompt_version,
            "sequential_model_loading": self.sequential_model_loading,
        }


def stable_checkpoint_identity(spec: Any) -> tuple[str, str]:
    """Return checkpoint identity independent of UI aliases and quantization."""
    model_id = str(getattr(spec, "model_id", "") or "").strip().casefold()
    revision = str(getattr(spec, "revision", "") or "").strip().casefold()
    options = getattr(spec, "options", {}) or {}
    # GGUF registry specs point at the original HF checkpoint, not the quantized
    # artifact. Its immutable source revision is the model identity.
    if options.get("gguf_revision"):
        revision = str(options.get("original_revision") or revision).strip().casefold()
    return model_id, revision


def validate_model_pair(strategy: str, generation_spec: Any, verifier_spec: Any = None) -> None:
    """Fail closed for unsupported or same-checkpoint cross-model selection."""
    if strategy == "self":
        return
    if strategy != "cross_model":
        raise ValueError("verification strategy must be 'self' or 'cross_model'")
    if verifier_spec is None:
        raise ValueError("cross_model verification requires a selected verifier model")
    if not bool(getattr(verifier_spec, "verification_supported", False)):
        raise ValueError(f"model {getattr(verifier_spec, 'key', '?')!r} has no registered image-claim verification path")
    if not bool(getattr(verifier_spec, "supports_image_input", False)):
        raise ValueError("the selected verifier does not support image input")
    if stable_checkpoint_identity(generation_spec) == stable_checkpoint_identity(verifier_spec):
        raise ValueError("cross_model verification cannot use the same underlying checkpoint as generation; quantization and aliases do not make it a different model")
