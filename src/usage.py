"""Usage accounting and budgets: model calls, tokens, latency, API cost, inspected regions."""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .vision_types import BudgetExceeded, VLMResponse


@dataclass
class CallRecord:
    stage: str
    model_id: str
    provider: str
    latency_ms: float
    input_tokens: Optional[int]
    output_tokens: Optional[int]
    cost_usd: Optional[float]
    remote: bool
    simulated: bool
    purpose: str = ""


@dataclass
class UsageTracker:
    """Collects every model call; enforces optional call / cost budgets."""
    max_calls: Optional[int] = None
    max_cost_usd: Optional[float] = None
    calls: List[CallRecord] = field(default_factory=list)
    regions_inspected: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    # -- budget -------------------------------------------------------------- #
    @property
    def n_calls(self) -> int:
        return len(self.calls)

    @property
    def total_cost_usd(self) -> Optional[float]:
        costs = [c.cost_usd for c in self.calls if c.cost_usd is not None]
        return float(sum(costs)) if costs else None

    def can_call(self) -> bool:
        if self.max_calls is not None and self.n_calls >= self.max_calls:
            return False
        if self.max_cost_usd is not None and (self.total_cost_usd or 0.0) >= self.max_cost_usd:
            return False
        return True

    def check(self) -> None:
        if not self.can_call():
            raise BudgetExceeded(f"budget reached (calls={self.n_calls}/{self.max_calls}, "
                                 f"cost={self.total_cost_usd}/{self.max_cost_usd})")

    # -- recording ----------------------------------------------------------- #
    def record(self, resp: VLMResponse, stage: str, purpose: str = "") -> None:
        with self._lock:
            self.calls.append(CallRecord(stage, resp.model_id, resp.provider, resp.latency_ms,
                                         resp.input_tokens, resp.output_tokens, resp.cost_usd,
                                         resp.remote, resp.simulated, purpose))

    # -- reporting ----------------------------------------------------------- #
    def summary(self) -> Dict[str, Any]:
        by_model: Dict[str, Dict[str, Any]] = {}
        for c in self.calls:
            m = by_model.setdefault(c.model_id, {"calls": 0, "latency_ms": 0.0, "input_tokens": 0,
                                                 "output_tokens": 0, "cost_usd": 0.0, "cost_known": True,
                                                 "remote": c.remote, "simulated": c.simulated})
            m["calls"] += 1
            m["latency_ms"] += c.latency_ms
            m["input_tokens"] += c.input_tokens or 0
            m["output_tokens"] += c.output_tokens or 0
            if c.cost_usd is None:
                m["cost_known"] = False
            else:
                m["cost_usd"] += c.cost_usd
        by_stage: Dict[str, int] = {}
        by_purpose: Dict[str, int] = {}
        by_model_stage: Dict[str, Dict[str, int]] = {}
        for c in self.calls:
            by_stage[c.stage] = by_stage.get(c.stage, 0) + 1
            purpose = c.purpose or c.stage
            by_purpose[purpose] = by_purpose.get(purpose, 0) + 1
            model_stages = by_model_stage.setdefault(c.model_id, {})
            model_stages[c.stage] = model_stages.get(c.stage, 0) + 1
        global_caption_calls = by_stage.get("global_understanding", 0)
        candidate_caption_calls = sum(n for stage, n in by_stage.items()
                                      if stage.startswith("candidate_caption:"))
        supplemental_region_caption_calls = sum(n for stage, n in by_stage.items()
                                                if stage.startswith("detail_caption:"))
        targeted_calls = (by_purpose.get("targeted_claim_probe", 0) +
                          by_purpose.get("targeted_claim_inspection", 0))
        verification_calls = by_purpose.get("claim_probe", 0)
        open_world_region_calls = by_purpose.get("open_world_region", 0)
        return {"model_calls": self.n_calls, "calls_by_stage": by_stage,
                "calls_by_model_and_stage": by_model_stage, "calls_by_purpose": by_purpose,
                "caption_generation_calls": global_caption_calls + candidate_caption_calls + supplemental_region_caption_calls,
                "global_caption_calls": global_caption_calls,
                "candidate_caption_calls": candidate_caption_calls,
                "global_candidate_caption_calls": candidate_caption_calls,
                "supplemental_region_caption_calls": supplemental_region_caption_calls,
                "claim_verification_calls": verification_calls,
                "targeted_inspection_calls": targeted_calls,
                "open_world_region_calls": open_world_region_calls,
                "inference_latency_ms": float(sum(c.latency_ms for c in self.calls)),
                "total_latency_ms": float(sum(c.latency_ms for c in self.calls)),
                "total_cost_usd": self.total_cost_usd,
                "cost_note": ("some calls have no configured price" if any(c.cost_usd is None and c.remote for c in self.calls)
                              else "local calls are not priced" if any(not c.remote for c in self.calls) else ""),
                "regions_inspected": self.regions_inspected, "by_model": by_model,
                "any_simulated": any(c.simulated for c in self.calls),
                "any_remote": any(c.remote for c in self.calls)}
