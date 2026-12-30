from src.usage import UsageTracker
from src.vision_types import VLMResponse


def test_usage_summary_reconciles_caption_inspection_and_model_stage_counts():
    usage = UsageTracker()
    usage.record(VLMResponse("caption", "qwen-local", "llama.cpp-local", latency_ms=125.0), "global_understanding")
    usage.record(VLMResponse("probe", "qwen-local", "llama.cpp-local", latency_ms=75.0), "verification", "targeted_claim_probe")
    usage.record(VLMResponse("view caption", "qwen-local", "llama.cpp-local", latency_ms=90.0), "candidate_caption:gamma")
    summary = usage.summary()
    assert summary["model_calls"] == 3
    assert summary["caption_generation_calls"] == 2
    assert summary["targeted_inspection_calls"] == 1
    assert summary["claim_verification_calls"] == 0
    assert summary["global_caption_calls"] == 1
    assert summary["candidate_caption_calls"] == 1
    assert summary["calls_by_model_and_stage"]["qwen-local"]["verification"] == 1
    assert summary["inference_latency_ms"] == 290.0
