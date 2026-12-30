"""Adapters, consent gate, transport retries. No network, no model downloads."""
from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

from src import privacy
from src.privacy import ConsentError, ConsentPolicy, encode_for_upload
from src.vision_models import (AnthropicVLM, BlipVLM, GeminiVLM, HFLocalVLM, HttpTransport,
                               OpenAICompatibleVLM, Pricing, extract_json, infer_family, is_local_url)
from src.vision_types import (BBox, UnsupportedTask, VLMAuthError, VLMError, VLMRateLimit,
                              VLMUnavailable)


@pytest.fixture
def img():
    rng = np.random.default_rng(1)
    return Image.fromarray(rng.integers(0, 255, (120, 160, 3), dtype=np.uint8))


class FakeResp:
    def __init__(self, status=200, body=None, headers=None):
        self.status_code, self._body, self.headers = status, body if body is not None else {}, headers or {}
        self.text = json.dumps(self._body)

    def json(self):
        return self._body


class FakeSession:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def post(self, url, headers=None, json=None, timeout=None):  # noqa: A002
        self.calls.append({"url": url, "headers": headers, "json": json})
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def transport(responses, retries=2):
    s = FakeSession(responses)
    return HttpTransport(max_retries=retries, sleep=lambda _s: None, session=s), s


ALLOW = ConsentPolicy(allow_remote=True)


# ------------------------------------------------------------------ helpers
def test_extract_json_variants():
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json('Sure!\n```json\n{"a": [1, 2]}\n```') == {"a": [1, 2]}
    assert extract_json('prefix {"a": {"b": 2}} suffix') == {"a": {"b": 2}}
    assert extract_json("[1, 2, 3]") == [1, 2, 3]
    assert extract_json("no json here") is None and extract_json("") is None


def test_family_and_local_url():
    assert infer_family("Qwen/Qwen2.5-VL-7B-Instruct", "local-hf") == "qwen"
    assert infer_family("claude-sonnet-5-5", "anthropic") == "anthropic"
    assert infer_family("gemini-x", "gemini") == "google" and infer_family("gpt-x", "openai") == "openai"
    assert is_local_url("http://localhost:11434/v1") and is_local_url("http://192.168.1.5:8000/v1")
    assert not is_local_url("https://api.openai.com/v1")


def test_pricing_cost_unknown_when_unset():
    assert Pricing().cost(100, 10) is None
    assert Pricing(3.0, 15.0).cost(1_000_000, 100_000) == pytest.approx(4.5)


def test_encode_for_upload_strips_metadata_downscales_and_picks_format(img):
    exif = Image.Exif()
    exif[0x010F] = "SecretCameraMaker"
    buf = __import__("io").BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    loaded = Image.open(__import__("io").BytesIO(buf.getvalue()))
    big = loaded.resize((4000, 3000))
    data, mime = encode_for_upload(big, max_side=800)
    out = Image.open(__import__("io").BytesIO(data))
    assert mime == "image/jpeg" and max(out.size) == 800 and not out.getexif()
    flat = Image.new("RGB", (300, 200), (255, 255, 255))
    assert encode_for_upload(flat)[1] == "image/png"          # screenshots/docs stay lossless


# ------------------------------------------------------------------ transport
def test_transport_retries_then_succeeds():
    t, s = transport([FakeResp(429, {"error": "slow"}, {"retry-after": "0"}), FakeResp(503, {}), FakeResp(200, {"ok": 1})])
    assert t.post_json("https://x.test/a", {}, {}) == {"ok": 1} and len(s.calls) == 3


def test_transport_auth_and_ratelimit_and_badrequest_errors():
    t, _ = transport([FakeResp(401, {"error": {"message": "bad key"}})])
    with pytest.raises(VLMAuthError):
        t.post_json("https://x.test/a", {}, {})
    t, _ = transport([FakeResp(429, {})] * 3, retries=2)
    with pytest.raises(VLMRateLimit):
        t.post_json("https://x.test/a", {}, {})
    t, s = transport([FakeResp(400, {"error": "invalid"})])
    with pytest.raises(VLMError):
        t.post_json("https://x.test/a", {}, {})
    assert len(s.calls) == 1                                    # 400 is not retried


def test_transport_network_failure_becomes_unavailable():
    import requests
    t, _ = transport([requests.ConnectionError("down")] * 3, retries=2)
    with pytest.raises(VLMUnavailable):
        t.post_json("https://x.test/a", {}, {})


# ------------------------------------------------------------------ consent gate
def test_remote_call_blocked_without_consent_and_no_request_made(img, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    t, s = transport([FakeResp(200, {})])
    m = AnthropicVLM("claude-test", policy=ConsentPolicy(allow_remote=False), transport=t)
    with pytest.raises(ConsentError):
        m.generate([img], "hi")
    assert s.calls == []                                        # nothing left the machine


def test_provider_restriction_and_egress_log(img, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    pol = ConsentPolicy(allow_remote=True, providers={"gemini"})
    t, s = transport([FakeResp(200, {})])
    with pytest.raises(ConsentError):
        AnthropicVLM("claude-test", policy=pol, transport=t).generate([img], "hi")
    pol2 = ConsentPolicy(allow_remote=True, providers={"anthropic"})
    t, s = transport([FakeResp(200, {"content": [{"type": "text", "text": "ok"}], "usage": {"input_tokens": 5, "output_tokens": 2}})])
    AnthropicVLM("claude-test", policy=pol2, transport=t).generate([img], "hi", purpose="unit")
    assert pol2.summary()["images_sent"] == 1 and pol2.log[0].purpose == "unit" and pol2.log[0].bytes_sent > 0


def test_missing_key_is_reported_not_crash(img, monkeypatch):
    for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    for m in (AnthropicVLM("x", policy=ALLOW), GeminiVLM("x", policy=ALLOW), OpenAICompatibleVLM("x", policy=ALLOW)):
        ok, why = m.available()
        assert not ok and "export" in why
        with pytest.raises(VLMUnavailable):
            m.generate([img], "hi")


def test_default_policy_comes_from_environment(monkeypatch):
    monkeypatch.setenv("EAIC_ALLOW_REMOTE_IMAGES", "1")
    monkeypatch.setenv("EAIC_REMOTE_PROVIDERS", "gemini, anthropic")
    privacy.reset_policy()
    p = privacy.get_policy()
    assert p.permits("gemini") and p.permits("anthropic") and not p.permits("openai")
    monkeypatch.delenv("EAIC_ALLOW_REMOTE_IMAGES")
    monkeypatch.delenv("EAIC_REMOTE_PROVIDERS")
    privacy.reset_policy()
    assert not privacy.get_policy().permits("anthropic")


# ------------------------------------------------------------------ adapters
def test_anthropic_payload_and_parsing(img, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sekret")
    t, s = transport([FakeResp(200, {"content": [{"type": "text", "text": " hello "}],
                                     "usage": {"input_tokens": 1000, "output_tokens": 50}})])
    m = AnthropicVLM("claude-test", policy=ALLOW, transport=t, pricing=Pricing(3.0, 15.0))
    r = m.generate([img], "describe", system="be terse", max_tokens=77, json_mode=True)
    c = s.calls[0]
    assert c["url"].endswith("/v1/messages") and c["headers"]["x-api-key"] == "sekret"
    p = c["json"]
    assert p["model"] == "claude-test" and p["max_tokens"] == 77 and p["system"] == "be terse"
    blocks = p["messages"][0]["content"]
    assert blocks[0]["type"] == "image" and blocks[0]["source"]["type"] == "base64"
    assert "JSON" in blocks[-1]["text"] and "sekret" not in json.dumps(p)
    assert r.text == "hello" and r.input_tokens == 1000 and r.cost_usd == pytest.approx(0.00375)
    assert r.remote and r.provider == "anthropic" and r.family == "anthropic" and not r.simulated


def test_gemini_payload_and_parsing(img, monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "g")
    t, s = transport([FakeResp(200, {"candidates": [{"content": {"parts": [{"text": '{"a":1}'}]}}],
                                     "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 4, "thoughtsTokenCount": 6}})])
    m = GeminiVLM("gem-test", policy=ALLOW, transport=t)
    r = m.generate([img, img], "q", json_mode=True, temperature=0.0)
    c = s.calls[0]
    assert c["url"].endswith("/models/gem-test:generateContent") and c["headers"]["x-goog-api-key"] == "g"
    parts = c["json"]["contents"][0]["parts"]
    assert sum("inline_data" in p for p in parts) == 2 and parts[-1] == {"text": "q"}
    assert c["json"]["generationConfig"]["responseMimeType"] == "application/json"
    assert r.output_tokens == 10 and r.text == '{"a":1}'


def test_gemini_blocked_prompt_raises_clear_error(img, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "g")
    t, _ = transport([FakeResp(200, {"promptFeedback": {"blockReason": "SAFETY"}})])
    with pytest.raises(VLMError, match="SAFETY"):
        GeminiVLM("g", policy=ALLOW, transport=t).generate([img], "q")


def test_openai_compatible_payload_and_local_server_needs_no_consent(img, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "o")
    t, s = transport([FakeResp(200, {"choices": [{"message": {"content": "hi"}}], "usage": {"prompt_tokens": 3, "completion_tokens": 1}})])
    m = OpenAICompatibleVLM("gpt-test", policy=ALLOW, transport=t)
    r = m.generate([img], "q", system="s", max_tokens=33, json_mode=True)
    p = s.calls[0]["json"]
    assert s.calls[0]["headers"]["Authorization"] == "Bearer o" and p["max_completion_tokens"] == 33
    assert p["response_format"] == {"type": "json_object"} and p["messages"][0]["role"] == "system"
    assert p["messages"][1]["content"][1]["image_url"]["url"].startswith("data:image/")
    assert r.remote and r.text == "hi"
    # local server: no key, no consent, not "remote", classic max_tokens
    t2, s2 = transport([FakeResp(200, {"choices": [{"message": {"content": "local"}}]})])
    loc = OpenAICompatibleVLM("qwen-local", base_url="http://localhost:8000/v1", policy=ConsentPolicy(allow_remote=False), transport=t2)
    r2 = loc.generate([img], "q")
    assert not r2.remote and r2.text == "local" and "max_tokens" in s2.calls[0]["json"]
    assert "Authorization" not in s2.calls[0]["headers"]


def test_malformed_provider_responses_raise_typed_errors(img, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    t, _ = transport([FakeResp(200, {"weird": 1})])
    with pytest.raises(VLMError):
        AnthropicVLM("x", policy=ALLOW, transport=t).generate([img], "q")
    t, _ = transport([FakeResp(200, {"weird": 1})])
    with pytest.raises(VLMError):
        OpenAICompatibleVLM("x", policy=ALLOW, transport=t).generate([img], "q")


# ------------------------------------------------------------------ local + baseline
class _Batch(dict):
    def to(self, *a, **k):
        return self


class FakeProc:
    def __init__(self):
        self.seen = None

    def apply_chat_template(self, messages, **kw):
        import torch
        self.seen = messages
        return _Batch(input_ids=torch.ones(1, 7, dtype=torch.long))

    def batch_decode(self, ids, **kw):
        return [f"decoded {ids.shape[-1]} tokens"]


class FakeModel:
    device = "cpu"
    dtype = None

    def generate(self, input_ids=None, max_new_tokens=0, do_sample=False, **kw):
        import torch
        return torch.cat([input_ids, torch.ones(1, 4, dtype=torch.long)], dim=1)

    def to(self, d):
        return self


def test_hf_local_plumbing_with_injected_model(img):
    proc = FakeProc()
    m = HFLocalVLM("Qwen/test-vl", model=FakeModel(), processor=proc, device="cpu")
    r = m.generate([img], "what is this?", system="sys", json_mode=True)
    assert r.text == "decoded 4 tokens" and r.input_tokens == 7 and r.output_tokens == 4
    assert not r.remote and not r.simulated and r.family == "qwen"
    msgs = proc.seen
    assert msgs[0]["role"] == "system" and msgs[1]["content"][0]["type"] == "image"
    assert "JSON" in msgs[1]["content"][-1]["text"]
    m.unload()
    assert m._model is None


def test_hf_local_load_failure_is_actionable_not_silent(tmp_path, img):
    m = HFLocalVLM(str(tmp_path / "missing-model"), device="cpu", cache_dir=str(tmp_path))
    with pytest.raises(VLMUnavailable, match="Could not load local model"):
        m.generate([img], "q")


def test_blip_vlm_is_caption_only(img):
    class Cap:
        name = "blip-x"

        def caption(self, image):
            from src.caption_generator import CaptionResult
            return CaptionResult("a dog", "blip-x", 5.0)
    b = BlipVLM(Cap())
    assert b.generate([img], "anything").text == "a dog" and b.capabilities == frozenset({"caption"})
    with pytest.raises(UnsupportedTask):
        b.generate([img], "list objects", json_mode=True)


def test_bbox_geometry():
    a, b = BBox(0, 0, 10, 10), BBox(5, 5, 15, 15)
    assert a.iou(b) == pytest.approx(25 / 175) and a.intersection_over_self(b) == pytest.approx(0.25)
    assert a.expand(0.5, 12, 12) == BBox(0, 0, 12, 12)
    n = BBox.from_norm(100, 200, 500, 800, 640, 480, scale=1000)
    assert n.to_list() == [64.0, 96.0, 320.0, 384.0]
