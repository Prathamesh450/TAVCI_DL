"""Residency/monitoring logic with a FAKE memory backend (no GPU needed). Real-GPU behaviour is only tested on the user's laptop."""
import pytest

from src.gpu_memory import (CudaOOM, InsufficientMemory, MemoryBackend, MemoryMonitor, MemoryPolicy, ResidencyManager, estimate_vram_gb,
                            estimate_streaming_load_peak_ram_gb,
                            params_from_id, GB)


class FakeBackend(MemoryBackend):
    name = "fake"

    def __init__(self, total_gb=8.0):
        self._total = total_gb
        self.used = 0.0
        self.peak = 0.0
        self.emptied = 0

    def has_cuda(self): return True
    def device_name(self): return "Fake RTX 4060 Laptop"
    def total(self): return int(self._total * GB)
    def free(self): return int((self._total - self.used) * GB)
    def allocated(self): return int(self.used * GB)
    def reserved(self): return int(self.used * GB)
    def peak_allocated(self): return int(self.peak * GB)
    def peak_reserved(self): return int(self.peak * GB)
    def reset_peak(self): self.peak = self.used
    def empty_cache(self): self.emptied += 1
    def add(self, g): self.used += g; self.peak = max(self.peak, self.used)


class FakeModel:
    def __init__(self, name, gb, backend, device_hint="cuda"):
        self.name, self.gb, self.b, self.device_hint = name, gb, backend, device_hint
        self.loaded = False
        self.unloads = 0

    def estimate_vram_gb(self): return self.gb
    def load(self): self.loaded = True; self.b.add(self.gb)
    def unload(self):
        if self.loaded:
            self.b.used -= self.gb
            self.loaded = False
        self.unloads += 1


def mgr(total=8.0, **kw):
    b = FakeBackend(total)
    return ResidencyManager(MemoryPolicy(**kw), MemoryMonitor(b)), b


def test_estimates():
    assert params_from_id("Qwen/Qwen2.5-VL-3B-Instruct") == 3.0 and params_from_id("llava-hf/llava-1.5-7b-hf") == 7.0
    assert params_from_id("HuggingFaceTB/SmolVLM-Instruct") is None
    assert estimate_vram_gb(3.0, "bf16") == pytest.approx(3 * 1.15 * 2 + 1.0)
    assert estimate_vram_gb(3.0, "bf16", "4bit") < estimate_vram_gb(3.0, "bf16", None) / 2
    assert estimate_vram_gb(None) is None
    # Token embedding tensors dominate the per-tensor loading working set for Qwen.
    assert estimate_streaming_load_peak_ram_gb("Qwen/Qwen2.5-VL-7B-Instruct") == pytest.approx(1.526, abs=0.01)
    assert estimate_streaming_load_peak_ram_gb("Qwen/Qwen2.5-VL-3B-Instruct") == pytest.approx(0.868, abs=0.01)
    assert estimate_streaming_load_peak_ram_gb("HuggingFaceTB/SmolVLM-Instruct") == pytest.approx(0.282, abs=0.01)
    assert estimate_streaming_load_peak_ram_gb("unknown/model") is None


def test_3b_bf16_does_not_fit_8gb_but_4bit_does_and_failure_happens_before_loading():
    m, b = mgr(8.0)
    big = FakeModel("qwen3b-bf16", estimate_vram_gb(3.0, "bf16"), b)            # ~7.9 GB
    with pytest.raises(InsufficientMemory) as e:
        m.ensure("gen", big)
    assert "quantization" in str(e.value) and not big.loaded                       # refused without loading anything
    small = FakeModel("qwen3b-4bit", estimate_vram_gb(3.0, "bf16", "4bit"), b)    # ~3 GB
    assert m.ensure("gen", small) == "cuda"


def test_sequential_residency_evicts_lru_and_releases_memory():
    m, b = mgr(8.0)
    gen, ver, det = FakeModel("gen", 3.0, b), FakeModel("ver", 3.0, b), FakeModel("owl", 2.0, b)
    for name, mod in (("gen", gen), ("ver", ver), ("owl", det)):
        m.ensure(name, mod)
        mod.load()
        assert len(m.resident) == 1 and m.resident_names() == [name]       # only one large model at a time
    assert gen.unloads == 1 and ver.unloads == 1 and not gen.loaded and not ver.loaded
    assert b.used == pytest.approx(2.0) and b.emptied >= 2
    assert [e["event"] for e in m.events].count("unload") == 2


def test_small_models_coreside_with_a_large_one():
    m, b = mgr(8.0)
    gen, clip = FakeModel("gen", 3.0, b), FakeModel("clip", 0.6, b)
    m.ensure("gen", gen); gen.load()
    m.ensure("clip", clip); clip.load()
    assert set(m.resident_names()) == {"gen", "clip"} and gen.loaded and clip.loaded


def test_max_resident_two_still_respects_budget():
    m, b = mgr(8.0, max_resident_large=2)
    a, c = FakeModel("a", 3.0, b), FakeModel("c", 3.0, b)
    m.ensure("a", a); a.load(); m.ensure("c", c); c.load()
    assert set(m.resident_names()) == {"a", "c"}                    # 6 GB <= 7 GB budget
    d = FakeModel("d", 3.0, b)
    m.ensure("d", d)
    assert "d" in m.resident_names() and len([n for n in m.resident_names()]) == 2


def test_ensure_is_idempotent_and_touches_lru_order():
    m, b = mgr(8.0, max_resident_large=2)
    a, c = FakeModel("a", 2.0, b), FakeModel("c", 2.0, b)
    m.ensure("a", a); m.ensure("c", c); m.ensure("a", a)
    assert m.resident_names() == ["c", "a"]
    assert sum(e["event"] == "admit" for e in m.events) == 2


def test_cpu_fallback_is_off_by_default_and_logged_when_allowed(monkeypatch):
    # This is a fake-backend policy test; simulate enough host RAM so its result
    # does not depend on the CI/container's currently available memory.
    import src.gpu_memory as gpu_memory
    monkeypatch.setattr(gpu_memory, "process_ram_bytes", lambda: (0, 8 * GB))
    m, b = mgr(4.0)
    big = FakeModel("big", 6.0, b)
    with pytest.raises(InsufficientMemory) as e:
        m.ensure("big", big)
    assert "CPU fallback is disabled" in str(e.value)
    m2, b2 = mgr(4.0, cpu_fallback="allow", ram_reserve_gb=1.0)
    big2 = FakeModel("big", 0.5 + 3.0, b2)           # does not fit 3 GB budget (4 - 1 reserve) -> CPU if RAM allows
    dev = m2.ensure("big", big2)
    assert dev == "cpu" and any(e["event"] == "cpu_fallback" for e in m2.events)


def test_oom_is_cleaned_up_and_reported():
    m, b = mgr(8.0)
    gen = FakeModel("gen", 3.0, b)
    gen.load()

    def boom():
        raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
    with pytest.raises(CudaOOM) as e:
        m.run("gen", gen, boom)
    assert "unloaded" in str(e.value) and "gen" not in m.resident_names() and not gen.loaded
    assert any(x["event"] == "oom" for x in m.events)


def test_non_oom_errors_propagate_unchanged_and_policy_errors_are_not_masked():
    m, b = mgr(8.0)
    gen = FakeModel("gen", 3.0, b)
    with pytest.raises(ValueError):
        m.run("gen", gen, lambda: (_ for _ in ()).throw(ValueError("bad input")))
    assert "gen" in m.resident_names()


def test_unknown_estimate_is_logged_not_guessed():
    m, b = mgr(8.0)

    class NoEst:
        device_hint = "cuda"
        def unload(self): pass
    m.ensure("x", NoEst())
    assert any(e["event"] == "estimate_unknown" for e in m.events)


def test_monitor_tracks_before_after_and_peak():
    b = FakeBackend(8.0)
    mon = MemoryMonitor(b)
    with mon.track("load") as t:
        b.add(3.0)
        b.add(1.0)
        b.used -= 1.0
    assert t["before"]["vram_allocated_gb"] == 0.0 and t["after"]["vram_allocated_gb"] == 3.0
    assert t["peak_vram_allocated_gb"] == 4.0 and t["seconds"] >= 0
    rep = mon.report()
    assert rep["device"] == "Fake RTX 4060 Laptop" and rep["total_vram_gb"] == 8.0


def test_monitor_aggregates_cuda_peaks_across_sequential_calls():
    b = FakeBackend(8.0)
    mon = MemoryMonitor(b)
    mon.reset_operation()
    with mon.track("generator"):
        b.add(4.0)
    b.used = 0.0
    with mon.track("clip"):
        b.add(2.0)
    rep = mon.report()
    assert rep["peak_vram_allocated_gb_operation"] == pytest.approx(4.0)
    assert rep["peak_vram_reserved_gb_operation"] >= 4.0


def test_policy_from_env_and_validation():
    p = MemoryPolicy.from_env({"EAIC_VRAM_RESERVE_GB": "1.5", "EAIC_MAX_RESIDENT": "2", "EAIC_CPU_FALLBACK": "allow", "EAIC_VRAM_BUDGET_GB": "6", "EAIC_RAM_RESERVE_GB": "2.75"})
    assert (p.vram_reserve_gb, p.max_resident_large, p.cpu_fallback, p.vram_budget_gb) == (1.5, 2, "allow", 6.0)
    assert p.ram_reserve_gb == 2.75
    with pytest.raises(ValueError):
        MemoryPolicy(cpu_fallback="maybe").validate()
    m, _ = mgr(8.0, vram_budget_gb=5.0)
    assert m.budget_gb == 5.0
