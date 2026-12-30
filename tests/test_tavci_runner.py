import csv
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest
from PIL import Image

from scripts.run_tavci_conditions import (_check_resume, _condition_config, _model_provenance,
    _enforce_image_limit, _preflight, _ram_policy, _run_hash, read_image_manifest, run_conditions)
from src.stubs import ScriptedVLM
from src.toolbox import Toolbox
from src.usage import UsageTracker


def test_condition_matrix_keeps_common_budget_and_separates_ablation_flags():
    cfg = {"base_call_budget": 4, "tavci_extra_call_budget": 8,
           "enhancement_extra_call_budget": 6, "targeted_claim_limit": 2, "transformations": ["gamma"]}
    rows = {c: _condition_config(c, cfg) for c in "ABCDE"}
    assert {row["base_call_budget"] for row in rows.values()} == {4}
    assert rows["A"]["verify_claims"] is False
    assert rows["B"]["enhancement_candidate_policy"] == "always"
    assert rows["B"]["enhancement_extra_call_budget"] == 6
    assert rows["C"]["enable_tavci"] is False
    assert rows["D"]["enable_tavci"] is True and rows["D"]["tavci_targeted_claim_limit"] == 0
    assert rows["E"]["tavci_targeted_claim_limit"] == 2


def test_cached_distinct_family_verdict_is_not_a_completed_target_inspection():
    from scripts.run_tavci_conditions import _target_inspection_resolved
    cached = {"inspection_status": "no_new_inspection_evidence", "inspection_completed": False,
              "inspection_ran": False, "calls_used": 0, "model_free_observation_added": False,
              "verdict": {"status": "supported", "verified": True,
                          "evidence": [{"independent": True, "family": "vlm:distinct"}]}}
    assert _target_inspection_resolved(cached) is False
    assert _target_inspection_resolved({**cached, "inspection_completed": True}) is True
    assert _target_inspection_resolved({**cached, "inspection_completed": True,
        "verdict": {"status": "supported", "verified": True,
                    "evidence": [{"independent": False, "family": "vlm:qwen"}]}}) is False


def test_efg_have_identical_k_call_caps_and_explicitly_different_strategies():
    cfg = {"base_call_budget": 8, "targeted_inspection_call_budget": 4,
           "tavci_candidate_extra_call_budget": 3,
           "targeted_claim_limit": 1, "transformations": ["gamma"],
           "random_seed": 17}
    rows = {c: _condition_config(c, cfg, random_seed=91) for c in "EFG"}
    assert {row["tavci_targeted_claim_limit"] for row in rows.values()} == {1}
    assert {row["targeted_inspection_call_budget"] for row in rows.values()} == {4}
    assert {row["tavci_candidate_extra_call_budget"] for row in rows.values()} == {3}
    assert {row["tavci_selector_strategy"] for row in rows.values()} == {"tavci", "uncertainty_only", "random"}
    assert rows["G"]["tavci_random_seed"] == 91
    h = _condition_config("H", {**cfg, "all_eligible_call_budget": 40, "all_eligible_target_limit": 1000})
    assert h["targeted_inspection_call_budget"] == 40
    assert h["tavci_targeted_claim_limit"] == 1000


def test_explicit_verification_config_is_common_to_efg_and_run_hash_bound():
    from src.tavci_protocol import load_protocol_provenance
    common = {"base_call_budget": 8, "targeted_inspection_call_budget": 4,
              "tavci_candidate_extra_call_budget": 4, "targeted_claim_limit": 1,
              "transformations": ["gamma"], "random_seed": 17,
              "verification": {"enabled": True, "strategy": "cross_model",
                               "verifier_model_id": "smolvlm", "prompt_version": "p2",
                               "sequential_model_loading": True}}
    rows = {condition: _condition_config(condition, common, random_seed=17) for condition in "EFG"}
    assert all(row["verification_strategy"] == "cross_model" for row in rows.values())
    assert all(row["verification_model_id"] == "smolvlm" for row in rows.values())
    assert all(row["verification_prompt_version"] == "p2" for row in rows.values())
    assert {row["tavci_selector_strategy"] for row in rows.values()} == {"tavci", "uncertainty_only", "random"}
    image = [{"image_id": "one", "sha256": "a" * 64}]
    model = {"provider": "local", "model_id": "qwen", "family": "qwen"}
    digest = lambda cfg: _run_hash(cfg, "prompt", model, image,
                                  protocol_provenance=load_protocol_provenance())
    assert digest(common) != digest({**common, "verification": {**common["verification"],
                                                                   "strategy": "self", "verifier_model_id": None}})
    assert digest(common) != digest({**common, "verification": {**common["verification"],
                                                                   "verifier_model_id": "llava-1.5-7b"}})


def test_run_manifest_verification_provenance_records_models_strategy_prompt_and_limits():
    from scripts.run_tavci_conditions import _verification_provenance
    generator = ScriptedVLM("qwen-checkpoint", "qwen")
    generator.registry_key = "gguf-qwen2.5-vl-3b"
    generator.checkpoint_identity = {"model_id": "Qwen/Qwen2.5-VL-3B-Instruct", "revision": "rev-gen"}
    verifier = ScriptedVLM("smol-checkpoint", "smolvlm")
    verifier.registry_key = "smolvlm"
    verifier.checkpoint_identity = {"model_id": "HuggingFaceTB/SmolVLM-Instruct", "revision": "rev-ver"}
    toolbox = Toolbox(generator=generator, verifier=verifier, usage=UsageTracker())
    toolbox._tavci_provider_status = {"verification": {
        "status": "cached_local_only", "resolved_snapshot_revision": "resolved-smol-snapshot",
        "hardware_preflight": {"can_load": True, "available_ram_gib": 6.0},
        "runtime_preflight": {"minimum_available_ram_gib": 4.0,
                               "minimum_free_vram_gib": 2.0}}}
    provenance = _verification_provenance({"verification": {
        "enabled": True, "strategy": "cross_model", "verifier_model_id": "smolvlm",
        "prompt_version": "original-atomic-claim-verification-v2.0.0",
        "sequential_model_loading": True}}, toolbox)
    assert provenance["strategy"] == "cross_model"
    assert provenance["generation_checkpoint"]["revision"] == "rev-gen"
    assert provenance["verifier_checkpoint"]["revision"] == "rev-ver"
    assert provenance["resolved_snapshot_revision"] == "resolved-smol-snapshot"
    assert provenance["prompt_sha256"]
    assert provenance["selection_independent"] is True
    assert provenance["model_predictions_are_human_labels"] is False
    assert provenance["resource_preflight"]["status"] == "cached_local_only"
    assert provenance["resource_preflight"]["runtime_preflight"]["minimum_available_ram_gib"] == 4.0
    assert provenance["resource_preflight"]["runtime_preflight"]["minimum_free_vram_gib"] == 2.0


def test_resource_preflight_refuses_missing_or_insufficient_measurements():
    with pytest.raises(RuntimeError, match="RAM"):
        _preflight({"host_ram_available_gib": None, "gpu_available": False},
                   {"minimum_available_ram_gib": 4, "minimum_free_vram_gib": 2})
    with pytest.raises(RuntimeError, match="CUDA"):
        _preflight({"host_ram_available_gib": 10, "gpu_available": False},
                   {"require_cuda": True, "minimum_free_vram_gib": 0})


def test_ram_policy_preserves_three_gib_reserve_and_adds_provisional_headroom():
    policy = _ram_policy({"windows_ram_reserve_gib": 3, "inference_operating_headroom_gib": 1,
                          "minimum_available_ram_gib": 4})
    assert policy["windows_reserve_gib"] == 3
    assert policy["effective_threshold_gib"] == 4
    assert "provisional" in policy["headroom_status"]
    # Misconfiguration cannot lower execution below the configured reserve + headroom.
    assert _ram_policy({"windows_ram_reserve_gib": 1, "inference_operating_headroom_gib": 1,
                        "minimum_available_ram_gib": 1})["effective_threshold_gib"] == 4
    assert _ram_policy({"windows_ram_reserve_gib": 1, "inference_operating_headroom_gib": 0,
                        "minimum_available_ram_gib": 0})["effective_threshold_gib"] == 3


def test_example_pilot_is_one_image_and_uses_low_memory_budget():
    config = json.loads((Path(__file__).resolve().parents[1] / "configs" / "tavci_ablation.example.json").read_text())
    assert config["max_images_per_run"] == 1
    assert (config["base_call_budget"], config["enhancement_extra_call_budget"],
            config["tavci_extra_call_budget"], config["targeted_claim_limit"]) == (8, 4, 4, 1)
    assert config["targeted_inspection_call_budget"] == 4
    assert config["tavci_candidate_extra_call_budget"] == 4
    assert (config["windows_ram_reserve_gib"], config["inference_operating_headroom_gib"],
            config["minimum_available_ram_gib"]) == (3.0, 1.0, 4.0)
    assert config["minimum_free_vram_gib"] > 0
    assert (config["gpu_layers"], config["mmproj_offload"], config["parallel"], config["context_size"]) == (99, True, 1, 2048)


def test_single_image_pilot_rejects_multi_image_manifest_without_truncating():
    with pytest.raises(ValueError, match="at most 1 image"):
        _enforce_image_limit([{"image_id": "a"}, {"image_id": "b"}], {"max_images_per_run": 1})
    _enforce_image_limit([{"image_id": "a"}], {"max_images_per_run": 1})


def test_preflight_refuses_insufficient_vram_even_when_host_ram_is_sufficient():
    with pytest.raises(RuntimeError, match="below 4.00 GiB.*reserve 3.00 GiB"):
        _preflight({"host_ram_available_gib": 1.94, "gpu_available": True, "gpu_vram_free_gib": 8},
                   {"minimum_available_ram_gib": 4, "minimum_free_vram_gib": 2,
                    "windows_ram_reserve_gib": 3, "inference_operating_headroom_gib": 1})
    with pytest.raises(RuntimeError, match="free GPU VRAM"):
        _preflight({"host_ram_available_gib": 8, "gpu_available": True, "gpu_vram_free_gib": 1.9},
                   {"minimum_available_ram_gib": 4, "minimum_free_vram_gib": 2})
    with pytest.raises(RuntimeError, match="free GPU VRAM"):
        _preflight({"host_ram_available_gib": 8, "gpu_available": True, "gpu_vram_free_gib": 1.99},
                   {"minimum_available_ram_gib": 4, "minimum_free_vram_gib": 0})
    _preflight({"host_ram_available_gib": 4, "gpu_available": True, "gpu_vram_free_gib": 2},
               {"minimum_available_ram_gib": 4, "minimum_free_vram_gib": 2})


def test_missing_image_manifest_explains_expected_jsonl_format(tmp_path):
    with pytest.raises(FileNotFoundError, match="Create a UTF-8 JSONL file"):
        read_image_manifest(tmp_path / "images.jsonl")


def test_scripted_pipeline_runs_all_conditions_and_json_csv_occurrences_reconcile(tmp_path):
    image_path = tmp_path / "scene.png"
    Image.new("RGB", (48, 32), (120, 50, 40)).save(image_path)
    records = [{"image_id": "scene", "path": image_path, "sha256": "f" * 64}]
    cfg = {"base_call_budget": 4, "tavci_extra_call_budget": 8,
           "enhancement_extra_call_budget": 8, "targeted_claim_limit": 1,
           "transformations": ["gamma"], "model_provenance": {}}
    tb = Toolbox(generator=ScriptedVLM("scripted-qwen", "qwen", default="A red car is parked on a road."),
                 usage=UsageTracker())
    tb.verifier = tb.generator
    result = run_conditions(records, cfg, tmp_path / "run", tb, run_hash="fixture-run")
    assert result["completed"] == 7 and result["failed"] == 0
    rows = [json.loads(line) for line in (tmp_path / "run" / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {row["condition"] for row in rows} == set("ABCDEFG")
    manifest = json.loads((tmp_path / "run" / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["run_uuid"]
    assert {row["run_uuid"] for row in rows} == {manifest["run_uuid"]}
    assert manifest["selector"]["strategies_by_condition"]["E"] == "tavci"
    assert manifest["selector"]["strategies_by_condition"]["F"] == "uncertainty_only"
    assert manifest["selector"]["strategies_by_condition"]["G"] == "random"
    assert manifest["implementation_versions"]["claim_parser"] == "shallow-grammar-v8-visual-candidate"
    assert manifest["implementation_versions"]["target_inspection_policy"] == "original-claim-inspection-v1"
    assert manifest["target_inspection_prompt_sha256"]
    from src.tavci_protocol import PROVENANCE_FIELDS, load_protocol_provenance
    protocol = load_protocol_provenance()
    assert all(manifest["annotation_protocol_provenance"][key] == protocol[key] for key in PROVENANCE_FIELDS)
    assert all(all(row[key] == protocol[key] for key in PROVENANCE_FIELDS) for row in rows)
    changed_protocol = {**protocol, "annotation_protocol_sha256": "0" * 64}
    with pytest.raises(ValueError, match="protocol or template provenance changed"):
        run_conditions(records, cfg, tmp_path / "run", tb, run_hash="fixture-run", resume=True,
                       protocol_provenance=changed_protocol)
    condition_b = next(row for row in rows if row["condition"] == "B")
    assert {"denoised", "sharpened", "brightness_contrast", "gamma"} <= set(condition_b["raw_captions"])
    assert condition_b["metrics"]["calls_beyond_base_budget"] <= cfg["enhancement_extra_call_budget"]
    for row in rows:
        assert row["metrics"]["model_calls"] == sum(row["metrics"]["calls_by_stage_for_condition"].values())
        assert row["metrics"]["targeted_inspections"] == sum(
            bool(target.get("inspection_ran")) for target in row["targeted_inspection_choices"])
        assert row["metrics"]["targeted_inspection_calls"] <= cfg["tavci_extra_call_budget"]
        assert row["metrics"]["regions_inspected"] == row["usage"]["regions_inspected"]
        assert row["resource"]["per_process_gpu_memory_gb"] is None
        assert row["resource"]["python_torch_cuda_memory_is_server_memory"] is False
        assert row["simulated"] is True
        assert "target_selection" in row
        assert "selected_claims" in row["target_selection"]
        # Targets are a separate audit output; final caption decisions remain candidate claims.
        assert all("inspection_status" not in claim for claim in row["final_claim_decisions"])
        assert "original" in row["transformation_provenance"]
        for view in row["raw_captions"]:
            assert view in row["transformation_provenance"]
    predictions = [json.loads(line) for line in (tmp_path / "run" / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all(all(row[key] == protocol[key] for key in PROVENANCE_FIELDS) for row in predictions)
    assert {row["condition"] for row in predictions} == set("ABCDEFG")
    assert all("target_selection" in row for row in predictions)
    efg = [row for row in predictions if row["condition"] in {"E", "F", "G"}]
    assert len({row["target_selection"]["original_evidence_context_sha256"] for row in efg}) == 1
    assert all(row["target_selection"]["efg_paired_pool_valid"] for row in efg)
    assert {row["target_selection"]["maximum_targeted_call_budget"] for row in efg} == {8}
    assert {row["target_selection"]["base_call_budget"] for row in efg} == {4}
    assert {row["target_selection"]["tavci_candidate_extra_call_budget"] for row in efg} == {0}
    assert all(row["target_selection"]["inspection_accounting"]["actual_targeted_calls"] <=
               row["target_selection"]["maximum_targeted_call_budget"] for row in efg)
    csv_rows = list(csv.DictReader((tmp_path / "run" / "claim_occurrences.csv").open(encoding="utf-8-sig", newline="")))
    json_ids = {item["occurrence_id"] for row in rows for item in row["claim_occurrences"]}
    assert json_ids == {row["occurrence_id"] for row in csv_rows}
    assert _check_resume(tmp_path / "run", "fixture-run", True)
    with pytest.raises(ValueError, match="incompatible"):
        _check_resume(tmp_path / "run", "different-run", True)


def test_run_hash_includes_selector_weights_strategy_and_seed():
    base = {"selector_weights": {"cross_view_conflict": 5}, "selector_strategy": "tavci", "random_seed": 17}
    image = [{"image_id": "one", "sha256": "a" * 64}]
    model = {"provider": "local", "model_id": "qwen", "family": "qwen"}
    digest = lambda cfg: _run_hash(cfg, "prompt", model, image)
    assert digest(base) != digest({**base, "selector_weights": {"cross_view_conflict": 4}})
    assert digest(base) != digest({**base, "selector_strategy": "uncertainty_only"})
    assert digest(base) != digest({**base, "random_seed": 18})
    assert digest({**base, "targeted_inspection_call_budget": 4}) != digest(
        {**base, "targeted_inspection_call_budget": 5})
    assert digest({**base, "tavci_candidate_extra_call_budget": 3}) != digest(
        {**base, "tavci_candidate_extra_call_budget": 4})
    from src.tavci_protocol import load_protocol_provenance
    protocol=load_protocol_provenance()
    changed={**protocol,"annotation_protocol_sha256":"0"*64}
    assert _run_hash(base,"prompt",model,image,protocol_provenance=protocol) != _run_hash(
        base,"prompt",model,image,protocol_provenance=changed)


def test_run_hash_binds_runtime_identity_but_not_volatile_memory_sample():
    from src.runtime_provenance import collect_runtime_provenance
    base={"selector_weights":{"cross_view_conflict":5},"selector_strategy":"tavci","random_seed":17}
    image=[{"image_id":"one","sha256":"a"*64}]; model={"provider":"local","model_id":"qwen","family":"qwen"}
    backend={"provider":"llama.cpp-local","model_id":"qwen3b","remote":False,"simulated":False,
        "backend_process":{"launch_profile":{"alias":"tavci-qwen2.5-vl-3b","port":8091,
            "context_size":2048,"parallel":1,"gpu_layers_requested":99,"mmproj_offload_requested":True}}}
    first=collect_runtime_provenance(backend_description=backend,
        resource_snapshot={"host_ram_available_gib":4.1,"gpu_vram_free_gib":6.2})
    lower_memory=collect_runtime_provenance(backend_description=backend,
        resource_snapshot={"host_ram_available_gib":3.2,"gpu_vram_free_gib":5.1})
    assert _run_hash(base,"prompt",model,image,runtime_provenance=first)==_run_hash(
        base,"prompt",model,image,runtime_provenance=lower_memory)
    different_gpu={**first,"gpu_identity_when_available":{"status":"available","devices":[
        {"name":"different GPU","driver_version":"1.0","compute_capability":"9.0"}]}}
    assert _run_hash(base,"prompt",model,image,runtime_provenance=first)!=_run_hash(
        base,"prompt",model,image,runtime_provenance=different_gpu)


def test_stable_claim_id_tracks_assertion_not_surface_or_view():
    from scripts.run_tavci_conditions import _stable_claim_id
    assertion = "attribute|car|color|red"
    assert _stable_claim_id({"assertion_key": assertion, "text": "A red car", "view": "original"}) == \
           _stable_claim_id({"assertion_key": assertion, "text": "The car is red", "view": "gamma"})
    assert _stable_claim_id({"assertion_key": assertion}) != _stable_claim_id({"assertion_key": "attribute|car|color|blue"})


def test_local_evidence_configuration_defaults_to_explicit_ranking_only_and_no_cloud(monkeypatch):
    import scripts.run_tavci_conditions as runner
    scripted = ScriptedVLM("scripted-qwen", "qwen", default="A visible object.")
    monkeypatch.setattr(runner, "build_toolbox", lambda cfg: (Toolbox(generator=scripted, usage=UsageTracker()),
        type("R", (), {"roles": [], "to_dict": lambda self: {}})()))
    tb, _ = runner._build_local_toolbox({"gguf_dir": "models/gguf", "port": 8091})
    assert tb.verifier is scripted
    assert "ranking-only" in " ".join(tb.notes)
    assert not tb._tavci_provider_status["owlv2"]["status"] == "cached_local_only"
    assert os.environ["HF_HUB_OFFLINE"] == "1" and os.environ["TRANSFORMERS_OFFLINE"] == "1"


def test_required_local_evidence_refuses_uncached_models_without_download(monkeypatch):
    import huggingface_hub
    import scripts.run_tavci_conditions as runner
    scripted = ScriptedVLM("scripted-qwen", "qwen", default="A visible object.")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **kwargs: (_ for _ in ()).throw(
        FileNotFoundError("not cached")))
    monkeypatch.setattr(runner, "build_toolbox", lambda cfg: (Toolbox(generator=scripted, usage=UsageTracker()),
        type("R", (), {"roles": [], "to_dict": lambda self: {}})()))
    config = {"evidence_provider_policy": "require_local_evidence",
              "evidence_provider_configuration": {"owlv2": {"enabled": True, "device": "cpu"}}}
    with pytest.raises(RuntimeError, match="required but none"):
        runner._build_local_toolbox(config)


def test_local_ocr_requires_nonempty_existing_model_directories(tmp_path, monkeypatch):
    import scripts.run_tavci_conditions as runner
    empty_det, empty_rec = tmp_path / "det", tmp_path / "rec"
    empty_det.mkdir(); empty_rec.mkdir()
    config = {"evidence_provider_policy": "require_local_evidence",
              "evidence_provider_configuration": {"ocr": {"enabled": True,
                  "local_model_dirs": {"det_model_dir": str(empty_det), "rec_model_dir": str(empty_rec)}}}}
    with pytest.raises(RuntimeError, match="required but none"):
        runner._build_local_toolbox(config)


def test_local_registry_attachment_reuses_same_model_for_nonindependent_probes(monkeypatch):
    import scripts.run_tavci_conditions as runner

    scripted = ScriptedVLM("scripted-qwen", "qwen", default="A visible object.")
    captured = {}

    def fake_build(cfg):
        captured["cfg"] = cfg
        return Toolbox(generator=scripted, usage=UsageTracker()), type("R", (), {"roles": [], "to_dict": lambda self: {}})()

    monkeypatch.setattr(runner, "build_toolbox", fake_build)
    config = {"gguf_dir": "models/gguf", "port": 8091, "context_size": 2048,
              "gpu_layers": 99, "mmproj_offload": True, "parallel": 1}
    toolbox, _ = runner._build_local_toolbox(config)
    assert toolbox.verifier is toolbox.generator
    options = captured["cfg"].models["gguf-qwen2.5-vl-3b"].options
    assert options["attach_existing_server"] is True
    assert options["port"] == 8091 and options["context_size"] == 2048
    assert options["gpu_layers"] == 99 and options["mmproj_offload"] is True and options["parallel"] == 1
    assert "server.start(" not in Path(runner.__file__).read_text(encoding="utf-8")


def test_server_launch_settings_are_in_provenance_and_run_hash(tmp_path):
    from src.llama_cpp_backend import GGUF_PROFILES
    profile = GGUF_PROFILES["qwen2.5-vl-3b"]
    for filename in (profile.model_file, profile.mmproj_file):
        (tmp_path / filename).write_bytes(b"GGUF" + b"x" * 32)
    base = {"gguf_dir": str(tmp_path), "port": 8091, "context_size": 2048,
            "gpu_layers": 99, "mmproj_offload": True, "parallel": 1,
            "minimum_available_ram_gib": 4, "windows_ram_reserve_gib": 3,
            "inference_operating_headroom_gib": 1}
    provenance = _model_provenance(base)
    settings = provenance["requested_server_settings"]
    assert settings == {"host": "127.0.0.1", "port": 8091, "context_size": 2048,
        "gpu_layers": 99, "mmproj_offload": True, "parallel": 1,
        "alias": "tavci-qwen2.5-vl-3b", "effective_settings_verified": False}
    image = [{"image_id": "one", "sha256": "a" * 64}]
    model = {"provider": "llama.cpp-local", "model_id": profile.original_model_id, "family": profile.family}
    first = {**base, "model_provenance": provenance}
    second = {**first, "gpu_layers": 20}
    assert _run_hash(first, "same prompt", model, image) != _run_hash(second, "same prompt", model, image)


def test_launcher_script_constructs_explicit_loopback_no_download_server_command():
    root = Path(__file__).resolve().parents[1]
    script = (root / "scripts" / "start_qwen3b_gguf.ps1").read_text(encoding="utf-8")
    helper = (root / "scripts" / "tavci_llama_runtime_helpers.ps1").read_text(encoding="utf-8")
    implementation = script + "\n" + helper
    for token in ("'127.0.0.1'", "'--port'", "'--model'", "'--mmproj'",
                  "'--n-gpu-layers'", "'--parallel'", "'--alias'",
                  "'--mmproj-offload'", "'--no-mmproj-offload'",
                  "'tavci-qwen2.5-vl-3b'", 'nvidia-smi', 'Start-Process', 'GGUF',
                  'EAIC_LLAMA_SERVER', 'EAIC_GGUF_DIR'):
        assert token in implementation
    assert "download" not in implementation.lower()


def test_cuda_runtime_gate_rejects_legacy_sidecar_and_never_infers_placement_from_requests(tmp_path):
    import json
    from scripts.run_tavci_conditions import _validate_cuda_server_runtime

    class FakeGenerator:
        provider = "llama.cpp-local"
        remote = False
        def describe(self):
            return {"provider": self.provider, "backend_process": {
                "runtime_attestation": {"gpu_layers_requested": 99,
                                         "mmproj_offload_requested": True,
                                         "dlls_loaded": ["ggml-cuda.dll", "cublas64_13.dll"],
                                         "gpu_process_visible": True,
                                         "vram_decreased": True}}}
        def available(self):
            return True, ""

    with pytest.raises(RuntimeError, match="current 127.0.0.1 listener"):
        _validate_cuda_server_runtime({"gpu_available": True, "host_ram_available_gib": 8,
            "gpu_vram_free_gib": 7}, {"require_cuda": True}, FakeGenerator())


@pytest.mark.parametrize("placement", [
    "load_model: multimodal projector allocated on CUDA0",
    "load_model: multimodal projector allocation successful on GPU0",
    "load_model: mmproj offloaded to GPU",
    "load_model: projector placement confirmed on CUDA0",
    "load_model: multimodal projector allocation unavailable",
    "load_model: no GPU allocation for multimodal projector",
    "load_model: multimodal projector placement not confirmed on GPU",
    "load_model: could not allocate multimodal projector on GPU",
    "load_model: multimodal projector allocation not attempted on GPU",
    "load_model: multimodal projector allocation failed on CUDA0",
    "load_model: multimodal projector allocated on CPU",
    "load_model: multimodal projector allocated on CUDA0; allocation failed",
])
def test_projector_textual_placement_is_rejected_without_build_matched_evidence(tmp_path, placement):
    from scripts.run_tavci_conditions import _validate_projector_gpu_placement

    projector = tmp_path / "mmproj.gguf"
    section = f"load_model: loading multimodal projector '{projector}'\n{placement}"
    with pytest.raises(RuntimeError, match="no verified projector GPU-placement"):
        _validate_projector_gpu_placement(section, str(projector))


def test_cuda_runtime_gate_refuses_missing_attestation_or_pytorch_cuda(tmp_path):
    from scripts.run_tavci_conditions import _validate_cuda_server_runtime
    executable = tmp_path / "server.exe"
    model = tmp_path / "model.gguf"
    projector = tmp_path / "mmproj.gguf"
    executable.write_bytes(b"mock executable")
    model.write_bytes(b"GGUF mock model")
    projector.write_bytes(b"GGUF mock projector")
    command = [str(executable), "--host", "127.0.0.1", "--port", "8091",
               "--model", str(model), "--mmproj", str(projector),
               "--ctx-size", "2048", "--n-gpu-layers", "99", "--parallel", "1",
               "--alias", "tavci-qwen2.5-vl-3b", "--mmproj-offload"]
    class FakeGenerator:
        provider = "llama.cpp-local"; remote = False
        def describe(self):
            return {"provider": self.provider, "current_listener": {"listening": True, "pid": 42,
                "host": "127.0.0.1", "port": 8091, "executable_path": str(executable),
                "process_create_time_epoch": 1700000000.0, "cmdline": command},
                "backend_process": {"running": True, "pid": 42,
                "executable_path": str(executable), "launch_profile": {
                    "host": "127.0.0.1", "port": 8091, "alias": "tavci-qwen2.5-vl-3b",
                    "context_size": 2048, "gpu_layers_requested": 99,
                    "mmproj_offload_requested": True, "parallel": 1,
                    "model_path": str(model), "projector_path": str(projector)}}}
        def available(self): return True, ""
    with pytest.raises(RuntimeError, match="PyTorch CUDA"):
        _validate_cuda_server_runtime({"gpu_available": False}, {"require_cuda": True}, FakeGenerator())
    with pytest.raises(RuntimeError, match="sidecar"):
        _validate_cuda_server_runtime({"gpu_available": True, "host_ram_available_gib": 8.0,
            "gpu_vram_free_gib": 7.0}, {
            "require_cuda": True, "port": 8091, "context_size": 2048,
            "gpu_layers": 99, "mmproj_offload": True, "parallel": 1,
            "llama_cpp_expected_alias": "tavci-qwen2.5-vl-3b"}, FakeGenerator())


def test_cuda_gate_does_not_accept_stale_last_inference_pid_without_current_listener():
    from scripts.run_tavci_conditions import _validate_cuda_server_runtime
    class StaleGenerator:
        provider = "llama.cpp-local"; remote = False
        def describe(self):
            return {"provider": self.provider, "backend_process": {"running": True, "pid": 4242,
                "pid_note": "PID retained from last inference", "executable_path": "llama-server.exe",
                "last_inference_process": {"pid": 4242}}}
        def available(self): return True, ""
    with pytest.raises(RuntimeError, match="current 127.0.0.1 listener"):
        _validate_cuda_server_runtime({"gpu_available": True, "host_ram_available_gib": 8.0,
            "gpu_vram_free_gib": 7.0}, {"require_cuda": True}, StaleGenerator())
