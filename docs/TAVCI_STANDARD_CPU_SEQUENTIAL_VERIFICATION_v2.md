# TAVCI Standard CPU Sequential Verification v2

**Scope:** Standard Visual Understanding CPU mode only. This policy is non-research and applies to the app-owned Qwen2.5-VL-3B CPU GGUF profile and installed CPU-capable local Transformers image VLMs. Official Research CUDA runtime attestation, model placement, 2 GiB VRAM checks, approvals, the frozen dataset, E/F/G selector and research runner are unchanged.

## RAM admission

Standard CPU mode has no fixed minimum available-RAM floor. The 3 GiB Windows reserve and model-specific/combined working-set estimates are displayed as informational measurements only. They are not subtracted from available RAM and do not block Start, Analyse, or verifier selection. Fresh Windows commit and physical-memory pressure at or above 95% blocks a model call. Missing/stale pressure data is reported as unavailable and does not fabricate a measurement or become an estimate-based RAM refusal. Backend allocation failures, process exits, timeouts and malformed verifier responses remain real errors and are recorded; no retry or alternate-model fallback is performed.

## Self verification

Self verification continues to use the generation model. The model is not released between generation and selected-claim inspection. Each selected claim is inspected against the original uploaded image by the same local model. The model output remains a machine assessment, separate from human labels.

## Cross-model verification

The Standard CPU Cross-model schedule is sequential:

1. Validate the uploaded original image and complete generation, candidate-caption, claim extraction, evidence preparation, E/F/G selection and any generator-dependent writing.
2. Keep the original decoded image, claims, selector results and image/provenance identity in the active analysis transaction.
3. Release the generator. For the CPU Qwen server, require the current Streamlit session lease, exact PID/process creation identity, executable and CPU command line, healthy `127.0.0.1:8094` endpoint and expected alias. The server must have exactly the current UI and generator leases; any other lease causes refusal.
4. Release only that owned Qwen server and wait for both its process exit and port 8094 listener release. Ports 8091 and 8093 and unrelated processes are never targeted. For a local Transformers generator, unload the exact model instance and confirm it is no longer resident.
5. Take a fresh OS pressure snapshot. There is no numeric available-RAM threshold. Fresh reliable critical pressure blocks the next model call; current RAM and provisional working-set values are recorded for diagnostics.
6. Load only the explicitly selected installed, adapter-compatible verifier and inspect the selected claims against the original image. The verifier does not receive E/F/G identity, ranking, scores, transformation provenance or selection rationale.
7. Record the resolved verifier identity, execution status, lifecycle evidence and any error. Unload verifier weights after processing. A failed release/load/inference is not changed into a positive/negative verdict and never falls back to self verification or restarts Qwen.

If generator release cannot be proven, target inspections are marked `generator_release_failed`; successful generation and selector outputs are retained in the normal result. If verifier load or inference fails, the operation is recorded as a provider failure and claims remain unresolved. The Streamlit single-request lock and llama.cpp single-flight lock continue to serialize heavy operations.

## Readiness and resource reporting

The readiness panel must distinguish installation and adapter compatibility from runtime state and measured OS pressure. Low available RAM alone does not display `Insufficient RAM`. It is shown as diagnostic information with sequential execution recommended in Cross-model mode. A verifier can be listed as installed/compatible and eligible for sequential execution while currently unloaded. The Analyse button remains gated by valid image input, an owned healthy generation endpoint where applicable, verified local assets, explicit verifier selection and adapter/checkpoint compatibility.

## User-initiated live test

No live test is part of the implementation or offline test suite. For a later authorized check, start the Standard CPU Qwen server from its UI control on port 8094, select `Cross-model verification`, choose an installed compatible verifier, upload a valid image, confirm the readiness panel identifies the generator and verifier separately, then click Analyse once. The application should stop only its exact owned Qwen process after generation and selection, and the result should show the recorded sequential lifecycle. If another lease is active, Qwen ownership is ambiguous, release is incomplete or fresh critical OS pressure is detected, verifier execution is refused. Qwen is not restarted automatically; start it explicitly in the UI before a later Qwen generation run.

Automated validation uses scripted models, fake processes and AppTests only. It does not establish actual low-memory fit, a real Qwen-to-SmolVLM transition, model unload behavior under Windows, or verifier accuracy.
