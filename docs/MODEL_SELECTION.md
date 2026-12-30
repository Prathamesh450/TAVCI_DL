# Model selection, licences, cost and hardware

> **Current app policy:** inference is local-only. Hosted-provider catalogue and cost notes retained below are historical research context, not active setup options. The local registry rejects hosted model specifications.

Last checked: **2026-11-03**. Facts below are tagged **[verified]** (read from the cited page on that date), **[vendor-reported]**
(a number the model's own card/page reports; not reproduced here) or **[NOT VERIFIED]** (written from general knowledge or an
estimate; check before relying on it). The build sandbox could download **no model weights** (huggingface.co refused the
shell), so *nothing here was benchmarked by this project*. Model pages were read through a separate web-fetch tool.

> No claim is made anywhere in this repository that the system is better than any hosted or open model. The comparison harness
> (`scripts/compare_vision_models.py`) exists so that such a claim could be *tested*; it has not been run on real models.

## 1. Design decision: why a verification system rather than "a better captioner"

BLIP (the original project's captioner) is a 2022-era caption-only model: it cannot follow instructions, read text reliably, answer
questions, or return structured output. Modern instruction-following VLMs can. The research contribution of this upgrade is not to
out-describe them but to make *any* generator's output **auditable**: split into claims, check each claim against evidence
that does not come from the model that wrote it, and state only what survives. That is model-independent, so the choice of
generator below is a configuration, not an architectural commitment.

## 2. Roles and the model chosen for each

| Role | Purpose | Default (catalogue key) | Alternatives |
|---|---|---|---|
| generator | first-pass description | `qwen2.5-vl-3b` (local) or a hosted model you configure | `qwen2.5-vl-7b`, `qwen3-vl-8b`, `llava-1.5-7b`, any OpenAI-compatible server |
| verifier | independent blind probes | a model of a **different family** from the generator | e.g. generator Qwen, verifier LLaVA; or hosted-vs-local |
| grounder | boxes for objects | `owlv2` | `grounding-dino-tiny`, `florence2-large`, VLM-box grounding |
| ocr | text evidence independent of the VLM | `paddleocr` (optional) | VLM transcription by an independent family |
| clip | relative image-text alignment (weak evidence) | `clip-b32` | - |
| baseline | the original project | `blip-base` | - |

Defaults are chosen for *feasibility on modest hardware* and *licence clarity*, not because they were found to be best: no
selection experiment could be run.

## 3. Catalogue facts

| Model | Licence | Source & status |
|---|---|---|
| Qwen/Qwen2.5-VL-7B-Instruct | Apache-2.0 | [verified] model card, 2026-11-03. Card benchmarks [vendor-reported]: DocVQA 95.7, ChartQA 87.3, TextVQA 84.9, OCRBench 864, MMMU 58.6. Card says older transformers need a source install (`KeyError: 'qwen2_5_vl'`). |
| Qwen/Qwen2.5-VL-3B-Instruct | **not stated on the card page** | [verified] absence of a licence statement. Read the repo's LICENSE before commercial use. Card benchmarks [vendor-reported]: DocVQA 93.9, TextVQA 79.3, MMMU 53.1. |
| Qwen/Qwen3-VL-8B-Instruct | Apache-2.0 | [verified] exists (~9B listed). Compatibility with `HFLocalVLM` **[NOT VERIFIED]**: not loaded here. |
| llava-hf/llava-1.5-7b-hf | Llama 2 Community License | [verified] card metadata `llama2`; card gives no commercial-use summary. |
| google/owlv2-base-patch16-ensemble | Apache-2.0 | [verified]. Card: research-intended, web-data bias, no hosted inference. |
| IDEA-Research/grounding-dino-tiny | Apache-2.0 | [verified]. Text queries must be lowercase and end with a period; our wrapper has **not** been run against it. |
| microsoft/Florence-2-large | MIT | [verified]. Every card snippet needs `trust_remote_code=True` (hence opt-in only). ~0.77B params. Our `Florence2Grounder` is **untested against real weights**. |
| Salesforce BLIP, OpenAI CLIP ViT-B/32 | - | [NOT VERIFIED] this session (used by turn-1 code; not re-checked). |
| PaddleOCR | - | [NOT VERIFIED] licence. Install is `pip install paddleocr` after the PaddlePaddle framework (page read 2026-11-03); the 3.x output fields were not confirmed (the page was truncated), so `PaddleOCREngine` is untested here. |
| Hosted Anthropic models | provider terms | [verified] IDs and prices on https://platform.claude.com/docs/en/models/overview, 2026-11-03 (below). |

Parameter counts shown on hub pages (e.g. "8B" for the 7B Qwen) include the vision tower; treat them as approximate.

### Hosted models (USD per million tokens, as listed 2026-11-03)

| API ID | input | output | image input |
|---|---|---|---|
| `claude-fable-5-1` | 10 | 50 (page text omitted the `$`) | yes |
| `claude-opus-5-5` | 4 | 20 | yes |
| `claude-sonnet-5-5` | 2 | 10 | yes |
| `claude-haiku-5-5` | from 0.10 | from 0.50 | yes |

Image cost, per the vision docs: tokens ≈ width × height / 750 for images that do not need resizing; images are down-scaled above
1568 px on the long edge / ~1.15 MP (so `EAIC_REMOTE_MAX_SIDE` defaults to 1568, which loses nothing and saves latency). The
Hosted-provider adapters are retained only as legacy research code and are not reachable through the active local-only
registry or UI. They have not been validated against live APIs in this project.

## 4. Hardware (estimates, **[NOT VERIFIED]**: nothing was measured here)

| Setup | Rough need |
|---|---|
| Baseline BLIP | CPU is workable (seconds per image) |
| 3B local VLM | ~8-12 GB VRAM bf16, or CPU (slow) |
| 7-9B local VLM | ~16-20 GB VRAM bf16, ~6-10 GB with 4-bit (`EAIC_LOCAL_QUANT=4bit`, needs CUDA + bitsandbytes) |
| Detector (OWLv2-base) | a few GB; CPU is slow |
| Hosted | no GPU; network + API key + consent |

`scripts/compare_vision_models.py` records the *actual* hardware, latency, calls, tokens and cost of every run
(`results/<run>/summary.json`); use those instead of these estimates.

## 5. Benchmarks

Vendor-reported numbers above are the only benchmark figures in this repository, and they are **not** results of this project.
The harness supports: object hallucination (CHAIR-style, COCO-80 vocabulary), object recall, ANLS, relaxed accuracy, CER/WER,
multiple-choice accuracy, selective accuracy, bootstrap CIs, paired bootstrap, latency/cost/hardware, blinded human evaluation
with Cohen's kappa and Krippendorff's alpha (checked against the `krippendorff` package to 1e-15). SPICE and BERTScore are
reported as *not run* with the reason. `scripts/export_public_subset.py` builds an annotated manifest from a public dataset
on a machine that can reach it; no public benchmark was downloaded in the sandbox.

## 6. What the user must configure to run for real

| Goal | Do this |
|---|---|
| Original BLIP baseline | internet (or a populated `HF_HOME`) once, to download the weights |
| Local VLM | install torch + a recent transformers; `export EAIC_MODE=local EAIC_LOCAL_MODEL=qwen2.5-vl-3b`; weights download on first use |
| Independent verifier | `export EAIC_VERIFIER_MODEL=llava-1.5-7b` (different family from the generator) |
| Qwen2.5-VL-3B GGUF | Select `gguf-qwen2.5-vl-3b` in the local UI, provision model/projector files explicitly, then use the manual `scripts/start_qwen3b_gguf.ps1` launcher |
| Local OpenAI-compatible server | Use a loopback URL in a local model configuration; external/hosted model specs are rejected by the active registry |
| Budgets | `EAIC_MAX_CALLS`, `EAIC_MAX_COST_USD`, or the sidebar |

The active application is local-only. Historical hosted-provider adapter notes elsewhere in this document describe legacy research code and are not setup instructions for the current app.

## 7. Licences of this project's dependencies and data

Flickr8k is distributed for research under its own terms (not re-checked); respect them. Model licences are in the table above; the
Llama 2 Community License and the missing Qwen2.5-VL-3B licence statement are the two that need your attention before commercial use.

## 8. Selection for the RTX 4060 Laptop (8 GB VRAM, 16 GB RAM) - added 2026-11-13

Everything in this section is an **estimate or a vendor/hub fact, not a measurement on your machine.** The first real numbers will come from `scripts/smoke_test_local.py` and are recorded in `docs/BENCHMARK_RESULTS.md`.

| Candidate | Download | Est. VRAM (4-bit nf4 / bf16) | Fits 8 GB? | Licence | Role |
|---|---|---|---|---|---|
| **Qwen/Qwen2.5-VL-3B-Instruct** | 7.52 GB, 2 safetensors shards [verified 2026-11-06, hub file list] | ~3.0 GB / ~7.9 GB | 4-bit yes; bf16 **refused** (no headroom) | not stated on the card page; repo has a LICENSE file - read it | **primary** (first model to test) |
| Qwen/Qwen3-VL-4B-Instruct | ~4B params, BF16 [verified 2026-11-06, card] | ~3.7 GB / ~10 GB | 4-bit yes | Apache-2.0 [verified] | second candidate; needs a transformers release that supports `qwen3_vl`; whether the pinned 5.22.1 loads it through `HFLocalVLM` was **not tested** here (no weights) |
| Qwen/Qwen2.5-VL-7B-Instruct | ~16 GB | ~5.2 GB / ~17 GB | 4-bit probably, tight with long outputs and 16 GB RAM during load | Apache-2.0 [verified] | stretch goal after the 3B baseline |
| llava-hf/llava-1.5-7b-hf | ~14 GB | ~5.2 GB (4-bit) | 4-bit probably | Llama 2 Community | different-family *verifier* candidate (sequential, never alongside the generator) |

VRAM formula used by `src/gpu_memory.py`: `params_b x 1.15 x bytes_per_param + 1 GB`, bytes = 2 (bf16), 1.1 (8-bit), 0.58 (4-bit). It is deliberately conservative and will be replaced by measured values once real runs exist.

**Why 3B + 4-bit first.** It is the only configuration of the catalogue that has a comfortable margin on 8 GB *and* a known-good integration path in the installed transformers (`Qwen2_5_VLForConditionalGeneration`, verified by loading a tiny random-weight model of the same architecture - this proves the loader, **not** the quality of any caption).

**Quantization caveat (known, not hidden).** 4-bit nf4 reduces quality somewhat versus bf16; how much for *this* model on *your* image types is unmeasured. The project therefore never quantizes silently or un-quantizes silently: the report records `quantization_requested` and `quantization_effective`.

**Legacy independent verification on 8 GB.** The earlier `EAIC_VERIFIER_MODEL` path calls a verifier *independent* only when it belongs to a different family; the residency manager loads the generator, unloads it, then loads the verifier. The current configurable strategy also supports self-verification and distinct same-family checkpoints, but those results are explicitly not family-independent. Current UI eligibility and behavior are documented below.


## Current application verification choices (prospective v1.3.0)

The Visual Understanding page reads generator and verifier options from `src/model_registry.py`; there is no separate UI-owned model list. Self-verification reuses the selected generator instance. Cross-model verification offers only registry entries whose local HF image/structured-claim execution path is implemented, whose complete pinned/unpinned cache snapshot is present offline, and whose runtime/resource preflight passes. The selectable registry currently includes Qwen2.5-VL-3B, Qwen2.5-VL-7B, LLaVA 1.5 7B, and SmolVLM when installed and compatible. Same-checkpoint aliases/quantizations are rejected; distinct Qwen-family checkpoints may be shown with a same-family warning. Qwen3-VL-8B is not selectable because compatibility with the local adapter has not been validated. BLIP is caption-only and cannot verify claims.

?Supported? here means the application contains an image-input/structured-target execution path; it does **not** mean pretrained inference was validated during this task. Actual selection is further gated by local weight installation, dependencies, hardware, and the unchanged memory/VRAM preflight. Model construction and registry checks use local files only. No automatic downloads, silent fallback, or cross-to-self substitution occur. Self-verification is not independent. Cross-model predictions remain fallible model outputs, not human truth or evidence of calibrated accuracy.
