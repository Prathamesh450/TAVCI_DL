# Phase 28 Research Evaluation and Readiness Report

**Project:** Transformation-Aware Visual Claim Intelligence (TAVCI)  
**Assessment date:** 2026-12-27  
**Scope:** real-image acquisition, DA-CNN training/evaluation, checkpoint-independent CRN preparation, and the remaining prerequisites for claim-level research.

## Executive assessment

Phase 28 now has a real 250-image source subset, 3,250 reproducible DA-CNN samples, fixed-model enhancement measurements, two CUDA training runs, held-out baselines, updated Colab workflows, and corrected preprocessing/API compatibility checks. The measured-benefit DA-CNN passes the repository's data and split eligibility checks, but it underperforms simple baselines on the small held-out subset. It is retained for research review and **is not integrated into the application**.

The CRN feature schema, checkpoint-independent Standard TAVCI collector, blinded review UI, batch preparation, adjudication, and dataset scripts are implemented. The local collector could not pass the existing model resource-readiness check, so this phase collected **zero** TAVCI claims and features. No human labels, CRN training, AMBER/POPE score, FaithScore result, or new E/F/G comparison is claimed. The original Standard TAVCI path and historical E/F/G results remain unchanged.

## Data acquisition and split

The source subset is Open Images V4 validation plus Open Images Localized Narratives validation captions. The official V4 page lists the 41,620-image validation set and its box annotations. Open Images says its annotations are CC BY 4.0, images are listed as CC BY 2.0, and image rights should be checked individually. Localized Narratives annotations are CC BY 4.0. The acquisition script checked the current Flickr license field for every selected source page and records the author, source page, URL, license check time, source hash, and pixel hash. This per-page check is recorded evidence, not a warranty from the dataset publisher. [Open Images V4](https://storage.googleapis.com/openimages/web/download_v4.html), [Open Images license and annotation notes](https://github.com/openimages/dataset/blob/main/READMEV2.md), [Localized Narratives license](https://google.github.io/localized-narratives/)

| Item | Result |
|---|---:|
| Selected source images / unique Flickr families | 250 / 250 |
| Current source-page CC BY 2.0 checks | 250 |
| Positive boxes / distinct box classes | 2,238 / 183 |
| Localized Narrative captions | 250 (one per selected image) |
| Downloaded image bytes | 76,351,452 |
| Sampling tags | 46 indoor, 45 animal, 146 people, 93 outdoor, 125 complex multi-object |
| Family split | 156 train / 34 validation / 25 calibration / 35 test |

Sampling tags overlap and are caption/object-keyword heuristics. They are not exhaustive scene labels. The 20 Open Images IDs and 20 Flickr families in the frozen pilot were excluded, and downloaded SHA-256 values were checked against the full 24-image pilot manifest; there were no binary matches.

Open Images metadata's `OriginalMD5` and `OriginalSize` did not match the downloaded CVDF mirror bytes for any of the 250 records (0/250 exact MD5 and byte-size matches). The manifest stores actual byte and decoded-pixel SHA-256 values and retains the official original size and orientation metadata. Treat the mirror mismatch as a data provenance limitation when reproducing the detector score. The object metric uses only positive box classes; unannotated classes are never treated as negative truth.

Source manifest SHA-256: `db3eedb2214274bdc6ef2e1e57b31c4d6ec149ba36af59f954f666287fce24ca`. Full IDs, annotations, captions, attribution fields, checks, and hashes are in `data/phase28_openimages/dataset_manifest.jsonl`; inventory details are in `data/phase28_openimages/dataset_inventory.json`.

The degradation set contains 13 rows per source image: one clean sample and three levels each of noise, low light, blur, and low contrast. All variants share the source-family split.

| Generated split | Samples |
|---|---:|
| Train | 2,028 |
| Validation | 442 |
| Calibration | 325 |
| Test | 455 |
| **Total** | **3,250** |

## DA-CNN measurement method

Enhancement benefit is measured, not inferred from degradation labels. Frozen `google/owlv2-base-patch16-ensemble` (revision `cfd3195ba4ea9592eec887ded089f4c08eff231d`) supplies object detections at threshold 0.10. The object score is micro F1 over annotated positive classes with greedy one-to-one box matching at IoU 0.5. Frozen `openai/clip-vit-base-patch32` (revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`) supplies mean cosine similarity to the Localized Narratives reference, mapped from [-1, 1] to [0, 1]. Each operator target is:

`0.5 * (object-F1 delta + CLIP-similarity delta)`

Five views (`input`, `denoising`, `sharpening`, `brightness_contrast`, `gamma`) were measured for 500 deterministic generated samples. This produced 2,500 per-view records over 221 distinct source images. The measured subset splits into 315 train, 65 validation, 50 calibration, and 70 test rows, spanning 137/31/22/31 source families respectively. The held-out measured-benefit test set is small.

The measurement process took 1,157.67 seconds on the RTX 4060 Laptop GPU. Environment: PyTorch 2.14.1+cu126, Transformers 5.22.1. Exact model revisions, manifest hashes, method definitions, and measurement-file hash are in `results/phase28/enhancement_measurement_metadata.json`; raw measurements remain outside the compact ZIP in `data/phase28_openimages/generated/benefit_measurements.jsonl`.

These fixed-model deltas are a proxy training objective, not independent human caption-quality truth.

## DA-CNN runs and results

The DA-CNN has **228,882 parameters**. Both runs used batch size 32, seed 2801, CUDA, and grouped source-family splits.

| Run | Training data / duration | Held-out result | Eligibility |
|---|---|---|---|
| Classification + severity, incomplete benefit head | 3,250 rows; 8 epochs; 393.22 s | 455 test rows: degradation accuracy 60.4%, severity MAE 0.1942; clean-class recall 0.0 | Ineligible; no measured benefit labels |
| Measured benefit | 500 complete rows; 8 epochs; 85.05 s; best epoch 5 | 70 test rows across 31 families: degradation accuracy 55.7%, severity MAE 0.1912, benefit MAE 0.04593 over 280 operator predictions, recommendation accuracy 15.7% | Metadata eligible; not integrated because baseline results are weaker |

The broader incomplete run's baseline comparison is 40.9% accuracy for the fixed image-statistics rules and 74.1% for image statistics plus train-fit logistic regression. DA-CNN is 60.4%. Severity MAE is 0.1942 for DA-CNN versus 0.1737 for train-fit image-statistics ridge regression.

On the 70-row measured-benefit test split, the DA-CNN benefit MAE is 0.04593 and top-one recommendation accuracy including “no enhancement” is 15.7%. A constant per-operator mean learned from the training split has MAE 0.02835 and recommendation accuracy 38.6%; always selecting no enhancement has MAE 0.02701 and recommendation accuracy 7.1%. The DA-CNN predicts an enhancement for every row while 7.1% of test rows have no positive-benefit operator. These results do not support learned transformation selection yet.

`research_eligible: true` on the measured checkpoint means the checkpoint met the code's data, complete-label, and grouped-split checks. It does not certify useful performance. We therefore preserve the checkpoint for evaluation but did not load it in the application.

Metrics and plots: `results/phase28/da_incomplete_test.json`, `da_measured_test.json`, `da_baselines.json`, `da_measured_baselines.json`, `da_baselines.png`, and `da_measured_baselines.png`. Weights remain outside the ZIP under `checkpoints/phase28/`; their sizes, SHA-256 values, and eligibility are regenerated in `CHECKPOINT_INVENTORY.md`.

## CRN, human review, and external benchmarks

The CRN uses 29 pre-inspection features in `tavci-crn-features-v2` and has 4,225 parameters at the default configuration. The collector calls the shared Standard TAVCI feature builder before targeted inspection. It does not need a DA or CRN model; optional DA predictions only provide predicted degradation context and candidate views. The feature collector and UI export path are implemented.

The attempted local collection did not pass the existing resource checks: the configured local Qwen readiness check reported 2.23 GiB available host RAM against the project's 4.00 GiB minimum. The project's configured `llama-server.exe` is also absent. No checks were bypassed. This attempt produced zero claims/features, zero review batches, and zero human labels. Therefore CRN training, calibration, and held-out comparison are not run. Machine-verifier output, missing object annotations, and OWLv2/CLIP measurements were not converted to claim labels. Details are in `results/phase28/crn_collection_status.json`.

AMBER includes generative and discriminative existence/attribute/relation tasks; POPE uses binary object-existence questions. These are useful external references, but their task labels are not directly compatible with TAVCI's naturally generated claim trajectories. Neither was adapted or scored here. [AMBER](https://github.com/junyangwang0410/AMBER), [POPE](https://github.com/RUCAIBox/POPE)

FaithScore was not run because there is no validated compatible evaluation pipeline for this corpus. The project’s historical E/F/G results were preserved, but a new matched comparison needs collected TAVCI outputs and independently reviewed labels on the same held-out source families.

## Implementation and verification

- Real image acquisition, official metadata download, source-family splitting, deterministic degradation generation, integrity-checked resume, benefit measurement, label attachment, and DA evaluation are implemented.
- Standard TAVCI feature collection is checkpoint-independent; the runtime UI feature export, review batching, blinded annotation UI, adjudication, and CRN preparation/training paths are implemented.
- Both Colab notebooks now lead with Phase 28 workflows. The DA notebook covers acquisition, measurement, both DA runs, test evaluation, baselines, and checkpoint export. The CRN notebook requires externally collected feature rows and reviewed labels before it trains.
- The full project suite passed **1,162 tests with 6 skipped** in 171.42 seconds. The Phase 28 focused suite passed **5 tests**.
- `compileall` passed for the research package and changed integration files. Both notebooks parse as valid JSON; Colab execution itself was not run locally.
- The source/review ZIP passed `ZipFile.testzip()` and a separate SHA-256 recheck. It contains 71 files and excludes image bytes and model weights.

## Remaining work

1. Run Standard TAVCI collection after the existing model readiness checks pass; this needs sufficient host RAM and the configured Standard CPU server executable.
2. Create reviewer batches from those real features, obtain at least two blinded determinate reviews per claim, and adjudicate disagreements.
3. Train/evaluate CRN with grouped splits and compare it against the historical selector, instability-only, logistic, and equal-budget random baselines on the same reviewed test claims.
4. Improve DA classification and benefit recommendations against the baselines before considering application integration.
5. Run a matched E/F/G natural-image evaluation and add FaithScore only if a validated compatible implementation is available.
