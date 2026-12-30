# TAVCI Phase 31 supervised benchmark

This milestone trains and evaluates the Claim Reliability Network (CRN) on two independently labelled tasks while preserving their different annotation units. RePOPE supplies corrected object-existence questions. M-HalDetect supplies human-labelled response spans. Neither result is presented as a general caption-factuality score.

## Main findings

- RePOPE caption-complete evaluation: 2,201 questions from 229 image families; test has 303 questions from 32 families and 224 incorrect claims. Full-evidence logistic regression reached AP 0.9927; full CRN reached 0.9926. The paired family-bootstrap AP difference (CRN minus logistic) was -0.000087, 95% CI [-0.000471, 0.000290].
- M-HalDetect: 5,307 usable binary spans from 250 image families; test has 839 spans from 40 families and 265 inaccurate spans. Original-image logistic regression reached AP 0.4883 (95% family CI 0.3914?0.6158); full CRN reached 0.4862 (0.3775?0.6285). A CRN without claim-category inputs reached AP 0.4892 (0.3806?0.6365), but its paired family-bootstrap difference from logistic regression was +0.004612 (95% CI -0.021329 to 0.036501) and its accuracy/F1 were lower. This is not evidence of robust CRN superiority.
- RePOPE transformation features did not produce measurable gains. CRN full minus CRN without transformation stability was AP +0.000004, 95% CI [-0.000793, 0.000718]. M-HalDetect had no transformed-caption features; the missing indicator is set for every row.
- Full CRN did not beat logistic regression. The no-category CRN has a marginally higher M-HalDetect AP point estimate but its paired uncertainty includes zero and its accuracy/F1 remain lower. Logistic regression remains the strongest measured non-neural baseline; no new checkpoint is integrated.
- Official FaithScore inference and a fair shared-subset comparison were unavailable.

## Frozen datasets

| Dataset task | Families | Usable examples | Positive/incorrect examples | Split families train / validation / calibration / test |
|---|---:|---:|---:|---|
| RePOPE object existence | 229 | 2,201 | 886 incorrect | 136 / 37 / 24 / 32 |
| M-HalDetect response spans | 250 | 5,307 | 1,666 inaccurate | 150 / 40 / 20 / 40 |

The RePOPE subset was formed from complete, label-blind five-view caption caches within the original frozen 500-family split. It is exploratory and not a random sample of all 500 families. RePOPE rows were also used in Phase 29 with another split. M-HalDetect examples are source-train rows reassigned by image family because the partial local Hugging Face mirror did not contain source validation images. The selected M-HalDetect families are disjoint from all RePOPE families.

A HalCap-labelled subset on the OMRON SINIC X AlignBench card was also reviewed as a possible HalDec candidate. Its dataset license and exact identity with HalDec are unresolved, so it was not acquired or used. Full provenance, licensing, image acquisition, overlap checks and label semantics are in

## Reproducible pipeline

The original-image M-Hal feature run is resumable and caches per image. RePOPE transformed captions are generated with the fixed local SmolVLM revision and deterministic decode settings. Benchmark labels are excluded during feature generation and are attached afterward.

```powershell
.venv/Scripts/python.exe research/TAVCI_Deep_Learning/phase31_benchmark_supervised/scripts/extract_mhal_segment_features.py `
  --manifest research/TAVCI_Deep_Learning/phase31_benchmark_supervised/data/frozen_mhal_embedded_manifest.jsonl `
  --output-dir research/TAVCI_Deep_Learning/phase31_benchmark_supervised/features/mhal_embedded `
  --resume

.venv/Scripts/python.exe research/TAVCI_Deep_Learning/phase31_benchmark_supervised/scripts/train_evaluate_repope.py `
  --manifest research/TAVCI_Deep_Learning/phase31_benchmark_supervised/features/mhal_embedded/mhal_segment_features.jsonl `
  --output-dir research/TAVCI_Deep_Learning/phase31_benchmark_supervised/results/mhal_model_comparison `
  --dataset-name "M-HalDetect span classification" `
  --label-source mhal_benchmark_human_span_annotation `
  --device auto
```

For RePOPE, use `data/repope_caption_features.jsonl`, an output directory under `results/repope_model_comparison`, `--dataset-name "RePOPE object-existence"`, and `--label-source repope_corrected_ground_truth`. The script compares the same eligible rows and frozen splits across the hand-weighted TAVCI proxy, random, instability-only, CLIP-only, detector-only, combined-evidence heuristic, logistic regression, shallow network, full CRN, CRN input ablations (transformation stability, claim categories, CLIP and OWLv2), original-image CRN, and residual CRN. It uses train-only fitting, validation early stopping and threshold selection, separate calibration fitting, one held-out test evaluation, and image-family bootstrap intervals including paired model differences.

The M-Hal feature cache used `google/owlv2-base-patch16-ensemble` and `openai/clip-vit-base-patch32` on the NVIDIA GeForce RTX 4060 Laptop GPU. The RePOPE report records the revisions, caption policy, and actual CUDA device. Checkpoints, metrics, training curves and confusion matrices are in the two model-comparison result directories.

## Scope and use

M-HalDetect remains a span-level evaluation, with `ANALYSIS` and `UNSURE` preserved in manifests and excluded from binary fitting. Its per-category breakdown uses the pre-label ClaimExtractor category and is not a dataset-provided hallucination taxonomy. RePOPE measures yes/no object existence. Both tasks show that the learned CRN does not beat logistic regression.

There is no end-to-end caption reconstruction claim.

The source and annotation identities do not imply that researcher CS24B1046 produced benchmark labels. M-HalDetect annotation data are CC BY-NC 4.0; source image terms still apply. The archive excludes extracted COCO images and the FaithScore annotation sample because its separate redistribution license is not explicit in the repository.
