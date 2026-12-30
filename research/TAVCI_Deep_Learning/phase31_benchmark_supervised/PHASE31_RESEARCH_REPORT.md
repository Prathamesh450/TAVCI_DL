# TAVCI Phase 31 supervised benchmark and CRN evaluation

Research owner: CS24B1046  
Prepared: 28 December 2026

## Abstract

Phase 30 did not provide enough independently labelled hallucinations for a reliable Claim Reliability Network (CRN): only five primary claims were labelled incorrect, with one in the training split. Phase 31 acquired and audited public annotations and trained/evaluated the CRN on two separate visual-grounding tasks. The selected M-HalDetect subset has 5,307 usable human-labelled response spans across 250 image families. The RePOPE subset has 2,201 corrected object-existence questions across 229 image families. These annotations are not pooled because response spans, atomic facts, and yes/no object-existence questions are different units.

On the RePOPE held-out subset, full-evidence logistic regression achieved average precision (AP) 0.99266; full CRN achieved 0.99256. The paired image-family bootstrap difference was -0.000087 AP (95% CI [-0.000471, 0.000290]). On M-HalDetect, logistic regression achieved AP 0.48831 and full CRN achieved 0.48621, with paired difference -0.000505 (95% CI [-0.026713, 0.033464]). Removing claim-category inputs produced a slightly higher M-HalDetect AP point estimate (0.48922); its paired difference from logistic regression was +0.004612 (95% CI [-0.021329, 0.036501]) and its accuracy/F1 remained lower. No neural advantage is established. RePOPE ablations found no measurable benefit from transformation-aware caption features. M-HalDetect contained no transformed-caption features, so it cannot answer that question.

The app was not changed. The benchmark tasks do not support an atomic-caption reconstruction comparison, and the official FaithScore execution could not run with the available dependencies and model/API resources. These are bounded benchmark results, not evidence of general caption reliability or deployable reconstruction quality.

## Phase 30 audit

The Phase 30 integrity report contains 220 annotation records: 200 primary claims and 20 repeated records. Of the primary claims, 148 were labelled correct, five incorrect, 30 not assessable, and 17 uncertain. This left 153 determinate primary examples. The grouped split had only one incorrect claim in training, one in validation, two in calibration, and one in test across 48 image families. The Phase 30 CRN checkpoints remain research-ineligible and were not used as independent ground truth. Phase 30 AI-assisted annotation remains distinct from benchmark-provided labels. Full audit details are in [PHASE30_AUDIT.md](PHASE30_AUDIT.md).

## Dataset acquisition and annotation units

| Source | Acquired data | Label unit and mapping | Licensing and use |
|---|---|---|---|
| RePOPE | Official corrected label files; 4,779 deduplicated questions over 500 COCO 2014 image families. | Yes/no object existence; correct = 0, incorrect = 1. Not a broad caption or relation label. | Label repository reports MIT; COCO image terms remain applicable. Same public rows were explored in Phase 29. |
| M-HalDetect | Official annotation repository (commit `6ef75f547c81a65dbb4883624a4bc34321c43b9c`), plus selected image bytes from the partial official HF Parquet mirror. | Human response spans: ACCURATE = 0, INACCURATE = 1. ANALYSIS and UNSURE remain in data but are excluded from binary evaluation. Not mapped to atomic facts. | Annotation license is CC BY-NC 4.0; image terms derive from COCO. The selected 250 images were verified, but the full mirror download stopped when DNS access failed. |
| FaithScore | Official code repository (commit `52179e5cfd3721b017132c5d90c1a639c5627480`) and its 180 annotation records over 30 image IDs. | Stage 2 provides atomic facts: 1 = hallucinated, 0 = supported. Separate from both tasks above. | Code is MIT. The annotation file has no separate row-level license statement; it is excluded from the review archive pending license clarity. |
| HalDec-Bench / HalCap candidate | Official [HalDec project page](https://dahlian00.github.io/HalDec-Bench-Page/) and paper, plus the OMRON SINIC X [AlignBench dataset card](https://huggingface.co/datasets/omron-sinicx/AlignBench), which exposes a halcap subset of about 102k segment records. | HalDec describes human-labelled caption segments with eight hallucination types. The AlignBench schema includes caption, annotation, error type/words and image provenance fields. It is potentially compatible as a separate segment task, but the exact HalDec/HalCap release identity and annotation mapping were not verified. | The halcap rows have no stated dataset license on the card; the HalDec page's website license does not establish dataset or image redistribution terms. No rows or images were acquired or used. |

The complete provenance and license analysis is in [DATASET_PROVENANCE_AND_LICENSING.md](DATASET_PROVENANCE_AND_LICENSING.md). The researcher ID identifies project ownership; it does not claim authorship of benchmark labels.

## Frozen data and split integrity

| Task | Train | Validation | Calibration | Test | Total usable | Test positive class |
|---|---:|---:|---:|---:|---:|---:|
| RePOPE object existence | 1,315 / 136 families | 357 / 37 | 226 / 24 | 303 / 32 | 2,201 | 224 incorrect |
| M-HalDetect spans | 3,256 / 150 families | 800 / 40 | 412 / 20 | 839 / 40 | 5,307 | 265 inaccurate |

RePOPE started from a frozen split of 300/75/50/75 families and SHA-256 `a97db2bdbb00e62738e47d02dc01235b5190a963b5aa4cca5906b8e37010dc13`. The five-view caption cache was slow; it was intentionally stopped after 229 image families had all five captions. The eligible subset retained the original split assignments (136/37/24/32 families) and was selected only by complete label-free caption availability. Since these were the first families reached by the sorted image manifest, the subset is not a random draw. The results are exploratory and need replication on all 500 families.

M-HalDetect used 250 image families with 150/40/20/40 train/validation/calibration/test assignments. Its frozen manifest SHA-256 is `37e0e5cad93b807598d95797e26e18eb5c41893737e615bd8a477fbe4d136033`. There are 7,060 total annotated spans in this subset; 5,307 are ACCURATE or INACCURATE. The remaining 1,753 ANALYSIS/UNSURE spans are preserved and excluded from binary fitting. The selected families are disjoint from the 500 RePOPE families. All selected M-Hal examples are from the source train partition because source validation image shards were not present in the incomplete local HF mirror.

Image-family disjointness was checked before training. The RePOPE test manifest was frozen before fitting. The same RePOPE benchmark rows had been examined in Phase 29 with a different split, so its held-out Phase 31 set is not project-level unseen data. The held-out class distributions are natural and were not oversampled.

## Label-free visual features

The RePOPE feature set contains original-image OWLv2 detector scores, CLIP image-text similarity, claim-type and missing-evidence features, and indicators describing whether a question's object phrase appears in captions generated from five image views: original, denoised, sharpened, brightness/contrast adjusted, and gamma adjusted. The caption generator was fixed to HuggingFaceTB/SmolVLM-Instruct revision `bb436dc36521da6d8cf80a8fdeb12e6b2e323f81`, using deterministic greedy decoding and one fixed prompt. It produced 1,147 cached captions for 229 complete image families. Benchmark labels were not used in generation or feature construction. Caption absence is not treated as evidence that an object is absent.

M-HalDetect features use original-image OWLv2 and CLIP only. Claim subjects and feature categories are extracted from each annotated span before labels are attached. All M-Hal transform features are marked missing, not treated as observed agreement. Models were `google/owlv2-base-patch16-ensemble` revision `cfd3195ba4ea9592eec887ded089f4c08eff231d` and `openai/clip-vit-base-patch32` revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` on an NVIDIA GeForce RTX 4060 Laptop GPU. Per-image feature caches support resuming the 250-image extraction.

Feature-generation provenance and hashes are recorded in `results/caption_feature_report.json` and `features/mhal_embedded/feature_report.json`. Label-leakage checks passed for both feature sets.

## Models and training procedure

All comparisons use the same eligible examples and fixed family splits within their own task. The methods are:

1. TAVCI hand-weighted priority proxy based on available task features.
2. Deterministic seeded random prioritization.
3. Transformation-instability-only, CLIP-only, and detector-only scoring.
4. Combined visual-evidence heuristic.
5. Logistic regression on original-image features and on all eligible features.
6. Shallow neural network.
7. Full CRN, original-image-only CRN, CRN without transformation stability, CRN without claim-category features, CRN without CLIP, CRN without OWLv2, and a residual CRN over the combined-evidence heuristic.
8. Majority-class baseline.

Learned models use standardized training features. Logistic regression uses class-weighted fitting. Neural models use AdamW, class-weighted binary cross-entropy, gradient clipping, dropout and early stopping against validation weighted BCE. Thresholds are selected on validation. Model probability calibration is fit on the separate calibration split. The test split is evaluated once after selection. Fixed heuristic scores are mapped to probabilities using a scalar logistic calibrator fit only on calibration rows. Training and evaluation ran on CUDA. The full CRN uses 40 input features, hidden layers of 64 and 32 units with ReLU, BatchNorm and dropout 0.20, then one output logit. Residual CRN adds the combined visual heuristic as a logit offset.

## RePOPE results

Test has 303 questions from 32 families, with 79 correct and 224 incorrect questions. AP uncertainty intervals use 600 image-family bootstrap resamples. Complete metrics for all 17 methods, including ROC-AUC, accuracy, precision, recall, F1, Brier, ECE, confusion counts, and verification-budget recalls, are in `results/repope_model_comparison/comparison.json` and `.csv`.

| Method | AP (95% family CI) | Accuracy | ROC-AUC | Precision | Recall | F1 | Recall at 10% review budget |
|---|---:|---:|---:|---:|---:|---:|
| Logistic regression, full | 0.9927 (0.9874–0.9972) | 0.9175 | 0.9793 | 0.9198 | 0.9732 | 0.9458 | 0.1384 |
| Full CRN | 0.9926 (0.9873–0.9969) | 0.9175 | 0.9789 | 0.9198 | 0.9732 | 0.9458 | 0.1384 |
| CRN, no claim-category input | 0.9926 (0.9873?0.9969) | 0.9175 | 0.9789 | 0.9198 | 0.9732 | 0.9458 | 0.1384 |
| Shallow neural network | 0.9925 (0.9871–0.9970) | 0.9208 | 0.9790 | 0.9237 | 0.9732 | 0.9478 | 0.1384 |
| CRN, original image only | 0.9924 (0.9873–0.9971) | 0.9043 | 0.9781 | 0.9046 | 0.9732 | 0.9376 | 0.1384 |
| CRN, no transformation stability | 0.9925 (0.9873–0.9973) | 0.9043 | 0.9788 | 0.9012 | 0.9777 | 0.9379 | 0.1384 |
| OWLv2 detector only | 0.9814 (0.9666–0.9946) | 0.9043 | 0.9581 | 0.9114 | 0.9643 | 0.9371 | 0.1384 |
| TAVCI hand-weighted proxy | 0.9623 (0.9470–0.9779) | 0.8944 | 0.9321 | 0.9898 | 0.8661 | 0.9238 | 0.1384 |
| CLIP only | 0.8958 (0.8633–0.9313) | 0.7954 | 0.7771 | 0.7893 | 0.9866 | 0.8770 | 0.1339 |
| Combined evidence heuristic | 0.7827 (0.7371–0.8476) | 0.8581 | 0.7347 | 0.8606 | 0.9643 | 0.9095 | 0.0536 |
| Random prioritization | 0.7643 (0.7145–0.8192) | 0.7360 | 0.5550 | 0.7400 | 0.9911 | 0.8473 | 0.0982 |
| Majority class | 0.7393 (0.7129–0.7677) | 0.7393 | 0.5000 | 0.7393 | 1.0000 | 0.8501 | 0.1027 |

Full logistic regression is the strongest measured baseline. Full CRN minus logistic regression had AP difference -0.000087 (paired family-bootstrap 95% CI [-0.000471, 0.000290]) and recall-at-10% difference 0.0000. No neural advantage is demonstrated. The high AP must be read alongside the natural test prevalence (224/303 incorrect) and modest recall at the 10% review budget; it does not represent caption-level factuality.

## M-HalDetect results

The test set has 839 spans from 40 families: 574 accurate and 265 inaccurate. Full metrics for all 17 methods are in `results/mhal_model_comparison/comparison.json` and `.csv`.

| Method | AP (95% family CI) | Accuracy | ROC-AUC | Precision | Recall | F1 | Recall at 10% review budget |
|---|---:|---:|---:|---:|---:|---:|
| Logistic regression, original image | 0.4883 (0.3914–0.6158) | 0.6734 | 0.7191 | 0.4888 | 0.7396 | 0.5886 | 0.1547 |
| Logistic regression, all features | 0.4883 (0.3914–0.6158) | 0.6734 | 0.7191 | 0.4888 | 0.7396 | 0.5886 | 0.1547 |
| Residual CRN | 0.4879 (0.3790–0.6308) | 0.6257 | 0.7038 | 0.4412 | 0.6943 | 0.5396 | 0.1774 |
| CRN, original image only | 0.4876 (0.3766–0.6336) | 0.6317 | 0.7046 | 0.4469 | 0.6981 | 0.5449 | 0.1660 |
| Shallow neural network | 0.4868 (0.3826–0.6295) | 0.6222 | 0.7110 | 0.4422 | 0.7509 | 0.5566 | 0.1698 |
| Full CRN | 0.4862 (0.3775–0.6285) | 0.6126 | 0.7053 | 0.4315 | 0.7132 | 0.5377 | 0.1698 |
| CRN, no claim-category input | 0.4892 (0.3806?0.6365) | 0.6246 | 0.7147 | 0.4405 | 0.6981 | 0.5401 | 0.1660 |
| CLIP only | 0.4760 (0.4144–0.5742) | 0.6496 | 0.7108 | 0.4651 | 0.7283 | 0.5676 | 0.1623 |
| CRN without OWLv2 | 0.4689 (0.4063–0.5569) | 0.6484 | 0.7044 | 0.4639 | 0.7283 | 0.5668 | 0.1623 |
| Combined evidence heuristic | 0.4400 (0.3472–0.5507) | 0.5805 | 0.6095 | 0.3788 | 0.5132 | 0.4359 | 0.1660 |
| OWLv2 detector only | 0.4083 (0.3298–0.5105) | 0.5876 | 0.5959 | 0.3846 | 0.5094 | 0.4383 | 0.1698 |
| TAVCI hand-weighted proxy | 0.3658 (0.3016–0.4502) | 0.3159 | 0.5762 | 0.3159 | 1.0000 | 0.4801 | 0.1698 |
| Transformation instability only | 0.3159 (0.2681–0.3648) | 0.3159 | 0.5000 | 0.3159 | 1.0000 | 0.4801 | 0.1057 |
| Majority class | 0.3159 (0.2681–0.3648) | 0.6841 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.1057 |
| Random prioritization | 0.3128 (0.2738–0.3584) | 0.3218 | 0.4855 | 0.3109 | 0.9434 | 0.4677 | 0.0981 |

Logistic regression is the strongest non-neural baseline and has higher accuracy (0.6734) and F1 (0.5886) than the full CRN (0.6126 and 0.5377). Full CRN minus full logistic regression had a paired family-bootstrap mean AP difference of -0.000505, 95% CI [-0.026713, 0.033464]. The no-category CRN has the highest neural AP point estimate, but its paired difference from logistic regression is +0.004612, 95% CI [-0.021329, 0.036501], and it still has lower accuracy and F1. These intervals do not establish superiority. Since all transformation fields were missing in this dataset, the model is an original-evidence span classifier, not a transformation-aware result.

The optional M-Hal category table is parser-derived, not benchmark-provided. The held-out object category has 807 segments (256 inaccurate); action has 23 (7 inaccurate), other has 5 (2 inaccurate), and attribute has 4 with no inaccurate examples. Small category groups and parser coverage prevent claims about category-level generalization. `per_category` records all available metric values and missing AP where no positive example occurs.

## Ablations and interpretation

| Ablation | RePOPE AP | Difference from full CRN | M-HalDetect AP | Difference from full CRN |
|---|---:|---:|---:|---:|
| Full CRN | 0.99256 | — | 0.48621 | — |
| CRN without claim-category features | 0.99256 | 0.00000 | 0.48922 | +0.00301 |
| CRN without transformation stability | 0.99253 | -0.000025 | 0.48621 | 0.000000 |
| CRN original image only | 0.99238 | -0.000175 | 0.48760 | +0.001385 |
| CRN without CLIP | 0.98487 | -0.007681 | 0.41150 | -0.074709 |
| CRN without OWLv2 | 0.94661 | -0.045945 | 0.46892 | -0.017288 |
| Full logistic regression | 0.99266 | +0.000105 | 0.48831 | +0.002098 |

RePOPE paired family resampling found full CRN versus no transformation stability: mean AP difference +0.000004, 95% CI [-0.000793, 0.000718]. Full CRN versus original-image-only: +0.000173, 95% CI [-0.000650, 0.000903]. Logistic full versus original-image-only: +0.000179, 95% CI [-0.000635, 0.000840]. These intervals span zero. Transformation-aware features did not show a measurable gain. RePOPE claim-category inputs are constant object-existence labels, so their ablation is exactly unchanged. On M-HalDetect, the observed no-category versus full-CRN AP difference is +0.00301; the paired bootstrap mean for full minus no-category was -0.005117, 95% CI [-0.023992, 0.013576]. The no-category CRN versus logistic paired mean was +0.004612, 95% CI [-0.021329, 0.036501]. Both intervals span zero. Removing CLIP or OWLv2 reduced AP on both task-specific runs, with the larger drop on RePOPE from removing OWLv2.

## FaithScore and caption reconstruction

The official FaithScore README requires a fact-extraction stage that calls OpenAI unless local LLaMA 2 is supplied, and an OFA/ModelScope or LLaVA visual-entailment path. This environment has no OpenAI API key, no `modelscope` package, and no local LLaMA 2 or LLaVA weights. The official implementation was inspected; an official runtime score was not produced. The annotation sample has 180 answers on 30 COCO IDs, but only one ID overlaps the RePOPE source (506483), which did not enter the caption-complete subset. There is no useful shared eligible image-caption subset for a head-to-head. No cross-dataset or annotation-derived score is presented as official FaithScore.

No end-to-end caption reconstruction comparison was run. RePOPE labels questions, not caption facts. M-HalDetect annotates spans in generated responses but does not give the same atomic facts, TAVCI-generated captions, and equal-budget original-image verification outputs required to compare baseline, existing TAVCI, CRN-assisted TAVCI, and E/F/G conditions. No claim is made that the classifier improves captions. The original-image check must remain mandatory, and CRN confidence or transformation agreement alone must never admit an atomic claim into a caption.

## Application status

No Phase 31 checkpoint was added to experimental deep-learning mode because neither task shows CRN superiority over its strongest logistic baseline and the labels do not match the app's general caption-claim reconstruction task. The Standard Analyse workflow remains unchanged. DA-CNN stays experimental and disabled by default. The M-Hal CRN and RePOPE CRN checkpoints are research artifacts only.

## Software tests, compute and checkpoint inventory

The full application regression command `python -m pytest -q` completed with **1,164 passed, 6 skipped, 0 failed** in 295.38 seconds. The project `.venv` did not contain pytest, so the installed Python 3.11 interpreter with pytest 9.2.0 ran the suite. Phase 31 research scripts were also byte-compiled, the full training/evaluation pipelines ran, hashes and image-family split integrity were checked, and the archived code paths preserve feature-label separation. These software tests are distinct from the scientific metrics above.

Models and feature generation used CUDA on the NVIDIA GeForce RTX 4060 Laptop GPU. Logistic regression has 27 original-image or 41 full-feature parameters. Full CRN has 4,929 parameters; its saved model state includes a scaler and configuration. The saved full CRN measured about 0.0023 ms per claim on RePOPE and 0.00068 ms per span on M-HalDetect in the held-out batch. These are batch-prediction measurements from the current host, not end-to-end application latency. Each task result directory contains eight neural checkpoints, training histories, a baseline chart, loss curves and confusion matrix charts. The JSON inventory reports parameter count, checkpoint bytes and inference time.

## Reproducibility and limitations

Reproduction commands and data hashes are recorded in [README.md](README.md), split reports, feature reports and the comparison JSON/CSV files. M-Hal image extraction and visual features are resumable from per-image caches. The archive intentionally omits COCO image bytes, model weights, full raw third-party checkouts, and the FaithScore annotation sample with unresolved redistribution terms. Re-extraction therefore requires licensed source images and the recorded model revisions.

The conclusions are limited by the non-random 229-family RePOPE caption-complete subset, prior project use of RePOPE, and M-Hal's source-train-only selected families. M-Hal per-category strata are sparse and parser-derived. FaithScore could not be executed. The HalDec page and a potentially related HalCap subset were reviewed, but dataset licensing and identity could not be verified, so no rows were acquired and overlap remains unchecked. No independent atomic-caption reconstruction result, caption-completeness measure, or application latency is available. The results support continued research, not deployment of the CRN as a general caption verifier.

## Figure and result files

- Architecture, feature ablation, and M-Hal parser-category figures: `results/figures/`.
- RePOPE comparison, training curves and confusion matrices: `results/repope_model_comparison/`.
- M-Hal comparison, training curves and confusion matrices: `results/mhal_model_comparison/`.
- Feature-generation report and model revisions: `results/caption_feature_report.json`, `features/mhal_embedded/feature_report.json`.
- Frozen split reports and manifests: `results/frozen_split_report.json`, `results/mhal_embedded_split_report.json`, and `data/`.
- Prior milestone audit: [PHASE30_AUDIT.md](PHASE30_AUDIT.md).
