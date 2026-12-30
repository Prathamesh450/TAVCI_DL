# TAVCI Phase 30: visual annotation and weak-label CRN study

**Status:** Phase 30 annotation, second-model QC, weak-label training, baseline comparison, and experimental app integration are complete. The CRN is a software experiment only. Its training labels are AI outputs and do not establish human-validated caption reliability.

Phase 30 keeps Phase 29's data and results intact. It adds separate files under `data/phase30`, `checkpoints/phase30`, and `results`, and switches the app's experimental CRN default to the Phase 30 checkpoint. The learned-module selector remains off by default.

## 1. Annotation set and provenance

The Phase 29 review file contained 200 primary natural-caption claims and 20 repeated items. Its annotation output was empty, so there were no prior human labels to preserve or use. Phase 30 wrote a separate 220-row file, `data/phase30/phase30_ai_annotations.jsonl`, linked to the original review batch by its recorded SHA-256. Annotator ID `ai_visual_annotator_phase30` is separate from owner ID `CS24B1046`.

The primary review was direct visual inspection of the original image with its claim text. The items were shuffled into 37 contact-sheet batches, and the earlier labels were not printed beside the repeated items. The same GPT visual reviewer handled the batches, so this is not a blind independent human study: context can carry across batches. The saved records contain short evidence descriptions, but the direct-review model response stream and an executable prompt transcript were not retained.

| Set | Correct | Incorrect | Uncertain | Not assessable | Total |
|---|---:|---:|---:|---:|---:|
| Primary items | 148 | 5 | 17 | 30 | 200 |
| Repeated items | 13 | 2 | 3 | 2 | 20 |
| All saved items | 161 | 7 | 20 | 32 | 220 |

Coverage is 220/220, with 200 distinct primary image-claim pairs. All 220 rows have non-empty evidence descriptions (mean 61.5 characters). Same-reviewer repeat agreement is 19/20 (0.95); interpret this only as intra-model repeat consistency. It is not human agreement, independent inter-rater agreement, or a gold-label accuracy estimate. Evidence descriptions were not independently graded for quality.

An unlabelled 30-item primary audit batch is in `data/phase30/human_audit_batch_30.jsonl`. It has no review decisions yet. A researcher can use it for a subsequent human audit without replacing the Phase 30 AI annotations.

## 2. Second-model quality check

Qwen2.5-VL-3B reviewed 64 selected records without receiving the Phase 30 labels: all 20 repeats, the 17 primary items marked uncertain by GPT, and 27 additional random primary items. The raw response file and a normalized file are both retained. Qwen supplied a specific evidence note for 63/64 records.

Across all 64 paired records, exact four-label agreement was 0.609 and Cohen's kappa was 0.265. On the 20 repeats, agreement was 0.75 and kappa was 0.482. On the 17 GPT-uncertain primaries, exact agreement was 0.294 and kappa was 0.0. This disagreement, especially on uncertain claims, argues against treating either model as ground truth. These are two-model comparisons, not human validation.

SmolVLM was also tried on the same QC set. With the refined classification prompt, it assigned `correct` to 63/64 and produced weak evidence notes. That run is retained for audit but excluded from any agreement or training claim because its output was not discriminative enough to use as a meaningful second opinion.

## 3. Weak-supervision CRN

Only determinate primary items were eligible for this experiment: correct maps to 0 and incorrect to 1. The 47 primary uncertain/not-assessable items and all 20 repeats were excluded. This leaves 153 claims: 148 labelled correct and only 5 labelled incorrect. The label source is always recorded as `ai_visual_annotator_phase30`.

The image-family-grouped split contains 48 families. A deterministic stratified assignment was needed because a plain grouped split had no incorrect examples in validation and test. The resulting split still has just one incorrect example in train, validation, and test, and two in calibration:

| Split | Rows | Image families | Correct | Incorrect |
|---|---:|---:|---:|---:|
| Train | 95 | 29 | 94 | 1 |
| Validation | 23 | 7 | 22 | 1 |
| Calibration | 15 | 5 | 13 | 2 |
| Test | 20 | 7 | 19 | 1 |

The original CRN architecture and `tavci-crn-features-v2` schema were used; Phase 30 did not add a new DA architecture or train further DA models. The best checkpoint is `checkpoints/phase30/crn_natural_caption_ai_weak/best.pt`. It is calibrated on the separate 15-row calibration partition, but the small calibration set does not make the probabilities trustworthy. Training metadata correctly marks it `research_eligible: false` because the labels are not independently reviewed human or auditable ground truth.

Validation metrics are descriptive only: accuracy 0.652, incorrect-class F1 0.20, average precision 0.50, Brier score 0.240, and ECE 0.449. There is one positive validation example, so these numbers are highly unstable. They should not be used as evidence of model performance.

## 4. Prioritization comparison and feature ablation

All methods were evaluated on the same 20-row AI-labelled test split, with one labelled incorrect claim. Average precision is shown below. The full per-method metrics and definitions are in `results/baseline_comparison.json` and `.csv`.

| Prioritizer | Test AP | Incorrect claims found in top 20% |
|---|---:|---:|
| CRN, all features | 0.083 | 0/1 |
| CRN with transformation stability removed | 0.053 | 0/1 |
| Logistic regression | 0.050 | 0/1 |
| Random ordering, 1,000 seeds | 0.180 mean (SD 0.218) | varies |
| Reconstructed original TAVCI selector | 0.125 | 0/1 |
| Instability-only | 0.111 | 0/1 |
| OWLv2-only | 0.200 | 0/1 |
| CLIP-only | 0.071 | 0/1 |
| Combined instability + OWLv2 + CLIP | 0.250 | 1/1 |

On this tiny weak-label test set, the combined evidence baseline ranks the sole incorrect label in the top 20%; the trained CRN does not. The random AP spread is wide, and one test error determines the positive-class ranking result. The numbers do not show that the CRN improves prioritization. Removing five transformation-stability inputs lowers AP from 0.083 to 0.053 on this split, but that one-positive comparison cannot establish a reliable benefit from those features.

The original TAVCI score was reconstructed by replaying `src.tavci.align_claims` and `rank_targeted_claims(strategy="tavci")` against cached captions and OWLv2 detections. Phase 29 did not preserve the original-verdict state for these rows, so the replay used an empty verdict list. It is an implementation-faithful replay of the evidence available in the cache, with that limitation recorded in `results/original_tavci_heuristic_reconstruction.json`.

No independent reference captions or reconstruction-quality targets exist for these 200 image-claim pairs. Phase 30 therefore cannot test whether the CRN improves caption reconstruction. The integration smoke test confirms that the CRN can produce a prioritization score and that the adapter leaves verdict assignment untouched; it is not a reconstruction-quality result.

## 5. External benchmark compatibility

- **AMBER:** its current dataset card shows about 15.2k image-question records and multiple discriminative and generative task types. It would require benchmark-specific feature extraction and task mapping before it could train or evaluate this natural-caption claim ranker; no Phase 30 AMBER run was made. [Dataset card](https://huggingface.co/datasets/MM-Hallu/amber-benchmark)
- **POPE:** the benchmark asks yes/no object-existence questions. Phase 29 already acquired RePOPE, which corrects POPE annotations, so adding ordinary POPE here would repeat that task family rather than provide a natural-caption test. [POPE repository](https://github.com/AoiDragon/POPE) · [RePOPE paper and release](https://arxiv.org/abs/2504.15707)
- **FaithScore:** evaluates generated answers through atomic-fact extraction and visual consistency. It is relevant to caption faithfulness but does not directly match this CRN's pre-inspection claim-ranking target; its released workflow also depends on additional model or API components. It was not run. [Official repository](https://github.com/bcdnlp/FAITHSCORE)

Phase 29's RePOPE results remain separate benchmark-only results; they were not mixed with this natural-caption weak-label experiment.

## 6. App integration and verification gate

The Visual Understanding page now defaults its experimental CRN path to the Phase 30 weak-label checkpoint. The learned-module mode still defaults to Off. Loading an ineligible checkpoint still requires the explicit experimental override; incompatible schemas and tensor shapes remain rejected. When the Phase 30 checkpoint is active, the page warns that its labels are AI weak supervision and are not validated against independent human labels.

CRN remains a claim-prioritization module. The existing original-image verifier remains the claim-admission gate. DA-CNN code and Phase 29 DA checkpoints were left unchanged.

Focused verification passed: **59 tests** across the new Phase 30 integration tests, `tests/test_tavci.py`, and `tests/test_visual_understanding_page.py`. The test run used the system Python 3.11 because the project `.venv` does not contain pytest. The new tests cover the two explicit ineligible/uncalibrated load controls and confirm that CRN ranking adds a score without assigning an original-image verdict.

## 7. Files and limitations

- Annotation and QC provenance: `data/phase30/phase30_ai_annotations.jsonl`, Qwen raw/normalized annotations, SmolVLM attempts, and `results/annotation_integrity.json` / `results/independent_vlm_qc_report.json`.
- Training inputs: AI-label CSV, grouped manifests, scored rows, and no-stability ablation manifest under `data/phase30/`.
- Reports: `results/group_stratified_split.json`, `results/feature_ablation.json`, `results/original_tavci_heuristic_reconstruction.json`, and baseline JSON/CSV/PNG.
- Reproduction and package instructions: `START_HERE_PHASE30.md`.

The dataset is small, has only five determinate AI-labelled incorrect examples, and has one in the held-out test split. The models disagree substantially. There are no human gold labels or independent caption-quality targets. Treat the checkpoint, metrics, and app mode as experimental plumbing and weak-label research artifacts; do not describe them as validated or as evidence of improved captioning.
