# TAVCI Phase 29 Research Report

**Status:** DA and RePOPE benchmark runs complete; natural-caption CRN evaluation requires the sole researcher to complete the blinded review batch.

Phase 29 keeps the Phase 28 dataset, report, checkpoints, and archive intact. New manifests, model outputs, and benchmark files live under `data/phase29`, `checkpoints/phase29`, and `results/phase29`.

## Expanded measured-benefit set

The existing Open Images V4 validation and Localized Narratives source set contains 250 image families. Phase 29 deterministically selected 1,000 generated clean/degraded samples and measured five views per sample with the same frozen OWLv2 and CLIP setup used in Phase 28. That produced 5,000 measurement rows and 4,000 complete operator-benefit labels. The measurement file SHA-256 is `6d3193109aac80c72c9ff7b5869fa5b39015574ffc2122edb2beba82e3122efe`.

| Split | Samples | Source families |
|---|---:|---:|
| Train | 624 | 156 |
| Validation | 132 | 34 |
| Calibration | 99 | 25 |
| Test | 145 | 35 |

All 250 source families are represented once across the grouped split. The 1,000-sample file is separate from Phase 28's 500-sample measurements. Benefit targets remain fixed-model proxy deltas, not human judgments of caption quality.

## DA model experiments

The two-stage recipe pretrains degradation and severity heads on Phase 28 generated variants, then initializes a second run and fine-tunes on Phase 29's measured-benefit labels. The standard CNN and hybrid statistics-plus-CNN runs completed. A byte-form resized-image cache was added for later runs; a one-image check confirmed exact float tensor equality with the uncached path.

All runs used CUDA and inverse-square-root class balancing. Early stopping selected the checkpoint by validation loss.

| Architecture | Stage 1 epochs (best; seconds) | Stage 2 epochs (best; seconds) | Batch / image size |
|---|---:|---:|---:|
| CNN | 8 (5; 468) | 10 (7; 36) | 32 / 160 |
| Hybrid statistics + CNN | 5 (2; 87) | 12 (12; 33) | 32 / 160 |
| CLIP ViT-B/32 transfer | 4 (2; 113) | 5 (2; 47) | 8 / 224 |

Current held-out benefit results use the 145-row test split. Recommendation thresholds for learned models were selected on the 132-row validation split and then frozen for test evaluation.

| Method | Test benefit MAE | Validation threshold | Test selected benefit | Test no-op rate |
|---|---:|---:|---:|---:|
| Constant per-operator train mean | 0.02865 | 0.00000 | 0.01173 | 0.0% |
| Image-statistics multi-output ridge | 0.02925 | 0.01143 | 0.01039 | 60.0% |
| CNN, two-stage | 0.07644 | 0.14204 | 0.00266 | 76.6% |
| Hybrid statistics + CNN, two-stage | 0.05602 | 0.05913 | 0.00480 | 46.2% |
| CLIP ViT-B/32 transfer, two-stage | 0.09833 | 0.09884 | 0.00281 | 44.8% |
| Always no enhancement | 0.02729 | not tuned | 0.00000 | 100.0% |

These runs do not show a useful DA improvement over simple baselines. The CNN's benefit MAE is substantially higher, and the tuned hybrid still has lower realized utility than the train-mean baseline. The always-no-enhancement comparator has the lowest MAE because most measured operator deltas are small; its utility is zero. Do not load any learned checkpoint as the production recommendation policy from this evidence.

The CNN test degradation accuracy is 51.7% and severity MAE is 0.2019. The hybrid test degradation accuracy is 53.1% and severity MAE is 0.2044. The CLIP transfer model reached 52.4% test degradation accuracy and 0.2374 severity MAE. The CNN and hybrid had zero clean-class recall on test. These results do not support integration of a learned DA policy. Full JSON metrics are in `results/phase29/cnn_test.json`, `hybrid_test.json`, `clip_transfer_test.json`, and `da_baselines_1000.json`.

## RePOPE object-existence benchmark

The [RePOPE dataset card](https://huggingface.co/MM-Hallu/RePOPE) acquisition completed with 8,185 corrected yes/no object-existence questions over 500 images. All question strings passed the object-category parser. The local manifest SHA-256 is `ecee571e5e282b6c5e8d65f68f1c980184650d061451da07e3df7829f4e2742c`. The benchmark annotations are labeled MIT by the dataset card; the underlying MSCOCO images retain their separate terms.

RePOPE can evaluate object-existence claims only. The 8,185 raw rows contain overlapping category subsets: 3,406 rows repeat an image/question pair, and none of those duplicates had a conflicting answer. The feature run retained one row per distinct pair, kept all category memberships, and produced 4,779 rows across the 500 grouped source images. The deduplicated split contains 2,722 train, 744 validation, 517 calibration, and 796 test claims. These benchmark labels remain separate from the natural-caption CRN experiment.

The deduplicated CRN trained for 25 epochs (best epoch 17) before early stopping. On 796 grouped held-out image/question pairs, it reached 91.96% accuracy, PR-AUC 0.9840, and ROC-AUC 0.9637. The test split has 590 incorrect labels out of 796, so precision-recall metrics reflect a 74.1% positive rate. Calibration Brier score was 0.0634 and ECE was 0.0654 after temperature scaling on the separate calibration split. At a 10% inspection budget, it found 13.4% of incorrect claims versus 10.1% mean random recall and 9.5% for the instability-only baseline. This is RePOPE object-existence performance only; the checkpoint is marked ineligible because the underlying image rights are not attested as cleared. Logistic regression was unavailable because scikit-learn is not installed, and the legacy TAVCI score was unavailable because it was not preserved in the exported features. Full results are in `results/phase29/repope_crn_test.json`.

The first, repeated-row feature export is preserved under `data/phase29/repope_features/` with a `SUPERSEDED.md` note; use `repope_features_deduplicated/` for benchmark training.

## Natural-caption CRN and single-researcher review

The local collector used cached models only, sequentially unloaded captioners before loading OWLv2 and CLIP, built the shared `tavci-crn-features-v2` schema, and cached captions, detector outputs, CLIP similarities, and feature rows for resume. It completed 50 image families, 250 SmolVLM captions, and 868 feature rows. SmolVLM passed its gate. Qwen was skipped because 3.626 GiB available host RAM was below its 4 GiB minimum (free VRAM was 6.867 GiB against 6.5 GiB required).

The review batch at `data/phase29/review_batch.jsonl` contains 200 primary claims from the 50 selected families and 20 repeated items (220 total). Its provenance records the feature-manifest SHA-256 and confirms that features, scores, and benchmark labels were excluded from the review items. The app supports autosave, correction, keyboard labels, navigation, zoom, progress, and export while hiding model scores.

No natural-caption claim labels are created by model outputs. The single researcher must label each item as correct, incorrect, uncertain, or not assessable. The repeated subset measures intra-annotator consistency; it is not independent inter-annotator agreement. Natural-caption CRN training remains blocked until those labels exist and the repeat-consistency gate passes.

## App and package

The Visual Understanding page supports Original, DA-CNN only, CRN only, and combined modes. Experimental ineligible or uncalibrated loads require a separate opt-in; incompatible model kinds and schemas remain rejected. If a RePOPE CRN is loaded experimentally, the page explicitly warns that its score is object-existence benchmark-only. The original-image verification gate remains in the path.

The changed Python files passed `py_compile`. The full project suite passed **1,161 tests with 7 skipped** in 201.07 seconds under the system Python 3.11; the project `.venv` does not contain pytest. The 1,000-sample Phase 29 measurement manifest and RePOPE source manifest hashes were checked against their recorded values. Phase 28's source manifest still hashes to `db3eedb2214274bdc6ef2e1e57b31c4d6ec149ba36af59f954f666287fce24ca`.

The standalone commands are in `START_HERE.md`. `TAVCI_PHASE29_SOLO_RESEARCH_REVIEW.zip` packages the source, reports, compact metrics, and provenance while excluding images and model weights. The packager verified ZIP integrity and the adjacent `.sha256` sidecar.

