# Phase 28 Reproducibility Guide

## Environment

- Python 3.11, PyTorch, NumPy, Pillow, OpenCV, scikit-learn, and Matplotlib.
- The measured runs in `REPORT.md` used CUDA on an NVIDIA RTX 4060 Laptop GPU with 8 GB memory. Frozen OWLv2 and CLIP model IDs are written into every measurement row.
- Source image bytes, generated variants, measurements, and model weights stay outside the compact review ZIP. The ZIP includes the metadata-only source manifest, code, notebooks, metrics, report, and checksum.

## Dataset and leakage controls

The source manifest is `data/phase28_openimages/dataset_manifest.jsonl`; its image bytes are under `data/phase28_openimages/images/`. Each row includes Open Images V4 ID, Flickr family, original URL and source page, current license check, attribution fields, annotations/captions, and source/pixel digests. The inventory preserves the official source URLs and license caveat.

`prepare_phase28_da_data.py` makes 13 deterministic samples per source image: one clean view and three levels for each of noise, low light, blur, and low contrast. The split is stable by Flickr family, with target ratios 60/15/10/15. All variants of one family stay in one split. Resume validates and decodes PNGs before reuse, and writes replacements atomically. `assert_group_split_disjoint` runs before training and evaluation.

The frozen pilot is excluded by source ID and Flickr family before sample selection. Downloaded bytes are also compared to pilot hashes. For Open Images annotations, only positively annotated classes are evaluated; missing labels are never treated as negatives.

## Enhancement-benefit measurement

`measure_enhancement_benefits.py` uses the same frozen OWLv2 detector and CLIP model across the input and all four enhancements. OWLv2 object F1 is a micro score over positively annotated classes, with greedy one-to-one box matching at IoU 0.5. CLIP similarity is the mean cosine similarity to the Localized Narratives references, mapped from [-1, 1] to [0, 1]. The sample-level enhancement target is `0.5 * (object-F1 delta + CLIP delta)`.

Measurements resume by sample ID and view. The evidence models are frozen and are not ground truth for human caption correctness. Record detector threshold, model IDs, view, raw component scores, and hashes. Use `attach_benefit_labels.py --include-only-complete-benefits` for the fully measured subset. A partially labeled checkpoint must remain ineligible.

## Training and evaluation commands

```powershell
python research/TAVCI_Deep_Learning/scripts/train_dacnn.py --manifest research/TAVCI_Deep_Learning/data/phase28_openimages/processed/manifest.jsonl --output-dir research/TAVCI_Deep_Learning/checkpoints/phase28/dacnn_incomplete --device cuda --epochs 8 --batch-size 32 --seed 2801 --allow-missing-benefit-labels
python research/TAVCI_Deep_Learning/scripts/measure_enhancement_benefits.py --dataset-manifest research/TAVCI_Deep_Learning/data/phase28_openimages/processed/manifest.jsonl --source-manifest research/TAVCI_Deep_Learning/data/phase28_openimages/dataset_manifest.jsonl --data-root research/TAVCI_Deep_Learning/data/phase28_openimages/processed --output research/TAVCI_Deep_Learning/data/phase28_openimages/generated/benefit_measurements.jsonl --max-images 500 --device cuda
python research/TAVCI_Deep_Learning/scripts/attach_benefit_labels.py --manifest research/TAVCI_Deep_Learning/data/phase28_openimages/processed/manifest.jsonl --measurements research/TAVCI_Deep_Learning/data/phase28_openimages/generated/benefit_measurements.jsonl --output research/TAVCI_Deep_Learning/data/phase28_openimages/processed/measured_complete.jsonl --include-only-complete-benefits
python research/TAVCI_Deep_Learning/scripts/train_dacnn.py --manifest research/TAVCI_Deep_Learning/data/phase28_openimages/processed/measured_complete.jsonl --output-dir research/TAVCI_Deep_Learning/checkpoints/phase28/dacnn_measured --device cuda --epochs 8 --batch-size 32 --seed 2801
python research/TAVCI_Deep_Learning/scripts/evaluate_dacnn.py --manifest research/TAVCI_Deep_Learning/data/phase28_openimages/processed/measured_complete.jsonl --checkpoint research/TAVCI_Deep_Learning/checkpoints/phase28/dacnn_measured/best.pt --output research/TAVCI_Deep_Learning/results/phase28/da_measured_test.json --device cuda --split test
python research/TAVCI_Deep_Learning/scripts/evaluate_dacnn.py --manifest research/TAVCI_Deep_Learning/data/phase28_openimages/processed/manifest.jsonl --checkpoint research/TAVCI_Deep_Learning/checkpoints/phase28/dacnn_incomplete/best.pt --output research/TAVCI_Deep_Learning/results/phase28/da_incomplete_test.json --device cuda --split test --allow-ineligible
python research/TAVCI_Deep_Learning/scripts/evaluate_dacnn_baselines.py --manifest research/TAVCI_Deep_Learning/data/phase28_openimages/processed/manifest.jsonl --output research/TAVCI_Deep_Learning/results/phase28/da_baselines.json --chart research/TAVCI_Deep_Learning/results/phase28/da_baselines.png
python research/TAVCI_Deep_Learning/scripts/evaluate_dacnn_baselines.py --manifest research/TAVCI_Deep_Learning/data/phase28_openimages/processed/measured_complete.jsonl --output research/TAVCI_Deep_Learning/results/phase28/da_measured_baselines.json --chart research/TAVCI_Deep_Learning/results/phase28/da_measured_baselines.png
```

Checkpoint files include the manifest SHA-256, model config, optimizer/scheduler state, training config, validation metrics, eligibility reasons, and resume epoch. Keep a fixed test split out of model/threshold tuning. These synthetic degradation labels measure corruption recovery, not real-world degradation prevalence. Passing checkpoint eligibility does not establish model usefulness; compare held-out metrics with the fixed and statistical baselines before app integration.

## CRN annotation rules

The feature collector calls Standard TAVCI before targeted inspection and uses the shared `build_crn_features` runtime builder. Collection requires no DA or CRN checkpoint. If an eligible DA checkpoint is supplied, its predicted degradation context can choose views; this is a model prediction and never a label.

Create at least two independently shuffled batches with `prepare_review_batches.py`. Reviewers see the original image and atomic claim, not system scores or other labels. Save each reviewer’s CSV separately. `adjudicate_reviews.py` exports unresolved disagreements for adjudication; merge only determinate, approved consensus labels into CRN training data. Keep uncertain, partial, and not-assessable rows out of binary loss. Do not use Qwen self-verification, OWLv2/CLIP scores, or absence from incomplete annotations as CRN ground truth.

AMBER provides related object/attribute/relation and existence evaluations. POPE is a yes/no object-existence task built from annotated objects and sampled negatives. Neither benchmark label set directly maps onto naturally generated TAVCI claim labels without documented alignment. Keep any adapted external evaluation separate from CRN training.

## Interpretation and packaging

The 250-source-image study is a pilot, not broad population evidence. Report source families and sample counts, class-level metrics, and baseline results. The benefit score is a frozen-model proxy. Do not claim improved caption truth from it.

Run `python -m pytest -q` for the project suite and validate both notebooks as JSON. Build the compact archive and SHA-256 with:

```powershell
python research/TAVCI_Deep_Learning/scripts/package_review_archive.py
```

The packager verifies ZIP integrity and checksum. Dataset image bytes and model weights remain outside the archive; `CHECKPOINT_INVENTORY.md` records local checkpoint hashes.

## Phase 29 continuation

Phase 29 keeps its 1,000-sample, 5,000-view enhancement measurement run in `data/phase29`; it does not replace the Phase 28 measurement files. The measured split is grouped by all 250 source image families (624 train, 132 validation, 99 calibration, 145 test). Stage one pretrains degradation and severity on Phase 28 variants. Stage two initializes from that checkpoint and fits the four benefit heads on the measured Phase 29 rows. Exact commands and checkpoint paths are in `START_HERE.md`.

The standard CNN, statistics-plus-CNN, and local CLIP ViT-B/32 variants were evaluated on the same held-out measured split. The multi-output image-statistics ridge and constant train-mean are controls because the learned variants may fail to beat them. Select recommendation thresholds on validation only; record held-out MAE, no-op rate, unhelpful-selection rate, and realized utility. Research eligibility checks data and label provenance; it is not a performance claim.

`data/phase29/repope` is a separate corrected object-existence benchmark. Its labels and CRN scores must remain benchmark-only and cannot count as natural-caption claim review. The offline collector records caption-model and processor provenance, resumes by image/model, and saves claims without creating labels. The solo review batch contains claims and source images while keeping scores hidden. Repeat items measure single-researcher consistency. Human label rows and benchmark ground truth remain separate.
