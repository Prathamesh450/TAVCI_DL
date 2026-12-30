# TAVCI Deep Learning research

This directory contains the DA-CNN and CRN implementations, training/evaluation code, selected historical reports, and benchmark artifacts.

## What was measured

- Phase 28 trained DA-CNN variants on Open Images/Localized Narratives-derived samples and measured degradation and enhancement-benefit proxies. The learned models did not beat the strongest simple baselines on the reported test slices.
- Phase 30 trained an experimental CRN using AI visual annotations as weak supervision. These labels are not independent human annotations.
- Phase 31 used RePOPE object-existence questions and M-HalDetect response spans. Its full CRN did not beat logistic regression on either held-out task. RePOPE transformation-aware features did not show a measurable gain; M-HalDetect did not provide transformed-caption features.

The tasks use different annotation units and were evaluated separately. Phase 31 did not run official FaithScore inference and did not evaluate end-to-end caption reconstruction. Do not describe these results as proof that the CRN improves captions.

## Entry points

- `models.py`, `features.py`, `data.py`, `training.py`, `metrics.py`: model and reusable training components.
- `scripts/train_dacnn.py`, `scripts/train_crn.py`: training entry points.
- `phase31_benchmark_supervised/`: reports, frozen split manifests, comparison tables, figures, checkpoints, and run scripts.
- `CHECKPOINT_INVENTORY.md`: selected checkpoint provenance and status.
- `REPRODUCIBILITY.md`: environment and commands.

The 20 custom-trained checkpoints, aggregate tables, training histories, and figures are included and trackable in a GitHub source release. Per-example dataset rows remain in the local submission folder but are ignored by Git. Follow the dataset terms in the Phase 31 provenance report.

