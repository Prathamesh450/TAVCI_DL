# Phase 30 audit

Phase 30 is preserved as an exploratory annotation and weak-supervision milestone. Its data and checkpoints are not overwritten by Phase 31.

## Annotation volume and imbalance

The integrity report records 220 AI visual-review items: 200 primary image/claim pairs and 20 repeated items. Among the 200 primary items, 148 were labelled correct, five incorrect, 30 not assessable, and 17 uncertain. The CRN manifest excluded uncertain and not-assessable rows, leaving 153 determinate rows. The labels came from one multimodal AI annotator (`ai_visual_annotator_phase30`), not independent human annotation. The owner ID CS24B1046 is stored separately from annotator provenance.

The grouped split placed only one incorrect primary claim in training, one in validation, one in test, and two in calibration. The training and validation sample sizes were 95 and 23. This is inadequate for fitting a hallucination detector or selecting a reliable model.

## Checkpoint and metric review

Both Phase 30 checkpoints are marked `research_eligible=false` because their labels lack independent human review or auditable benchmark ground truth. The validation table has one incorrect example among 23 rows. It reports the transformation-aware CRN at accuracy 0.652, incorrect-class precision 0.111, recall 1.0, F1 0.20 and AP 0.50. The ablated checkpoint reports accuracy 0.957, precision 0.50, recall 1.0 and F1 0.667, also with AP 0.50. These single-positive results do not establish a meaningful improvement or stable ranking quality.

The Phase 30 held-out test set has 20 claims with only one incorrect claim. The training split contains one incorrect claim. Its reported test comparisons are therefore highly unstable and cannot answer whether a learned CRN is useful. The hand-weighted selector replay also lacked original claim-verdict state; 78 rows were non-candidates assigned zero and 75 received reconstructed selector scores.

The Phase 29 annotation file referenced by the earlier solo workflow is empty (0 bytes). The Phase 30 weak-label manifest, reports, validation curves and checkpoints remain intact.

## Phase 31 response

Phase 31 moves to 4,779 benchmark-labelled RePOPE object-existence claims from 500 image families, including 3,576 incorrect propositions. It freezes image-family partitions before fitting. This addresses the sample-count and training-positive shortage for the object-existence task. It does not repair the broader annotation limitation: RePOPE does not label full-caption atomic facts, attributes, actions, counts, or relations. M-HalDetect and FaithScore remain the priority acquisitions for those tasks, subject to data access and license review.
