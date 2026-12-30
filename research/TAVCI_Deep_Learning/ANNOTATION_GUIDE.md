# CRN claim review guide

Use one row per claim per annotator. Review the **original image only** for the truth label. Transformed captions and machine-generated verifier answers may help identify a claim for review but are not visual ground truth.

## Labels

- `correct`: the complete atomic claim is clearly supported by visible content in the original image.
- `incorrect`: the claim is clearly contradicted by visible content in the original image.
- `partial`: at least one part is supported but the full claim is not; exclude from the binary CRN training set unless a documented adjudication policy resolves it.
- `uncertain`: the image does not support a reliable decision; exclude from binary training.
- `not_assessable`: the claim cannot be judged from this image (including unreadable text or insufficient visual detail); exclude from binary training.

Annotators should record a short evidence description and, when useful, normalized `x1,y1,x2,y2` coordinates in `[0,1]`. Claim types include object, attribute, count, relation, action, and visible text. Do not mark an object claim incorrect only because an object is absent from a dataset annotation.

At least two independent annotators should label each candidate without seeing each other's label or the model's CRN score. Send disagreements and all uncertain/partial cases to an adjudicator. Export one determinate final row per `(source_image_id, claim_id)` with `label_source=human_consensus` or `expert_review`; retain the original rows and adjudication notes separately for audit. Synthetic controls must use a `synthetic_*` label source and remain explicitly separated from natural claims.

The CSV columns `round`, `adjudication_status`, and `label_source` are provenance fields. `confidence` is the annotator's subjective confidence from 0 to 1, not a calibrated probability.
