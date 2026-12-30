# TAVCI Human Claim Annotation Guide

Guide ID: TAVCI-CLAIM-ANNOTATION-GUIDE  
Version: 1.3.0  
Canonical protocol: `research/protocol/TAVCI_CLAIM_ANNOTATION_PROTOCOL_v1.3.0.json`  

The protocol JSON references the separately versioned canonical analysis plan; statistical settings are authoritative only in that plan file, whose exact SHA-256 is frozen independently.
Template: `docs/TAVCI_ANNOTATION_TEMPLATE_v3.0.0.csv`  
Analysis plan: `research/protocol/TAVCI_STATISTICAL_ANALYSIS_PLAN_v1.0.0.json`

The guide has its own exact-byte SHA-256 and is recorded separately from the protocol, CSV template, and statistical analysis plan. The earlier unversioned guide and template v2 are historical; this version is required for prospective annotations.

## Annotation task and evidence

One task is one untouched original image and one atomic eligible assertion. Judge only what the original image visibly supports at the claim’s stated specificity. Do not use outside knowledge, generated captions, model output, or transformed images. Nonvisibility alone does not prove a claim false; use ambiguous or not-assessable when the image cannot support a responsible decision.

Annotator-facing batches may show the original image and its stable image ID/path/hash, one atomic claim, claim type when useful, neutral instructions, the truth choices, the importance choices/rubric, and optional rationale/evidence notes. Claim/task IDs are opaque. Each annotator receives a separately randomized batch.

Do not show annotators selector identity (E/F/G), whether a selector selected the claim, score/rank/order, transformation or caption-condition provenance, model predictions/confidence, other annotators’ answers, or data-manager metadata. Keep the manager map outside the shareable batch directory. Transformed images are never ground truth.

## Truth labels

Use exactly one final truth label:

- `supported`: the untouched original visibly supports the assertion at its stated specificity.
- `contradicted_unsupported`: the original contradicts the assertion or does not support it at its stated specificity. Note direct contradiction versus insufficient visual support where possible.
- `ambiguous`: multiple plausible visual readings remain.
- `not_assessable`: image pixels or quality prevent a responsible judgment.

Legacy input aliases remain supported by the scorer: `unsupported` maps to `contradicted_unsupported`, and `not_visually_determinable` maps to `not_assessable`. `unresolved` is a workflow state, never a truth label.

## Importance, separate from truth

Rate salience independently of truth:

- `1`: low salience or incidental detail.
- `2`: moderate salience; useful but not central.
- `3`: high salience; central object, action, relation, or task-relevant detail.

Provide a short importance rationale for 1 or 3 and whenever the judgment is debatable. A false but important claim remains false. Importance must not weight or alter primary unsupported-yield@K. Any importance-weighted or utility endpoint requires its own name, rationale, and preregistration before label exposure.

## K, completeness, and pairing

Use one common positive K frozen before labels are exposed. Every included image must have at least K eligible assertions before selection, and E/F/G must each select exactly K distinct claims from the same frozen pool. If an image has fewer than K eligible assertions, exclude it before the run or freeze a smaller common K for the whole experiment; never shrink K by image or selector.

A selected blank or unresolved final truth makes that image-selector primary score incomplete. Do not impute, count it as supported, zero-fill, or shrink the denominator. Ambiguous and not-assessable are final labels and remain in K. Paired E−F includes only images with complete E and F scores on the same pool. Target coverage requires labels for the complete eligible pool.

## Independent annotations and adjudication

At least two annotators work independently before seeing one another’s labels. The project lead must decide full-pool double annotation versus a predeclared stratified subset, and designate an adjudicator or freeze a consensus procedure before collection. The current batch tool sends the complete eligible pool to every named annotator.

Mark `agreement` only when at least two expected annotators completed both truth and importance, both fields are unanimous, and the final truth and importance equal those unanimous values. Missing responses or any disagreement require `adjudicated` or `unresolved`, never agreement. `adjudicated` requires adjudicator ID, timestamp, and a rationale. A locked unresolved task retains blank final truth/importance, status `unresolved`, and a reason; locked does not mean complete.

Preserve raw responses immutably, including each annotator’s labels, importance, rationale, evidence notes, pseudonymous ID, and timestamp. The locked manifest binds the raw file, response archive, mapping, queue, final export, freeze, protocol, guide, template, and analysis plan by exact hashes and task IDs.

## Omission and manager records

Facts noticed independently by annotators but absent from all generated captions use `record_type=omission_fact` and are never added to the E/F/G eligible pool.

Only after truth and importance are locked may a separate data manager populate `transformed_only` and `supported_and_missing_from_original_caption` from frozen caption provenance/alignment. Annotators do not see those fields or the source metadata. The data manager records alignment version, inputs, identity, and timestamp separately.

## Analysis identity and status

Prospective rows carry separate protocol, template, guide, and analysis-plan IDs, versions, and SHA-256 values. Do not substitute a template hash for the guide hash. Historical v1.0.0 protocol/template records remain readable as legacy data but cannot enter prospective paired scoring.

The current 24-image collection is an operational pilot, not a presumed powered confirmatory study. No human annotations or annotator batches are included in this project release. See the versioned protocol and analysis plan for the fixed E−F primary contrast, pilot interpretation, and statistical details.


## Supplemental model verification (not annotation truth)

The application may record a model-generated assessment for a claim selected by an E/F/G selector. Self-verification uses the generation checkpoint; cross-model verification uses a separately selected checkpoint. Both assess the untouched original image. These outputs are predictions only and must not be copied into human truth labels or shown to annotators before their annotation records are locked. Verification strategy and output do not affect the eligible pool, selector ranking, target choice, K, or the primary endpoint. Failed or malformed responses remain failed/unresolved model outputs; they do not count as supported or unsupported human labels. The current protocol and statistical analysis plan remain authoritative for human annotation and E/F/G evaluation.
