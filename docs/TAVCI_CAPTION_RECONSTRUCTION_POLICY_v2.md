# TAVCI Development Caption Reconstruction Policy v2

**Status:** prospective Standard Visual Understanding development extension; not a research-protocol amendment.

## Scope and isolation

Policy v2 is selected only for the Standard, local Qwen, self-verification workflow when the user enables four-view TAVCI analysis. It reuses the selected generation/verifier instance and the existing Standard CPU ownership, pressure, image, concurrency, timeout, no-retry, and model-call-budget safeguards. Cross-model reconstruction is deferred. Official Research, frozen E/F/G definitions and weights, human annotation, primary endpoints, pilot data, and historical results are unchanged.

The authoritative configuration is `configs/tavci_caption_improvement.development.v2.json`. Execution provenance records the policy and extractor IDs, analysis/run ID, input signature, source fingerprint, generator/verifier identities, verification strategy, and stage statuses. A legacy-only output is not treated as a successful v2 run: extraction or reconstruction failures are recorded, and original and selected raw captions remain available.

## Structured claim extraction

The selected local Qwen model receives one bounded text-only structured request over the caption bank. It does not receive selector scores or an image for this extraction step. The requested JSON preserves per-caption IDs, explicit entity IDs/types, exact source quotes and half-open character spans, typed atomic predicates, polarity, quantifier, qualifiers, and ambiguity status.

The application validates the schema, offsets, exact quotes, caption entailment, entity/property attachment, type compatibility, duplicate identity, coreference, polarity, and count/scope constraints. Quote traceability is necessary but does not by itself establish entailment. Invalid or missing structured output abstains; it does not silently fall back to the legacy shallow parser. Deterministic language checks reject unsupported or ambiguous propositions, including gaze targets misrepresented as depicted objects. The model-generated claims remain proposals, not truth labels.

One extraction call is charged to the existing usage tracker. Claims per caption and target batch size are bounded by the versioned policy. Failed requests are recorded; there is no automatic retry.

## Original-image target verification and admission

After claim extraction and the existing selector have completed, the same local Qwen model receives the original image and a bounded batch of selected claims. The verifier sees only opaque request IDs and claim text. It receives no selector identity, ranking, score, or reason. Every requested claim must map to exactly one response assessment. Missing, duplicate, unknown, malformed, ambiguous, or blank-evidence assessments remain unresolved; absence of an assessment is not negative evidence.

Each assessment remains `independent=false`, `verified=false`, and `human_annotation=null`. The evidence record is model-assisted, same-family, and not human ground truth. Admission validates the original image's canonical pixel and dimension-aware identity, original evidence-context identity, model/provider, condition, run UUID, claim and assertion identity, exact ordered batch prompt, opaque request-to-claim binding, shared response digest, visible evidence, and cross-layer row/result/operation consistency. It also checks that the batch is complete and its actual successful-call accounting totals one shared model call. A missing or invalid assessment remains unresolved without turning the missing item into evidence; a separately valid sibling assessment may still be considered when the shared batch provenance is complete. A real region is retained only if supplied and validated; the system does not manufacture boxes.

Supported original-image assessments may enter the development reconstruction plan only under this policy. Contradicted claims are recorded as model-assisted contradictions and removed from asserted output; uncertain, ambiguous, not-assessable, missing, or invalid results are unresolved and omitted/qualified conservatively. None of these model outcomes becomes an annotation label or changes the frozen research endpoint.

## Entity-aware reconstruction

The policy compares typed claims from the original and all enabled transformed captions. It can use an individually admissible detail from a transformed caption even when the original caption remains the selected overall candidate. Correlated transformations are proposals, not independent votes. Entity IDs and property scopes prevent a red object and a blue object, a red border and green fill, or orange and white fur patches from being incorrectly merged into one contradiction.

The content plan records retained original assertions, supported corrections/additions, contradicted removals, qualified/uncertain items, unassessed items, evidence level, source caption/transformation provenance, and reasons. A deterministic bounded realizer uses only admitted typed claims; it makes no extra model call. Semantic/content validation rejects unapproved details and preserves entity, polarity, count, relation, and source-plan constraints. If sufficient evidence is absent or validation fails, the system preserves raw captions and reports abstention rather than claiming an improvement.

The UI separates the original caption, selected raw candidate, revised evidence-guided caption, change categories, claim evidence, and remaining uncertainty. JSON and CSV exports carry analysis and source fingerprints, policies, model identities, decisions, and target operation provenance.

## Evaluation and limits

Software-contract tests use synthetic images, mocked model responses, and AppTest. These establish contracts and regression behavior only. They do not establish that Qwen's verdicts are accurate, that reconstructed captions improve factual precision/recall, or that the local model fits/works on a particular machine.

Scientific development acceptance requires independently adjudicated reference facts, live local Qwen evidence on a controlled three-shape positive control and the cluttered desk image, transparent raw call/time counts, and reporting of both corrections and regressions. Model self-assessment is not an independent evaluation label. Until those steps occur, factual effectiveness metrics are undefined and no scientific improvement claim is permitted.

The separate v1 policy remains unchanged as a historical record of the prior deterministic hybrid design.
