# TAVCI methodology (prototype v0.2)

## Scope and status

Transformation-Aware Visual Claim Inspection (TAVCI) is a proposed method under evaluation, not an established novel or effective method. See [the contribution and novelty statement](TAVCI_NOVELTY_AND_CONTRIBUTION.md) for the narrow hypothesis and falsification plan. This prototype reuses the project's `UnderstandingPipeline`, `ClaimExtractor`, `ClaimVerifier`, grounding and classical enhancement functions. It adds transformation provenance and a claim ledger across candidate views. It does not train a model or establish improved caption quality.

## Formal inputs and outputs

Let the original RGB image be (I). The selected controlled transformations are (T_1,\ldots,T_m), producing (I_k=T_k(I)). In the first prototype, the available operations are denoising, sharpening, brightness/contrast adjustment, and gamma correction, implemented by the existing OpenCV module. A run policy decides whether to use a subset or all four. The TAVCI UI option selects deep mode, which requests all four.

The same primary VLM (M), prompt (p), and inference settings θ produce captions (C_k=M(I_k,p;θ)), including (C_0) from the original. Existing rule-based claim extraction gives (Q_k=E(C_k)). The aligner groups semantically compatible claims and retains their view identities and value variants. Existing verification is applied to each candidate's claims using an `InspectionContext` built from the original image (I): (V_I(q)). The final description uses only the selected candidate's claims admitted by that original-image verification and the project's renderer.

Each view record stores transformation name, parameters, dimensions, single-operation sequence, elapsed processing time, identity coordinate mapping, and a qualitative information-loss risk. The classical operations preserve pixel coordinates; externally supplied candidate transforms are marked with unknown mapping and provenance.

## Measured claim features

For an aligned claim group (q), let (A(q)) be the candidate-view keys where the claim occurs, and (K) the transformed views generated in the run.

- Original presence: (o(q)=1) if `original` is in (A(q)), otherwise 0.
- Transformed presence count: (n_T(q)=|A(q)\cap K|).
- Number of transformed views: (m=|K|).
- Transformation presence rate: (r_T(q)=n_T(q)/m) when (m>0); undefined when no transformed view ran.
- Original-image verifier outcome: status, verified flag, support and contradiction from the existing `ClaimVerdict`.
- Provenance: operation and parameters associated with every view in (A(q)).

(r_T) is a descriptive frequency, **not** a probability or independent-evidence score. All transformed captions use the same generator and related image content, so their errors can be correlated. The current implementation does not add view agreement to the verifier's support strength.

## Verification labels

The ledger maps the existing original-image verifier outcome to display categories:

| Existing outcome | TAVCI display category |
|---|---|
| verified `supported` | Supported |
| verified `partial` | Supported with limited specificity |
| `unsupported` | Contradicted |
| verified `uncertain`, or a claim found in one transformed view without a supported verdict | Uncertain or transformation-dependent, depending on view availability |
| no verified evidence | Unverifiable |

The mapping is a transparent rule, not a learned classifier. Existing support and contradiction strengths remain uncalibrated. The verifier's current cross-family aggregation is inherited; it groups evidence by family and combines family strengths heuristically, including a noisy-OR step for families treated as independent. That independence assumption is not validated. TAVCI does not count additional transformation captions as independent families.

## Final synthesis

The primary Description preserves the raw caption of the selected original/enhanced candidate as an explicitly unverified draft. A separate evidence-grounded section uses usable claims from that selected candidate, checked against the untouched original image. Claims first seen after transformation can be stated only if that original-image check supports them; transformed-view visibility alone is insufficient. Supported, partial, uncertain, contradicted and unverified details remain distinguishable. Generalization follows the verifier's `broadened_to` behavior.

The output also exposes the aligned claim ledger, selected candidate/model provenance and selection reason. Four-view TAVCI can be disabled while enhancement candidate analysis continues under its independent policy. The selection rule requires new supported semantic detail, retention of original supported detail and a minimum margin; it never treats omission or transformation agreement as independent evidence. It is a heuristic preference only and must not be described as a proven improvement without human-annotated paired evaluation.

## Current limitations

Claim extraction and matching are rule-based. Transformation coverage is limited to four classical operations; the prototype does not yet include configured degradations such as blur, compression and noise. Existing verifier quality, detector coverage and model-family assumptions remain. A verified label means the current verifier crossed its heuristic decision threshold, not that truth is known. Only real inference on human-annotated examples can establish performance.


## Reliability sprint implementation notes (2026-11-15)

The current deterministic extractor preserves the source caption and per-candidate parser diagnostics in the JSON report, including rejected fragments. It remains a shallow parser. Alignment removes duplicate exact assertions within each view but retains per-view occurrences and separate semantic trajectory state. Original-image verdicts are not inherited by a non-identical assertion. Final report fields distinguish fully supported, partial, uncertain, unsupported, and important unverified claims. The selected raw caption is visible alongside these assessments; TAVCI's result lists remain an audit layer and do not constitute a new learned caption generator.

The supported result list is restricted to `supported` verdicts. Partial claims are exposed separately with lower-specificity language. This serialization distinction does not claim the current renderer's prose is always grammatically ideal. For actual run telemetry, see `usage` and `timings_ms`; unavailable llama.cpp process GPU/RAM values remain null and should not be read as zero.
