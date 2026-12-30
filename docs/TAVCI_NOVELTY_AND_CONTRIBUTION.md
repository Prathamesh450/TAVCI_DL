# TAVCI: novelty and contribution statement

**Status:** research hypothesis and implemented prototype, not an established effectiveness result.

## 1. Research problem

Image captioners can produce fluent statements that are unsupported by the image, while ordinary enhancement methods optimize visual appearance rather than the truth of semantic claims. A caption can also omit a small but important object or action. A better-looking transformed image does not establish that its new caption is correct, and repeated captions from one model are correlated observations rather than independent votes.

Object hallucination has been evaluated directly in image captioning, including CHAIR's distinction between hallucinated objects and ordinary caption omissions ([Rohrbach et al., 2018, EMNLP](https://aclanthology.org/D18-1437/)). Later work has created targeted VLM hallucination probes such as POPE ([Li et al., 2023, EMNLP](https://doi.org/10.18653/v1/2023.emnlp-main.20)). These establish the problem and evaluation directions; they do not establish TAVCI's effectiveness.

## 2. Proposed contribution

TAVCI is a **transformation-conditioned inspection policy**: it uses claim differences across controlled image transformations to rank claims for additional inspection, then tests selected claims against the untouched original image. The transformed captions are signals for allocating inspection effort. They are never ground truth and do not add independent verification votes.

### Algorithm

1. Generate a caption from the untouched original image.
2. Apply a predeclared set of classical transformations with recorded parameters.
3. Generate captions for the transformed views with the same primary captioning model and fixed decoding settings.
4. Extract atomic, traceable claim occurrences from each caption while retaining the raw caption and parser diagnostics.
5. Align claims by semantic slot while preserving exact assertion identity, polarity, qualifiers, candidate, and transformation provenance.
6. Mark stable, transformation-only, disappearing, or conflicting claim trajectories. The trajectory state does not overwrite individual evidence verdicts.
7. Rank transformed-view claims for inspection using transparent heuristic components and a fixed inspection budget.
8. Reinspect selected claims on the untouched original image only.
9. Aggregate original-image evidence by source family. Same-generator and same-family evidence is not treated as independent; model-free signals remain explicitly weaker and are not represented as an independent VLM.
10. Accept, partially accept, reject, or abstain at claim level according to configured evidence rules.
11. Render the final evidence-aware caption from claims supported on the original, with partial, unresolved, and contradicted claims disclosed separately.

### Pseudocode

```text
function TAVCI(original, transformations, inspection_budget):
    views = {"original": original}
    for transform in transformations:
        views[transform.id] = transform.apply(original)

    captions = {view: captioner.describe(image) for view, image in views}
    claims = {view: extractor.atomic_claims(captions[view]) for view in views}
    trajectories = align_by_semantic_slot(claims, preserve_exact_assertions=True)
    priorities = rank_inconsistency_and_uncertainty(trajectories)

    original_evidence = inspect_original(
        original, select(priorities, budget=inspection_budget)
    )
    verdicts = aggregate_by_independent_source_family(original_evidence)
    return render_with_abstention(verdicts), trajectories, provenance, metrics
```

### Architecture and data flow

```mermaid
flowchart LR
    O[Untouched original] --> C0[Primary captioner]
    O --> T[Controlled transformations]
    T --> C1[Same primary captioner]
    C0 --> X[Atomic claim extraction]
    C1 --> X
    X --> A[Semantic alignment and trajectory states]
    A --> R[Budgeted inspection ranking]
    O --> I[Targeted inspection on original]
    R --> I
    I --> E[Evidence ledger and independence-aware aggregation]
    E --> F[Supported / partial / unsupported / abstain]
    F --> Y[Evidence-aware caption and audit export]
```

## 3. Relationship to established work

| Area | Established work | Relation to TAVCI |
|---|---|---|
| Object hallucination | CHAIR measures object hallucinations and separates them from omissions ([Rohrbach et al., 2018](https://aclanthology.org/D18-1437/)). POPE probes object-presence hallucination in VLMs ([Li et al., 2023](https://doi.org/10.18653/v1/2023.emnlp-main.20)). | TAVCI addresses claim reliability and inspection allocation; it does not replace benchmark metrics or establish lower hallucination rates. |
| Atomic claim verification | FaithScore evaluates fine-grained image facts in generated text ([Jing et al., 2024, Findings EMNLP](https://doi.org/10.18653/v1/2024.findings-emnlp.290)); Pelican decomposes claims into predicates/subclaims and verifies them with tools ([Sahu et al., 2024, EMNLP](https://doi.org/10.18653/v1/2024.emnlp-main.470)). | Claim-level decomposition and verification are established. TAVCI's hypothesis concerns how transformation disagreement guides which claims are inspected on the original. |
| Visual correction and verification | Woodpecker uses concept extraction, question formulation, validation, claim generation, and correction ([Yin et al., 2024, *Science China Information Sciences*](https://doi.org/10.1007/s11432-024-4251-x)). | Iterative visual inspection and correction are established. TAVCI tests a transformation-conditioned, fixed-budget priority signal while preserving the original as authority. |
| Visual grounding | Flickr30k Entities provides phrase grounding, coreference, and bounding boxes ([Plummer et al., 2015, ICCV](https://doi.org/10.1109/ICCV.2015.303)). | Region grounding is established; TAVCI can use grounded regions but does not claim a new grounding method. |
| Selective evidence acquisition | Task-driven visual question acquisition is established in VQA, e.g. iterative knowledge acquisition ([Zhu et al., 2017, CVPR](https://openaccess.thecvf.com/content_cvpr_2017/html/Zhu_Knowledge_Acquisition_for_CVPR_2017_paper.html)). | Selective inspection is established broadly; TAVCI's proposed ranking feature is cross-transformation claim instability. |
| Text-image similarity and question-based evaluation | CLIPScore is a reference-free text-image metric ([Hessel et al., 2021, EMNLP](https://doi.org/10.18653/v1/2021.emnlp-main.595)); TIFA uses question answering for fine-grained text-image faithfulness ([Hu et al., 2023, ICCV](https://arxiv.org/abs/2303.11897)). | Similarity and QA-based checks are complementary signals; neither alone is proof that a specific claim is true. |
| Budgeted evidence acquisition | BCEA, “Look Again Before You Abstain: Budgeted Conformal Evidence Acquisition for Reliable Vision-Language Model,” Jian Xu, Yanning Wu, Delu Zeng, John Paisley, and Qibin Zhao (arXiv:2606.16667, 2026) ([arXiv source](https://arxiv.org/abs/2606.16667)). | This is a close neighbor: it chooses answer, abstain, or acquire image evidence under budget and considers calibration after acquisition. TAVCI's hypothesis is narrower: same-generator disagreement across controlled transformed views ranks claims for original-image inspection. TAVCI does not claim conformal guarantees. |
| Counter-evidence verification | CoEV, “Hallucination Detection and Correction in Medical VLMs via Counter-Evidence Verification,” Nan Zhou, Ke Zou, Meng Liu, Linchao He, Jiaqi Zhu, Yi Zhang, Hu Chen, and Huazhu Fu (MICCAI 2026, LNCS 16878) ([MICCAI source](https://papers.miccai.org/miccai-2026/0442-Paper0281.html)). | CoEV uses claim-level medical evidence localization and region masking to assess visual grounding. TAVCI instead tests a transformation-disagreement acquisition signal on a broad image-captioning workflow; overlap in claim verification means comparative experiments are necessary. |
| Counterfactual image evaluation | “VLM Reality Check: A Causal Counterfactual Benchmark for Diagnosing Cognitive Biases in Vision-Language Models,” Ayan Sar, Pranav Puri, Anurag Kaushish, Sampurna Roy, Sumit Aich, Tanupriya Choudhury, and Ajith Abraham (CVPR Workshops 2026, pp. 4361–4375) ([CVF source](https://openaccess.thecvf.com/content/CVPR2026W/DataMFM/html/Sar_VLM_Reality_Check_A_Causal_Counterfactual_Benchmark_for_Diagnosing_Cognitive_CVPRW_2026_paper.html)). | It uses minimal-edit counterfactuals to diagnose bias. That is a benchmark for causal sensitivity, not a method that allocates a fixed claim inspection budget against an authoritative original image. |
| Perceptual hallucination benchmark | DocHallu, “Perceptual Hallucination in Vision–Language Models: Definition, Analysis and Verification,” Taewook Hwang, Inbum Heo, Sung Jun Lee, and Sangkeun Jung (Findings of ACL 2026, pp. 24710–24725; DOI 10.18653/v1/2026.findings-acl.1237) ([ACL Anthology source](https://aclanthology.org/2026.findings-acl.1237/)). | DocHallu studies perceptual hallucination on original/damaged document-image pairs. Its corruption benchmark is relevant to perception, but it does not test TAVCI's proposed transformation-instability ranking policy. |

### Narrow novelty hypothesis

The candidate methodological distinction is the **use of disagreement or instability among same-model captions of controlled transformed views as a budget-allocation signal for reinspection on the untouched source image**, with exact assertion verdicts kept separate from semantic trajectory states. This combination is narrower than claiming novelty for claim verification, image transformations, grounding, or selective inspection individually.

Budgeted evidence acquisition is already explicit in BCEA; claim-level counter-evidence verification and counterfactual image evaluation are also established, distinct neighboring approaches. TAVCI's testable hypothesis is specifically whether **same-generator disagreement among controlled transformed views is a useful budget-allocation signal for selecting original-image claim inspections**. A controlled comparison against original-only verification, enhancement candidates, trajectory analysis without targeting, random selection, and uncertainty-only selection is required to determine if that signal adds measurable value. The hypothesis remains unproven. This is a focused literature position, not a systematic review and not a first-ever claim.

## 4. Experiments that could falsify the hypothesis

Use a preregistered, image-disjoint test set with human-labeled atomic claims, object omissions, attributes, actions, relations, and readable text. Compare the same captioner, prompts, and inspection budget across:

1. Original-only inspection.
2. Random claim selection.
3. Uncertainty-only selection from the original caption.
4. Transformation-disagreement selection (TAVCI).
5. All-claims inspection as a cost-free upper bound.

Report claim precision/recall/F1, unsupported-claim or hallucination rate, important-object omission recall, abstention, paired quality/cost curves, call count, region count, wall time, and confidence intervals. Separate results by claim kind and image category. Use paired bootstrap intervals and appropriate paired significance tests. Have annotators blind to the system condition and report agreement.

The novelty hypothesis is weakened or falsified if TAVCI does not improve supported-claim recall or error reduction over uncertainty-only/random selection at equal cost; if its gains vanish on held-out categories or captioners; if the rankings mostly reproduce ordinary caption uncertainty; or if enhancement artifacts increase false alerts enough to erase the benefit.

## 5. Scientific and implementation limits

- A working parser, passing tests, one successful inference, or a visually plausible example does not establish scientific effectiveness.
- Current rules are a shallow deterministic parser, not a general linguistic parser. They need human audit on a broad regression/evaluation corpus.
- Transformation captions share one model and are correlated. They must not be counted as independent evidence.
- When no independent VLM verifier is configured, report model-free signals and the limitation explicitly. Detector, CLIP, OCR, pixel, and geometry sources are not equivalent to independent VLM verification.
- Evidence strengths are uncalibrated heuristics, not probabilities. They need calibration against human labels before probabilistic interpretation.
- Claim omissions require annotations; generated captions alone cannot reveal which important facts were missed.
- Existing user-reported Qwen2.5-VL-3B GGUF pilot observations are not independently reproduced by this implementation session and do not support a benchmark result.
- Current effort is local-only. No cloud inference, paid API, free-tier GPU, automatic download, or automatic server startup is part of the method.
# Phase 1 narrowed contribution (2026-11-16)

The research contribution under test is **transformation-induced claim instability as a signal for allocating a limited original-image inspection budget**. The falsifiable hypothesis is that this signal improves human-reviewed target quality over (F) original-image uncertainty with non-transformation metadata and (G) seeded random selection, given equal eligible pools, K, and call caps. The null is no measurable improvement.

No empirical improvement or publication-level novelty is claimed. Classical image enhancement, generic claim extraction, visual grounding, hallucination detection, and budgeted evidence acquisition are established ideas and are not presented individually as novel. The distinguishing question is whether instability across controlled transformations is a useful prioritization feature in this specific equal-budget setting. H (all eligible claims) is a higher-cost reference, not an equal-cost baseline.

The A-G scripted runner, target-selection JSONL schema, human-only metrics, image-paired bootstrap, and provider provenance make this question testable. Actual research validity still depends on preregistered weights/budgets, human annotation quality, enough diverse images, verified equal-cost behavior, and analysis of negative as well as positive findings.
