# TAVCI research limitations

- **Novelty is unverified.** The literature review is an initial focused search, not a systematic review. Claim decomposition, hallucination correction, evidence prompting, corruption robustness and caption evaluation all predate this prototype.
- **Qwen3B GGUF pilot is user-reported, not reproduced in this development session.** The user reports nine calls across five views and four targeted inspections, but the run JSON was not inspected here. Earlier SmolVLM inference is documented separately; neither observation is a controlled quality result.
- **Claim parsing and alignment are heuristic.** Rule-based extraction can omit or mislabel claims; matching can miss synonyms, instance identity, hierarchy, negation, and relations.
- **Transformations are not independent.** Each view derives from the same original pixels and every caption comes from the same primary generator. Presence across views is a stability descriptor only.
- **The original-image verifier is imperfect.** Detector omissions do not prove absence; VLM probe answers may be biased; OCR and pixel evidence cover narrow claim categories.
- **Evidence aggregation assumptions remain.** The inherited verifier groups repeated evidence by family, then uses a heuristic noisy-OR across families considered independent. Cross-family independence and the evidence-strength values have not been calibrated.
- **The first TAVCI policy uses four enhancement operations.** It lacks controlled mild degradations, combinations, held-out transformation policies and coordinate warps. External candidates can have unknown provenance.
- **No human-labeled transformation dataset is bundled.** Human support judgments are required for meaningful claim precision/recall and calibration. Existing Flickr8k caption references are not sufficient ground truth for every attribute, relation or small object.
- **Metrics can disagree.** CIDEr/SPICE and text overlap measure reference similarity; CLIPScore measures broad image-text compatibility; none alone validates every atomic claim. Human evaluation and claim labels are required.
- **No generalization claim is justified.** Four transformations, scripted tests, or a few demonstration images cannot establish robustness across cameras, genres, models or severe degradations.
- **Hardware evidence is model-specific.** One SmolVLM run is documented on the RTX 4060 laptop. The Qwen2.5-VL-3B GGUF run is only user-reported in the current sprint; no independent verification result or live telemetry was reproduced.

## Reliability sprint updates (2026-11-15)

- Shallow claim parsing has new regression coverage and raw per-view diagnostics, but parser correctness beyond the small corpus requires human audit.
- The A-E scorer now reports claim F1, important-object omissions when labeled, attribute/relation/OCR accuracy, and available telemetry. It consumes saved annotations/predictions; the automated paired condition runner remains outstanding.
- The proposed novelty is narrow and falsifiable: use same-generator cross-transformation claim instability to rank a budgeted set of original-image inspections. No empirical advantage has been measured.
- Successful tests or a single model run do not demonstrate effectiveness, generalization, or superiority. No human-labeled dataset results are claimed.
