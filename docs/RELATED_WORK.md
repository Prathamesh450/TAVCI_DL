# Related work for transformation-aware claim analysis

**Review status:** focused first-pass review, checked 2026-11-13. This is not an exhaustive systematic review. The references below establish that caption hallucination, claim decomposition, visual verification, image-corruption robustness, and image-text compatibility are prior work. No broad novelty claim follows from combining them.

| Existing approach | Existing capability | Remaining limitation relevant to this prototype | Proposed difference to investigate |
|---|---|---|---|
| CHAIR / object hallucination in captioning ([Rohrbach et al., 2018](https://arxiv.org/abs/1809.02156)) | Measures object mentions unsupported by human-verified image labels and shows language metrics can miss hallucination. | Focuses mainly on object mentions against annotation vocabularies; does not track claim changes across restoration and degradation views. | Extend evaluation to attributes, actions and relations with controlled view provenance. |
| POPE ([Li et al., 2023](https://arxiv.org/abs/2305.10355)) | Probes object presence through yes/no questions and evaluates object hallucination under different negative-sampling settings. | Object-presence probe benchmark; not a multi-transformation caption-level claim ledger. | Keep claim-level view history as an additional analysis axis, while retaining POPE/CHAIR-style measures for comparison. |
| CLIPScore ([Hessel et al., 2021](https://aclanthology.org/2021.emnlp-main.595/)) | Reference-free image-text compatibility metric correlated with human caption judgments in reported settings. | A sentence-level score does not identify which detail changed or prove a claim; it can miss counts and fine relations. | Do not use CLIP similarity as sole verification; preserve atomic claims and original-image evidence. |
| Woodpecker ([Yin et al., 2023](https://arxiv.org/abs/2310.16045)) | Training-free, staged claim/concept checking and hallucination correction using visual tools. | Does not, in its described pipeline, make controlled transformation provenance and claim stability the central evaluated object. | Compare whether the transformation trajectory helps detect enhancement-only details beyond the original-image verification baseline. |
| Pelican ([Sahu et al., 2024](https://arxiv.org/abs/2407.02352)) | Decomposes visual claims into predicate-based subclaims and verifies with tools/program-of-thought. | Addresses compositional claim verification rather than controlled restoration/degradation view transitions. | Reuse its lesson that claims should be decomposed; test a view-aware extension. |
| Visual Evidence Prompting ([Li et al., ACL 2025](https://aclanthology.org/2025.acl-long.205/)) | Adds fine-grained outputs from specialist visual models as evidence to mitigate VLM confusions. | Evidence prompting is not itself a transformation-history analysis; specialist outputs can have their own dependencies. | Explicitly label evidence origin and avoid counting multiple views of one generator as independent support. |
| VLM robustness under common corruptions ([Usama et al., 2025](https://arxiv.org/abs/2504.13690)); caption-oriented visual analytics ([Wang et al., 2025](https://arxiv.org/abs/2509.14571)) | Studies VLM performance changes under corruption types; VisMoDAl includes image-captioning robustness analysis and interactive exploration. | The first-pass abstracts emphasize robustness/task-level metrics and exploration; they do not establish that the exact claim admission rule in this project is new. | Evaluate claim-level changes and whether restored-view claims survive direct inspection of the untouched original. |

## What the review supports

Claim extraction, claim verification, evidence prompting, caption hallucination measurement, and corruption robustness are established directions. The candidate research question is narrower: **does recording claim-level trajectories over controlled classical transformations, while requiring final support from the unmodified original, improve factual caption quality on degraded-image cases compared with original-only verification?**

The focused search did not identify a paper that exactly matches that complete experimental formulation. This is only a search observation, not proof of novelty. Search terms and scope are incomplete, and image restoration, robustness, and hallucination literature are broad. Before a novelty claim, search databases and citations systematically, including recent work after this review, and compare full papers rather than abstracts.

## Primary references

- [Object Hallucination in Image Captioning](https://arxiv.org/abs/1809.02156)
- [Evaluating Object Hallucination in Large Vision-Language Models (POPE)](https://arxiv.org/abs/2305.10355)
- [CLIPScore: A Reference-free Evaluation Metric for Image Captioning](https://aclanthology.org/2021.emnlp-main.595/)
- [Woodpecker: Hallucination Correction for Multimodal Large Language Models](https://arxiv.org/abs/2310.16045)
- [Pelican: Correcting Hallucination in Vision-LLMs via Claim Decomposition and Program of Thought Verification](https://arxiv.org/abs/2407.02352)
- [Visual Evidence Prompting Mitigates Hallucinations in Large Vision-Language Models](https://aclanthology.org/2025.acl-long.205/)
- [Analysing the Robustness of Vision-Language-Models to Common Corruptions](https://arxiv.org/abs/2504.13690)
- [VisMoDAl: Visual Analytics for Evaluating and Improving Corruption Robustness of Vision-Language Models](https://arxiv.org/abs/2509.14571)
