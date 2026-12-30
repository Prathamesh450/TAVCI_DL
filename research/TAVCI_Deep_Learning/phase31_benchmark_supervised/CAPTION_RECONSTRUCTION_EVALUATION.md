# Phase 31 caption reconstruction evaluation status

## Result

No end-to-end caption reconstruction comparison was run, and no caption-improvement claim is made. Phase 31 evaluates two narrower tasks: RePOPE yes/no object-existence questions and M-HalDetect human-labelled response spans. Their ground truth does not provide the shared atomic-caption facts and reconstructed outputs required to compare the original baseline, existing TAVCI, CRN-assisted TAVCI, and existing E/F/G conditions fairly.

## Available benchmark evidence

- RePOPE supplies 2,201 object-existence questions from 229 images. It does not label a caption's attributes, counts, relations, actions, completeness, or newly recovered supported details.
- M-HalDetect supplies 5,307 binary usable human-labelled spans from 250 images. Its spans come from InstructBLIP responses, but the Phase 31 experiment did not generate matched TAVCI/E/F/G reconstructions or independently verify each reconstructed atomic claim under equal human-review budgets.
- The FaithScore sample has 180 answers across 30 images, but only one source image overlaps RePOPE and that image is absent from the caption-complete RePOPE subset. The official FaithScore implementation could not run in the available environment. The single overlap is not a meaningful shared evaluation subset.

The RePOPE and M-HalDetect score tables do measure detection and prioritization, including recall at fixed review budgets. Those scores are not caption reconstruction metrics. They do not establish unsupported claims removed, supported claims preserved, recovered details, incorrect additions, factual precision/recall of reconstructed captions, completeness, or abstention rates.

## Decision for the application

The new checkpoint is not integrated. On both benchmark tasks, logistic regression is at least as strong as the CRN, and neither task validates the app's general caption reconstruction workflow. Standard Analyse remains unchanged and DA-CNN remains experimental and disabled by default.

For a future reconstruction comparison, retain the CRN as a review-priority signal only. Every candidate claim must pass original-image verification before it can enter a final caption. Compare baseline, existing TAVCI and CRN-assisted reconstructions on the same independently annotated image-caption cases and use equal verification budgets.
