# Application and model architecture

## Application flow

1. The user supplies an image and selects a local caption generator.
2. TAVCI generates a baseline caption and, when enabled, captions for selected transformed views.
3. Claim extraction and trajectory analysis record each claim's presence, absence, and instability across views.
4. Original-image evidence adapters can add OWLv2, CLIP, OCR, and verifier signals. Missing evidence is represented separately from negative evidence.
5. The optional CRN assigns an inspection priority. It does not establish truth.
6. Candidate caption changes pass the application's original-image evidence and abstention rules. A draft is not a factuality guarantee.

The Standard Visual Understanding flow remains independent of the experimental learned models. DA-CNN and CRN are optional experimental components.

## DA-CNN

The default `DACNN` input is a three-channel image resized to 160 by 160. Four convolution blocks use 24, 40, 64, and 96 channels. Each block has two 3 by 3 convolutions with batch normalization and ReLU; max pooling follows the first three blocks. The spatial sequence is 160, 80, 40, 20, and 20 after adaptive average pooling. The resulting 96-value representation feeds dropout and three heads: five degradation classes, one sigmoid severity estimate, and four tanh enhancement-benefit estimates. The default model has 228,882 parameters.

Training combines cross-entropy for degradation class, Smooth L1 for severity, and masked Smooth L1 for benefit targets. The default configuration uses AdamW, 40 epochs, batches of 32, learning rate 0.001, weight decay 0.0001, gradient clipping, a validation-loss scheduler, and early stopping (patience 8, seed 17). The benefit target is a proxy made from detector and CLIP changes, not a human judgement of image quality. The Phase 28 measured-benefit experiment did not beat simple baselines; see the report and inventory before using the checkpoint.

## CRN

The application schema contains 29 numeric features covering claim/view occurrence and instability, original-caption agreement, detector and CLIP signals, missing-evidence flags, OCR consistency, degradation, and claim category. The application CRN maps 29 inputs through 64 and 32 hidden units to one logit with batch normalization, ReLU, and dropout. It has 4,225 parameters. Its score is a prioritization signal.

Phase 31 benchmark variants are separate research models. The RePOPE full-feature model uses 40 inputs (29 core plus 11 benchmark caption-view features) and the same 64/32 hidden widths; it has 4,929 parameters. M-HalDetect lacks transformed-caption features, so those values are recorded as missing. The Phase 31 evaluation did not show an advantage over logistic regression, and these benchmark checkpoints were not integrated into the application.

The Phase 30 application checkpoint used AI-produced visual annotations as weak labels. It is experimental and is not independently human-validated. Do not describe it as an independently supervised model.

## Pretrained components

Caption generators, OWLv2, and CLIP are pretrained third-party models. They are not TAVCI-trained networks. Weights and executable model servers are intentionally absent from this source release. Model terms and local setup are summarized in [third-party notices](../THIRD_PARTY_NOTICES.md) and [installation](INSTALLATION.md).

