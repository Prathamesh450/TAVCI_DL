# Enhancement-Aware Image Captioning Using Transformation-Aware Visual Claim Intelligence

TAVCI is a local-first research prototype for image captioning that examines whether details in a caption remain consistent across image transformations and visual evidence. It combines pretrained vision-language and evidence models with two custom-trained networks: a Degradation-Aware Convolutional Neural Network (DA-CNN) and a Claim Reliability Network (CRN).

The application can run on CPU with a supported local model. GPU is optional for normal application use. Training and the Phase 31 benchmark feature extraction were conducted on an NVIDIA RTX 4060 Laptop GPU.

> Research status: TAVCI is an experimental system. The Phase 31 CRN did not outperform the strongest logistic-regression baseline on either benchmark. The tested caption-reconstruction workflow has no end-to-end factuality evaluation. Read the results and limits below before interpreting model scores.

## Project overview

An image caption may mention an object, color, count, action, or relationship that is not visible. TAVCI turns a generated caption into smaller claims, compares how those claims appear in captions generated from transformed views, and gathers visual signals such as detector and image-text similarity scores. Selected claims can then be inspected against the original image. A claim is not admitted to a revised caption from CRN confidence or transformation agreement alone.

## Key features

- **Enhancement-aware analysis:** classical denoising, sharpening, brightness/contrast, and gamma views can be compared with the original.
- **Caption comparison:** original and transformed-image captions are checked for claim appearance, disappearance, and instability.
- **Atomic claim handling:** captions can be split into object, attribute, count, relation, action, text, and other claims.
- **Evidence-based inspection:** OWLv2, CLIP, OCR, or a selected image VLM can contribute evidence where configured. These signals are fallible.
- **Caption reconstruction:** a separate evidence-guided draft can be shown when the configured extraction and original-image assessment pass. Same-model self-assessment is model-assisted, not independent or human-verified.
- **DA-CNN:** optional custom multitask model for degradation type, severity, and measured enhancement-benefit targets.
- **CRN:** optional custom MLP that prioritizes claims for inspection. It does not decide caption admission.
- **Interactive application:** Streamlit pages for Visual Understanding, evidence inspection, performance, and export.
- **Scripted interface demo:** available when no model is installed. Its outputs are simulated and must not be presented as model predictions.

## System architecture

~~~mermaid
flowchart LR
    A[Original image] --> B[Quality checks and optional classical transforms]
    A --> C[Pretrained VLM caption of original]
    B --> D[Captions of selected transformed views]
    E[DA-CNN optional] -. recommends views .-> B
    C --> F[Atomic claim extraction]
    D --> G[Claim trajectories across views]
    F --> G
    G --> H[Pre-inspection evidence features]
    I[Original-image OWLv2 / CLIP / OCR signals] --> H
    J[CRN optional] -. ranks inspection priority .-> K[Targeted claim inspection]
    H --> J
    K --> L[Original-image verification gate]
    A --> L
    L --> M[Evidence-guided caption draft]
    L --> N[Evidence ledger and exports]
    C --> M
    M --> N
~~~

DA-CNN recommendations and CRN rankings are optional experimental inputs. Original-image evidence remains necessary for claim admission. The full architecture and tensor shapes are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Deep learning contribution

### DA-CNN

The default CNN receives an RGB image resized to 160 × 160. Four convolutional blocks use 24, 40, 64, and 96 channels. Each block has two 3 × 3 convolutions, batch normalization, and ReLU; max pooling follows the first three blocks. Adaptive average pooling and shared dropout feed three heads:

1. five-way degradation classification (clean, noisy, low light, blurred, low contrast);
2. one sigmoid severity value;
3. four tanh enhancement-benefit predictions.

The multitask objective is weighted cross-entropy plus Smooth L1 severity loss plus masked Smooth L1 benefit loss. The default training configuration uses AdamW, a 0.001 learning rate, 1e-4 weight decay, a ReduceLROnPlateau scheduler, gradient clipping, and validation-loss early stopping. The implementation also contains hybrid-statistics and CLIP-transfer variants used in later experiments.

### CRN

The application feature schema has 29 numerical pre-inspection features. They represent claim presence across views, instability, original-caption agreement, detector and CLIP evidence, missing-evidence flags, degradation indicators, OCR consistency, and claim category. The Phase 31 RePOPE task adds 11 benchmark caption-view features, giving 40 inputs for its full model. M-HalDetect did not have transformed-caption features, so its CRN treats those fields as missing.

The CRN is a fully connected network: input → 64 units → 32 units → one logit, with batch normalization, ReLU, and 0.20 dropout on hidden layers. Training uses weighted binary cross-entropy with logits, AdamW, validation-based early stopping, and a separate calibration split. Its score ranks verification work; it is not a substitute for original-image verification.

These networks are custom project models. SmolVLM, Qwen, OWLv2, and CLIP are pretrained components and are not TAVCI-trained networks. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for actual layers, dimensions, loss functions, and training details.

## Research results

The saved Phase 31 test comparisons are task-specific. RePOPE questions, M-HalDetect response spans, and FaithScore atomic facts are different annotation units; they were not pooled.

| Benchmark and method | Held-out unit | Average precision | Accuracy | F1 |
|---|---:|---:|---:|---:|
| RePOPE full-feature logistic regression | 303 object-existence questions | 0.99266 | 0.9175 | 0.9458 |
| RePOPE full CRN | 303 object-existence questions | 0.99256 | 0.9175 | 0.9458 |
| M-HalDetect full-feature logistic regression | 839 labelled spans | 0.48831 | 0.6734 | 0.5886 |
| M-HalDetect full CRN | 839 labelled spans | 0.48621 | 0.6126 | 0.5377 |

RePOPE’s test subset contains 224 incorrect questions out of 303, so its high AP must be read with that class prevalence and the modest recall at a 10% review budget. The CRN-minus-logistic AP differences were -0.000087 (95% family-bootstrap CI [-0.000471, 0.000290]) for RePOPE and -0.000505 (95% CI [-0.026713, 0.033464]) for M-HalDetect. Neither establishes a neural advantage. A no-category CRN had a slightly higher M-HalDetect AP point estimate (0.48922), but lower accuracy/F1 than logistic regression and a paired AP interval that includes zero.

The DA-CNN’s measured-benefit held-out run used 70 rows: degradation accuracy 55.7%, severity MAE 0.1912, benefit MAE 0.04593, and top-one recommendation accuracy 15.7%. A constant per-operator mean baseline achieved benefit MAE 0.02835 and top-one accuracy 38.6%. A separate incomplete-label run achieved 60.4% degradation accuracy, below the 74.1% image-statistics-plus-logistic baseline. These findings do not support learned enhancement selection yet.

Ablations did not show a measurable transformation-aware improvement on RePOPE: full CRN versus original-image-only had an AP difference of 0.000173 with a 95% family-bootstrap CI [-0.000650, 0.000903]. M-HalDetect had no transformed-caption features and cannot answer that question. Full metric tables, confidence intervals, confusion counts, and plots are under [research/TAVCI_Deep_Learning/phase31_benchmark_supervised/results](research/TAVCI_Deep_Learning/phase31_benchmark_supervised/results).

Official FaithScore execution did not run because its required model/API resources were unavailable. No end-to-end caption-reconstruction comparison was run. TAVCI therefore makes no measured caption-improvement claim. The full account is in the [Phase 31 research report](research/TAVCI_Deep_Learning/phase31_benchmark_supervised/PHASE31_RESEARCH_REPORT.md).

## Installation and quick start

The primary documented target is Windows with PowerShell and Python 3.11. Linux and macOS operation has not been validated. A CPU PyTorch installation is sufficient for the local application and inference-capable CPU models. CUDA is optional and is used by the recorded research training runs.

~~~powershell
cd TAVCI_Submission
python --version # use Python 3.11
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt -r requirements/ui.txt
python -m streamlit run app.py
~~~

For tests and research evaluation, install the optional groups:

~~~powershell
python -m pip install -r requirements/dev.txt -r requirements/eval.txt
python -m pytest -q
~~~

The app does not silently download models. For a simple demonstration, SmolVLM through Transformers is the recommended local path; run python scripts/download_smolvlm.py to install its pinned snapshot. Qwen GGUF CPU setup is optional and requires the exact model/projector files and matching llama.cpp server described in the installation guide. The 20 custom-trained TAVCI checkpoints are included under research; large pretrained weights and the server executable are not bundled.

Release validation details are recorded in [docs/VALIDATION_STATUS.md](docs/VALIDATION_STATUS.md).

## How to use the application

1. Start Streamlit with the command above and open the local URL printed in the terminal.
2. Choose **Visual Understanding** in Streamlit navigation.
3. Select **Standard Visual Understanding** and **Configured models**.
4. Select an installed local vision-language model. If using the Qwen GGUF CPU profile, start its server from the sidebar and wait for the owned-process readiness check.
5. Upload a non-private image.
6. Select self-verification for the simplest local path. Self-verification reuses the caption model and is not independent verification.
7. Keep **Run four-view TAVCI analysis** enabled to compare the original with denoised, sharpened, brightness/contrast, and gamma views. Enhancement candidates are separately configurable.
8. Click **Analyse**. The page generates captions and claim-level signals under the configured call and resource limits.
9. Inspect the **Inspection** and **Evidence ledger** tabs. Uncertain claims can remain unresolved; a missing detector hit is not by itself proof of falsity.
10. Compare the original and any evidence-guided revised draft in **Description**. The app keeps raw and revised captions distinct; a change is not a measured accuracy improvement.
11. Open **Export** and choose from the formats available for that run.

The Phase 30 CRN can be selected only as an explicit software experiment. Its checkpoint was trained with AI visual annotations as weak supervision. It is not a research-eligible general caption-claim model; the Phase 31 benchmark checkpoints were not integrated into the application because the benchmark tasks do not validate general caption reconstruction.

## Limitations and future scope

- The Phase 28 DA-CNN did not beat simple baselines on the reported held-out tasks.
- Phase 31’s full CRN did not beat full-feature logistic regression on either benchmark.
- RePOPE is object-existence detection and its Phase 31 caption-complete subset is not a random sample; the same public rows were explored in Phase 29 with a different split.
- M-HalDetect evaluates human-labelled spans from model responses, not TAVCI-generated atomic caption claims. The selected subset uses source-train rows because the local mirror lacked validation image shards.
- AI-generated Phase 30 labels remain weak supervision, separate from benchmark labels.
- Transformation-aware features did not show a measurable gain on the available RePOPE test; M-HalDetect lacked those features.
- FaithScore and end-to-end caption improvement remain unevaluated in this project.
- Stronger evidence would require larger, image-family-disjoint data and matched human-reviewed caption-reconstruction comparisons with equal verification budgets.

## Repository structure

- app.py and pages/: Streamlit application.
- src/: image analysis, captioning, evidence, verification, and UI services.
- configs/ and schemas/: example runtime and research configurations plus validation schemas.
- models/: instructions for local pretrained model assets; large third-party weights are not bundled. Custom-trained TAVCI checkpoints are listed under research/.
- scripts/: explicit model setup, smoke, hardware, and experiment utilities.
- research/TAVCI_Deep_Learning/: custom networks, training/evaluation, checkpoints, benchmark splits, reports, and figures.
- docs/: installation, usage, architecture, troubleshooting, and release guidance.
- submission/: location instructions for the report and presentation you will add.
- tests/: software regression tests.

See [research/README.md](research/README.md) for the research file index and [docs/GITHUB_RELEASE.md](docs/GITHUB_RELEASE.md) before publishing.

## References and acknowledgements

- RePOPE corrected object-existence annotations: [official repository](https://github.com/YanNeu/RePOPE), [dataset card](https://huggingface.co/datasets/MM-Hallu/RePOPE), [paper](https://arxiv.org/abs/2504.15707).
- M-HalDetect human-labelled response spans: [official repository and terms](https://github.com/hendryx-scale/mhal-detect), [dataset card](https://huggingface.co/datasets/MM-Hallu/mhal-detect), [paper](https://arxiv.org/abs/2308.06394).
- FaithScore: [official implementation](https://github.com/bcdnlp/FAITHSCORE), [ACL Findings paper](https://aclanthology.org/2024.findings-emnlp.290/).
- Open Images and Localized Narratives: [Open Images licensing notes](https://github.com/openimages/dataset/blob/main/READMEV2.md), [Open Images V4](https://storage.googleapis.com/openimages/web/download_v4.html), [Localized Narratives](https://google.github.io/localized-narratives/).
- Pretrained local VLMs: [SmolVLM-Instruct model card](https://huggingface.co/HuggingFaceTB/SmolVLM-Instruct), [Qwen2.5-VL-3B model card and license](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct).
- Evidence models and implementation libraries: [OWLv2](https://huggingface.co/google/owlv2-base-patch16-ensemble), [CLIP](https://huggingface.co/openai/clip-vit-base-patch32), [PyTorch](https://pytorch.org/), [Transformers](https://github.com/huggingface/transformers), [Streamlit](https://streamlit.io/), [llama.cpp](https://github.com/ggml-org/llama.cpp).

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [LICENSE_RECOMMENDATION.md](LICENSE_RECOMMENDATION.md) for release terms.
