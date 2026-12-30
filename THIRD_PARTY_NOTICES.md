# Third-party and dataset notices

This source tree refers to third-party models, libraries, datasets, and benchmark annotations. Their terms are separate from the TAVCI source code. No pretrained model weights, benchmark images, or external model server binary are bundled here.

| Component | Project use | Terms / provenance |
|---|---|---|
| M-HalDetect | Independently annotated response spans for Phase 31 evaluation | Annotation repository states CC BY-NC 4.0. Its Flickr/COCO image sources have separate terms. The report keeps the span labels separate from atomic caption claims. [Repository and license](https://github.com/hendryx-scale/mhal-detect) |
| RePOPE | Corrected object-existence benchmark questions | Use the official repository and dataset card terms; associated COCO images remain subject to their source terms. [Repository](https://github.com/YanNeu/RePOPE) |
| FaithScore | Official implementation inspected; full inference not run in this project | Official implementation is MIT; this does not grant rights to its model dependencies or evaluation data. [Repository](https://github.com/bcdnlp/FAITHSCORE) |
| Open Images / Localized Narratives | Earlier DA-CNN source imagery and annotations | Check image and annotation terms independently. [Open Images licensing notes](https://github.com/openimages/dataset/blob/main/READMEV2.md) |
| SmolVLM-Instruct | Optional local caption generator | Check the exact model card and revision before use or redistribution. [Model card](https://huggingface.co/HuggingFaceTB/SmolVLM-Instruct) |
| Qwen2.5-VL-3B-Instruct | Optional GGUF/local generation profile | Model repository lists the Qwen Research License. Do not assume Apache terms. [Model repository](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) |
| OWLv2, CLIP | Optional detector and image/text evidence components | Their model cards and upstream implementation licenses apply. [OWLv2](https://huggingface.co/google/owlv2-base-patch16-ensemble), [CLIP](https://huggingface.co/openai/clip-vit-base-patch32) |
| PyTorch, Transformers, Streamlit, llama.cpp | Runtime and application dependencies | Distributed under their respective upstream licenses. Review the exact versions and dependencies installed for a deployment. |

Phase 31 acquisition and annotation semantics are documented in [dataset provenance](research/TAVCI_Deep_Learning/phase31_benchmark_supervised/DATASET_PROVENANCE_AND_LICENSING.md). Do not redistribute source images or model weights solely because a local evaluation used them.

