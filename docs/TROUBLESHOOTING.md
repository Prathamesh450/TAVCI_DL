# Troubleshooting

## “generation model is not ready”

Choose a configured local model and make sure its files are present. For GGUF mode, verify the configured `llama-server.exe`, model, projector, and port profile. TAVCI does not adopt an unrelated process listening on the same port. The app does not silently download models.

## “Upload a valid image before analysis”

Select a supported image file in the Visual Understanding page before pressing **Analyse**. If the upload control is empty, no caption request can run.

## Checkpoint refused because labels are not independently reviewed

This guard means the checkpoint metadata identifies AI-generated or otherwise ineligible labels. Phase 30 is weak supervision and is not an independently reviewed human-label checkpoint. It can be inspected only through the explicit experimental route. Do not relabel it as human-supervised. Phase 31 benchmark checkpoints are task-specific and were not integrated as general caption-claim models.

## Missing local checkpoint

The optional DA-CNN path defaults to the included small Phase 28 measured-benefit checkpoint. Other checkpoint locations can be provided using `TAVCI_DA_CNN_CHECKPOINT` or `TAVCI_CRN_CHECKPOINT`. The small custom-trained checkpoints in this submission are tracked by Git. Large third-party model weights remain local and ignored.

## Import or dependency errors

Activate the project virtual environment first, then install the base and UI requirements. Install `requirements/dev.txt` for pytest. On Windows, choose CPU or CUDA PyTorch wheels intentionally and verify with `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`.

