from __future__ import annotations

import torch
from PIL import Image

from research.TAVCI_Deep_Learning.data import split_group
from research.TAVCI_Deep_Learning.models import DEGRADATION_CLASSES
from research.TAVCI_Deep_Learning.scripts.evaluate_dacnn_baselines import fixed_rule
from research.TAVCI_Deep_Learning.scripts.measure_enhancement_benefits import box_iou, measure_objects
from research.TAVCI_Deep_Learning.scripts.prepare_phase28_da_data import _is_valid_image


def test_phase28_four_way_group_split_is_stable_and_named() -> None:
    rows = [split_group(f"flickr:{index}", seed=2801, ratios=(0.60, 0.15, 0.10, 0.15)) for index in range(500)]
    assert set(rows) == {"train", "validation", "calibration", "test"}
    assert split_group("flickr:family-a", seed=2801, ratios=(0.60, 0.15, 0.10, 0.15)) == split_group(
        "flickr:family-a", seed=2801, ratios=(0.60, 0.15, 0.10, 0.15))


def test_iou_is_exact_for_matching_box() -> None:
    assert box_iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert box_iou([0, 0, 10, 10], [10, 10, 20, 20]) == 0.0


def test_object_f1_counts_duplicate_detection_as_false_positive() -> None:
    class Processor:
        def __call__(self, **kwargs):
            return {"input_ids": torch.tensor([[1]])}

        def post_process_grounded_object_detection(self, output, *, target_sizes, threshold, text_labels):
            return [{"labels": torch.tensor([0, 0]),
                     "boxes": torch.tensor([[10.0, 10.0, 50.0, 50.0], [60.0, 60.0, 80.0, 80.0]])}]

    class Model:
        def __call__(self, **kwargs):
            return object()

    source = {"objects": [{"label_id": "/m/cat", "label": "cat", "bbox_xyxy_normalized": [0.1, 0.1, 0.5, 0.5]}]}
    score, details = measure_objects(Model(), Processor(), Image.new("RGB", (100, 100)), source,
                                     torch.device("cpu"), 0.1)
    assert score == 2 / 3
    assert details["tp"] == 1 and details["fp"] == 1 and details["fn"] == 0


def test_fixed_rule_uses_documented_low_light_threshold() -> None:
    stats = [80.0, 15.0, 100.0, 200.0, 4.0, 35.0, 0.0, 0.0]
    assert fixed_rule(stats) == DEGRADATION_CLASSES.index("low_light")


def test_phase28_resume_rejects_truncated_png(tmp_path) -> None:
    valid = tmp_path / "valid.png"
    Image.new("RGB", (8, 8), "white").save(valid)
    assert _is_valid_image(valid)

    truncated = tmp_path / "truncated.png"
    truncated.write_bytes(valid.read_bytes()[:-20])
    assert not _is_valid_image(truncated)
