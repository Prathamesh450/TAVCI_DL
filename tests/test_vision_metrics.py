import math

import pytest

from src.vision_metrics import (anls, bootstrap_ci, cer, chair, claim_precision_recall, exact_match, levenshtein, mc_accuracy,
                                mentioned_classes, paired_bootstrap, relaxed_correct, selective_accuracy, unavailable_metrics,
                                weak_ground_truth, wer)


def test_mentions_synonyms_plurals_multiword_and_ambiguity():
    assert mentioned_classes("Two men ride bikes past a fire hydrant") == ["person", "bicycle", "fire hydrant"]
    m = mentioned_classes("Two men ride bikes past a fire hydrant and a hot dog stand")
    assert m == ["person", "bicycle", "fire hydrant", "hot dog"]
    assert mentioned_classes("a mouse next to an orange", strict=True) == []
    assert mentioned_classes("a mouse next to an orange", strict=False) == ["mouse", "orange"]
    assert mentioned_classes("a sofa and a television") == ["couch", "tv"]


def test_chair_counts():
    caps = ["A dog and a frisbee on a couch", "A man rides a bike"]
    gts = [{"dog", "frisbee"}, {"person", "bicycle"}]
    r = chair(caps, gts)
    assert r["n_mentions"] == 5 and r["n_hallucinated_mentions"] == 1          # 'couch' is not in the GT
    assert r["chair_i"] == pytest.approx(0.2) and r["chair_s"] == pytest.approx(0.5) and r["object_recall"] == pytest.approx(1.0)


def test_weak_gt_from_references():
    gt = weak_ground_truth(["A boy plays with a dog.", "A child and his puppy run."])
    assert gt == {"person", "dog"}


def test_edit_distance_metrics():
    assert levenshtein("kitten", "sitting") == 3 and cer("abcd", "abxd") == 0.25 and wer("a b c d", "a x c d") == 0.25
    assert anls("Hello", ["hello"]) == 1.0 and anls("xyz", ["hello"]) == 0.0 and 0.5 < anls("helo", ["hello"]) < 1.0


def test_relaxed_accuracy_and_em():
    assert relaxed_correct("102", "100") and not relaxed_correct("110", "100") and relaxed_correct("Blue", "blue") and not relaxed_correct("red", "blue")
    assert exact_match("The Dog.", "the dog") and mc_accuracy(["A", "b"], ["A", "C"]) == 0.5


def test_claim_pr_selective_and_bootstrap():
    r = claim_precision_recall([("a", True), ("b", False), ("c", True)], 4)
    assert r["precision"] == pytest.approx(2 / 3) and r["recall"] == pytest.approx(0.5)
    sel = selective_accuracy([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 1], (1.0, 0.5))
    assert sel[0.5] == 1.0 and sel[1.0] == 0.75
    m, lo, hi = bootstrap_ci([0.0, 1.0] * 50)
    assert lo < m < hi and 0.35 < lo and hi < 0.65
    pb = paired_bootstrap([1, 1, 1, 0.9] * 10, [0, 0, 0, 0.1] * 10)
    assert pb["mean_diff"] > 0.5 and pb["p_a_not_better"] < 0.01


def test_unavailable_metrics_are_reported_honestly():
    assert "SPICE" in unavailable_metrics() and "not run" in unavailable_metrics()["SPICE"]
