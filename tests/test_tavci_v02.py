"""TAVCI v0.2 identity, alignment and configuration regressions."""
from src.tavci import align_claims, build_tavci_report, rank_targeted_claims, same_semantic_slot
from src.understanding_pipeline import CandidateOutcome, UnderstandingConfig
from src.vision_types import Claim, ClaimVerdict, K_ACTION, K_ATTRIBUTE, K_OBJECT, K_RELATION, SUPPORTED, UNSUPPORTED


def claim(view, kind, subject, value, *, text=None, obj="", polarity=1, entity="", prop=""):
    return Claim("c1", text or f"{subject} {value}", kind, subject, value, obj, "medium", "", view,
                 polarity=polarity, entity_id=entity, property_name=prop)


def verdict(c, status):
    return ClaimVerdict(c, status, True, .7 if status == SUPPORTED else 0.0,
                        0.0 if status == SUPPORTED else .7, [], "independent test evidence")


def outcomes(original_claims, transformed_claims, original_status, transformed_status):
    return {
        "original": CandidateOutcome("original", "original caption", original_claims,
                                     [verdict(c, s) for c, s in zip(original_claims, original_status)], 0, 0, 0),
        "gamma": CandidateOutcome("gamma", "transformed caption", transformed_claims,
                                  [verdict(c, s) for c, s in zip(transformed_claims, transformed_status)], 0, 0, 0),
    }


def test_red_supported_blue_unsupported_verdicts_are_separate():
    red = claim("original", K_ATTRIBUTE, "car", "red")
    blue = claim("gamma", K_ATTRIBUTE, "car", "blue")
    report = build_tavci_report(outcomes([red], [blue], [SUPPORTED], [UNSUPPORTED]), "original", {})
    assert report["claims"][0]["individual_verdict"] == SUPPORTED
    assert report["claims"][1]["individual_verdict"] == UNSUPPORTED
    assert report["claim_groups"][0]["trajectory_state"] == "conflicting"


def test_blue_supported_red_unsupported_verdicts_are_separate():
    blue = claim("original", K_ATTRIBUTE, "car", "blue")
    red = claim("gamma", K_ATTRIBUTE, "car", "red")
    report = build_tavci_report(outcomes([blue], [red], [SUPPORTED], [UNSUPPORTED]), "original", {})
    assert [x["individual_verdict"] for x in report["claims"]] == [SUPPORTED, UNSUPPORTED]


def test_conflicting_object_labels_align_only_with_explicit_same_entity():
    car = claim("original", K_OBJECT, "car", "car", entity="object-1")
    truck = claim("gamma", K_OBJECT, "truck", "truck", entity="object-1")
    assert same_semantic_slot(car, truck)
    groups, _ = align_claims({"original": [car], "gamma": [truck]})
    assert len(groups) == 1 and groups[0].state == "conflicting"
    other = claim("gamma", K_OBJECT, "truck", "truck", entity="object-2")
    assert not same_semantic_slot(car, other)


def test_conflicting_actions_align_on_known_action_family():
    sit = claim("original", K_ACTION, "person", "sit")
    stand = claim("gamma", K_ACTION, "person", "stand")
    groups, _ = align_claims({"original": [sit], "gamma": [stand]})
    assert len(groups) == 1 and groups[0].state == "conflicting"


def test_conflicting_spatial_relations_are_kept_separate():
    left = claim("original", K_RELATION, "cup", "left of", obj="plate")
    right = claim("gamma", K_RELATION, "cup", "right of", obj="plate")
    groups, occurrences = align_claims({"original": [left], "gamma": [right]})
    assert len(groups) == 1 and groups[0].state == "conflicting"
    assert len(occurrences) == 2


def test_negated_and_positive_claims_have_distinct_identity():
    yes = claim("original", K_OBJECT, "dog", "dog", polarity=1)
    no = claim("gamma", K_OBJECT, "dog", "dog", polarity=-1)
    assert yes.assertion_key != no.assertion_key
    groups, _ = align_claims({"original": [yes], "gamma": [no]})
    assert groups[0].state == "conflicting"


def test_identical_assertion_with_different_surface_wording_aligns_and_matches():
    a = claim("original", K_ATTRIBUTE, "car", "red", text="The car is red.")
    b = claim("gamma", K_ATTRIBUTE, "car", "red", text="A red automobile.")
    assert a.assertion_key == b.assertion_key
    report = build_tavci_report(outcomes([a], [b], [SUPPORTED], [SUPPORTED]), "original", {})
    assert len(report["claim_groups"]) == 1
    assert [row["individual_verdict"] for row in report["claims"]] == [SUPPORTED, SUPPORTED]


def test_same_subject_attribute_different_values_group_but_do_not_merge():
    a = claim("original", K_ATTRIBUTE, "car", "red")
    b = claim("gamma", K_ATTRIBUTE, "car", "blue")
    groups, occurrences = align_claims({"original": [a], "gamma": [b]})
    assert len(groups) == 1 and len(occurrences) == 2
    assert a.assertion_key != b.assertion_key


def test_multiple_claims_from_one_view_are_preserved():
    red = claim("original", K_ATTRIBUTE, "car", "red")
    parked = claim("original", K_ACTION, "car", "park")
    groups, occurrences = align_claims({"original": [red, parked]})
    assert len(groups) == 2 and len(occurrences) == 2


def test_conflicting_claims_across_multiple_transformed_views_are_preserved():
    red = claim("original", K_ATTRIBUTE, "car", "red")
    blue = claim("gamma", K_ATTRIBUTE, "car", "blue")
    green = claim("sharpened", K_ATTRIBUTE, "car", "green")
    groups, occurrences = align_claims({"original": [red], "gamma": [blue], "sharpened": [green]})
    assert len(groups) == 1 and groups[0].state == "conflicting"
    assert len(groups[0].conflict_pairs) == 3 and len(occurrences) == 3


def test_enabling_tavci_does_not_change_effort_or_enhancement_settings():
    base = UnderstandingConfig(mode="fast", enable_enhancement=False, enable_tavci=False)
    tavci = UnderstandingConfig(mode="fast", enable_enhancement=False, enable_tavci=True)
    assert base.mode == tavci.mode == "fast"
    assert base.enable_enhancement == tavci.enable_enhancement is False


def test_prioritized_target_is_not_reported_as_an_inspection_without_an_attempt():
    target = claim("gamma", K_OBJECT, "character", "character")
    choice = {"claim": target, "assertion_key": target.assertion_key, "view": "gamma", "group_id": "g1",
              "heuristic_priority": 4, "priority_components": {"uncertain": 2},
              "selection_reasons": ["uncertain"], "estimated_cost": "low"}
    report = build_tavci_report(outcomes([claim("original", K_OBJECT, "character", "character")],
                                          [target], [SUPPORTED], [SUPPORTED]), "original", {},
                                targeted_selection=[choice])
    row = report["targeted_inspections"][0]
    assert row["inspection_status"] == "prioritized_not_attempted"
    assert row["inspection_ran"] is False and row["inspection_completed"] is False
    assert row["calls_used"] == 0 and row["inspected_image"] is None


def test_efg_selectors_share_unique_pool_and_f_excludes_transformation_features():
    original = [claim("original", K_ATTRIBUTE, "car", "red"),
                claim("original", K_OBJECT, "tree", "tree"),
                claim("original", K_OBJECT, "person", "person")]
    transformed = [claim("gamma", K_ATTRIBUTE, "car", "blue"),
                   claim("gamma", K_OBJECT, "sword", "sword"),
                   claim("sharpened", K_OBJECT, "sword", "sword"),
                   claim("gamma", K_OBJECT, "dog", "dog")]
    groups, _ = align_claims({"original": original, "gamma": transformed[:3],
                              "sharpened": transformed[2:3]})
    original_verdicts = [verdict(c, UNSUPPORTED) for c in original]
    e, pool_e = rank_targeted_claims(groups, original_verdicts, 20, original_claims=original, strategy="tavci")
    f, pool_f = rank_targeted_claims(groups, original_verdicts, 20, original_claims=original,
                                     strategy="uncertainty_only")
    g, pool_g = rank_targeted_claims(groups, original_verdicts, 20, original_claims=original,
                                     strategy="random", random_seed=5)
    keys = lambda rows: {x["assertion_key"] for x in rows}
    assert keys(pool_e) == keys(pool_f) == keys(pool_g)
    assert len(keys(pool_e)) == len(pool_e)
    assert all(not ({"cross_view_conflict", "transformation_only_appearance", "disappearance"} &
                    set(x["priority_components"])) for x in f)
    assert any("cross_view_conflict" in x["priority_components"] for x in e)
    assert all(x["rank"] <= 20 for x in e + f + g)


def test_random_target_selector_is_seeded_and_deduplicates_exact_assertions():
    original = [claim("original", K_OBJECT, f"object{i}", f"object{i}") for i in range(8)]
    transformed = [claim("gamma", K_OBJECT, f"extra{i}", f"extra{i}") for i in range(8)]
    duplicate = claim("sharpened", K_OBJECT, "extra0", "extra0")
    groups, _ = align_claims({"original": original, "gamma": transformed, "sharpened": [duplicate]})
    args = (groups, [verdict(c, UNSUPPORTED) for c in original], 4)
    one, pool = rank_targeted_claims(*args, original_claims=original, strategy="random", random_seed=1)
    repeat, _ = rank_targeted_claims(*args, original_claims=original, strategy="random", random_seed=1)
    other, _ = rank_targeted_claims(*args, original_claims=original, strategy="random", random_seed=2)
    assert [x["assertion_key"] for x in one] == [x["assertion_key"] for x in repeat]
    assert [x["assertion_key"] for x in one] != [x["assertion_key"] for x in other]
    assert len(pool) == len({x["assertion_key"] for x in pool}) == 8
