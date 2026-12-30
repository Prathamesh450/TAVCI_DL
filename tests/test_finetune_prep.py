import json

from src.finetune_prep import baseline_gate, validate_jsonl


def _rec(**kw):
    r = {"image": "a.jpg", "messages": [{"role": "user", "content": "Describe."}, {"role": "assistant", "content": "A cat."}], "source": "own photo"}
    r.update(kw)
    return json.dumps(r)


def test_dataset_validation(tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"x")
    good = tmp_path / "g.jsonl"
    good.write_text(_rec() + "\n")
    assert validate_jsonl(good, tmp_path)["ok"]
    bad = tmp_path / "b.jsonl"
    bad.write_text(_rec(image="missing.jpg") + "\n" + _rec(messages=[{"role": "assistant", "content": "x"}]) + "\n" + _rec(source="") + "\n{oops\n")
    rep = validate_jsonl(bad, tmp_path)
    assert not rep["ok"] and rep["n_problems"] >= 4


def test_gate_blocks_without_a_measured_baseline(tmp_path):
    ok, why = baseline_gate(tmp_path)
    assert not ok and len(why) == 3


def test_gate_opens_only_with_real_results_and_failure_cases(tmp_path):
    (tmp_path / "results" / "smoke").mkdir(parents=True)
    (tmp_path / "results" / "smoke" / "s.json").write_text(json.dumps({"result_kind": "plumbing_test_random_weights"}))
    assert not baseline_gate(tmp_path)[0]
    (tmp_path / "results" / "smoke" / "s.json").write_text(json.dumps({"result_kind": "actual_inference"}))
    (tmp_path / "results" / "category_eval" / "r").mkdir(parents=True)
    (tmp_path / "results" / "category_eval" / "r" / "meta.json").write_text(json.dumps({"result_kind": "actual_inference"}))
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "FAILURE_CASES.md").write_text("\n".join(f"## Case {i}\n- x" for i in range(1, 5)))
    ok, why = baseline_gate(tmp_path)
    assert not ok and "4 confirmed" in why[0]
    (tmp_path / "docs" / "FAILURE_CASES.md").write_text("\n".join(f"## Case {i}\n- x" for i in range(1, 6)))
    assert baseline_gate(tmp_path) == (True, [])
