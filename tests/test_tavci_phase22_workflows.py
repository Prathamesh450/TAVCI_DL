import csv
import hashlib
import json
from pathlib import Path

import pytest
from PIL import Image

from src import tavci_annotation_workflow as workflow
from src import tavci_freeze
from src.tavci_protocol import PROVENANCE_FIELDS, load_protocol_provenance
from src.vision_types import (canonical_inference_image_identity,
    canonical_original_image_identity, prepare_inference_image_rgb)
from src.runtime_provenance import collect_runtime_provenance, collect_software_snapshot, validate_runtime_provenance


PROTOCOL = load_protocol_provenance()


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def _project_fixture(root: Path):
    research = root / "research"
    images_dir = research / "pilot_images"
    images_dir.mkdir(parents=True)
    image = Image.new("RGB", (8, 6), (10, 20, 30))
    image_path = images_dir / "sample.png"
    image.save(image_path, format="PNG")
    encoded = image_path.read_bytes()
    file_hash = hashlib.sha256(encoded).hexdigest()
    with Image.open(image_path) as opened:
        identity = canonical_original_image_identity(opened).to_dict()
    categories = ["people_interactions", "animals", "vehicles_transport", "everyday_objects_indoor", "landscapes_outdoor", "documents_signs_visible_text"]
    dataset_rows = []
    for index in range(24):
        image_id = f"img_{index:02d}"
        dataset_rows.append({"image_id": image_id, "source_image_id": f"source_{index:02d}",
            "dataset_id": "fixture", "category": categories[index // 4], "path": "pilot_images/sample.png",
            "original_url": f"https://example.invalid/{index}", "landing_url": f"https://example.invalid/{index}/page",
            "author": "Fixture Author", "license": "CC BY 2.0", "license_url": "https://creativecommons.org/licenses/by/2.0/",
            "date_accessed_utc":"2026-11-22","source_verified": True, "rights_verified": True, "format": "PNG", "width": identity["width"],
            "height": identity["height"], "sha256": file_hash, "rgb_pixel_sha256": identity["pixel_sha256"]})
    manifest_path = research / "TAVCI_PILOT_DATASET_MANIFEST.jsonl"
    _write_jsonl(manifest_path, dataset_rows)
    run_dir = root / "results" / "run"
    run_dir.mkdir(parents=True)
    captions = {"original": "A red car is parked."}
    caption_hash = hashlib.sha256(json.dumps(captions, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    claims = [{"claim_id": "claim_1", "assertion_key": "object|car|car", "assertion_text": "A car is visible.", "claim_type": "object"}]
    pool_hash = hashlib.sha256(json.dumps(sorted(["object|car|car"]), sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    content_hash=hashlib.sha256(json.dumps(claims,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()
    context={"detector":{"ran":False},"ocr":{"ran":False}}
    context_hash=hashlib.sha256(json.dumps(context,ensure_ascii=False,sort_keys=True,separators=(",", ":")).encode("utf-8")).hexdigest()
    frozen_context={**context,"sha256":context_hash,"independence_note":"shared original-image context"}
    # The freeze snapshots the complete active software/dependency surface.
    for rel, payload in (("config.py", "FIXTURE_CONFIG = True\n"), ("app.py", "# synthetic fixture\n"),
                         ("requirements.txt", "Pillow\n"), ("requirements/lock-tested-sandbox.txt", "Pillow==fixture\n"),
                         ("configs/tavci_ablation.example.json", "{}\n"), ("configs/tavci_ablation.cuda_required.v1.json", "{}\n"),
                         ("configs/active.json", "{}\n"), ("src/model_registry.py", "# fixture\n"),
                         ("src/llama_cpp_backend.py", "# fixture\n"), ("scripts/stub.py", "# fixture\n")):
        target=root/rel; target.parent.mkdir(parents=True,exist_ok=True); target.write_text(payload,encoding="utf-8")
    from src.tavci_protocol import load_protocol_provenance
    current=load_protocol_provenance()
    protocol_files={}
    for key, source_key in (("protocol","annotation_protocol_path"),("template","annotation_template_path"),
                            ("guide","annotation_guide_path"),("analysis_plan","analysis_plan_path")):
        source=Path(current[source_key]); target=root/((Path("research/protocol")/source.name) if key in {"protocol","analysis_plan"} else (Path("docs")/source.name))
        target.parent.mkdir(parents=True,exist_ok=True); target.write_bytes(source.read_bytes()); protocol_files[key]=str(target.resolve())
    config_path=root/"configs/active.json"
    dep_paths={"requirements.txt":root/"requirements.txt","requirements/lock-tested-sandbox.txt":root/"requirements/lock-tested-sandbox.txt",
               "config.py":root/"config.py","src/model_registry.py":root/"src/model_registry.py","src/llama_cpp_backend.py":root/"src/llama_cpp_backend.py"}
    dep_hashes={rel:hashlib.sha256(path.read_bytes()).hexdigest() for rel,path in dep_paths.items()}
    source_hashes={path.relative_to(root).as_posix():hashlib.sha256(path.read_bytes()).hexdigest()
        for folder in (root/"src",root/"scripts",root/"pages") if folder.is_dir()
        for path in folder.rglob("*.py")}
    source_hashes.update({path.relative_to(root).as_posix():hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.glob("*.py")})
    config_hashes={path.relative_to(root).as_posix():hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (root/"configs").rglob("*.json")}
    records=[]; predictions=[]; run_hash="d"*64; run_uuid="11111111-1111-4111-8111-111111111111"
    for image_row in dataset_rows:
        for condition in "ABCDEFG":
            selection={**{key:PROTOCOL[key] for key in PROVENANCE_FIELDS},"strategy":{"E":"tavci","F":"uncertainty_only","G":"random"}.get(condition,"not_targeted"),
                "efg_paired_pool_valid":True,"eligible_pool_sha256":pool_hash,"eligible_claims_content_sha256":content_hash,
                "eligible_claims":json.loads(json.dumps(claims)),
                "selected_claims":[{"claim_id":"claim_1","assertion_key":"object|car|car"}],
                "target_claim_limit_k":1,"maximum_targeted_call_budget":4,"base_call_budget":8,
                "tavci_candidate_extra_call_budget":4,"enhancement_extra_call_budget":4,
                "caption_bank_sha256":caption_hash,"original_evidence_context_sha256":context_hash,
                "original_evidence_context":frozen_context,
                "random_seed":17 if condition=="G" else None}
            record={"image_id":image_row["image_id"],"image_sha256":file_hash,"condition":condition,"status":"complete",
                "run_hash":run_hash,"run_uuid":run_uuid,
                **PROTOCOL,"condition_config":{"base_call_budget":8},"raw_captions":captions,"target_selection":selection}
            records.append(record)
            predictions.append({"image_id":image_row["image_id"],"image_sha256":file_hash,"condition":condition,
                "run_hash":run_hash,"run_uuid":run_uuid,"claims":[],**{key:PROTOCOL[key] for key in PROVENANCE_FIELDS},"target_selection":selection})
    run_manifest={"schema":"tavci_ablation_run_v5","run_hash":run_hash,"run_uuid":run_uuid,
        "images":[{"image_id":row["image_id"],"sha256":file_hash} for row in dataset_rows],
        "conditions":{condition:{} for condition in "ABCDEFG"},
        "annotation_protocol_provenance":{key:PROTOCOL[key] for key in PROVENANCE_FIELDS},
        "annotation_protocol_files":protocol_files,"software_dependency_inputs":dep_hashes,
        "software_source_sha256_manifest":source_hashes,"software_configuration_sha256_manifest":config_hashes,
        "configuration":{"targeted_claim_limit":1,"image_preprocessing":"pillow-exif-transpose-to-rgb-v1; shared src.vision_types.prepare_inference_image_rgb",
            "configuration_source":{"path":str(config_path.resolve()),"sha256":hashlib.sha256(config_path.read_bytes()).hexdigest()}},
        "model":{"provider":"local","model_id":"fixture","family":"fixture"},
        "model_provenance":{},"runtime_provenance":collect_runtime_provenance(backend_description={"provider":"fixture","model_id":"fixture","remote":False,"simulated":False}),
        "implementation_versions":{"claim_parser":"parser-v1"},"selector":{"tie_breaking":"stable"}}
    (run_dir/"run_manifest.json").write_text(json.dumps(run_manifest),encoding="utf-8")
    _write_jsonl(run_dir/"records.jsonl",records); _write_jsonl(run_dir/"predictions.jsonl",predictions)
    return manifest_path,run_dir,image_path,dataset_rows,records,predictions


def test_protocol_exact_byte_hashes_and_template_hash_changes(tmp_path):
    current=load_protocol_provenance()
    assert all(current[field] for field in PROVENANCE_FIELDS)
    protocol=Path(current["annotation_protocol_path"])
    template=Path(current["annotation_template_path"])
    changed_protocol=tmp_path/"protocol.json"; changed_protocol.write_bytes(protocol.read_bytes()+b" ")
    changed_template=tmp_path/"template.csv"; changed_template.write_bytes(template.read_bytes()+b"\n")
    assert load_protocol_provenance(changed_protocol,template)["annotation_protocol_sha256"] != current["annotation_protocol_sha256"]
    assert load_protocol_provenance(protocol,changed_template)["annotation_template_sha256"] != current["annotation_template_sha256"]
    malformed_template=tmp_path/"malformed_template.csv"
    malformed_template.write_bytes(template.read_bytes().replace(b"caption_alignment_version,",b"caption_alignment_version\\n,"))
    with pytest.raises(ValueError,match="malformed"):
        load_protocol_provenance(protocol,malformed_template)


def test_freeze_validation_build_and_verify_with_complete_synthetic_inputs(tmp_path, monkeypatch):
    manifest,run_dir,_,_,_,_=_project_fixture(tmp_path)
    monkeypatch.setattr(tavci_freeze,"PROJECT_ROOT",tmp_path)
    report=tavci_freeze.validate_freeze_inputs(manifest,run_dir)
    assert report["ready"] is True
    output=tmp_path/"freeze.json"
    freeze=tavci_freeze.build_freeze(manifest,run_dir,output)
    assert freeze["freeze_id"].startswith("tavci-freeze-v2-") and len(freeze["images"])==24
    assert tavci_freeze.verify_freeze(output)["valid"] is True
    with pytest.raises(FileExistsError): tavci_freeze.build_freeze(manifest,run_dir,output)


@pytest.mark.parametrize("added_path",["src/new_policy.py","configs/new_active.json"])
def test_freeze_verifier_rejects_new_source_or_configuration_files(tmp_path,monkeypatch,added_path):
    manifest,run_dir,_,_,_,_=_project_fixture(tmp_path)
    monkeypatch.setattr(tavci_freeze,"PROJECT_ROOT",tmp_path)
    output=tmp_path/"freeze.json"
    tavci_freeze.build_freeze(manifest,run_dir,output)
    added=tmp_path/added_path; added.parent.mkdir(parents=True,exist_ok=True); added.write_text("# added after freeze\n" if added.suffix==".py" else "{}\n",encoding="utf-8")
    verification=tavci_freeze.verify_freeze(output)
    assert verification["valid"] is False
    assert any("current software environment" in issue for issue in verification["issues"])


def test_freeze_environment_records_model_asset_ids_and_hashes_without_paths(tmp_path,monkeypatch):
    manifest,run_dir,_,_,_,_=_project_fixture(tmp_path)
    monkeypatch.setattr(tavci_freeze,"PROJECT_ROOT",tmp_path)
    manifest_path=run_dir/"run_manifest.json"
    run_manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
    run_manifest["model_provenance"]={"catalogue_key":"gguf-qwen2.5-vl-3b",
        "original_model_id":"Qwen/Qwen2.5-VL-3B-Instruct","original_revision":"immutable-revision",
        "gguf_repo":"fixture/repo","gguf_revision":"immutable-gguf-commit","quantization":"Q4_K_M",
        "files":{"model":{"filename":"model-Q4_K_M.gguf","exists":True,"sha256":"a"*64,"path":"private/local/path"},
                 "projector":{"filename":"mmproj-Q8_0.gguf","exists":True,"sha256":"b"*64,"path":"private/local/path"}}}
    manifest_path.write_text(json.dumps(run_manifest),encoding="utf-8")
    freeze=tavci_freeze.build_freeze(manifest,run_dir,tmp_path/"freeze.json")
    model=freeze["software_environment"]["model_weight_hashes_when_available"]
    assert model["original_model_id"]=="Qwen/Qwen2.5-VL-3B-Instruct"
    assert model["original_revision"]=="immutable-revision"
    assert model["files"]["model"]["filename"]=="model-Q4_K_M.gguf"
    assert model["artifact_hashes"]["files.model.sha256"]=="a"*64
    assert "path" not in json.dumps(model).lower()


@pytest.mark.parametrize("mutation,expected", [
    ("protocol", "annotation_protocol_sha256"), ("caption", "caption-bank hashes"),
    ("context", "original-evidence context hashes"),
    ("pool", "eligible-pool records"), ("k", "K mismatch"), ("duplicate_claim", "duplicate claim IDs"),
    ("missing_claim", "eligible-pool records"),
])
def test_freeze_validator_rejects_provenance_and_pairing_mismatches(tmp_path, mutation, expected):
    manifest,run_dir,_,_,records,_=_project_fixture(tmp_path)
    e_record=next(row for row in records if row["image_id"]=="img_00" and row["condition"]=="E")
    f_record=next(row for row in records if row["image_id"]=="img_00" and row["condition"]=="F")
    if mutation=="protocol": f_record["annotation_protocol_sha256"]="0"*64
    if mutation=="caption": f_record["target_selection"]["caption_bank_sha256"]="0"*64
    if mutation=="context": f_record["target_selection"]["original_evidence_context_sha256"]="0"*64
    if mutation=="pool": f_record["target_selection"]["eligible_claims"][0]["assertion_text"]="Different text"
    if mutation=="k": f_record["target_selection"]["target_claim_limit_k"]=2
    if mutation=="duplicate_claim": e_record["target_selection"]["eligible_claims"].append(e_record["target_selection"]["eligible_claims"][0])
    if mutation=="missing_claim": e_record["target_selection"]["eligible_claims"]=[]
    _write_jsonl(run_dir/"records.jsonl",records)
    result=tavci_freeze.validate_freeze_inputs(manifest,run_dir)
    assert result["ready"] is False
    assert any(expected in issue for issue in result["issues"])


def test_freeze_validator_detects_image_identity_change(tmp_path):
    manifest,run_dir,image_path,_,_,_=_project_fixture(tmp_path)
    image_path.write_bytes(image_path.read_bytes()+b"changed")
    result=tavci_freeze.validate_freeze_inputs(manifest,run_dir)
    assert any("encoded-file SHA-256" in issue for issue in result["issues"])


@pytest.fixture(autouse=True)
def _annotation_project_root(tmp_path, monkeypatch):
    monkeypatch.setattr(workflow, "PROJECT_ROOT", tmp_path)


def _synthetic_annotation_freeze():
    root=workflow.PROJECT_ROOT
    image_dir=root/"research"/"pilot_images"; image_dir.mkdir(parents=True,exist_ok=True)
    image_path=image_dir/"a.png"; Image.new("RGB",(8,6),(10,20,30)).save(image_path,format="PNG")
    file_hash=hashlib.sha256(image_path.read_bytes()).hexdigest()
    with Image.open(image_path) as opened: identity=canonical_original_image_identity(opened).to_dict()
    claims=[]
    for i in range(8): claims.append({"claim_id":f"c{i}","assertion_text":f"Claim number {i} is visible.","claim_type":"object"})
    claims.append({"record_type":"omission_fact","claim_id":"omit1","assertion_text":"Omission stays separate."})
    return {"freeze_id":"test-freeze","freeze_sha256":"c"*64,
        "run_identity":{"run_hash":"d"*64,"run_uuid":"11111111-1111-4111-8111-111111111111"},
        "annotation_protocol_provenance":{key:PROTOCOL[key] for key in PROVENANCE_FIELDS},
        "images":[{"image_id":"image_1","file_sha256":file_hash,"path":"research/pilot_images/a.png",
            "pixel_sha256":identity["pixel_sha256"],"image_identity_sha256":identity["sha256"],
            "width":identity["width"],"height":identity["height"],"color_representation":"RGB",
            "eligible_claims":claims,"eligible_pool_sha256":"pool","caption_bank_sha256":"captions",
            "source_id":"source1","source_url":"https://example.invalid/source","license":"CC BY",
            "caption_bank":[],"strategies":{"E":{"selected_claims_in_rank_order":[]},"F":{"selected_claims_in_rank_order":[]},"G":{"selected_claims_in_rank_order":[]}}}]}


def test_blinded_batches_are_deterministic_randomized_and_selector_free(tmp_path,monkeypatch):
    monkeypatch.setattr(workflow,"_load_freeze",lambda path:_synthetic_annotation_freeze())
    out=tmp_path/"batches"; mapping=tmp_path/"private_map.json"
    workflow.prepare_blinded_batches("unused",["ann-a","ann-b"],out,mapping,{"ann-a":17,"ann-b":29})
    a=list(csv.DictReader((out/"annotator_ann-a.csv").open(encoding="utf-8")))
    b=list(csv.DictReader((out/"annotator_ann-b.csv").open(encoding="utf-8")))
    assert [r["annotation_task_id"] for r in a]==[r["annotation_task_id"] for r in csv.DictReader((out/"annotator_ann-a.csv").open(encoding="utf-8"))]
    assert len(a)==8 and len(b)==8
    assert [r["annotation_task_id"] for r in a] != [r["annotation_task_id"] for r in b]
    fields=set(a[0])
    forbidden={"selector","selector_name","selected","selection_status","score","ranking","rank","transformation_provenance","transformed_only","source_provenance"}
    assert fields.isdisjoint(forbidden)
    private=json.loads(mapping.read_text(encoding="utf-8"))
    assert len(private["assignments"])==8 and private["assignments"][0]["efg_selections"]
    assert not any("Omission stays separate" in row["claim_text"] for row in a)
    batch_meta=json.loads((out/"annotator_ann-a.batch.json").read_text(encoding="utf-8"))
    assert batch_meta["freeze_id"] and "freeze_sha256" in batch_meta and "run_uuid" in batch_meta
    assert set(PROVENANCE_FIELDS).issubset(batch_meta["protocol_provenance"])


def test_annotation_validation_detects_missing_duplicate_unknown_bad_label_hash_and_protocol(tmp_path,monkeypatch):
    monkeypatch.setattr(workflow,"_load_freeze",lambda path:_synthetic_annotation_freeze())
    out=tmp_path/"batches"; mapping=tmp_path/"map.json"
    workflow.prepare_blinded_batches("unused",["ann-a","ann-b"],out,mapping,{"ann-a":1,"ann-b":2})
    path=out/"annotator_ann-a.csv"
    rows=list(csv.DictReader(path.open(encoding="utf-8")))
    result=workflow.validate_raw_annotations(path,mapping)
    assert result["valid"] and len(result["blank_label_task_ids"])==8
    assert len(result["missing_task_ids"])==8  # other annotator's assignments are still missing
    assert len(result["missing_task_assignments"])==8
    # Missing rows are reported, not silently scored.
    one=tmp_path/"one.csv"
    with one.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=workflow.ANNOTATOR_FIELDS); w.writeheader(); w.writerow(rows[0])
    missing=workflow.validate_raw_annotations(one,mapping)
    assert len(missing["missing_task_ids"])==8
    assert len(missing["missing_task_assignments"])==15
    rows[0]["truth"]="fabricated"
    rows[1]["annotation_task_id"]=rows[0]["annotation_task_id"]
    rows[2]["annotation_task_id"]="unknown-task"
    rows[3]["original_image_sha256"]="0"*64
    rows[4]["annotation_protocol_version"]="9.9"
    bad=tmp_path/"bad.csv"
    with bad.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=workflow.ANNOTATOR_FIELDS); w.writeheader(); w.writerows(rows)
    errors=workflow.validate_raw_annotations(bad,mapping)["errors"]
    assert any("invalid truth" in e for e in errors)
    assert any("duplicate task/annotator" in e for e in errors)
    assert any("unknown annotation task" in e for e in errors)
    assert any("frozen assignment original_image_sha256 mismatch" in e for e in errors)
    assert any("annotation_protocol_version mismatch" in e for e in errors)
    conflict_rows=[dict(row) for row in list(csv.DictReader(path.open(encoding="utf-8")))]
    conflict_rows[1]["original_image_sha256"]="0"*64
    conflict=tmp_path/"conflict.csv"
    with conflict.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=workflow.ANNOTATOR_FIELDS); w.writeheader(); w.writerows(conflict_rows)
    conflict_errors=workflow.validate_raw_annotations(conflict,mapping)["errors"]
    assert any("conflicting image hashes" in e for e in conflict_errors)


def test_raw_import_is_write_once_and_adjudication_requires_complete_lock(tmp_path,monkeypatch):
    monkeypatch.setattr(workflow,"_load_freeze",lambda path:_synthetic_annotation_freeze())
    out=tmp_path/"batches"; mapping=tmp_path/"map.json"
    workflow.prepare_blinded_batches("unused",["ann-a","ann-b"],out,mapping,{"ann-a":1,"ann-b":2})
    raw=tmp_path/"combined_raw.csv"
    all_rows=[]
    for annotator in ("ann-a","ann-b"):
        batch=list(csv.DictReader((out/f"annotator_{annotator}.csv").open(encoding="utf-8")))
        for row in batch:
            row["truth"]="supported"; row["importance"]="2"
            row["visual_evidence_notes"]="Visible in original image."
            row["annotation_timestamp"]="2026-11-22T11:00:00Z"
            all_rows.append(row)
    with raw.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=workflow.ANNOTATOR_FIELDS); writer.writeheader(); writer.writerows(all_rows)
    raw_hash=hashlib.sha256(raw.read_bytes()).hexdigest()
    imported=tmp_path/"raw_locked.csv"
    workflow.import_raw_annotations(raw,mapping,imported)
    assert hashlib.sha256(raw.read_bytes()).hexdigest()==raw_hash
    with pytest.raises(FileExistsError): workflow.import_raw_annotations(raw,mapping,imported)
    queue=tmp_path/"queue.csv"
    workflow.prepare_adjudication_queue(imported,mapping,queue)
    with pytest.raises(ValueError,match="not final"):
        workflow.export_locked_annotations(queue,tmp_path/"truth.csv")
    queue_rows=list(csv.DictReader(queue.open(encoding="utf-8")))
    for row in queue_rows:
        row["adjudication_status"]="adjudicated"
        row["adjudicated_truth"]="supported"
        row["adjudicated_importance"]="2"
        row["adjudicator_id"]="adjudicator-a"
        row["adjudication_timestamp"]="2026-11-22T12:00:00Z"
        row["adjudication_notes"]="Reviewed both independent labels against the original image."
    with queue.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=queue_rows[0].keys()); w.writeheader(); w.writerows(queue_rows)
    locked=tmp_path/"truth_locked.csv"
    lock=workflow.export_locked_annotations(queue,locked)
    assert lock["locked"] is True and len(list(csv.DictReader(locked.open(encoding="utf-8"))))==8
    manager=tmp_path/"manager.csv"
    with manager.open("w",encoding="utf-8",newline="") as f:
        fields=["image_id","claim_id","transformed_only","supported_and_missing_from_original_caption","data_manager_id","data_manager_timestamp","caption_alignment_version"]
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for row in queue_rows: w.writerow({"image_id":row["image_id"],"claim_id":row["claim_id"],"transformed_only":"no",
            "supported_and_missing_from_original_caption":"not_applicable","data_manager_id":"manager-a",
            "data_manager_timestamp":"2026-11-22T12:30:00Z","caption_alignment_version":"align-v1"})
    prelock=tmp_path/"prelock.csv"; prelock.write_bytes(locked.read_bytes())
    with pytest.raises(ValueError,match="locked adjudication"):
        workflow.attach_manager_metadata(prelock,manager,tmp_path/"managered.csv")
    final=tmp_path/"managered.csv"
    attached=workflow.attach_manager_metadata(locked,manager,final)
    assert attached["row_count"]==8
    final_rows=list(csv.DictReader(final.open(encoding="utf-8")))
    assert all(row["data_manager_id"]=="manager-a" for row in final_rows)
    # The lock file binds the original file; editing it invalidates attachment.
    lock_path=locked.with_suffix(locked.suffix+".lock.json")
    locked.write_bytes(locked.read_bytes()+b" ")
    with pytest.raises(ValueError,match="changed after lock"):
        workflow.attach_manager_metadata(locked,manager,tmp_path/"different.csv")


def test_combine_annotator_csvs_preserves_rows_and_reports_missing_assignments(tmp_path,monkeypatch):
    monkeypatch.setattr(workflow,"_load_freeze",lambda path:_synthetic_annotation_freeze())
    out=tmp_path/"batches"; mapping=tmp_path/"map.json"
    workflow.prepare_blinded_batches("unused",["ann-a","ann-b"],out,mapping,{"ann-a":1,"ann-b":2})
    batch_paths=[]
    for annotator in ("ann-a","ann-b"):
        path=out/f"annotator_{annotator}.csv"
        rows=list(csv.DictReader(path.open(encoding="utf-8")))
        for row in rows:
            row["truth"]="supported"; row["importance"]="2"; row["annotation_timestamp"]="2026-11-22T11:00:00Z"
        with path.open("w",encoding="utf-8",newline="") as handle:
            writer=csv.DictWriter(handle,fieldnames=workflow.ANNOTATOR_FIELDS); writer.writeheader(); writer.writerows(rows)
        batch_paths.append(path)
    combined=tmp_path/"combined.csv"
    result=workflow.combine_annotation_csvs(batch_paths,mapping,combined)
    rows=list(csv.DictReader(combined.open(encoding="utf-8")))
    assert result["row_count"]==16 and len(rows)==16
    assert result["missing_task_assignments"]==[]
    assert workflow.validate_raw_annotations(combined,mapping)["valid"]
    with pytest.raises(FileExistsError): workflow.combine_annotation_csvs(batch_paths,mapping,combined)


def test_annotation_export_protocol_mismatch_fails_closed():
    from src.tavci_evaluation import validate_records
    annotation={"image_id":"one","claim_id":"c1","truth":"supported",**PROTOCOL}
    selection={"annotation_protocol_id":PROTOCOL["annotation_protocol_id"],
        "annotation_protocol_version":PROTOCOL["annotation_protocol_version"],
        "annotation_protocol_sha256":PROTOCOL["annotation_protocol_sha256"],
        "annotation_template_version":PROTOCOL["annotation_template_version"],
        "annotation_template_sha256":"0"*64}
    prediction={"image_id":"one","condition":"E","claims":[],"target_selection":selection}
    with pytest.raises(ValueError,match="annotation/prediction annotation_template_sha256 mismatch"):
        validate_records([annotation],[prediction])


def test_legacy_unversioned_efg_cannot_enter_prospective_primary_comparison():
    from src.tavci_evaluation import score_target_selection
    annotations=[{"image_id":"legacy","claim_id":"c1","truth":"supported"}]
    predictions=[]
    for condition in "EFG":
        predictions.append({"image_id":"legacy","condition":condition,"image_sha256":"i",
          "target_selection":{"efg_paired_pool_valid":True,"caption_bank_sha256":"c","eligible_pool_sha256":"p",
            "eligible_claims_content_sha256":"pc","original_evidence_context_sha256":"x","target_claim_limit_k":1,
            "maximum_targeted_call_budget":1,"base_call_budget":1,"tavci_candidate_extra_call_budget":0,
            "enhancement_extra_call_budget":0,"eligible_claims":[{"claim_id":"c1"}],"selected_claims":[{"claim_id":"c1"}]}})
    legacy=score_target_selection(annotations,predictions,bootstrap_iterations=5)
    assert legacy["paired_comparisons"]["E_vs_F"]["unsupported_claim_yield_at_k"]["images"]==0
    assert legacy["paired_comparisons"]["E_vs_F"]["legacy_unversioned_image_ids"]==["legacy"]
    with pytest.raises(ValueError,match="missing protocol/template provenance"):
        score_target_selection(annotations,predictions,require_protocol_provenance=True)


def test_scorer_loader_rejects_mixed_protocol_versions_across_annotators(tmp_path):
    from scripts.score_tavci_eval import load_annotations
    fields=["record_type","image_id","claim_id","truth","annotator_id","adjudication_status","adjudicated_truth",*PROVENANCE_FIELDS]
    rows=[]
    for annotator in ("ann-a","ann-b"):
        row={field:"" for field in fields}; row.update({"record_type":"eligible_claim","image_id":"one","claim_id":"c1",
            "truth":"supported","annotator_id":annotator,"adjudication_status":"not_started",
            **{key:PROTOCOL[key] for key in PROVENANCE_FIELDS}})
        rows.append(row)
    rows[1]["annotation_protocol_sha256"]="0"*64
    path=tmp_path/"annotations.csv"
    with path.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    with pytest.raises(ValueError,match="conflicting annotation_protocol_sha256"):
        load_annotations(path)


def test_actual_phase6_run_is_legacy_and_cannot_build_a_24_image_freeze(tmp_path):
    root=Path(__file__).resolve().parents[1]
    manifest=root/"research/TAVCI_PILOT_DATASET_MANIFEST.jsonl"
    run_dir=root/"results/tavci_phase6_one_image_20261120-235937-674"
    if not manifest.is_file() or not run_dir.is_dir():
        pytest.skip("real pilot images/run are intentionally excluded from the independent review bundle")
    image_paths=[root/"research"/str(row.get("path") or "") for row in
        (json.loads(line) for line in manifest.read_text(encoding="utf-8-sig").splitlines() if line.strip())]
    if len(image_paths)!=24 or any(not path.is_file() for path in image_paths):
        pytest.skip("original 24 pilot images are intentionally excluded from the independent review bundle")
    result=tavci_freeze.validate_freeze_inputs(manifest,run_dir)
    assert result["dataset"]["verified_image_count"]==24
    assert result["ready"] is False
    assert result["run_schema"]=="tavci_ablation_run_v3"
    assert result["run_uuid"] is None
    freeze_path=tmp_path/"must_not_exist.json"
    with pytest.raises(ValueError,match="freeze is not complete"):
        tavci_freeze.build_freeze(manifest,run_dir,freeze_path)
    assert not freeze_path.exists()


def test_annotation_template_has_unique_plain_fields_and_separates_omissions():
    path=Path(__file__).resolve().parents[1]/"docs/TAVCI_ANNOTATION_TEMPLATE_v3.0.0.csv"
    assert len(path.read_text(encoding="utf-8-sig").splitlines())==1
    with path.open("r",encoding="utf-8-sig",newline="") as handle: header=next(csv.reader(handle))
    assert len(header)==len(set(header)) and len(header)>=50
    assert all(name==name.strip() and name and not name.startswith(("#","<","&")) for name in header)
    assert "caption_alignment_version" in header
    assert "record_type" in header and "claim_id" in header and "omission_fact_id" in header
    assert set(PROVENANCE_FIELDS).issubset(header)


@pytest.mark.parametrize("orientation,expected_size", [(1,(7,3)),(6,(3,7)),(8,(3,7))])
def test_inference_identity_applies_exif_orientation_before_rgb_hash(orientation,expected_size,tmp_path):
    source=Image.new("RGB",(7,3),(30,80,120)); exif=Image.Exif(); exif[274]=orientation
    path=tmp_path/f"orientation_{orientation}.png"; source.save(path,format="PNG",exif=exif)
    with Image.open(path) as opened:
        prepared=prepare_inference_image_rgb(opened)
        shared=canonical_inference_image_identity(opened)
        direct=canonical_original_image_identity(prepared)
    assert prepared.size==expected_size
    assert shared==direct
    assert shared.to_dict()["width"]*shared.to_dict()["height"]==21


def test_inference_identity_handles_non_square_image_without_exif(tmp_path):
    path=tmp_path/"no_exif.png"; Image.new("RGB",(9,4),(1,2,3)).save(path)
    with Image.open(path) as opened:
        before=canonical_inference_image_identity(opened)
        prepared=prepare_inference_image_rgb(opened)
        after=canonical_original_image_identity(prepared)
    assert before==after and (before.width,before.height)==(9,4)


def test_exif_rotated_dataset_freeze_build_and_verify_share_inference_identity(tmp_path,monkeypatch):
    manifest,run_dir,image_path,dataset_rows,records,predictions=_project_fixture(tmp_path)
    exif=Image.Exif(); exif[274]=6
    Image.new("RGB",(8,6),(15,45,90)).save(image_path,format="PNG",exif=exif)
    encoded=image_path.read_bytes(); file_hash=hashlib.sha256(encoded).hexdigest()
    with Image.open(image_path) as opened: identity=canonical_inference_image_identity(opened).to_dict()
    for row in dataset_rows:
        row.update({"sha256":file_hash,"width":identity["width"],"height":identity["height"],
                    "rgb_pixel_sha256":identity["pixel_sha256"]})
    _write_jsonl(manifest,dataset_rows)
    for row in records: row["image_sha256"]=file_hash
    for row in predictions: row["image_sha256"]=file_hash
    _write_jsonl(run_dir/"records.jsonl",records); _write_jsonl(run_dir/"predictions.jsonl",predictions)
    run_manifest=json.loads((run_dir/"run_manifest.json").read_text(encoding="utf-8"))
    for item in run_manifest["images"]: item["sha256"]=file_hash
    (run_dir/"run_manifest.json").write_text(json.dumps(run_manifest),encoding="utf-8")
    monkeypatch.setattr(tavci_freeze,"PROJECT_ROOT",tmp_path)
    readiness=tavci_freeze.validate_freeze_inputs(manifest,run_dir)
    assert readiness["ready"] is True
    freeze=tavci_freeze.build_freeze(manifest,run_dir,tmp_path/"freeze.json")
    assert all((item["width"],item["height"])==(6,8) for item in freeze["images"])
    assert tavci_freeze.verify_freeze(tmp_path/"freeze.json")["valid"] is True


@pytest.mark.parametrize("mutation",[
    "record_hash","record_uuid","prediction_hash","prediction_uuid","record_image_hash","prediction_image_hash",
    "manifest_duplicate_image","missing_record_provenance","missing_prediction_provenance",
    "duplicate_record","stale_prediction","changed_dependency","changed_source",
    "missing_dependency","external_dependency",
])
def test_freeze_rejects_mixed_or_changed_run_identity(tmp_path,mutation):
    manifest,run_dir,_,_,records,predictions=_project_fixture(tmp_path)
    if mutation=="record_hash": records[0]["run_hash"]="e"*64
    elif mutation=="record_uuid": records[0]["run_uuid"]="22222222-2222-4222-8222-222222222222"
    elif mutation=="prediction_hash": predictions[0]["run_hash"]="e"*64
    elif mutation=="prediction_uuid": predictions[0]["run_uuid"]="22222222-2222-4222-8222-222222222222"
    elif mutation=="record_image_hash": records[0]["image_sha256"]="e"*64
    elif mutation=="prediction_image_hash": predictions[0]["image_sha256"]="e"*64
    elif mutation=="manifest_duplicate_image":
        run_manifest_path=run_dir/"run_manifest.json"
        run_manifest=json.loads(run_manifest_path.read_text(encoding="utf-8"))
        run_manifest["images"].append(dict(run_manifest["images"][0]))
        run_manifest_path.write_text(json.dumps(run_manifest),encoding="utf-8")
    elif mutation=="missing_record_provenance": records[0].pop("annotation_guide_sha256")
    elif mutation=="missing_prediction_provenance": predictions[0].pop("annotation_guide_sha256")
    elif mutation=="duplicate_record": records.append(dict(records[0]))
    elif mutation=="stale_prediction": predictions[0]["image_id"]="stale_image_from_another_run"
    elif mutation=="changed_dependency": (tmp_path/"requirements.txt").write_text("Pillow changed\n",encoding="utf-8")
    elif mutation in {"missing_dependency","external_dependency"}:
        run_manifest_path=run_dir/"run_manifest.json"
        run_manifest=json.loads(run_manifest_path.read_text(encoding="utf-8"))
        if mutation=="missing_dependency": run_manifest["software_dependency_inputs"].pop("src/model_registry.py")
        else:
            outside=tmp_path.parent/"outside_dependency.txt"; outside.write_text("fixture secret-free",encoding="utf-8")
            run_manifest["software_dependency_inputs"]["../outside_dependency.txt"]=hashlib.sha256(outside.read_bytes()).hexdigest()
        run_manifest_path.write_text(json.dumps(run_manifest),encoding="utf-8")
    elif mutation=="changed_source": (tmp_path/"scripts/stub.py").write_text("# changed fixture source\n",encoding="utf-8")
    _write_jsonl(run_dir/"records.jsonl",records); _write_jsonl(run_dir/"predictions.jsonl",predictions)
    report=tavci_freeze.validate_freeze_inputs(manifest,run_dir)
    assert report["ready"] is False


def test_private_map_must_resolve_outside_shareable_batch_directory(tmp_path,monkeypatch):
    monkeypatch.setattr(workflow,"_load_freeze",lambda path:_synthetic_annotation_freeze())
    output=tmp_path/"batches"
    with pytest.raises(ValueError,match="outside"):
        workflow.prepare_blinded_batches("unused",["ann-a","ann-b"],output,output/"private_map.json",{"ann-a":1,"ann-b":2})
    assert not output.exists()


def test_private_map_symlink_resolving_inside_shareable_directory_is_rejected(tmp_path,monkeypatch):
    monkeypatch.setattr(workflow,"_load_freeze",lambda path:_synthetic_annotation_freeze())
    output=tmp_path/"batches"; output.mkdir()
    alias=tmp_path/"batch_alias"
    try:
        alias.symlink_to(output,target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"directory symlink unavailable in this Windows environment: {exc}")
    with pytest.raises(ValueError,match="outside"):
        workflow.prepare_blinded_batches("unused",["ann-a","ann-b"],output,alias/"private_map.json",{"ann-a":1,"ann-b":2})
    assert not (output/"annotator_ann-a.csv").exists()


def _queued_fixture(tmp_path,monkeypatch,*,second_truth="supported",include_second=True,second_importance="2"):
    monkeypatch.setattr(workflow,"_load_freeze",lambda path:_synthetic_annotation_freeze())
    batches=tmp_path/"batches"; mapping=tmp_path/"private_map.json"
    workflow.prepare_blinded_batches("unused",["ann-a","ann-b"],batches,mapping,{"ann-a":11,"ann-b":22})
    raw=tmp_path/"raw.csv"; input_rows=[]
    annotators=("ann-a","ann-b") if include_second else ("ann-a",)
    for annotator in annotators:
        for row in csv.DictReader((batches/f"annotator_{annotator}.csv").open(encoding="utf-8")):
            row.update({"truth":("contradicted_unsupported" if annotator=="ann-b" and second_truth!="supported" else second_truth),
                        "importance":(second_importance if annotator=="ann-b" else "2"),"importance_rationale":"Moderate centrality.",
                        "visual_evidence_notes":f"Evidence noted by {annotator}.","annotation_timestamp":"2026-11-22T10:00:00Z"})
            input_rows.append(row)
    with raw.open("w",encoding="utf-8",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=workflow.ANNOTATOR_FIELDS); writer.writeheader(); writer.writerows(input_rows)
    queue=tmp_path/"queue.csv"; workflow.prepare_adjudication_queue(raw,mapping,queue)
    rows=list(csv.DictReader(queue.open(encoding="utf-8")))
    return raw,mapping,queue,rows


def _prepare_test_batches(tmp_path, monkeypatch):
    monkeypatch.setattr(workflow,"_load_freeze",lambda path:_synthetic_annotation_freeze())
    out=tmp_path/"batches"; mapping=tmp_path/"private_map.json"
    workflow.prepare_blinded_batches("unused",["ann-a","ann-b"],out,mapping,{"ann-a":11,"ann-b":22})
    return out,mapping


@pytest.mark.parametrize("field,value",[
    ("claim_text","Claim number 0 is visible. "),
    ("claim_type","relation"),
    ("original_image_path","research/pilot_images/other.png"),
    ("claim_id","different-claim"),
])
def test_annotation_assignment_rejects_exact_identity_edits(tmp_path,monkeypatch,field,value):
    out,mapping=_prepare_test_batches(tmp_path,monkeypatch)
    path=out/"annotator_ann-a.csv"; rows=list(csv.DictReader(path.open(encoding="utf-8")))
    rows[0][field]=value
    edited=tmp_path/"edited.csv"
    with edited.open("w",encoding="utf-8",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=workflow.ANNOTATOR_FIELDS); writer.writeheader(); writer.writerows(rows)
    result=workflow.validate_raw_annotations(edited,mapping)
    assert not result["valid"]
    assert any(f"frozen assignment {field} mismatch" in error for error in result["errors"])


def test_annotation_validation_rejects_changed_original_image_bytes(tmp_path,monkeypatch):
    out,mapping=_prepare_test_batches(tmp_path,monkeypatch)
    image=tmp_path/"research"/"pilot_images"/"a.png"
    image.write_bytes(image.read_bytes()+b"tampered")
    result=workflow.validate_raw_annotations(out/"annotator_ann-a.csv",mapping)
    assert not result["valid"]
    assert any("encoded SHA-256 mismatch" in error for error in result["errors"])


@pytest.mark.parametrize("truth,importance,rationale,timestamp,valid,expected",[
    ("", "", "", "", True, ""),
    ("supported", "2", "", "2026-11-22T10:00:00Z", True, ""),
    ("supported", "1", "", "2026-11-22T10:00:00Z", False, "importance 1 requires"),
    ("supported", "3", "  ", "2026-11-22T10:00:00Z", False, "importance 3 requires"),
    ("supported", "2", "", "", False, "valid ISO-8601 timestamp"),
    ("supported", "2", "", "2026-02-30T10:00:00Z", False, "valid ISO-8601 timestamp"),
])
def test_annotation_timestamp_and_importance_rationale_rules(tmp_path,monkeypatch,truth,importance,rationale,timestamp,valid,expected):
    out,mapping=_prepare_test_batches(tmp_path,monkeypatch)
    source=out/"annotator_ann-a.csv"; rows=list(csv.DictReader(source.open(encoding="utf-8")))
    rows[0].update({"truth":truth,"importance":importance,"importance_rationale":rationale,"annotation_timestamp":timestamp})
    edited=tmp_path/"labels.csv"
    with edited.open("w",encoding="utf-8",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=workflow.ANNOTATOR_FIELDS); writer.writeheader(); writer.writerows(rows)
    result=workflow.validate_raw_annotations(edited,mapping)
    assert result["valid"] is valid
    if expected: assert any(expected in error for error in result["errors"])


def test_wrong_annotator_assignment_and_duplicate_response_fail_closed(tmp_path,monkeypatch):
    out,mapping=_prepare_test_batches(tmp_path,monkeypatch)
    source=out/"annotator_ann-a.csv"; rows=list(csv.DictReader(source.open(encoding="utf-8")))
    rows[0]["annotator_id"]="ann-b"
    payload=json.loads(mapping.read_text(encoding="utf-8"))
    assignment=next(item for item in payload["assignments"] if item["annotation_task_id"]==rows[0]["annotation_task_id"])
    assignment["assigned_annotator_ids"]=["ann-a"]
    mapping.write_text(json.dumps(payload),encoding="utf-8")
    wrong=tmp_path/"wrong.csv"
    with wrong.open("w",encoding="utf-8",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=workflow.ANNOTATOR_FIELDS); writer.writeheader(); writer.writerows(rows)
    result=workflow.validate_raw_annotations(wrong,mapping)
    assert any("annotator is not assigned" in error for error in result["errors"])
    good=list(csv.DictReader(source.open(encoding="utf-8")))
    good.append(dict(good[0])); duplicate=tmp_path/"duplicate.csv"
    with duplicate.open("w",encoding="utf-8",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=workflow.ANNOTATOR_FIELDS); writer.writeheader(); writer.writerows(good)
    assert any("duplicate task/annotator" in error for error in workflow.validate_raw_annotations(duplicate,mapping)["errors"])


def test_explicit_project_root_remapping_keeps_exact_content_identity(tmp_path,monkeypatch):
    out,mapping=_prepare_test_batches(tmp_path,monkeypatch)
    other=tmp_path/"other-root"; target=other/"research"/"pilot_images"/"a.png"
    target.parent.mkdir(parents=True); target.write_bytes((tmp_path/"research"/"pilot_images"/"a.png").read_bytes())
    source=out/"annotator_ann-a.csv"
    assert workflow.validate_raw_annotations(source,mapping,project_root=other)["valid"]
    target.write_bytes(target.read_bytes()+b"changed")
    result=workflow.validate_raw_annotations(source,mapping,project_root=other)
    assert any("encoded SHA-256 mismatch" in error for error in result["errors"])


def test_canonical_rgb_identity_mismatch_is_rejected_even_when_file_hash_matches(tmp_path,monkeypatch):
    out,mapping=_prepare_test_batches(tmp_path,monkeypatch)
    payload=json.loads(mapping.read_text(encoding="utf-8"))
    payload["assignments"][0]["canonical_rgb_pixel_sha256"]="0"*64
    mapping.write_text(json.dumps(payload),encoding="utf-8")
    result=workflow.validate_raw_annotations(out/"annotator_ann-a.csv",mapping)
    assert any("canonical RGB pixel identity mismatch" in error for error in result["errors"])


def test_freeze_readiness_requires_current_runtime_inventory(tmp_path,monkeypatch):
    manifest,run_dir,_,_,_,_=_project_fixture(tmp_path)
    monkeypatch.setattr(tavci_freeze,"PROJECT_ROOT",tmp_path)
    manifest_file=run_dir/"run_manifest.json"; run_manifest=json.loads(manifest_file.read_text(encoding="utf-8"))
    run_manifest.pop("runtime_provenance")
    manifest_file.write_text(json.dumps(run_manifest),encoding="utf-8")
    result=tavci_freeze.validate_freeze_inputs(manifest,run_dir)
    assert not result["ready"]
    assert any("runtime provenance" in issue for issue in result["issues"])


def test_freeze_readiness_rejects_runtime_package_snapshot_drift(tmp_path,monkeypatch):
    manifest,run_dir,_,_,_,_=_project_fixture(tmp_path)
    monkeypatch.setattr(tavci_freeze,"PROJECT_ROOT",tmp_path)
    manifest_file=run_dir/"run_manifest.json"; run_manifest=json.loads(manifest_file.read_text(encoding="utf-8"))
    run_manifest["runtime_provenance"]["software"]["packages"]["torch"]="0.0-fabricated"
    manifest_file.write_text(json.dumps(run_manifest),encoding="utf-8")
    result=tavci_freeze.validate_freeze_inputs(manifest,run_dir)
    assert not result["ready"]
    assert any("runtime software versions/platform differ" in issue for issue in result["issues"])


def test_task_v2_ids_bind_freeze_run_claim_bytes_and_keep_legacy_id():
    provenance={key:PROTOCOL[key] for key in PROVENANCE_FIELDS}
    base=workflow._task_id("freeze-a","11111111-1111-4111-8111-111111111111","image","claim","A car is red.",provenance)
    assert base!=workflow._task_id("freeze-b","11111111-1111-4111-8111-111111111111","image","claim","A car is red.",provenance)
    assert base!=workflow._task_id("freeze-a","22222222-2222-4222-8222-222222222222","image","claim","A car is red.",provenance)
    assert base!=workflow._task_id("freeze-a","11111111-1111-4111-8111-111111111111","image","claim","A car is blue.",provenance)
    assert workflow._legacy_task_id(PROTOCOL["annotation_protocol_sha256"],"image","claim").startswith("task_")


def test_legacy_v2_mapping_and_csv_remain_valid(tmp_path,monkeypatch):
    out,mapping=_prepare_test_batches(tmp_path,monkeypatch)
    payload=json.loads(mapping.read_text(encoding="utf-8")); payload["schema"]="tavci-private-annotation-map-v2"
    payload.pop("task_id_scheme",None); payload.pop("image_path_policy",None)
    for item in payload["assignments"]:
        item["annotation_task_id"]=workflow._legacy_task_id(PROTOCOL["annotation_protocol_sha256"],item["image_id"],item["claim_id"])
    mapping.write_text(json.dumps(payload),encoding="utf-8")
    current=list(csv.DictReader((out/"annotator_ann-a.csv").open(encoding="utf-8")))
    for row in current:
        row.pop("claim_id")
        row["annotation_task_id"]=workflow._legacy_task_id(PROTOCOL["annotation_protocol_sha256"],row["image_id"],"c"+row["claim_text"].split()[2])
    # Rebind IDs directly from mapping rather than parsing claim text.
    by_pair={(item["image_id"],item["claim_text"]):item["annotation_task_id"] for item in payload["assignments"]}
    for row in current: row["annotation_task_id"]=by_pair[(row["image_id"],row["claim_text"])]
    legacy_csv=tmp_path/"legacy.csv"
    with legacy_csv.open("w",encoding="utf-8",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=workflow.LEGACY_ANNOTATOR_FIELDS); writer.writeheader(); writer.writerows(current)
    assert workflow.validate_raw_annotations(legacy_csv,mapping)["valid"]


def test_analysis_plan_single_authority_rejects_nested_duplicate_and_tampered_bytes(tmp_path):
    current=load_protocol_provenance()
    protocol=json.loads(Path(current["annotation_protocol_path"]).read_text(encoding="utf-8"))
    nested=dict(protocol); nested["analysis_plan"]={"id":protocol["analysis_plan_id"],"version":protocol["analysis_plan_version"],"bootstrap_iterations":1}
    nested_path=tmp_path/"nested.json"; nested_path.write_text(json.dumps(nested),encoding="utf-8")
    with pytest.raises(ValueError,match="reference, not duplicate"):
        load_protocol_provenance(nested_path)
    plan=Path(current["analysis_plan_path"]); altered=tmp_path/plan.name
    altered.write_bytes(plan.read_bytes()+b" ")
    with pytest.raises(ValueError,match="exact-byte SHA-256"):
        load_protocol_provenance(analysis_plan_path=altered)


def test_nvidia_smi_runtime_identity_parser_is_bounded_and_sanitized(monkeypatch):
    from types import SimpleNamespace
    import src.runtime_provenance as runtime
    monkeypatch.setattr(runtime.shutil,"which",lambda name:"nvidia-smi" if name=="nvidia-smi" else None)
    seen={}
    def fake_run(args,**kwargs):
        seen["args"]=args; seen["kwargs"]=kwargs
        return SimpleNamespace(returncode=0,stdout="NVIDIA RTX 4060, 560.10, 8.9\n",stderr="")
    monkeypatch.setattr(runtime.subprocess,"run",fake_run)
    value=runtime.nvidia_smi_identity()
    assert value=={"status":"available","devices":[{"name":"NVIDIA RTX 4060","driver_version":"560.10","compute_capability":"8.9"}]}
    assert seen["kwargs"]["shell"] is False and seen["kwargs"]["timeout"]==5
    assert "--query-gpu=name,driver_version,compute_cap" in seen["args"]
    monkeypatch.setattr(runtime.subprocess,"run",lambda *args,**kwargs:SimpleNamespace(returncode=1,stdout="",stderr="private error"))
    assert runtime.nvidia_smi_identity()=={"status":"unavailable","devices":[]}


def test_runtime_provenance_separates_request_from_confirmed_offload_and_is_strict():
    from src.runtime_provenance import collect_runtime_provenance
    requested_only={"provider":"llama.cpp-local","model_id":"qwen3b","remote":False,"simulated":False,
        "backend_process":{"launch_profile":{"alias":"tavci-qwen2.5-vl-3b","port":8091,"context_size":2048,
            "parallel":1,"gpu_layers_requested":99,"mmproj_offload_requested":True}}}
    runtime=collect_runtime_provenance(backend_description=requested_only)
    assert runtime["requested_gpu_offload"]["gpu_layers"]==99
    assert runtime["requested_gpu_offload"]["mmproj_offload"] is True
    assert runtime["gpu_runtime_attestation"]["cuda_backend"]["status"]=="not_attested"
    assert runtime["gpu_runtime_attestation"]["model_layer_placement"]["actual_layers"] is None
    assert "executable_path" not in json.dumps(runtime) and "model_path" not in json.dumps(runtime)
    assert not validate_runtime_provenance(runtime)
    with pytest.raises(ValueError,match="passed CUDA attestation lacks current process"):
        collect_runtime_provenance(backend_description=requested_only,cuda_runtime_evidence={"required":True,"status":"passed"})
    bound = {**requested_only, "backend_process": {**requested_only["backend_process"], "runtime_attestation": {
        "server_pid": 42, "process_create_time_epoch": 1700000000.0,
        "server_build_id": "synthetic-fixture-build",
        "startup_log_snapshots": {"stdout": {"sha256": "a" * 64}, "stderr": {"sha256": "b" * 64}}}}}
    measured=collect_runtime_provenance(backend_description=bound,cuda_runtime_evidence={
        "required":True,"status":"passed","cuda_initialization_log_evidence":True,
        "cuda_device_count":1,"cuda_reported_total_vram_mib":8192,
        "cuda_source_log_line":"synthetic: found 1 CUDA devices",
        "actual_gpu_layers_offloaded":32,"total_model_layers":32,
        "model_layer_source_log_line":"synthetic: offloaded 32/32 layers to GPU",
        "projector_gpu_placement_log_evidence":True,
        "projector_evidence_source":"synthetic build-bound placement record"})
    assert measured["gpu_runtime_attestation"]["cuda_backend"]["status"]=="confirmed"
    assert measured["gpu_runtime_attestation"]["model_layer_placement"]["actual_layers"]==32
    assert measured["gpu_runtime_attestation"]["projector_placement"]["status"]=="confirmed"
    assert set(("python","os","packages","cuda_runtime"))==set(measured["software"])
    assert {"torch","torchvision","transformers","tokenizers","huggingface_hub","accelerate","Pillow","numpy","opencv","bitsandbytes"}.issubset(measured["software"]["packages"])
    unsafe={**runtime,"credential":"must-not-be-recorded"}
    assert any("unsupported field" in issue or "credential" in issue for issue in validate_runtime_provenance(unsafe))


def _write_queue(path,rows):
    with path.open("w",encoding="utf-8",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def test_agreement_lock_requires_and_accepts_two_unanimous_completed_responses(tmp_path,monkeypatch):
    _,_,queue,rows=_queued_fixture(tmp_path,monkeypatch)
    for row in rows:
        row.update({"adjudication_status":"agreement","adjudicated_truth":"supported","adjudicated_importance":"2",
                    "adjudicator_id":"lock-reviewer","adjudication_timestamp":"2026-11-22T12:00:00Z"})
    _write_queue(queue,rows)
    lock=workflow.export_locked_annotations(queue,tmp_path/"locked.csv")
    assert lock["status_counts"]=={"agreement":8}
    assert lock["task_counts"]=={"total":8,"agreement":8,"adjudicated":0,"unresolved":0}
    archive_rows=[json.loads(line) for line in Path(lock["raw_response_archive_path"]).read_text(encoding="utf-8").splitlines()]
    assert all(len(row["responses"])==2 for row in archive_rows)
    assert all({"truth","importance","importance_rationale","visual_evidence_notes","annotator_id","annotation_timestamp"}
               .issubset(set(response)) for row in archive_rows for response in row["responses"])


def test_agreement_lock_rejects_zero_annotator_responses(tmp_path,monkeypatch):
    monkeypatch.setattr(workflow,"_load_freeze",lambda path:_synthetic_annotation_freeze())
    batches=tmp_path/"batches"; mapping=tmp_path/"private_map.json"
    workflow.prepare_blinded_batches("unused",["ann-a","ann-b"],batches,mapping,{"ann-a":11,"ann-b":22})
    raw=tmp_path/"no_responses.csv"
    with raw.open("w",encoding="utf-8",newline="") as handle:
        csv.writer(handle).writerow(workflow.ANNOTATOR_FIELDS)
    queue=tmp_path/"queue.csv"; workflow.prepare_adjudication_queue(raw,mapping,queue)
    rows=list(csv.DictReader(queue.open(encoding="utf-8")))
    for row in rows:
        row.update({"adjudication_status":"agreement","adjudicated_truth":"supported","adjudicated_importance":"2",
                    "adjudicator_id":"reviewer-a","adjudication_timestamp":"2026-11-22T12:00:00Z"})
    _write_queue(queue,rows)
    with pytest.raises(ValueError,match="agreement"):
        workflow.export_locked_annotations(queue,tmp_path/"locked.csv")


@pytest.mark.parametrize("case",["disagreement","missing_annotator","blank_importance"])
def test_agreement_lock_rejects_incomplete_or_nonunanimous_responses(tmp_path,monkeypatch,case):
    _,_,queue,rows=_queued_fixture(tmp_path,monkeypatch,second_truth=("contradicted_unsupported" if case=="disagreement" else "supported"),
                                   include_second=case!="missing_annotator",
                                   second_importance="" if case=="blank_importance" else "2")
    for row in rows:
        row.update({"adjudication_status":"agreement","adjudicated_truth":"supported","adjudicated_importance":"2",
                    "adjudicator_id":"lock-reviewer","adjudication_timestamp":"2026-11-22T12:00:00Z"})
    _write_queue(queue,rows)
    with pytest.raises(ValueError,match="agreement"):
        workflow.export_locked_annotations(queue,tmp_path/"locked.csv")


def test_locked_unresolved_rows_remain_blank_and_score_as_unresolved(tmp_path,monkeypatch):
    from scripts.score_tavci_eval import load_annotations
    from src.tavci_evaluation import score_target_selection
    _,_,queue,rows=_queued_fixture(tmp_path,monkeypatch,include_second=False)
    for row in rows:
        row.update({"adjudication_status":"unresolved","adjudicated_truth":"","adjudicated_importance":"",
                    "adjudicator_id":"adjudicator-a","adjudication_timestamp":"2026-11-22T12:00:00Z",
                    "adjudication_notes":"Second expected response is missing; outcome unresolved."})
    _write_queue(queue,rows)
    lock=workflow.export_locked_annotations(queue,tmp_path/"locked_unresolved.csv")
    annotations=load_annotations(tmp_path/"locked_unresolved.csv")
    assert lock["status_counts"]=={"unresolved":8}
    assert all(row["truth"]=="unresolved" for row in annotations)
    assert all(not row["adjudicated_truth"] and not row["adjudicated_importance"] for row in
        csv.DictReader((tmp_path/"locked_unresolved.csv").open(encoding="utf-8")))
    prediction={"image_id":"image_1","condition":"E","target_selection":{"strategy":"tavci","target_claim_limit_k":1,
        "eligible_claims":[{"claim_id":f"c{i}"} for i in range(8)],"selected_claims":[{"claim_id":"c0"}]}}
    score=score_target_selection(annotations,[prediction])
    assert score["per_image"]["image_1"]["E"]["primary_score_status"]=="incomplete"
    assert score["per_image"]["image_1"]["E"]["primary_denominator_k"]==1
    assert score["per_image"]["image_1"]["E"]["unsupported_claim_yield_at_k"] is None
    assert score["per_image"]["image_1"]["E"]["target_coverage_at_k"] is None


def test_selected_score_can_be_complete_when_nonselected_pool_labels_are_unresolved():
    from src.tavci_evaluation import score_target_selection
    annotations=[{"image_id":"image_1","claim_id":"c0","truth":"supported"}]
    prediction={"image_id":"image_1","condition":"E","target_selection":{"strategy":"tavci","target_claim_limit_k":1,
        "eligible_claims":[{"claim_id":f"c{i}"} for i in range(8)],"selected_claims":[{"claim_id":"c0"}]}}
    score=score_target_selection(annotations,[prediction])["per_image"]["image_1"]["E"]
    assert score["primary_score_status"]=="complete"
    assert score["unsupported_claim_yield_at_k"]==0
    assert score["eligible_annotation_complete"] is False
    assert score["target_coverage_at_k"] is None


@pytest.mark.parametrize("missing_field,expected",[("adjudication_notes","rationale"),("adjudication_timestamp","timestamp")])
def test_adjudicated_lock_requires_rationale_and_timestamp(tmp_path,monkeypatch,missing_field,expected):
    _,_,queue,rows=_queued_fixture(tmp_path,monkeypatch)
    for row in rows:
        row.update({"adjudication_status":"adjudicated","adjudicated_truth":"supported","adjudicated_importance":"2",
                    "adjudicator_id":"reviewer-a","adjudication_timestamp":"2026-11-22T12:00:00Z",
                    "adjudication_notes":"Resolved after reviewing both original-image annotations."})
    rows[0][missing_field]=""
    _write_queue(queue,rows)
    with pytest.raises(ValueError,match=expected):
        workflow.export_locked_annotations(queue,tmp_path/"locked.csv")


@pytest.mark.parametrize("artifact",["raw","mapping","queue"])
def test_annotation_export_rejects_altered_raw_mapping_or_queue(tmp_path,monkeypatch,artifact):
    raw,mapping,queue,rows=_queued_fixture(tmp_path,monkeypatch)
    if artifact=="raw": raw.write_text(raw.read_text(encoding="utf-8")+"\n",encoding="utf-8")
    elif artifact=="mapping": mapping.write_text(mapping.read_text(encoding="utf-8")+" ",encoding="utf-8")
    else:
        rows[0]["claim_text"]="Tampered claim"; _write_queue(queue,rows)
    with pytest.raises(ValueError,match="changed|immutable"):
        workflow.export_locked_annotations(queue,tmp_path/"locked.csv")


@pytest.mark.parametrize("artifact",["raw","mapping","queue","archive","lock_manifest"])
def test_locked_annotation_handoff_rejects_tampered_linked_artifacts(tmp_path,monkeypatch,artifact):
    raw,mapping,queue,rows=_queued_fixture(tmp_path,monkeypatch)
    for row in rows:
        row.update({"adjudication_status":"agreement","adjudicated_truth":"supported","adjudicated_importance":"2",
                    "adjudicator_id":"reviewer-a","adjudication_timestamp":"2026-11-22T12:00:00Z"})
    _write_queue(queue,rows)
    locked=tmp_path/"locked.csv"; lock=workflow.export_locked_annotations(queue,locked)
    if artifact=="raw": raw.write_text(raw.read_text(encoding="utf-8")+"\n",encoding="utf-8")
    elif artifact=="mapping": mapping.write_text(mapping.read_text(encoding="utf-8")+" ",encoding="utf-8")
    elif artifact=="queue": queue.write_text(queue.read_text(encoding="utf-8")+"\n",encoding="utf-8")
    elif artifact=="archive":
        archive=Path(lock["raw_response_archive_path"])
        archive.write_text(archive.read_text(encoding="utf-8")+"\n",encoding="utf-8")
    else:
        lock_path=locked.with_suffix(locked.suffix+".lock.json")
        lock_path.write_text(lock_path.read_text(encoding="utf-8").replace('"locked": true','"locked": false'),encoding="utf-8")
    with pytest.raises(ValueError,match="changed|integrity|locked"):
        workflow.attach_manager_metadata(locked,tmp_path/"manager.csv",tmp_path/"attached.csv")
