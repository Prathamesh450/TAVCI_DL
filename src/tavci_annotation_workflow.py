"""Blinded, local CSV annotation workflow for frozen TAVCI claim pools."""
from __future__ import annotations
import csv, hashlib, json, random, re, time, uuid
from collections import defaultdict
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence
from PIL import Image
from src.tavci_freeze import MAX_PIXELS, PROJECT_ROOT, sha256_file
from src.tavci_protocol import PROVENANCE_FIELDS, TEMPLATE_RELATIVE_PATH, load_protocol_provenance
from src.tavci_freeze import verify_freeze
from src.vision_types import canonical_original_image_identity, prepare_inference_image_rgb

CANONICAL_LABELS={"supported","contradicted_unsupported","ambiguous","not_assessable"}
ANNOTATOR_FIELDS=("annotation_task_id","annotator_id",*PROVENANCE_FIELDS,"freeze_id","freeze_sha256","run_hash","run_uuid","image_id","claim_id","original_image_path",
 "original_image_sha256","claim_text","claim_type","truth","importance","importance_rationale",
 "visual_evidence_notes","annotation_timestamp")
LEGACY_ANNOTATOR_FIELDS=tuple(field for field in ANNOTATOR_FIELDS if field!="claim_id")
with TEMPLATE_RELATIVE_PATH.open("r",encoding="utf-8-sig",newline="") as _template_handle:
    TEMPLATE_FIELDS=tuple(next(csv.reader(_template_handle)))


def _write_new(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("xb") as handle: handle.write(payload)


def _write_csv_new(path: Path, fields: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> str:
    import io
    stream=io.StringIO(newline="")
    writer=csv.DictWriter(stream,fieldnames=list(fields),lineterminator="\n",extrasaction="ignore")
    writer.writeheader(); writer.writerows(rows)
    data=stream.getvalue().encode("utf-8")
    _write_new(path,data)
    return hashlib.sha256(data).hexdigest()


def _audit(output: Path, event: str, details: Mapping[str, Any]) -> None:
    audit=output.with_suffix(output.suffix+".audit.jsonl")
    audit.parent.mkdir(parents=True,exist_ok=True)
    record={"event":event,"timestamp_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),**dict(details)}
    with audit.open("a",encoding="utf-8") as handle: handle.write(json.dumps(record,ensure_ascii=False)+"\n")


def _load_freeze(path: str | Path) -> dict[str,Any]:
    file=Path(path).resolve()
    result=verify_freeze(file)
    if not result["valid"]: raise ValueError("freeze verification failed: "+"; ".join(result["issues"]))
    freeze=json.loads(file.read_text(encoding="utf-8"))
    if len(freeze.get("images",[]))!=24: raise ValueError("annotation generation requires a complete 24-image freeze")
    return freeze


def _legacy_task_id(protocol_sha: str,image_id: str,claim_id: str) -> str:
    raw=f"tavci-annotation-task-v1|{protocol_sha}|{image_id}|{claim_id}".encode("utf-8")
    return "task_"+hashlib.sha256(raw).hexdigest()[:24]


def _task_id(freeze_id: str, run_uuid: str, image_id: str, claim_id: str, claim_text: str,
             protocol_provenance: Mapping[str, Any]) -> str:
    """Version 2 binds opaque task identity to one frozen run and exact claim bytes."""
    claim_sha=hashlib.sha256(claim_text.encode("utf-8")).hexdigest()
    protocol_identity={field:str(protocol_provenance.get(field) or "") for field in
        ("annotation_protocol_id","annotation_protocol_version","annotation_protocol_sha256")}
    identity={"scheme":"tavci-annotation-task-v2","freeze_id":freeze_id,"run_uuid":run_uuid,
        "image_id":image_id,"claim_id":claim_id,"claim_content_sha256":claim_sha,
        "protocol_identity":protocol_identity}
    digest=hashlib.sha256(json.dumps(identity,sort_keys=True,separators=(",", ":"),ensure_ascii=False).encode("utf-8")).hexdigest()
    return "task_v2_"+digest[:32]


_ISO8601_TZ_RE=re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:\d{2})$")


def _valid_iso8601_timestamp(value: str) -> bool:
    value=str(value or "").strip()
    if not _ISO8601_TZ_RE.fullmatch(value) or value.endswith("-00:00"):
        return False
    try:
        parsed=datetime.fromisoformat(value[:-1]+"+00:00" if value.endswith("Z") else value)
    except ValueError:
        return False
    return parsed.tzinfo is not None and parsed.utcoffset() is not None


def _safe_frozen_image_path(project_root: str | Path, relative_path: str) -> Path:
    value=str(relative_path or "")
    if not value or "\\" in value:
        raise ValueError("frozen image path must use the exact project-relative POSIX path")
    rel=PurePosixPath(value)
    if rel.is_absolute() or ".." in rel.parts or rel.parts[:2]!=("research","pilot_images"):
        raise ValueError("frozen image path must remain below research/pilot_images")
    root=Path(project_root).resolve()
    allowed=(root/"research"/"pilot_images").resolve()
    image=(root.joinpath(*rel.parts)).resolve()
    try:
        image.relative_to(allowed)
    except ValueError as exc:
        raise ValueError("resolved image path escapes the permitted pilot image directory") from exc
    return image


def _verify_frozen_image_assignment(item: Mapping[str, Any], project_root: str | Path, *, require_canonical: bool = False) -> list[str]:
    rel=str(item.get("original_image_path") or item.get("path") or "")
    label=str(item.get("annotation_task_id") or item.get("image_id") or "<unknown>")
    try:
        path=_safe_frozen_image_path(project_root,rel)
    except ValueError as exc:
        return [f"image path policy mismatch for {label}: {exc}"]
    if not path.is_file():
        return [f"frozen original image is missing for {label}"]
    expected_file=str(item.get("original_image_sha256") or item.get("image_sha256") or "").lower()
    if not re.fullmatch(r"[0-9a-f]{64}",expected_file) or sha256_file(path)!=expected_file:
        return [f"frozen original image encoded SHA-256 mismatch for {label}"]
    errors=[]
    try:
        with Image.open(path) as opened:
            width,height=opened.size
            if width*height>MAX_PIXELS:
                return [f"frozen original image exceeds decoded pixel limit for {label}"]
            image=prepare_inference_image_rgb(opened)
            image.load()
            identity=canonical_original_image_identity(image).to_dict()
    except Exception as exc:
        return [f"frozen original image cannot be decoded for {label}: {type(exc).__name__}"]
    expected_pixel=str(item.get("canonical_rgb_pixel_sha256") or item.get("pixel_sha256") or "").lower()
    expected_identity=str(item.get("canonical_image_identity_sha256") or item.get("image_identity_sha256") or "").lower()
    # Legacy task maps predate the explicit canonical identity fields. Their
    # encoded hash still pins the exact bytes; current v3 maps must pin both.
    if expected_pixel and identity.get("pixel_sha256")!=expected_pixel:
        errors.append(f"frozen original image canonical RGB pixel identity mismatch for {label}")
    if expected_identity and identity.get("sha256")!=expected_identity:
        errors.append(f"frozen original image canonical identity mismatch for {label}")
    if item.get("image_width",item.get("width")) is not None and int(item.get("image_width",item.get("width")))!=identity.get("width"):
        errors.append(f"frozen original image width mismatch for {label}")
    if item.get("image_height",item.get("height")) is not None and int(item.get("image_height",item.get("height")))!=identity.get("height"):
        errors.append(f"frozen original image height mismatch for {label}")
    if not expected_pixel and not expected_identity and require_canonical:
        errors.append(f"current frozen assignment lacks canonical original-image identity for {label}")
    return errors


def prepare_blinded_batches(freeze_path: str | Path, annotators: Sequence[str], output_dir: str | Path,
                            mapping_path: str | Path, seeds: Mapping[str,int]) -> dict[str,Any]:
    if len(annotators)<2 or len(set(annotators))!=len(annotators) or any(not re.fullmatch(r"[A-Za-z0-9_-]{1,64}",str(x)) for x in annotators):
        raise ValueError("provide at least two unique pseudonymous annotator IDs using letters, digits, underscore, or hyphen")
    if set(annotators)-set(seeds): raise ValueError("a deterministic shuffle seed is required for every annotator")
    freeze=_load_freeze(freeze_path)
    output=Path(output_dir).resolve()
    mapping=Path(mapping_path).resolve()
    try:
        mapping.relative_to(output)
    except ValueError:
        pass
    else:
        raise ValueError("private manager map must resolve outside the shareable annotation batch directory")
    if output.exists() and any(output.iterdir()): raise FileExistsError(f"annotation batch directory is not empty: {output}")
    if mapping.exists(): raise FileExistsError(f"refusing to overwrite private manager map: {mapping}")
    provenance={key:(freeze.get("annotation_protocol_provenance") or {}).get(key) for key in PROVENANCE_FIELDS}
    if any(not provenance[k] for k in PROVENANCE_FIELDS): raise ValueError("freeze lacks complete protocol/template provenance")
    freeze_id=str(freeze.get("freeze_id") or "")
    freeze_sha256=str(freeze.get("freeze_sha256") or "").lower()
    run_identity=freeze.get("run_identity") or {}
    run_hash=str(run_identity.get("run_hash") or "").lower()
    run_uuid=str(run_identity.get("run_uuid") or "")
    try:
        uuid_value=str(uuid.UUID(run_uuid))
    except (ValueError,TypeError,AttributeError):
        uuid_value=""
    if (not freeze_id or not re.fullmatch(r"[0-9a-f]{64}",freeze_sha256)
            or not re.fullmatch(r"[0-9a-f]{64}",run_hash) or uuid_value!=run_uuid):
        raise ValueError("freeze is missing valid freeze SHA-256, run hash, or canonical run UUID for task identity")
    assignments=[]; private=[]
    for image in freeze["images"]:
        for claim in image.get("eligible_claims",[]):
            if str(claim.get("record_type") or "eligible_claim")=="omission_fact":
                continue
            claim_id=str(claim.get("claim_id") or "")
            raw_text=claim.get("assertion_text") if claim.get("assertion_text") is not None else claim.get("text") if claim.get("text") is not None else claim.get("claim")
            text=str(raw_text or "")
            claim_type=str(claim.get("claim_type") or claim.get("kind") or "other")
            if not claim_id or not text.strip() or not claim_type.strip(): raise ValueError(f"frozen claim lacks claim_id, exact text, or claim type for image {image.get('image_id')}")
            task=_task_id(freeze_id,run_uuid,str(image["image_id"]),claim_id,text,provenance)
            assignment={"annotation_task_id":task,"image_id":str(image["image_id"]),"claim_id":claim_id,
                "image_sha256":str(image["file_sha256"]),"original_image_path":str(image["path"]),"claim_text":text,
                "claim_type":claim_type,"canonical_rgb_pixel_sha256":image.get("pixel_sha256"),
                "canonical_image_identity_sha256":image.get("image_identity_sha256"),
                "image_width":image.get("width"),"image_height":image.get("height"),
                "color_representation":image.get("color_representation","RGB")}
            assignments.append(assignment)
            private.append({**assignment,"assigned_annotator_ids":list(annotators),
                "eligible_pool_hash":image.get("eligible_pool_sha256"),
                "caption_bank_hash":image.get("caption_bank_sha256"),"source_id":image.get("source_id"),
                "source_url":image.get("source_url"),"license":image.get("license"),
                "caption_provenance":image.get("caption_bank"),
                "efg_selections":{c:image.get("strategies",{}).get(c,{}).get("selected_claims_in_rank_order",[]) for c in "EFG"}})
    if not assignments: raise ValueError("freeze contains no eligible claims")
    mapping_payload=json.dumps({"schema":"tavci-private-annotation-map-v3","task_id_scheme":"tavci-annotation-task-v2",
        "image_path_policy":{"schema":"project-relative-pilot-image-path-v1","allowed_prefix":"research/pilot_images",
            "remapping":"explicit alternate project root only; exact relative field and content hashes remain frozen"},
        "freeze_id":freeze_id,"freeze_sha256":freeze_sha256,"run_hash":run_hash,"run_uuid":run_uuid,
        "protocol_provenance":provenance,"assignments":private},ensure_ascii=False,indent=2).encode("utf-8")+b"\n"
    output.mkdir(parents=True,exist_ok=True)
    _write_new(mapping,mapping_payload)
    batch_summaries={}
    for annotator in annotators:
        seed=int(seeds[annotator]); rows=[]
        ordered=list(assignments); random.Random(seed).shuffle(ordered)
        for item in ordered:
            rows.append({"annotation_task_id":item["annotation_task_id"],"annotator_id":annotator,
                **provenance,"freeze_id":freeze.get("freeze_id", ""),"freeze_sha256":freeze.get("freeze_sha256", ""),
                "run_hash":run_identity.get("run_hash", ""),"run_uuid":run_identity.get("run_uuid", ""),
                "image_id":item["image_id"],"claim_id":item["claim_id"],"original_image_path":item["original_image_path"],
                "original_image_sha256":item["image_sha256"],"claim_text":item["claim_text"],
                "claim_type":item["claim_type"],"truth":"","importance":"","importance_rationale":"",
                "visual_evidence_notes":"","annotation_timestamp":""})
        csv_path=output/f"annotator_{annotator}.csv"
        csv_hash=_write_csv_new(csv_path,ANNOTATOR_FIELDS,rows)
        batch_meta={"schema":"tavci-blinded-batch-v1","annotator_id":annotator,"randomization_seed":seed,
            "freeze_id":freeze["freeze_id"],"freeze_sha256":freeze.get("freeze_sha256"),
            "run_hash":run_identity.get("run_hash"),"run_uuid":run_identity.get("run_uuid"),
            "task_count":len(rows),"protocol_provenance":provenance,
            "csv_path":csv_path.name,"csv_sha256":csv_hash}
        meta_path=output/f"annotator_{annotator}.batch.json"
        _write_new(meta_path,json.dumps(batch_meta,indent=2,ensure_ascii=False).encode("utf-8")+b"\n")
        _audit(meta_path,"prepare_blinded_batch",{"csv_sha256":csv_hash,"task_count":len(rows),"seed":seed})
        batch_summaries[annotator]=batch_meta
    return {"freeze_id":freeze["freeze_id"],"annotator_count":len(annotators),"task_count_per_annotator":len(assignments),
        "batch_summaries":batch_summaries,"private_mapping_path":str(mapping)}


def validate_raw_annotations(csv_path: str | Path, mapping_path: str | Path, *,
                             project_root: str | Path | None = None) -> dict[str,Any]:
    mapping=json.loads(Path(mapping_path).read_text(encoding="utf-8"))
    prov=mapping.get("protocol_provenance") or {}
    map_schema=str(mapping.get("schema") or "")
    is_current=map_schema=="tavci-private-annotation-map-v3"
    legacy=map_schema=="tavci-private-annotation-map-v2"
    errors=[]
    if not (is_current or legacy):
        errors.append(f"unsupported private annotation mapping schema {map_schema!r}")
    if is_current:
        if mapping.get("task_id_scheme")!="tavci-annotation-task-v2":
            errors.append("current private mapping has an unsupported task-ID scheme")
        expected_policy={"schema":"project-relative-pilot-image-path-v1","allowed_prefix":"research/pilot_images",
            "remapping":"explicit alternate project root only; exact relative field and content hashes remain frozen"}
        if mapping.get("image_path_policy")!=expected_policy:
            errors.append("current private mapping image-path remapping policy is missing or changed")
        for field,pattern in (("freeze_sha256",r"[0-9a-f]{64}"),("run_hash",r"[0-9a-f]{64}")):
            if not re.fullmatch(pattern,str(mapping.get(field) or "")):
                errors.append(f"current private mapping has missing or malformed {field}")
        try:
            if str(uuid.UUID(str(mapping.get("run_uuid") or "")))!=mapping.get("run_uuid"):
                raise ValueError("noncanonical UUID")
        except (ValueError,TypeError,AttributeError):
            errors.append("current private mapping has missing or malformed run_uuid")
    root=Path(project_root).resolve() if project_root is not None else PROJECT_ROOT.resolve()
    assignments=mapping.get("assignments",[])
    if not isinstance(assignments,list):
        errors.append("private annotation mapping assignments must be a list")
        assignments=[]
    by_task={}; expected_pairs=set(); verified_images={}
    for assignment in assignments:
        task=str(assignment.get("annotation_task_id") or "")
        if not task or task in by_task:
            errors.append(f"private mapping has missing or duplicate task assignment {task!r}")
            continue
        by_task[task]=assignment
        if is_current:
            expected_task=_task_id(str(mapping.get("freeze_id") or ""),str(mapping.get("run_uuid") or ""),
                str(assignment.get("image_id") or ""),str(assignment.get("claim_id") or ""),
                str(assignment.get("claim_text") or ""),prov)
            if task!=expected_task:
                errors.append(f"private mapping task ID does not bind frozen identity for {task}")
        elif task!=_legacy_task_id(str(prov.get("annotation_protocol_sha256") or ""),
                str(assignment.get("image_id") or ""),str(assignment.get("claim_id") or "")):
            errors.append(f"legacy private mapping task ID does not match v1 scheme for {task}")
        annotators=assignment.get("assigned_annotator_ids",[])
        if not annotators and assignment.get("annotator_id"):
            annotators=[assignment.get("annotator_id")]
        expected_pairs.update((task,str(annotator)) for annotator in annotators)
        image_key=(str(assignment.get("original_image_path") or assignment.get("path") or ""),
                   str(assignment.get("image_sha256") or assignment.get("original_image_sha256") or ""))
        if image_key not in verified_images:
            verified_images[image_key]=_verify_frozen_image_assignment(assignment,root,require_canonical=is_current)
        errors.extend(verified_images[image_key])
    if not by_task:
        errors.append("private annotation mapping contains no task assignments")
    if is_current and not all(str(mapping.get(key) or "").strip() for key in
            ("freeze_id","freeze_sha256","run_hash","run_uuid")):
        errors.append("current private mapping lacks complete freeze/run identity")
    if any(not str(prov.get(field) or "").strip() for field in PROVENANCE_FIELDS):
        errors.append("private annotation mapping lacks complete protocol provenance")

    seen=set(); labels={}; image_hashes={}; rows=[]
    with Path(csv_path).open("r",encoding="utf-8-sig",newline="") as handle:
        reader=csv.DictReader(handle)
        observed_fields=tuple(reader.fieldnames or ())
        expected_schema=LEGACY_ANNOTATOR_FIELDS if legacy else ANNOTATOR_FIELDS
        if observed_fields != expected_schema:
            errors.append("annotator CSV columns do not match blinded schema")
        for line_no,row in enumerate(reader,2):
            task=str(row.get("annotation_task_id") or ""); annotator=str(row.get("annotator_id") or "")
            key=(task,annotator)
            if key in seen: errors.append(f"line {line_no}: duplicate task/annotator response {key}")
            seen.add(key)
            if task not in by_task: errors.append(f"line {line_no}: unknown annotation task {task!r}"); continue
            expected=by_task[task]
            expected_hash=str(expected.get("original_image_sha256") or expected.get("image_sha256") or "")
            exact_fields={"annotation_task_id":task,"image_id":str(expected.get("image_id") or ""),
                "original_image_sha256":expected_hash,
                "claim_text":str(expected.get("claim_text") or ""),"claim_type":str(expected.get("claim_type") or ""),
                "original_image_path":str(expected.get("original_image_path") or expected.get("path") or "")}
            if not legacy:
                exact_fields["claim_id"]=str(expected.get("claim_id") or "")
            for field,expected_value in exact_fields.items():
                if str(row.get(field) or "")!=expected_value:
                    errors.append(f"line {line_no}: frozen assignment {field} mismatch for task {task}")
            assigned_annotators=expected.get("assigned_annotator_ids",[])
            if not assigned_annotators and expected.get("annotator_id"):
                assigned_annotators=[expected.get("annotator_id")]
            if annotator not in assigned_annotators:
                errors.append(f"line {line_no}: annotator is not assigned to task {task}")
            if not annotator: errors.append(f"line {line_no}: annotator_id missing")
            for field in PROVENANCE_FIELDS:
                if str(row.get(field) or "") != str(prov.get(field) or ""):
                    errors.append(f"line {line_no}: {field} mismatch")
            for field in ("freeze_id", "freeze_sha256", "run_hash", "run_uuid"):
                expected_value = mapping.get(field)
                if expected_value is not None and str(row.get(field) or "") != str(expected_value):
                    errors.append(f"line {line_no}: {field} mismatch")
            truth=str(row.get("truth") or "").strip()
            if truth and truth not in CANONICAL_LABELS: errors.append(f"line {line_no}: invalid truth label {truth!r}")
            if truth: labels.setdefault(task,{}).setdefault(truth,0); labels[task][truth]+=1
            importance=str(row.get("importance") or "").strip()
            if importance and importance not in {"1","2","3"}: errors.append(f"line {line_no}: invalid importance {importance!r}")
            if truth or importance:
                if not _valid_iso8601_timestamp(str(row.get("annotation_timestamp") or "")):
                    errors.append(f"line {line_no}: completed truth/importance response requires a valid ISO-8601 timestamp with timezone")
            if importance in {"1","3"} and not str(row.get("importance_rationale") or "").strip():
                errors.append(f"line {line_no}: importance {importance} requires importance_rationale")
            image_hashes.setdefault(str(row.get("image_id")),set()).add(str(row.get("original_image_sha256")))
            rows.append(dict(row))
    for image_id,hashes in image_hashes.items():
        if len(hashes)>1: errors.append(f"conflicting image hashes for image {image_id}")
    present={(str(r.get("annotation_task_id") or ""),str(r.get("annotator_id") or "")) for r in rows}
    missing_pairs=sorted(expected_pairs-present)
    missing=sorted({task for task,_ in missing_pairs})
    disagreements=sorted(task for task,counts in labels.items() if len(counts)>1)
    return {"valid":not errors,"rows":rows,"errors":errors,"missing_task_ids":missing,
        "missing_task_assignments":[{"annotation_task_id":task,"annotator_id":annotator} for task,annotator in missing_pairs],
        "blank_label_task_ids":sorted({r["annotation_task_id"] for r in rows if not str(r.get("truth") or "").strip()}),
        "blank_importance_task_ids":sorted({r["annotation_task_id"] for r in rows if not str(r.get("importance") or "").strip()}),
        "disagreement_task_ids":disagreements,"task_count":len(by_task),"response_count":len(rows),
        "protocol_provenance":prov,"mapping_schema":map_schema}


def combine_annotation_csvs(csv_paths: Sequence[str | Path],mapping_path: str | Path,output_path: str | Path, *,
                            project_root: str | Path | None = None) -> dict[str,Any]:
    if len(csv_paths)<2: raise ValueError("combine requires at least two per-annotator CSVs")
    combined=[]; seen=set(); provenance=None
    for source in csv_paths:
        result=validate_raw_annotations(source,mapping_path,project_root=project_root)
        if result["errors"]: raise ValueError(f"invalid raw annotation file {source}: "+"; ".join(result["errors"]))
        provenance=result["protocol_provenance"]
        for row in result["rows"]:
            key=(row.get("annotation_task_id"),row.get("annotator_id"))
            if key in seen: raise ValueError(f"duplicate task/annotator response across input files: {key}")
            seen.add(key); combined.append(row)
    output=Path(output_path); digest=_write_csv_new(output,ANNOTATOR_FIELDS,combined)
    validation=validate_raw_annotations(output,mapping_path,project_root=project_root)
    _audit(output,"combine_annotator_csvs",{"input_file_count":len(csv_paths),"row_count":len(combined),
        "missing_task_assignment_count":len(validation["missing_task_assignments"]),"output_sha256":digest,
        "protocol_provenance":provenance})
    return {"output_path":str(output),"output_sha256":digest,"row_count":len(combined),
        "missing_task_assignments":validation["missing_task_assignments"],"protocol_provenance":provenance}


def import_raw_annotations(csv_path: str | Path,mapping_path: str | Path,output_path: str | Path, *,
                           project_root: str | Path | None = None) -> dict[str,Any]:
    result=validate_raw_annotations(csv_path,mapping_path,project_root=project_root)
    if result["errors"]: raise ValueError("raw annotation validation failed: "+"; ".join(result["errors"]))
    raw=Path(csv_path).read_bytes(); dest=Path(output_path); _write_new(dest,raw)
    _audit(dest,"import_raw_annotations",{"source_sha256":hashlib.sha256(raw).hexdigest(),"row_count":result["response_count"],
        "missing_task_count":len(result["missing_task_ids"]),"blank_label_count":len(result["blank_label_task_ids"])})
    return {key:value for key,value in result.items() if key!="rows"}|{"output_path":str(dest),"output_sha256":sha256_file(dest)}


def _immutable_queue_digest(rows: Sequence[Mapping[str, Any]]) -> str:
    stable_fields=("annotation_task_id","image_id","claim_id","image_sha256","original_image_path","claim_text","claim_type",
        "annotator_labels_json","expected_annotator_ids_json","freeze_id","freeze_sha256","run_hash","run_uuid",*PROVENANCE_FIELDS)
    stable=[{field:row.get(field,"") for field in stable_fields} for row in rows]
    return hashlib.sha256(json.dumps(stable,sort_keys=True,ensure_ascii=False,separators=(",", ":")).encode("utf-8")).hexdigest()


def _verify_lock_links(lock: Mapping[str, Any], locked_csv: Path) -> None:
    if lock.get("locked") is not True or sha256_file(locked_csv)!=lock.get("csv_sha256"):
        raise ValueError("locked annotation export changed after lock")
    for label,path_key,hash_key in (("raw annotations","raw_annotations_path","raw_annotations_sha256"),
        ("private manager map","mapping_path","mapping_sha256"),("adjudication queue","queue_path","queue_sha256"),
        ("raw response archive","raw_response_archive_path","raw_response_archive_sha256")):
        path=Path(str(lock.get(path_key) or ""))
        if not path.is_file() or sha256_file(path)!=lock.get(hash_key):
            raise ValueError(f"locked {label} source missing or changed")
    manifest_path=Path(str(lock.get("queue_manifest_path") or ""))
    manifest_sidecar=manifest_path.with_suffix(manifest_path.suffix+".sha256")
    if (not manifest_path.is_file() or sha256_file(manifest_path)!=lock.get("queue_manifest_sha256")
            or not manifest_sidecar.is_file()):
        raise ValueError("locked adjudication queue manifest missing or changed")
    manifest_bytes=manifest_path.read_bytes()
    if manifest_sidecar.read_text(encoding="utf-8").split()[0]!=hashlib.sha256(manifest_bytes).hexdigest():
        raise ValueError("locked adjudication queue manifest sidecar mismatch")


def prepare_adjudication_queue(raw_path: str | Path,mapping_path: str | Path,output_path: str | Path, *,
                               project_root: str | Path | None = None) -> dict[str,Any]:
    result=validate_raw_annotations(raw_path,mapping_path,project_root=project_root)
    if result["errors"]: raise ValueError("raw annotation validation failed: "+"; ".join(result["errors"]))
    raw_file=Path(raw_path).resolve(); mapping_file=Path(mapping_path).resolve(); dest=Path(output_path).resolve()
    if dest.exists(): raise FileExistsError(f"refusing to overwrite adjudication queue: {dest}")
    mapping=json.loads(mapping_file.read_text(encoding="utf-8")); by_task={r["annotation_task_id"]:r for r in mapping["assignments"]}
    raw_by_task=defaultdict(list)
    for row in result["rows"]: raw_by_task[row["annotation_task_id"]].append(dict(row))
    archive=dest.with_suffix(dest.suffix+".raw_responses.jsonl")
    archive_rows=[{"annotation_task_id":task,"responses":raw_by_task.get(task,[])} for task in sorted(by_task)]
    archive_payload="".join(json.dumps(row,ensure_ascii=False,sort_keys=True)+"\n" for row in archive_rows).encode("utf-8")
    _write_new(archive,archive_payload)
    queue=[]
    for task,item in sorted(by_task.items()):
        responses=raw_by_task.get(task,[])
        expected=sorted(str(x) for x in item.get("assigned_annotator_ids",[]))
        queue.append({"annotation_task_id":task,"image_id":item["image_id"],"claim_id":item["claim_id"],
            "image_sha256":item["image_sha256"],"original_image_path":item["original_image_path"],
            "claim_text":item["claim_text"],"claim_type":item["claim_type"],
            "expected_annotator_ids_json":json.dumps(expected,separators=(",", ":")),
            "annotator_labels_json":json.dumps(responses,ensure_ascii=False,sort_keys=True),
            "adjudication_status":"","adjudicated_truth":"","adjudicated_importance":"","adjudicator_id":"",
            "adjudication_timestamp":"","adjudication_notes":"","freeze_id":mapping.get("freeze_id", ""),
            "freeze_sha256":mapping.get("freeze_sha256", ""),"run_hash":mapping.get("run_hash", ""),
            "run_uuid":mapping.get("run_uuid", ""),**mapping["protocol_provenance"]})
    fields=("annotation_task_id","image_id","claim_id","image_sha256","original_image_path","claim_text","claim_type",
        "expected_annotator_ids_json","annotator_labels_json","freeze_id","freeze_sha256","run_hash","run_uuid",
        "adjudication_status","adjudicated_truth","adjudicated_importance",
        "adjudicator_id","adjudication_timestamp","adjudication_notes",*PROVENANCE_FIELDS)
    queue_hash=_write_csv_new(dest,fields,queue)
    with dest.open("r",encoding="utf-8-sig",newline="") as _queue_handle:
        persisted_queue=list(csv.DictReader(_queue_handle))
    manifest={"schema":"tavci-adjudication-queue-manifest-v2","freeze_id":mapping.get("freeze_id"),
        "freeze_sha256":mapping.get("freeze_sha256"),"run_hash":mapping.get("run_hash"),"run_uuid":mapping.get("run_uuid"),"expected_task_ids":sorted(by_task),
        "protocol_provenance":mapping.get("protocol_provenance"),"raw_annotations_path":str(raw_file),
        "raw_annotations_sha256":sha256_file(raw_file),"mapping_path":str(mapping_file),"mapping_sha256":sha256_file(mapping_file),
        "queue_path":str(dest),"queue_prepared_sha256":queue_hash,"queue_immutable_content_sha256":_immutable_queue_digest(persisted_queue),
        "raw_response_archive_path":str(archive),"raw_response_archive_sha256":sha256_file(archive),
        "queue_created_at_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())}
    manifest_path=dest.with_suffix(dest.suffix+".manifest.json")
    manifest_bytes=json.dumps(manifest,indent=2,ensure_ascii=False,sort_keys=True).encode("utf-8")+b"\n"
    _write_new(manifest_path,manifest_bytes)
    _write_new(manifest_path.with_suffix(manifest_path.suffix+".sha256"),(hashlib.sha256(manifest_bytes).hexdigest()+"  "+manifest_path.name+"\n").encode())
    _audit(dest,"prepare_adjudication_queue",{"queued_count":len(queue),"source_sha256":manifest["raw_annotations_sha256"],"output_sha256":queue_hash})
    return {"queue_count":len(queue),"output_path":str(dest),"output_sha256":queue_hash,"manifest_path":str(manifest_path),
        "raw_response_archive_path":str(archive),"raw_response_archive_sha256":manifest["raw_response_archive_sha256"]}


def export_locked_annotations(queue_path: str | Path,output_path: str | Path,mapping_path: str | Path | None=None, *,
                              project_root: str | Path | None = None) -> dict[str,Any]:
    path=Path(queue_path).resolve(); manifest_path=path.with_suffix(path.suffix+".manifest.json")
    if not manifest_path.is_file(): raise ValueError("adjudication queue manifest is required to verify completeness")
    manifest_bytes=manifest_path.read_bytes(); sidecar=manifest_path.with_suffix(manifest_path.suffix+".sha256")
    if not sidecar.is_file() or sidecar.read_text(encoding="utf-8").split()[0]!=hashlib.sha256(manifest_bytes).hexdigest():
        raise ValueError("adjudication queue manifest integrity check failed")
    queue_manifest=json.loads(manifest_bytes.decode("utf-8"))
    resolved_mapping=Path(mapping_path).resolve() if mapping_path else Path(queue_manifest["mapping_path"]).resolve()
    if resolved_mapping!=Path(queue_manifest["mapping_path"]).resolve(): raise ValueError("private manager map path differs from queue manifest")
    for label,pkey,hkey in (("raw annotations","raw_annotations_path","raw_annotations_sha256"),
        ("mapping","mapping_path","mapping_sha256"),("raw response archive","raw_response_archive_path","raw_response_archive_sha256")):
        source=Path(queue_manifest[pkey])
        if not source.is_file() or sha256_file(source)!=queue_manifest[hkey]: raise ValueError(f"{label} changed or is missing since queue preparation")
    raw_path=Path(queue_manifest["raw_annotations_path"])
    raw_validation=validate_raw_annotations(raw_path,resolved_mapping,project_root=project_root)
    if raw_validation["errors"]:
        raise ValueError("raw annotation validation failed before lock: "+"; ".join(raw_validation["errors"]))
    mapping=json.loads(resolved_mapping.read_text(encoding="utf-8"))
    archive_path=Path(queue_manifest["raw_response_archive_path"])
    archived={}
    for line_no,line in enumerate(archive_path.read_text(encoding="utf-8").splitlines(),1):
        try:
            entry=json.loads(line)
            task=str(entry.get("annotation_task_id") or "")
            if not task or task in archived or not isinstance(entry.get("responses"),list):
                raise ValueError("missing/duplicate task ID or invalid response list")
            archived[task]=entry["responses"]
        except Exception as exc:
            raise ValueError(f"raw response archive has invalid entry on line {line_no}: {exc}") from exc
    expected_archive={str(item.get("annotation_task_id") or ""):[] for item in mapping.get("assignments",[])}
    for raw_row in raw_validation["rows"]:
        expected_archive.setdefault(str(raw_row["annotation_task_id"]),[]).append(dict(raw_row))
    if archived!=expected_archive:
        raise ValueError("raw response archive responses differ from validated original annotation rows")
    rows=list(csv.DictReader(path.open("r",encoding="utf-8-sig",newline="")))
    observed_immutable_digest=_immutable_queue_digest(rows)
    if observed_immutable_digest!=queue_manifest.get("queue_immutable_content_sha256"):
        raise ValueError(f"adjudication queue immutable response or identity fields changed ({observed_immutable_digest} != {queue_manifest.get('queue_immutable_content_sha256')})")
    mapped={str(item["annotation_task_id"]):item for item in mapping.get("assignments",[])}
    expected=set(queue_manifest.get("expected_task_ids",[])); seen=set(); locked=[]; status_counts=defaultdict(int); adjudicator_rows=[]
    for row in rows:
        task=str(row.get("annotation_task_id") or "")
        if not task or task in seen: raise ValueError(f"missing or duplicate adjudication task {task!r}")
        seen.add(task)
        source=mapped.get(task)
        source_hash=str(source.get("image_sha256") or source.get("original_image_sha256") or "") if source else ""
        expected_queue_identity={"claim_id":str(source.get("claim_id") or "") if source else "",
            "image_id":str(source.get("image_id") or "") if source else "","image_sha256":source_hash,
            "original_image_path":str(source.get("original_image_path") or source.get("path") or "") if source else "",
            "claim_text":str(source.get("claim_text") or "") if source else "",
            "claim_type":str(source.get("claim_type") or "") if source else ""}
        if not source or any(str(row.get(field) or "")!=value for field,value in expected_queue_identity.items()):
            raise ValueError(f"queue identity does not match private map for task {task}")
        for field in ("freeze_id","freeze_sha256","run_hash","run_uuid"):
            if str(row.get(field) or "")!=str(mapping.get(field) or ""):
                raise ValueError(f"queue {field} mismatch for task {task}")
        for field in PROVENANCE_FIELDS:
            if str(row.get(field) or "")!=str((queue_manifest.get("protocol_provenance") or {}).get(field) or ""):
                raise ValueError(f"queue {field} mismatch for task {task}")
        status=str(row.get("adjudication_status") or "").strip()
        truth=str(row.get("adjudicated_truth") or "").strip()
        importance=str(row.get("adjudicated_importance") or "").strip()
        adjudicator=str(row.get("adjudicator_id") or "").strip(); timestamp=str(row.get("adjudication_timestamp") or "").strip()
        notes=str(row.get("adjudication_notes") or "").strip()
        if status not in {"agreement","adjudicated","unresolved"}: raise ValueError(f"task {task} is not final: invalid adjudication status {status!r}")
        if not adjudicator or not _valid_iso8601_timestamp(timestamp): raise ValueError(f"task {task} lacks adjudicator ID or a valid ISO-8601 timestamp with timezone")
        raw_responses=json.loads(row.get("annotator_labels_json") or "[]")
        expected_annotators=set(json.loads(row.get("expected_annotator_ids_json") or "[]"))
        if status=="agreement":
            responses={str(item.get("annotator_id") or ""):item for item in raw_responses}
            if len(responses)!=len(raw_responses): raise ValueError(f"agreement contains duplicate annotator responses for task {task}")
            if len(expected_annotators)<2 or set(responses)!=expected_annotators:
                raise ValueError(f"agreement requires responses from all expected annotators for task {task}")
            if any(not str(responses[a].get("truth") or "").strip() or not str(responses[a].get("importance") or "").strip() for a in expected_annotators):
                raise ValueError(f"agreement requires completed truth and importance from every annotator for task {task}")
            for annotator in expected_annotators:
                response=responses[annotator]
                if not _valid_iso8601_timestamp(str(response.get("annotation_timestamp") or "")):
                    raise ValueError(f"agreement response lacks a valid timestamp for task {task}")
                if str(response.get("importance") or "").strip() in {"1","3"} and not str(response.get("importance_rationale") or "").strip():
                    raise ValueError(f"agreement response importance 1 or 3 requires rationale for task {task}")
            truths={str(responses[a].get("truth") or "").strip() for a in expected_annotators}
            importances={str(responses[a].get("importance") or "").strip() for a in expected_annotators}
            if len(truths)!=1 or len(importances)!=1 or truth not in truths or importance not in importances:
                raise ValueError(f"agreement requires unanimous truth and importance matching final values for task {task}")
        elif status=="adjudicated":
            if truth not in CANONICAL_LABELS or importance not in {"1","2","3"} or not notes:
                raise ValueError(f"adjudicated task {task} requires final truth, importance, and rationale")
        else:
            if truth or importance or not notes:
                raise ValueError(f"unresolved task {task} must keep final truth and importance blank and include a reason")
        if status!="unresolved" and (truth not in CANONICAL_LABELS or importance not in {"1","2","3"}):
            raise ValueError(f"task {task} lacks valid final truth or importance")
        status_counts[status]+=1
        archive_entry={"annotation_task_id":task,"responses":raw_responses}
        out={field:"" for field in TEMPLATE_FIELDS}
        out.update({"record_type":"eligible_claim","image_id":source["image_id"],"image_sha256":source_hash,
            "original_image_path":expected_queue_identity["original_image_path"],
            "claim_id":source["claim_id"],"claim_text":source["claim_text"],"claim_type":source["claim_type"],
            "truth":truth if status!="unresolved" else "","importance":importance if status!="unresolved" else "",
            "annotator_id":";".join(sorted(expected_annotators)),"adjudication_status":status,
            "adjudicated_truth":truth,"adjudicated_importance":importance,"adjudicator_id":adjudicator,
            "adjudication_timestamp":timestamp,"adjudication_notes":notes,"annotation_task_id":task,
            "freeze_id":queue_manifest.get("freeze_id"),"freeze_sha256":queue_manifest.get("freeze_sha256"),
            "run_hash":queue_manifest.get("run_hash"),"run_uuid":queue_manifest.get("run_uuid"),
            "raw_annotations_sha256":queue_manifest["raw_annotations_sha256"],
            "raw_response_archive_sha256":queue_manifest["raw_response_archive_sha256"],
            "adjudication_queue_sha256":queue_manifest.get("queue_prepared_sha256"),
            **{key:row.get(key) for key in PROVENANCE_FIELDS}})
        locked.append(out); adjudicator_rows.append({"annotation_task_id":task,"status":status,"adjudicator_id":adjudicator,"timestamp":timestamp})
    if seen!=expected: raise ValueError(f"adjudication queue is incomplete or altered; missing={sorted(expected-seen)}, unknown={sorted(seen-expected)}")
    dest=Path(output_path).resolve(); digest=_write_csv_new(dest,TEMPLATE_FIELDS,locked)
    lock={"schema":"tavci-locked-annotation-export-v2","locked":True,"locked_at_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
        "csv_sha256":digest,"row_count":len(locked),
        "task_counts":{"total":len(locked),"agreement":status_counts.get("agreement",0),
            "adjudicated":status_counts.get("adjudicated",0),"unresolved":status_counts.get("unresolved",0)},
        "status_counts":dict(status_counts),"task_adjudicator_records":adjudicator_rows,
        "freeze_id":queue_manifest.get("freeze_id"),"freeze_sha256":queue_manifest.get("freeze_sha256"),
        "run_hash":queue_manifest.get("run_hash"),"run_uuid":queue_manifest.get("run_uuid"),
        "protocol_provenance":queue_manifest.get("protocol_provenance"),
        "raw_annotations_path":queue_manifest["raw_annotations_path"],"raw_annotations_sha256":queue_manifest["raw_annotations_sha256"],
        "mapping_path":str(resolved_mapping),"mapping_sha256":queue_manifest["mapping_sha256"],
        "queue_path":str(path),"queue_sha256":sha256_file(path),
        "queue_manifest_path":str(manifest_path),"queue_manifest_sha256":sha256_file(manifest_path),
        "raw_response_archive_path":queue_manifest["raw_response_archive_path"],
        "raw_response_archive_sha256":queue_manifest["raw_response_archive_sha256"],
        "raw_response_task_ids":sorted(expected)}
    lock_path=dest.with_suffix(dest.suffix+".lock.json"); lock_bytes=json.dumps(lock,indent=2,ensure_ascii=False,sort_keys=True).encode("utf-8")+b"\n"
    _write_new(lock_path,lock_bytes)
    _write_new(lock_path.with_suffix(lock_path.suffix+".sha256"),(hashlib.sha256(lock_bytes).hexdigest()+"  "+lock_path.name+"\n").encode())
    _audit(dest,"export_locked_annotations",{"locked":True,"csv_sha256":digest,"row_count":len(locked),"status_counts":dict(status_counts)})
    return lock


def attach_manager_metadata(locked_path: str | Path, manager_csv: str | Path, output_path: str | Path) -> dict[str,Any]:
    locked=Path(locked_path).resolve(); lock_path=locked.with_suffix(locked.suffix+".lock.json")
    if not lock_path.is_file(): raise ValueError("manager metadata can be attached only after a locked adjudication export")
    lock_bytes=lock_path.read_bytes(); sidecar=lock_path.with_suffix(lock_path.suffix+".sha256")
    if not sidecar.is_file() or sidecar.read_text(encoding="utf-8").split()[0]!=hashlib.sha256(lock_bytes).hexdigest():
        raise ValueError("locked annotation manifest integrity check failed")
    lock=json.loads(lock_bytes.decode("utf-8")); _verify_lock_links(lock,locked)
    rows=list(csv.DictReader(locked.open("r",encoding="utf-8-sig",newline="")))
    with Path(manager_csv).open("r",encoding="utf-8-sig",newline="") as handle: manager=list(csv.DictReader(handle))
    key=lambda row:(str(row.get("image_id") or ""),str(row.get("claim_id") or ""))
    lookup={key(row):row for row in manager}
    if len(lookup)!=len(manager): raise ValueError("duplicate manager metadata row")
    expected_keys={key(row) for row in rows}
    if set(lookup)!=expected_keys: raise ValueError("manager metadata must cover exactly the locked claim rows")
    for row in rows:
        metadata=lookup.get(key(row))
        if not metadata: raise ValueError(f"post-lock manager metadata missing for {key(row)!r}")
        transformed=str(metadata.get("transformed_only") or "").strip().lower()
        missing=str(metadata.get("supported_and_missing_from_original_caption") or "").strip().lower()
        if transformed not in {"yes","no"} or missing not in {"yes","no","not_applicable","not_determined"}:
            raise ValueError(f"invalid post-lock manager metadata for {key(row)!r}")
        if missing=="yes" and row.get("truth")!="supported": raise ValueError(f"supported-new-detail cannot be yes for a non-supported claim {key(row)!r}")
        if not metadata.get("data_manager_id") or not metadata.get("data_manager_timestamp") or not metadata.get("caption_alignment_version"):
            raise ValueError(f"post-lock manager provenance fields are required for {key(row)!r}")
        row["transformed_only"]=transformed; row["supported_and_missing_from_original_caption"]=missing
        row["data_manager_id"]=metadata["data_manager_id"]; row["data_manager_timestamp"]=metadata["data_manager_timestamp"]
        row["caption_alignment_version"]=metadata["caption_alignment_version"]
    dest=Path(output_path); digest=_write_csv_new(dest,TEMPLATE_FIELDS,rows)
    _audit(dest,"attach_post_lock_manager_metadata",{"locked_input_sha256":lock["csv_sha256"],"output_sha256":digest,"row_count":len(rows)})
    return {"output_path":str(dest),"output_sha256":digest,"row_count":len(rows),"source_locked_sha256":lock["csv_sha256"]}
