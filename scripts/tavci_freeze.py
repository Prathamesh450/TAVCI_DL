#!/usr/bin/env python
"""Validate, build, and verify a complete immutable TAVCI experiment freeze."""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from src.tavci_freeze import PROJECT_ROOT, build_freeze, validate_freeze_inputs, verify_freeze


def _write_once(path: Path, data: str) -> None:
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf-8",newline="") as handle: handle.write(data)


def _audit(path: Path, command: str, result: dict) -> None:
    audit=path.with_suffix(path.suffix+".audit.jsonl")
    audit.parent.mkdir(parents=True,exist_ok=True)
    with audit.open("a",encoding="utf-8") as handle:
        handle.write(json.dumps({"command":command,"timestamp_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),"result":result},ensure_ascii=False)+"\n")


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    for name in ("validate","build"):
        child=sub.add_parser(name)
        child.add_argument("--dataset",default="research/TAVCI_PILOT_DATASET_MANIFEST.jsonl")
        child.add_argument("--run-dir",required=True)
        child.add_argument("--protocol",default="research/protocol/TAVCI_CLAIM_ANNOTATION_PROTOCOL_v1.3.0.json")
        child.add_argument("--template",default="docs/TAVCI_ANNOTATION_TEMPLATE_v3.0.0.csv")
        child.add_argument("--guide",default="docs/TAVCI_ANNOTATION_GUIDE_v1.3.0.md")
        child.add_argument("--analysis-plan",default="research/protocol/TAVCI_STATISTICAL_ANALYSIS_PLAN_v1.0.0.json")
        child.add_argument("--output",required=True)
    verify=sub.add_parser("verify")
    verify.add_argument("--freeze",required=True)
    verify.add_argument("--protocol",default="research/protocol/TAVCI_CLAIM_ANNOTATION_PROTOCOL_v1.3.0.json")
    verify.add_argument("--template",default="docs/TAVCI_ANNOTATION_TEMPLATE_v3.0.0.csv")
    verify.add_argument("--guide",default="docs/TAVCI_ANNOTATION_GUIDE_v1.3.0.md")
    verify.add_argument("--analysis-plan",default="research/protocol/TAVCI_STATISTICAL_ANALYSIS_PLAN_v1.0.0.json")
    args=parser.parse_args(argv)
    if args.action=="validate":
        result=validate_freeze_inputs(args.dataset,args.run_dir,args.protocol,args.template,args.guide,args.analysis_plan)
        output=Path(args.output); _write_once(output,json.dumps(result,indent=2,ensure_ascii=False)+"\n")
        _audit(output,args.action,result)
    elif args.action=="build":
        try: result=build_freeze(args.dataset,args.run_dir,args.output,args.protocol,args.template,args.guide,args.analysis_plan)
        except Exception as exc:
            result={"ready":False,"error":f"{type(exc).__name__}: {exc}"}
            output=Path(args.output).with_suffix(Path(args.output).suffix+".readiness.json")
            if not output.exists(): _write_once(output,json.dumps(result,indent=2)+"\n")
            _audit(output,args.action,result)
            print(json.dumps(result,indent=2)); return 2
        _audit(Path(args.output),args.action,{"freeze_id":result["freeze_id"],"freeze_sha256":result["freeze_sha256"]})
    else:
        result=verify_freeze(args.freeze,args.protocol,args.template,args.guide,args.analysis_plan)
        _audit(Path(args.freeze),args.action,result)
    print(json.dumps(result,indent=2,ensure_ascii=False))
    return 0 if result.get("ready",result.get("valid",False)) else 2

if __name__=="__main__": raise SystemExit(main())
