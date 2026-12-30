#!/usr/bin/env python
"""Prepare and validate blinded local TAVCI claim annotation CSVs."""
from __future__ import annotations
import argparse,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from src.tavci_annotation_workflow import (attach_manager_metadata,combine_annotation_csvs,export_locked_annotations,
 import_raw_annotations,prepare_adjudication_queue,prepare_blinded_batches,validate_raw_annotations)


def _audit(path:Path,event:str,payload:dict)->None:
 audit=path.with_suffix(path.suffix+".audit.jsonl"); audit.parent.mkdir(parents=True,exist_ok=True)
 with audit.open("a",encoding="utf-8") as handle:
  handle.write(json.dumps({"event":event,"timestamp_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),**payload},ensure_ascii=False)+"\n")


def main(argv=None):
 parser=argparse.ArgumentParser(description=__doc__); sub=parser.add_subparsers(dest="action",required=True)
 prep=sub.add_parser("prepare"); prep.add_argument("--freeze",required=True); prep.add_argument("--annotators",required=True,help="comma-separated pseudonymous IDs; at least two")
 prep.add_argument("--seed",type=int,required=True,help="base seed; each annotator gets a distinct recorded seed")
 prep.add_argument("--output-dir",required=True); prep.add_argument("--mapping-out",required=True)
 val=sub.add_parser("validate"); val.add_argument("--csv",required=True); val.add_argument("--mapping",required=True); val.add_argument("--project-root",help="explicit local project root for safe relative image-path remapping")
 combine=sub.add_parser("combine"); combine.add_argument("--csv",action="append",required=True,help="per-annotator CSV; repeat once per file")
 combine.add_argument("--mapping",required=True); combine.add_argument("--output",required=True); combine.add_argument("--project-root",help="explicit local project root for safe relative image-path remapping")
 imp=sub.add_parser("import"); imp.add_argument("--csv",required=True); imp.add_argument("--mapping",required=True); imp.add_argument("--output",required=True); imp.add_argument("--project-root",help="explicit local project root for safe relative image-path remapping")
 adj=sub.add_parser("adjudication-queue"); adj.add_argument("--raw",required=True); adj.add_argument("--mapping",required=True); adj.add_argument("--output",required=True); adj.add_argument("--project-root",help="explicit local project root for safe relative image-path remapping")
 lock=sub.add_parser("lock"); lock.add_argument("--queue",required=True); lock.add_argument("--mapping",required=True); lock.add_argument("--output",required=True); lock.add_argument("--project-root",help="explicit local project root for safe relative image-path remapping")
 manager=sub.add_parser("attach-manager-metadata"); manager.add_argument("--locked",required=True); manager.add_argument("--csv",required=True); manager.add_argument("--output",required=True)
 args=parser.parse_args(argv)
 if args.action=="prepare":
  annotators=[x.strip() for x in args.annotators.split(",") if x.strip()]
  seeds={name:args.seed+i for i,name in enumerate(annotators)}
  result=prepare_blinded_batches(args.freeze,annotators,args.output_dir,args.mapping_out,seeds)
 elif args.action=="validate":
  result=validate_raw_annotations(args.csv,args.mapping,project_root=args.project_root)
  result={key:value for key,value in result.items() if key!="rows"}
  _audit(Path(args.csv),"validate_raw_annotations",result)
 elif args.action=="combine": result=combine_annotation_csvs(args.csv,args.mapping,args.output,project_root=args.project_root)
 elif args.action=="import": result=import_raw_annotations(args.csv,args.mapping,args.output,project_root=args.project_root)
 elif args.action=="adjudication-queue": result=prepare_adjudication_queue(args.raw,args.mapping,args.output,project_root=args.project_root)
 elif args.action=="lock": result=export_locked_annotations(args.queue,args.output,args.mapping,project_root=args.project_root)
 else: result=attach_manager_metadata(args.locked,args.csv,args.output)
 print(json.dumps(result,indent=2,ensure_ascii=False))
 if args.action=="validate": return 0 if result.get("valid") else 2
 return 0

if __name__=="__main__": raise SystemExit(main())
