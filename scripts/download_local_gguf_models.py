"""Explicitly download one pinned local GGUF model and its projector. Never runs implicitly."""
import argparse, json, shutil, hashlib
from pathlib import Path
from huggingface_hub import hf_hub_download, HfApi
from src.llama_cpp_backend import GGUF_PROFILES

ROOT=Path(__file__).resolve().parents[1]
DEST=Path(__import__('os').environ.get('EAIC_GGUF_DIR',ROOT/'models'/'gguf'))
MANIFEST=DEST/'manifest.json'

def inspect_gguf(path):
    path=Path(path)
    if not path.is_file() or path.stat().st_size<1_000_000: raise ValueError(f'incomplete GGUF file: {path}')
    with path.open('rb') as f:
        if f.read(4)!=b'GGUF': raise ValueError(f'invalid GGUF magic: {path}')
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''): h.update(block)
    return {"filename":path.name,"path":str(path),"bytes":path.stat().st_size,"local_sha256":h.hexdigest(),
            "downloaded":True,"gguf_header_validated":True,"local_sha256_recorded":True,
            "remote_digest_available":False,"trusted_digest_compared":False,"trusted_digest_matched":None,
            "integrity_verified":False}

def reconcile_file_integrity(item, remote_sha256=None):
    """Record independent integrity facts without treating a local hash as a remote check."""
    trusted = isinstance(remote_sha256, str) and len(remote_sha256) == 64 and all(c in "0123456789abcdefABCDEF" for c in remote_sha256)
    compared = bool(trusted and item.get("local_sha256_recorded"))
    matched = (item["local_sha256"].lower() == remote_sha256.lower()) if compared else None
    return {**item, "remote_digest_available": trusted, "remote_sha256": remote_sha256 if trusted else None,
            "trusted_digest_compared": compared, "trusted_digest_matched": matched,
            "integrity_verified": bool(item.get("downloaded") and item.get("gguf_header_validated") and compared and matched)}

def manifest_integrity(files):
    return {"files_downloaded": bool(files) and all(x.get("downloaded") for x in files),
            "gguf_headers_validated": bool(files) and all(x.get("gguf_header_validated") for x in files),
            "local_sha256_recorded": bool(files) and all(x.get("local_sha256_recorded") for x in files),
            "remote_digest_available": bool(files) and all(x.get("remote_digest_available") for x in files),
            "trusted_digest_compared": bool(files) and all(x.get("trusted_digest_compared") for x in files),
            "trusted_digest_matched": (all(x.get("trusted_digest_matched") is True for x in files)
                                       if files and all(x.get("trusted_digest_compared") for x in files) else None),
            "integrity_verified": bool(files) and all(x.get("integrity_verified") for x in files),
            "local_files": files}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--model',choices=GGUF_PROFILES,required=True); a=p.parse_args()
    profile=GGUF_PROFILES[a.model]
    if not profile.gguf_commit: p.error('profile revision is not pinned')
    DEST.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(DEST).free < 8*1024**3: p.error('at least 8 GiB free disk is required for model plus projector')
    outputs=[]
    try:
        info=HfApi(token=False).model_info(profile.gguf_repo,revision=profile.gguf_commit,files_metadata=True)
        expected={s.rfilename:getattr(getattr(s,'lfs',None),'sha256',None) for s in info.siblings}
        for name in (profile.model_file,profile.mmproj_file):
            source=hf_hub_download(repo_id=profile.gguf_repo,filename=name,revision=profile.gguf_commit,
                                   local_dir=DEST,token=False)
            item=reconcile_file_integrity(inspect_gguf(source), expected.get(name))
            if item['trusted_digest_matched'] is False: raise ValueError(f'remote SHA-256 mismatch for {name}')
            outputs.append(item)
    except Exception as e: p.error(f'public model download failed: {e}')
    if MANIFEST.exists(): m=json.loads(MANIFEST.read_text(encoding='utf-8'))
    else: m=json.loads((ROOT/'configs'/'gguf_models.example.json').read_text(encoding='utf-8'))
    integrity=manifest_integrity(outputs)
    integrity['integrity_status'] = ('trusted_sha256_compared_and_matched' if integrity['integrity_verified']
                                     else 'local_sha256_recorded_remote_digest_unavailable' if not integrity['remote_digest_available']
                                     else 'trusted_sha256_comparison_incomplete')
    m['models'][a.model].pop('files_verified_locally', None)  # retired ambiguous boolean
    m['models'][a.model].update(integrity)
    MANIFEST.write_text(json.dumps(m,indent=2)+"\n",encoding='utf-8')
    print(json.dumps({"model":a.model,"revision":profile.gguf_commit,"files":outputs},indent=2))
if __name__=='__main__': main()
