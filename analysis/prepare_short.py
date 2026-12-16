"""Prepare *derived* short-cavity inputs for the archived trainers and evaluator.

The distribution removes a private absolute path and a working-directory name.
This changes the range-gate and manifest digests. Rebind only the exact, verified
release to a fresh output folder. Never overwrite an archive or use the new files
as evidence for the historical weights.
"""
import argparse
import hashlib
from pathlib import Path
import json
import torch
from check_data import sha_file, loads

PRIVATE = "37d3c8220f4589f1665d066153e38c05f043936140b473fb73d540efcf06123a"
PUBLIC = "caf2bfd859120b5d6d9aedcd9a0d7f35ba753148f2edd165317c3ec3b190f490"
LABELS = "adf71073b0aeb32f4e6d2186d7627175ee19943de768a9ab7f9bb67df26c52cd"
TEST = "598f59909bf2f0e4fdd996a3c3b22c91af289eaf6eda067b5935f8935c2ebcdf"
INDEX = "131d559e6368830c33c54415e4a82743dabfbb795c7021df3fa41767e9f283c9"
CACHE = "b54e7fdfb3895c2bae82dfacd96fc213552f17557ec7883b25f022aff63fa9d7"


def require(condition,item):
    if not condition:
        raise ValueError(f"Unexpected input or changed content: {item}")


def read_pt(path):
    return torch.load(path,map_location="cpu",weights_only=True)


def copy_pt(obj,path):
    def identical(a,b):
        if isinstance(a,torch.Tensor):
            return a.dtype==b.dtype and torch.equal(a,b)
        if type(a)!=type(b):return False
        if isinstance(a,dict):return a.keys()==b.keys() and all(identical(v,b[k])for k,v in a.items())
        if isinstance(a,(tuple,list)):return len(a)==len(b) and all(identical(x,y)for x,y in zip(a,b))
        return a==b
    torch.save(obj,path)
    require(identical(obj,read_pt(path)),path)


def bind(root,out):
    dataset=root/"short/04_结果/formal_main_20261017T1225Z"
    processed=root/"short/02_处理数据"
    index=root/"evaluation/formal_run_index.json"
    require(sha_file(index)==INDEX,index)
    spec=dataset/"manifest.json"
    require(sha_file(spec)==PUBLIC,spec)
    require(sha_file(dataset/"range_gate.json")==loads(spec)["range_gate_sha256"],spec)
    cache=sorted((processed/"steady_state_cache_pilot_20261019").glob("*.pt"))
    h=hashlib.sha256()
    for p in cache:
        h.update((p.name+" "+sha_file(p)+"\n").encode())
    require(len(cache)==4307 and h.hexdigest()==CACHE,"steady fields")
    out.mkdir(parents=True,exist_ok=False)
    (out/"cache").mkdir()
    ledger={"original_manifest":PRIVATE,"public_manifest":PUBLIC,"cache_count":len(cache),
            "source_cache_list":CACHE,"files":{}}
    def record(p,q):
        ledger["files"][q.relative_to(out).as_posix()]=dict(source=sha_file(p),derived=sha_file(q))
    for f,old,dst in (("compatible_labels_direct_modes_cap50_20261019.json",LABELS,"labels.json"),
                      ("test_manifest_50_20261019.json",TEST,"test.json")):
        p=processed/f
        require(sha_file(p)==old,p)
        raw=p.read_bytes()
        require(raw.count(PRIVATE.encode())==1,p)
        (out/dst).write_bytes(raw.replace(PRIVATE.encode(),PUBLIC.encode()))
        record(p,out/dst)
    new_labels=sha_file(out/"labels.json")
    weights=[r for r in loads(index)["models"] if r["cavity"]=="short"]
    require(len(weights)==20,"weights")
    parent=next(r for r in weights if r["model"]=="M0")
    for row in sorted(weights,key=lambda r:r["model"]):
        p=root/"evaluation"/row["checkpoint_member"]
        require(sha_file(p)==row["checkpoint_sha256"],p)
        obj=read_pt(p)
        m=obj["metadata"]
        require(m["manifest_sha256"]==PRIVATE,p)
        m["manifest_sha256"]=PUBLIC
        if m.get("compatible_labels_sha256"):
            require(m["compatible_labels_sha256"]==LABELS,p)
            m["compatible_labels_sha256"]=new_labels
        if m.get("base_checkpoint_sha256"):
            require(m["base_checkpoint_sha256"]==parent["checkpoint_sha256"],p)
            m["base_checkpoint_sha256"]=sha_file(out/"M0.pt")
        q=out/(row["model"]+".pt")
        copy_pt(obj,q)
        record(p,q)
    h=hashlib.sha256()
    for p in cache:
        obj=read_pt(p)
        ident=obj["identity"]
        require(ident["manifest_sha256"]==PRIVATE and ident["case_id"]==p.stem,p)
        ident["manifest_sha256"]=PUBLIC
        q=out/"cache"/p.name
        copy_pt(obj,q)
        h.update((q.name+" "+sha_file(q)+"\n").encode())
    ledger["derived_cache_list"]=h.hexdigest()
    (out/"provenance.json").write_text(json.dumps(ledger,indent=2),encoding="utf-8")
    print("Derived inputs verified:",len(cache),"fields,",len(weights),"weights. Originals unchanged.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("extraction",type=Path)
    parser.add_argument("new_folder",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1)
    bind(args.extraction,args.new_folder)

