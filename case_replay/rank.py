"""Audit all cold starts and rank survivors using the compiled target only."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from fields import read, sha

SEEDS=(20261001,20261002,20261003)


def save_rows(path,rows):
    with path.open("w",encoding="utf8",newline="") as handle:
        w=csv.DictWriter(handle,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def propagation_file(root,model,n,seed):
    return root/"propagation"/f"{model}_{n:02d}_{seed}.npz"


def verify(root):
    sample=read(root/"inference.json")
    freeze=read(root/"freeze.json")
    identity=hashlib.sha256(json.dumps(freeze,sort_keys=True).encode()).hexdigest()
    assert sha(root/"target.npz")==freeze["target"]==sample["target_sha256"]
    assert sha(root/"inference.json")==freeze["inference"]
    assert sample["models"]==["M1","M6b-C"] and sample["samples_per_model"]==50
    runs=[];groups=[]
    with np.load(root/"target.npz",allow_pickle=False) as f:
        targets={k:f[k] for k in ("acf","osa")}
    for c in sample["candidates"]:
        trio=[]
        for seed in SEEDS:
            payload=propagation_file(root,c["model"],c["number"],seed)
            record=read(payload.with_suffix(".json"))
            assert all(record[k]==v for k,v in c.items())
            assert record["input_sha256"]==identity and record["seed"]==seed
            assert sha(payload)==record["payload_sha256"]
            assert 1<=record["round_trips"]<=4000
            with np.load(payload,allow_pickle=False) as f:
                assert all(np.isfinite(f[k]).all() for k in f.files)
                for k,y in targets.items():
                    assert f[k].shape==y.shape
                    e=float(np.linalg.norm(f[k]-y)/np.linalg.norm(y))
                    assert abs(e-record[k+"_L2"])<1e-9
            trio.append(record)
            runs.append({k:v for k,v in record.items() if k!="parameters"})
        values={k:float(np.median([s[k] for s in trio])) for k in ["acf_L2","osa_L2","acf_MAE","osa_MAE"]}
        n=sum(s["stable"] for s in trio)
        e1=values["acf_L2"];e2=values["osa_L2"]
        edf,smf,pump=c["parameters"]
        groups.append(dict(model=c["model"],number=c["number"],source_index=c["source_index"],
                           EDF_m=edf,SMF_m=smf,pump_mW=pump,OC=c["oc"],stable_seeds=n,
                           eligible=int(n>=2),target_score=max(e1,e2),**values))
    keys={(g["model"],g["number"]) for g in groups}
    assert keys=={(m,i+1) for m in sample["models"] for i in range(50)}
    assert len(runs)==300 and len(groups)==100
    assert len(list((root/"propagation").glob("*.json")))==len(runs)
    assert len(list((root/"propagation").glob("*.npz")))==len(runs)
    groups.sort(key=lambda g:(-g["eligible"],g["target_score"],g["acf_L2"]+g["osa_L2"],g["model"],g["number"]))
    for i,g in enumerate(groups,1):
        g["target_rank"]=i if g["eligible"] else 0
    save_rows(root/"per_seed.csv",runs)
    save_rows(root/"target_ranking.csv",groups)
    winner=groups[0]
    summary=dict(system=sample["system"],seed_runs=len(runs),stable_runs=sum(s["stable"] for s in runs),
                 stable_configurations=sum(g["eligible"] for g in groups),target_first=winner if winner["eligible"] else None,
                 target_sha256=sample["target_sha256"],ranking_sha256=sha(root/"target_ranking.csv"))
    (root/"selection_before_measurement.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf8")
    return summary


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("case_replay",type=Path)
    a=p.parse_args()
    for system in ["long","short"]:
        print(verify(a.case_replay/system))

