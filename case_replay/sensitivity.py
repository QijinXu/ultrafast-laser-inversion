"""Check analytic flat-top priors at fixed Fig. 5a specifications against training-only simulations."""
from pathlib import Path
import json
import argparse
import numpy as np
from fields import compile_target, HERE, read, sha

def assess(root, output):
    spec = read(HERE/"targets.json")["long"]
    base = read(HERE/"templates.json")["long"]
    profiles = {
        "tilted":base,
        "softer":dict(base,edge_exponent=16),
        "blue":dict(base,tilt_per_fwhm=-base["tilt_per_fwhm"]),
        "flat":dict(base,tilt_per_fwhm=0.),
        "symmetric":dict(base,tilt_per_fwhm=0.,blue_to_red_width_ratio=1.)
    }
    # Construct all target pairs before reading any simulated training observation.
    targets={k:compile_target("long",spec,v) for k,v in profiles.items()}
    curves = {k:[] for k in profiles}
    plan=read(root/"design.json")
    split = {c["configuration_id"]:c["split"] for c in plan["configurations"]}
    for entry in plan["runs"]:
        if split[entry["configuration_id"]]!="train":continue
        run=entry["run_id"]
        record=read(root/"records"/(run+".json"))
        if record["status"]!="completed" or record["stable_single_pulse"]!=1:continue
        path=root/record["relative_npz"]
        assert root.resolve() in path.resolve().parents and sha(path)==record["file_sha256"]
        with np.load(path,allow_pickle=False) as raw:
            ac=raw["autocorrelation"].astype(np.float32).astype(np.float64)
            sp=raw["osa_linear_relative"].astype(np.float32).astype(np.float64)
        for name,(pair,_) in targets.items():
            et=float(np.abs(ac/ac.max()-pair["acf"]).mean())
            es=float(np.abs(sp/sp.max()-pair["osa"]).mean())
            curves[name].append([et+es,run,et,es])
    report={}
    for name,records in curves.items():
        assert len(records)==3200
        best=sorted(records)[:10]
        report[name]={"prior":profiles[name],"checked":len(records),"top10":best,
                      "mean_top10_sum":float(np.mean([r[0] for r in best])),
                      "compiler":targets[name][1]}
    pick=min(report,key=lambda p:report[p]["mean_top10_sum"])
    output.mkdir(exist_ok=True,parents=True)
    payload={"comparison":"Sensitivity of the analytic spectral shape to independently specified priors. Only simulated training curves enter the discrepancy.","settings":report,"smallest_training_discrepancy":pick}
    (output/"template_sensitivity.json").write_text(json.dumps(payload,indent=2,allow_nan=False),encoding="utf-8")
    print({n:q['mean_top10_sum'] for n,q in report.items()},pick)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("long_train_root",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    assess(a.long_train_root,a.output)

