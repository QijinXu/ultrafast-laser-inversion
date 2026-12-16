"""Fixed-model sensitivity to the analytic shoulder and tilt priors. No real trace is read."""
import argparse,json
from pathlib import Path
import numpy as np
from fields import HERE, read, sha, compile_target
from replay import setup,infer,write

def generate(report,weights,output):
    spec=read(HERE/"targets.json")["long"]
    setup("long")
    scores=read(report)["settings"]
    for name,method in scores.items():
        path=output/name
        path.mkdir(parents=True,exist_ok=True)
        if (path/"inference.json").is_file() or name=="tilted":
            # Use the main run to avoid duplicating an experiment.
            continue
        arrays,info=compile_target("long",spec,method["prior"])
        np.savez_compressed(path/"target.npz",**arrays)
        info.update(target_sha256=sha(path/"target.npz"),code_sha256=sha(HERE/"fields.py"))
        write(path/"compiler.json",info)
        infer("long",path,weights)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("report",type=Path);p.add_argument("weights",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args()
    generate(a.report,a.weights,a.output)

