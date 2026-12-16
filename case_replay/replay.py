"""Infer and independently replay the two target pairs on CPU. No instrument file is read here."""
import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
from fields import HERE, read, sha, unit, width

MODELS = ("M1", "M6b-C")
ASE = (20261001, 20261002, 20261003)
OC = {"long": (.05,.10,.15,.20,.25,.30,.35,.40), "short": (.08,.10,.12)}
SEED = {"long":20260924, "short":20261118}


def write(path, data):
    text = json.dumps(data, indent=2, allow_nan=False)
    tmp = path.with_suffix(".part")
    tmp.write_text(text,encoding="utf-8")
    tmp.replace(path)


def setup(system):
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    source = HERE.parent/"frozen_sources"/("long_cavity" if system=="long" else "short_cavity/four-meter-task-a-working")
    sys.path.insert(0,str(source))
    import torch
    torch.set_num_threads(1)
    if system == "long":
        from laser_inv.simulator.dispersion_laser import simulate_dispersion_laser
    else:
        from laser_inv.simulator.cnt_laser_torch import simulate_cnt_laser
    return source


def infer(system,out,weights):
    import torch
    if system=="long":
        from laser_inv.model.dispersion_posterior import DispersionPosterior as Model
    else:
        from laser_inv.model.second_dataset_posterior import SecondDatasetPosterior as Model
    batch={}
    target=out/"target.npz"
    assert sha(target)==read(out/"compiler.json")["target_sha256"]
    with np.load(target,allow_pickle=False) as t:
        for name,x,y,scale in (("time","delay_ps","acf",1e-12),("spectrum","wavelength_nm","osa",1e-9)):
            ax=torch.tensor(t[x],dtype=torch.float32).unsqueeze(0)*scale
            values=torch.tensor(t[y],dtype=torch.float32).unsqueeze(0)
            batch[name]=(ax,values,torch.ones_like(ax,dtype=torch.bool))
    groups=[]
    for model_name in MODELS:
        known=read(HERE/"weights.json")[f"{system}/{model_name}"]
        path=weights/known["checkpoint_member"]
        # Only unpickle the exact archived research checkpoints.
        if sha(path)!=known["checkpoint_sha256"]:raise ValueError(path)
        obj=torch.load(path,map_location="cpu",weights_only=False)
        assert obj["step"]==known["checkpoint_step"] and obj["metadata"]["model_type"]=="edm"
        net=Model(model_type="edm",sigma_data=obj["metadata"]["sigma_data"])
        net.load_state_dict(obj["model"],strict=True)
        net.eval()
        torch.manual_seed(SEED[system])
        with torch.no_grad():
            result=net.sample(batch,num_samples=50,num_steps=18)
        params=result["parameters"][0].double().numpy()
        classes=result["oc_class"][0].tolist()
        assert params.shape==(50,3) and np.isfinite(params).all() and len(classes)==50
        for j,(p,k) in enumerate(zip(params,classes)):
            groups.append(dict(system=system,model=model_name,number=j+1,source_index=j,parameters=p.tolist(),oc_class=k,oc=OC[system][k]))
        print(system,model_name,"OC frequencies",np.bincount(classes,minlength=len(OC[system])).tolist(),flush=True)
    write(out/"inference.json",dict(system=system,seed=SEED[system],models=list(MODELS),steps=18,
          torch_version=torch.__version__,samples_per_model=50,target_sha256=sha(target),
          checkpoints_sha256=sha(HERE/"weights.json"),candidates=groups))


def library(system,out,root):
    if system=="long":
        from laser_inv.data.dispersion_inverse import DispersionInverseDataset as Data
        expected=3200
    else:
        from laser_inv.data.second_dataset_inverse import SecondDatasetInverseDataset as Data
        expected=4307
    with np.load(out/"target.npz",allow_pickle=False) as t:
        target={k:t[k] for k in ("delay_ps","acf","wavelength_nm","osa")}
    ds=Data(root,"train")
    assert len(ds)==expected,(system,len(ds))
    records=[]
    for j in range(len(ds)):
        row=ds[j]
        errors=[]
        for name,x,y,fac in (("time","delay_ps","acf",1e12),("spectrum","wavelength_nm","osa",1e9)):
            axis,signal,mask=row[name]
            assert mask.all()
            axis=axis.numpy().astype(float)*fac
            assert np.max(abs(axis-target[x]))<.0005
            errors.append(float(np.mean(abs(unit(signal.numpy())-target[y]))))
        records.append([row["run_id" if system=="long" else "case_id"],*errors,sum(errors),row["payload_sha256"]])
        if hasattr(ds,"_cache"):ds._cache.clear()
    records.sort(key=lambda a:(a[3],a[0]))
    with (out/"library.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.writer(f);w.writerow(["id","temporal_MAE","spectral_MAE","sum_MAE","payload_sha256"]);w.writerows(records)
    print(system,len(records),records[:1],flush=True)


def one(args):
    import torch
    from laser_inv.physics.measurement_operators import gaussian_intensity_autocorrelation,osa_observation
    row,seed,out,identity=args
    system=row["system"]
    dest=out/"propagation"/(row["model"]+f'_{row["number"]:02d}_{seed}')
    record=dest.with_suffix(".json")
    payload=dest.with_suffix(".npz")
    if record.exists():
        result=read(record)
        assert result["input_sha256"]==identity and result["seed"]==seed and result["number"]==row["number"]
        assert sha(payload)==result["payload_sha256"]
        return "verified"
    p=torch.tensor(row["parameters"],dtype=torch.float64)
    t0=time.perf_counter()
    with torch.no_grad():
        if system=="long":
            from laser_inv.simulator.dispersion_laser import simulate_dispersion_laser
            result=simulate_dispersion_laser(p,output_fraction=row["oc"],seed=seed,device="cpu")
            stable=bool(result["stable_single_pulse"])
            delay,ac=gaussian_intensity_autocorrelation(result["time_ps"],result["time_power_W"])
            native=result["wavelength_nm"]
            spec=result["spectrum_W_per_nm"]
        else:
            from laser_inv.simulator.cnt_laser_torch import simulate_cnt_laser,CNTLaserPhysics,CNTLaserConfig
            physics=read(HERE/"frozen_physics.json")
            target=read(HERE/"targets.json")["short"]
            physics.update(ac_angle_rad=target["receiver_theta_rad"],ac_phase_rad=target["receiver_phi_rad"])
            physics=CNTLaserPhysics(**{k:tuple(v) if isinstance(v,list) else v for k,v in physics.items()})
            result=simulate_cnt_laser(p,output_fraction=row["oc"],config=CNTLaserConfig(seed=seed),physics=physics,mode="adaptive")
            stable=bool(result["diagnostics"]["label"])
            delay,ac=result["time_ps"],result["acf_average"]
            x=result["wavelength_nm"]
            kept=(x>=1545.)&(x<=1585.)
            native,spec=x[kept],result["spectrum_W_per_nm"][kept]
        grid,osa,_=osa_observation(native,spec)
    ac,osa=unit(ac.numpy()),unit(osa.numpy())
    with np.load(out/"target.npz",allow_pickle=False) as a:
        assert np.allclose(delay.numpy(),a["delay_ps"],atol=1e-8,rtol=0)
        assert np.allclose(grid.numpy(),a["wavelength_nm"],atol=1e-8,rtol=0)
        metrics={}
        for field,y in [("acf",ac),("osa",osa)]:
            delta=y-a[field]
            metrics[field+"_L2"]=float(np.linalg.norm(delta)/np.linalg.norm(a[field]))
            metrics[field+"_MAE"]=float(np.mean(abs(delta)))
            try:metrics[field+"_fwhm"]=width(a["delay_ps" if field=="acf" else "wavelength_nm"],y)
            except ValueError:metrics[field+"_fwhm"]=None
    tmp=payload.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,acf=ac,osa=osa,time_power_W=result['time_power_W'].numpy(),
           wavelength_native_nm=result['wavelength_nm'].numpy(),spectrum_W_per_nm=result['spectrum_W_per_nm'].numpy())
    tmp.replace(payload)
    result_record={**row,"seed":seed,"stable":stable,"round_trips":int(result["round_trips"]),
                   **metrics,"elapsed_s":time.perf_counter()-t0,"payload_sha256":sha(payload),"input_sha256":identity}
    write(record,result_record)
    print(dest.name,stable,result_record["round_trips"],round(result_record["elapsed_s"],2),
          round(metrics["acf_L2"],4),round(metrics["osa_L2"],4),flush=True)
    return "done"


def run(system,out,workers,source,first_only):
    manifest=read(out/"inference.json")
    assert sha(out/"target.npz")==manifest["target_sha256"]
    assert len(manifest["candidates"])==100
    frozen={str(f.relative_to(HERE.parent)):sha(f) for f in sorted((source/"laser_inv").rglob("*.py"))}
    for f in [HERE/"targets.json",HERE/"templates.json",HERE/"weights.json",HERE/"frozen_physics.json",HERE/"fields.py",Path(__file__).resolve()]:
        frozen[f.name]=sha(f)
    frozen.update(target=manifest["target_sha256"],inference=sha(out/"inference.json"))
    identity=hashlib.sha256(json.dumps(frozen,sort_keys=True).encode()).hexdigest()
    if (out/"freeze.json").exists():
        assert read(out/"freeze.json")==frozen,"use a new output directory for different code or inputs"
    else:write(out/"freeze.json",frozen)
    (out/"propagation").mkdir(exist_ok=True)
    jobs=[(q,seed,out,identity) for q in manifest["candidates"] for seed in ASE]
    if first_only:jobs=jobs[:1]
    if workers==1:
        for arg in jobs:one(arg)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            for result in pool.map(one,jobs):pass
    print("completed",system,len(jobs))


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("system",choices=OC)
    a.add_argument("stage",choices=("infer","library","replay"))
    a.add_argument("output",type=Path)
    a.add_argument("--input",type=Path)
    a.add_argument("--workers",type=int,default=1)
    a.add_argument("--first-only",action="store_true")
    args=a.parse_args()
    source=setup(args.system)
    out=args.output/args.system
    if args.stage=="infer":infer(args.system,out,args.input)
    elif args.stage=="library":library(args.system,out,args.input)
    else:run(args.system,out,args.workers,source,args.first_only)

