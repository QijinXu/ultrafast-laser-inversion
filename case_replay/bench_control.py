"""Assess the long-cavity setting recorded on the bench using three archived test seeds.

Run after freezing both target rankings. Only this independent control uses
the hardware to locate a reference simulation in the existing data archive.
"""
import io
import hashlib
import csv
import json
import tarfile
import argparse
from pathlib import Path
import numpy as np
from compare import recorded, errors
from fields import read, unit, width
from rank import save_rows


def run(formal,measure,case,dest):
    assert (case/"selection_before_measurement.json").exists()
    b=read(measure/"bench.json")["long"]
    keys=("edf_m","smf_m","pump_mW","oc")
    if not set(keys).issubset(b):
        raise ValueError("This optional control lookup requires the reproduction metadata. Use check_results.py for the width analysis.")
    h=tuple(b[k] for k in keys)
    with np.load(case/"target.npz") as z:
        tau= z["delay_ps"]
        wl= z["wavelength_nm"]
    refs=recorded("long",measure,tau,wl)
    keys=("edf_length_m","smf_length_m","pump_mW","output_fraction")
    records={}
    payloads={}
    with tarfile.open(formal/"long_cavity_69f8403.tar",mode="r|") as a:
        for m in a:
            if m.name=="design.json":
                design=json.loads(a.extractfile(m).read())
                cfg,=[row for row in design["configurations"] if tuple(row[k] for k in keys)==h]
                assert cfg["split"]=="test"
                ids={x["run_id"] for x in design["runs"] if x["configuration_id"]==cfg["configuration_id"]}
                assert len(ids)==3
            elif m.isfile() and Path(m.name).stem in ids:
                name=Path(m.name).stem
                blob=a.extractfile(m).read()
                if m.name.endswith(".npz"):payloads[name]=blob
                else:records[name]=json.loads(blob)
                if set(payloads)==set(records)==ids:break
    rows=[]
    curves=[]
    for name in sorted(ids):
        m=records[name];blob=payloads[name]
        assert tuple(m[k] for k in keys)==h and m["status"]=="completed"
        assert hashlib.sha256(blob).hexdigest()==m["file_sha256"]
        with np.load(io.BytesIO(blob)) as p:
            np.testing.assert_allclose(p["ac_delay_ps"],tau,rtol=0,atol=1e-7)
            np.testing.assert_allclose(p["osa_wavelength_nm"],wl,rtol=0,atol=1e-7)
            ac=unit(p["autocorrelation"]);osa=unit(p["osa_linear_relative"])
        obs=errors(ac,osa,refs)
        rows.append(dict(run_id=name,seed=m["seed"],rounds=m["actual_round_trips"],
            stable=m["stable_single_pulse"],peak_nm=float(wl[osa.argmax()]),acf_ps=width(tau,ac),
            osa_nm=width(wl,osa),payload_sha256=m["file_sha256"],**obs))
        curves.append((ac,osa))
    dest.mkdir(exist_ok=True,parents=True)
    save_rows(dest/"bench_control.csv",rows)
    for k,(stem,x,y) in enumerate([("acf",tau,refs[1]),("osa",wl,refs[3])]):
        np.savetxt(dest/("bench_control_"+stem+".csv"),np.column_stack([x,y]+[a[k] for a in curves]),
             header="axis,measured,"+",".join('seed_'+str(r["seed"]) for r in rows),delimiter=",",comments="")
    summary={k:float(np.median([x[k]for x in rows])) for k in ("acf_ps","osa_nm","peak_nm","ac_relative","osa_relative")}
    summary.update(configuration=cfg,stable_count=sum(int(r["stable"]) for r in rows),seeds=[r['seed'] for r in rows])
    (dest/"bench_control.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf8")
    print(summary)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args()
    run(a.data/"formal",a.data/"measured",a.data/"case_replay/long",a.output)

