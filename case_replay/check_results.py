"""Verify simulations, recorded curves and manuscript width tables."""
import argparse
import subprocess
import sys as python
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import numpy as np
from fields import read, sha, HERE
from rank import verify
from compare import compare


def check_csv(a,b,*,columns_only=False):
    with a.open(encoding="utf-8-sig",newline="") as x,b.open(encoding="utf-8-sig",newline="") as y:
        rows=list(csv.reader(x)); expected=list(csv.reader(y))
    if columns_only:
        # Earlier releases also stored optional rankings and a selected overlay.
        extra=set(expected[0])-set(rows[0])
        assert extra <= {"match","oc_match","parameter_distance","derived_MHz","curve_distance","joint_distance","display"}
        if extra:
            indices=[expected[0].index(name) for name in rows[0]]
            expected=[[row[i] for i in indices] for row in expected]
    assert len(rows)==len(expected) and rows[0]==expected[0],a
    for r,s in zip(rows[1:],expected[1:]):
        assert len(r)==len(s)
        numeric=[]
        for v,w in zip(r,s):
            if v==w:continue
            try:numeric.append((float(v),float(w)))
            except ValueError:raise AssertionError((a,v,w))
        if numeric:
            z=np.asarray(numeric)
            np.testing.assert_allclose(z[:,0],z[:,1],rtol=1e-8,atol=1e-10,err_msg=str(a))


def check(data,tmp,*,settings_audit=False):
    for sys in ("long","short"):
        source=data/"case_replay"/sys
        dest=tmp/"replay"/sys
        dest.mkdir(parents=True)
        for name in ("target.npz","inference.json","freeze.json"):
            shutil.copyfile(source/name,dest/name)
        for f,h in read(dest/"freeze.json").items():
            if f in ("target","inference"):continue
            assert sha((HERE.parent if "/"in f else HERE)/f)==h,f
        shutil.copytree(source/"propagation",dest/"propagation")
        result=verify(dest)
        for f in ("target_ranking.csv","per_seed.csv"):check_csv(dest/f,source/f)
        first=result["target_first"]
        print(sys,result["stable_runs"],"stable runs. Target first:",first["model"],first["number"])
    # Both ranks are fixed before opening a measured input.
    diagnostic=data/"cases_audit"/"curve_distance"
    separate=diagnostic.is_dir()
    if settings_audit:
        examples_csv=diagnostic/"curve_distance_examples.csv" if separate else data/"source_tables/Table_S12.csv"
        with examples_csv.open(encoding="utf-8-sig") as h:
            published=list(csv.DictReader(h))
        assert len(published)==8
    for n,sys in ((5,"long"),(6,"short")):
        out=tmp/"comparison"/sys
        report=compare(sys,tmp/"replay"/sys,data/"measured",out,settings_audit=settings_audit)
        reference=(diagnostic if separate else data/"comparison")/sys
        if not settings_audit:
            assert report["seed_runs"]==300
            for name in ("cases.csv","comparison_per_seed.csv","record_ac.csv","record_osa.csv"):
                check_csv(out/name,reference/name,columns_only=True)
            print(sys,"recorded traces and all per-seed curve errors verified")
            continue
        tables={"cases.csv","comparison_per_seed.csv","target_ac.csv","target_osa.csv","record_ac.csv","record_osa.csv"}
        assert {f.name for f in out.glob("*.csv")}==tables=={f.name for f in reference.glob("*.csv")}
        for name in sorted(tables):
            check_csv(out/name,reference/name)
        examples=report["examples"]
        assert len(examples)==4
        for r in examples:
            k=r["display"]-1
            p=published[(n-5)*4+k]
            assert p["Cavity"].lower()==sys and p["Model"]==r["model"]
            assert int(p["Index"])+1==r["number"]==r["source_index"]+1
            for col,key in (("EDF (m)","EDF_m"),("SMF (m)","SMF_m"),("Pump (mW)","pump_mW")):
                assert p[col]==format(r[key],".5f")
            assert p["OC"]==format(r["OC"],".0%")
        match=examples[0]
        print(sys,"curve-distance diagnostic:",match["model"],match["number"],"target rank",match["target_rank"])
    output=tmp/"widths"
    script=HERE.parent/"analysis"/"manuscript"/"recalculate.py"
    subprocess.run([python.executable,str(script),str(data),str(output)],check=True)
    if separate:
        reports=list(output.glob("*.csv"))
        assert len(reports)==20
        for report in reports:
            name=report.name
            if name.startswith("Fig"):
                reference=data/"figures"/name[:4]/name
            elif name=="Table_S12.csv":
                reference=data/"source_tables"/name
            else:
                reference=data/"comparison"/"widths"/name
            check_csv(report,reference)
        print("Verified",len(reports),"manuscript tables")


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Run without -O")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("--settings-audit",action="store_true",help="Also verify the optional legacy hardware-distance comparison.")
    args=p.parse_args()
    if args.settings_audit and not all("oc" in v for v in read(args.data/"measured"/"bench.json").values()):
        p.error("--settings-audit requires the optional reproduction metadata. Omit this flag to verify the paper.")
    with TemporaryDirectory() as f:check(args.data,Path(f),settings_audit=args.settings_audit)

