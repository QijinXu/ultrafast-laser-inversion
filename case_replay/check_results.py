"""Recompute the example rankings and Fig. 5/6 comparisons without rerunning a simulator."""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import numpy as np
from fields import read, sha, HERE
from rank import verify
from compare import compare


def check_csv(a,b):
    with a.open(encoding="utf-8-sig",newline="") as x,b.open(encoding="utf-8-sig",newline="") as y:
        rows=list(csv.reader(x)); expected=list(csv.reader(y))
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


def check(data,tmp):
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
    with (data/"source_tables/Table_S12.csv").open(encoding="utf-8-sig") as h:
        published=list(csv.DictReader(h))
    assert len(published)==8
    for n,sys in ((5,"long"),(6,"short")):
        out=tmp/"comparison"/sys
        report=compare(sys,tmp/"replay"/sys,data/"measured",out)
        tables={"cases.csv","comparison_per_seed.csv","target_ac.csv","target_osa.csv","record_ac.csv","record_osa.csv"}
        reference=data/"comparison"/sys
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
        print(sys,"retrospective:",match["model"],match["number"],"target rank",match["target_rank"])


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Run without -O")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    args=p.parse_args()
    with TemporaryDirectory() as f:check(args.data,Path(f))

