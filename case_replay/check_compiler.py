"""Reproduce the target pair in an empty directory using only numeric inputs.
Run as: python case_replay/check_compiler.py ../data/case_replay
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import os
import sys
import subprocess
import shutil
import json
import numpy as np

HERE=Path(__file__).resolve().parent

def check(folder, reference):
    for n in ("fields.py","targets.json","templates.json"):
        shutil.copyfile(HERE/n,folder/n)
    # Enforce that Python opens no files from the project outside this temporary directory.
    script = """
import runpy,sys,os
from pathlib import Path
root=Path(sys.argv[1]).resolve()
def restrict(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes)):return
    full=Path(os.fsdecode(args[0])).resolve()
    if full.is_relative_to(root):
        raise RuntimeError('Attempted to read the project during standalone compilation')
sys.addaudithook(restrict)
sys.argv=['fields.py','check']
runpy.run_path('fields.py',run_name='__main__')
"""
    # Only Python dependencies in the environment, no project imports through PYTHONPATH.
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
    subprocess.run([sys.executable,"-I","-c",script,str(HERE.parent)],cwd=folder,env=env,check=True)
    for system in ("long","short"):
        actual=folder/"check"/system
        c=json.loads((actual/"compiler.json").read_text(encoding="utf8"))
        t=c["specification"]
        assert abs(c["achieved_acf_ps"]-t["temporal_fwhm_ps"])<1e-6
        assert abs(c["achieved_spectral_nm"]-t["spectral_fwhm_nm"])<1e-6
        if reference:
            with np.load(actual/"target.npz") as a,np.load(reference/system/"target.npz") as b:
                for k in ("delay_ps","wavelength_nm","acf","osa","spectral_field"):
                    np.testing.assert_allclose(a[k],b[k],rtol=1e-9,atol=1e-10)
        print("PASS",system)
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("reference",type=Path,nargs="?")
    args=parser.parse_args()
    with TemporaryDirectory() as tmp:
        check(Path(tmp),args.reference)

