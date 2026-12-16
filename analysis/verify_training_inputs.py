"""Open the deposited inputs with the historical training loaders. No parameter updates."""
from pathlib import Path
import argparse
import sys
import torch
from check_data import loads,sha_file


def check_short(extraction,derived):
    from scripts.train_second_dataset_physics import (
        load_supervision_dataset,load_warm_cache,verify_simulator_extension,
        SecondDatasetPosterior)
    from scripts.evaluate_second_dataset_candidates import _validate_manifest
    dataset=extraction/"short/04_结果/formal_main_20261017T1225Z"
    manifest=sha_file(dataset/"manifest.json")
    assert len(_validate_manifest(loads(derived/"test.json"),dataset))==50
    simulator=loads(dataset/"manifest.json")["simulator_sha256"]
    verify_simulator_extension(root/"four-meter-task-a-working/laser_inv/simulator/cnt_laser_torch.py",
                               root/"second_physics_tail_v1/laser_inv/simulator/cnt_laser_torch.py",simulator)
    train,labels=load_supervision_dataset(dataset,derived/"labels.json","C",20261019)
    assert len(train.base)==4307
    for i in range(len(train.base)):
        load_warm_cache(train.base,i,derived/"cache",manifest,simulator,False)
    for name in ("M0","M1","M6b-C"):
        state=torch.load(derived/(name+".pt"),map_location="cpu",weights_only=True)
        meta=state["metadata"]
        assert meta["manifest_sha256"]==manifest and meta["simulator_sha256"]==simulator
        if name=="M6b-C":assert meta["compatible_labels_sha256"]==labels
        if name!="M0":assert meta["base_checkpoint_sha256"]==sha_file(derived/"M0.pt")
        net=SecondDatasetPosterior(sigma_data=meta["sigma_data"],model_type=meta["model_type"])
        net.load_state_dict(state["model"],strict=True)
        torch.optim.Adam(net.parameters(),lr=1e-3).load_state_dict(state["optimizer"])
    print("Short: 4,307 training rows and cache identities, test manifest, simulator extension, M0/M1/M6b-C states checked.")


def check_long(extraction,data):
    from scripts.train_dispersion_physics import load_supervision_dataset,DispersionPosterior
    dataset=extraction/"long"
    parent=data/"formal/parents/long/edm.step_100000.pt"
    assert sha_file(parent)=="bfa9b4005847346a95222a1d4f9cd52746631e6b0abe4c7d04712e71535036eb"
    base=torch.load(parent,map_location="cpu",weights_only=True)
    assert base["step"]==100000 and base["metadata"]["design_sha256"]==sha_file(dataset/"design.json")
    net=DispersionPosterior("edm",base["metadata"]["sigma_data"])
    net.load_state_dict(base["model"],strict=True)
    train,labels=load_supervision_dataset(dataset,"compatible",data/"formal/long_compatible_labels.json","C",20260924)
    assert len(train)==3200 and labels=="c7e65d3656a24d498b53305d87b22211c5aea0ed37fc49ab83db18a19d857987"
    train[0]
    print("Long: 3,200 training rows, design, labels and 100k parent checked.")


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Use Python without -O")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("system",choices=["long","short"])
    p.add_argument("extraction",type=Path)
    p.add_argument("inputs",type=Path,help="long: data root. short: output folder of prepare_short.py")
    a=p.parse_args()
    root=Path(__file__).resolve().parents[1]/"frozen_sources"/(a.system+"_cavity" if a.system=="short" else "long_multi_instance")
    sys.path.insert(0,str(root/"second_physics_tail_v1" if a.system=="short" else root))
    torch.set_num_threads(1)
    (check_short if a.system=="short" else check_long)(a.extraction,a.inputs)

