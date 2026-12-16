"""Exploratory envelope uncertainty at the fixed Fig. 5a inputs.

Exactly 50 analytic priors. One conditional draw per model per prior. No
measurement files, hardware parameters, training curves or fit residuals
enter this stage. Save inputs and raw draws before running a bench comparison.
"""
import argparse
import json
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.stats import qmc
from fields import HERE, read, sha, compile_target
from replay import MODELS, SEED, OC, setup, write

SEED_PRIOR=20261216

def propose(root,weights):
    setup('long')
    import torch
    from laser_inv.model.dispersion_posterior import DispersionPosterior
    root.mkdir(parents=True,exist_ok=True)
    spec=read(HERE/'targets.json')['long']
    # Reduce dependence on a choice of spectral skew, shoulder and edge order.
    # The 50-point Latin hypercube uses equal strata in all three coordinates.
    u=qmc.LatinHypercube(d=3,seed=SEED_PRIOR).random(n=50)
    np.savetxt(root/'design.csv',u,header='ratio_unit,tilt_unit,exponent_unit',delimiter=',',comments='')
    meta=[];inputs=[]
    for i,(r,t,e) in enumerate(u):
        prior=dict(blue_to_red_width_ratio=1.+1.4*r,tilt_per_fwhm=t-.5,edge_exponent=16.+16.*e)
        pair,report=compile_target('long',spec,prior)
        inputs.append(pair)
        meta.append(dict(index=i,**report))
    batch={}
    for name,x,y,scale in (('time','delay_ps','acf',1e-12),('spectrum','wavelength_nm','osa',1e-9)):
        ax=torch.tensor(np.stack([t[x] for t in inputs]),dtype=torch.float32)*scale
        values=torch.tensor(np.stack([t[y] for t in inputs]),dtype=torch.float32)
        batch[name]=(ax,values,torch.ones_like(ax,dtype=torch.bool))
    saved={k:np.stack([t[k] for t in inputs]) for k in ('delay_ps','acf','wavelength_nm','osa')}
    np.savez_compressed(root/'target_pairs.npz',**saved)
    write(root/'priors.json',meta)
    groups=[]
    for name in MODELS:
        known=read(HERE/'weights.json')['long/'+name]
        f=weights/known['checkpoint_member']
        if sha(f)!=known['checkpoint_sha256']:raise ValueError(f)
        obj=torch.load(f,map_location='cpu',weights_only=False)
        assert obj['step']==known['checkpoint_step'] and obj['metadata']['model_type']=='edm'
        net=DispersionPosterior(model_type='edm',sigma_data=obj['metadata']['sigma_data'])
        net.load_state_dict(obj['model'],strict=True)
        net.eval()
        torch.manual_seed(SEED['long'])
        with torch.no_grad():sample=net.sample(batch,num_samples=1,num_steps=18)
        params=sample['parameters'][:,0].double().numpy()
        cls=sample['oc_class'][:,0].tolist()
        assert params.shape==(50,3) and np.isfinite(params).all() and len(cls)==50
        for j,(p,k) in enumerate(zip(params,cls)):
            groups.append(dict(system='long',model=name,number=j+1,source_index=j,parameters=p.tolist(),oc_class=k,oc=OC['long'][k]))
        print(name,sorted(Counter(cls).items()))
    write(root/'draws.json',dict(system='long',sampling_seed=SEED['long'],prior_seed=SEED_PRIOR,
             prior_sha256=sha(root/'priors.json'),targets=sha(root/'target_pairs.npz'),
             design=sha(root/'design.csv'),models=list(MODELS),steps=18,samples_per_model=50,
             code=sha(Path(__file__)),checkpoints=sha(HERE/'weights.json'),candidates=groups))

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('output',type=Path)
    a.add_argument('weights',type=Path)
    args=a.parse_args()
    propose(args.output,args.weights)

