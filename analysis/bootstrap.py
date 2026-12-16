"""Reproducible post-hoc statistics and coverage display from frozen outputs."""
import csv
import json
from pathlib import Path
import numpy as np



def cluster_bootstrap(rows, group_ids, left, right, seed):
    keys = ['physical_valid_candidate_rate', 'observation_success_at_least_1',
            'observation_success_at_least_3', 'separated_valid_configuration_count']
    by_model = {name: {x['position']: x['summary'] for x in rows if x['model'] == name}
                for name in (left, right)}
    assert all(len(x) == 50 for x in by_model.values())
    difference = np.array([[float(by_model[right][i][k])-float(by_model[left][i][k])
                            for k in keys] for i in range(50)])
    groups = [np.flatnonzero(np.array(group_ids) == label) for label in dict.fromkeys(group_ids)]
    totals = np.array([difference[g].sum(axis=0) for g in groups])
    sizes = np.array([len(g) for g in groups])
    chosen = np.random.default_rng(seed).integers(0, len(groups), (20000, len(groups)))
    draws = totals[chosen].sum(axis=1)/sizes[chosen].sum(axis=1)[:, None]
    bounds = np.percentile(draws, [2.5, 97.5], axis=0)
    return {'left':left, 'right':right, 'groups':len(groups), 'observations':50,
            'seed':seed, 'resamples':20000, 'interval':'two-sided 95% percentile',
            'scope':'post-hoc fixed-checkpoint test-design uncertainty, not training variation',
            'metrics':{key:{'difference':float(difference[:,j].mean()),
                            'ci95':[float(bounds[0,j]),float(bounds[1,j])]}
                       for j,key in enumerate(keys)}}


import tarfile
import sys

def analyse(root):
    summaries=[]
    raw=root/'formal'
    order=json.loads((raw/'test_manifest_50_long.json').read_text(encoding='utf8'))['run_ids']
    ref=json.loads((raw/'paired_cluster_statistics.json').read_text(encoding='utf8'))
    lookup={}
    with tarfile.open(raw/'long_cavity_69f8403.tar','r|') as h:
        for member in h:
            if member.name.startswith('records/') and member.name.endswith('.json'):
                if Path(member.name).stem in order:
                    record=json.loads(h.extractfile(member).read())
                    lookup[Path(member.name).stem]=record['continuous_point_id']
                    if len(lookup)==len(order):break
    groups=[lookup[i] for i in order]
    assert len(set(groups))==34
    rows=[]
    with (root/'source_tables/Table_S11_model_observation_metrics.csv').open(encoding='utf-8-sig')as f:
        for r in csv.DictReader(f):
            if r['cavity']!='long':continue
            k=int(r['K_0.025'])
            rows.append(dict(position=int(r['position']),model=r['model'],summary=dict(
                physical_valid_candidate_rate=int(r['valid_of_50'])/50,
                observation_success_at_least_1=int(k>=1),observation_success_at_least_3=int(k>=3),
                separated_valid_configuration_count=k)))
    for test in ref:
        now=cluster_bootstrap(rows,groups,test['left'],test['right'],test['seed'])
        for metric,vs in test['metrics'].items():
            for key,q in vs.items():
                np.testing.assert_allclose(now['metrics'][metric][key],q,rtol=1e-8,atol=1e-10)
        print(now['left'],now['right'],now['groups'],now['resamples'],'paired intervals verified.')
        summaries.append(now)
    return summaries

if __name__=='__main__':
    analyse(Path(sys.argv[1]))
