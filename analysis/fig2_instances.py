"""Reconstruct the anchor, three compatible and three deliberately dissimilar Fig. 2a training examples."""
import csv
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tarfile

import numpy as np

import sys
project,out = map(Path,sys.argv[1:])
out.mkdir(exist_ok=True,parents=True)
archive = project / 'formal' / 'long_cavity_69f8403.tar'
frozen = project / 'formal' / 'long_compatible_labels.json'
art = json.loads(frozen.read_text(encoding='utf-8'))
records, modes = art['records'], art['mode_ids']
keys = ('autocorrelation', 'osa', 'i0_time', 'i0_spectrum', 'width_time', 'width_spectrum')
edges = defaultdict(dict)
for edge in art['edges']:
    edges[edge['observation_run_id']][edge['label_run_id']] = edge['errors']
fractions = art['dataset']['metadata']['output_fractions']

def distance(i, j):
    return float(np.linalg.norm((np.asarray(records[j]['parameters'])
                                 - records[i]['parameters']) / [2., 2., 70.]))

def pick_matches(anchor, options):
    seen = {modes[anchor][anchor]}
    selected = []
    for target in sorted(options, key=lambda j: max(options[j].values())):
        mode = modes[anchor][target]
        if mode not in seen and distance(anchor, target) >= .22:
            selected.append(target)
            seen.add(mode)
            if len(selected) == 3:
                return selected
    return []

choices = [(i, pick_matches(i, menu)) for i, menu in edges.items()]
anchor, matches = min(((i, js) for i, js in choices if js),
                      key=lambda p: max(max(edges[p[0]][j].values()) for j in p[1]))

def weights(x):
    dx = np.abs(np.diff(x))
    return np.r_[dx[0]/2, (dx[1:]+dx[:-1])/2, dx[-1]/2]

def observables(x, y, center=None):
    x, y = x.astype('float64'), y.astype('float64')
    a = weights(x)
    mass = np.sum(a*y)+np.sum(a)*1e-12
    if center is None:
        center = x.mean()+np.sum(a*y*(x-x.mean()))/mass
    v = np.sum(a*y*(x-center)**2)/mass
    width = np.hypot(1.7627*np.sqrt(12*v)/np.pi, np.min(np.abs(np.diff(x)))*1e-3)
    decay = np.exp(-2*np.abs(1.7627*(x-center)/width))
    profile = 4*decay/(1+decay)**2
    i0 = np.sum(a*y*profile)/max(np.sum(a*profile**2),np.sum(a)*1e-15)
    return i0, width

names = ('ac_delay_ps','autocorrelation','osa_wavelength_nm','osa_linear_relative',
         'time_ps','time_power_W','wavelength_nm','spectrum_W_per_nm')

def load(tar, run_id, verify=False):
    blob = tar.extractfile(f'raw/{run_id}.npz').read()
    if verify:
        assert sha256(blob).hexdigest() == records[run_id]['payload_sha256']
        rec = json.load(tar.extractfile(f'records/{run_id}.json'))
        assert rec['split'] == 'train' and rec['stable_single_pulse'] == 1
        assert rec['source_commit'] == art['dataset']['metadata']['source_commit']
    with np.load(BytesIO(blob), allow_pickle=False) as payload:
        return {k: payload[k] for k in names}

def values(arr):
    acx, ac, spx, sp, t, p, wl, spec = [arr[k].astype('float32') for k in names]
    center = 1565.4e-9
    return (acx*1e-12, ac, spx*1e-9, sp,
            np.asarray([observables(t*1e-12,p)[0], observables(wl*1e-9,spec,center)[0],
                        observables(acx*1e-12,ac)[1], observables(spx*1e-9,sp,center)[1]]))

def errors(i, j):
    x, a, w, s, o = i
    X, b, W, t, p = j
    assert np.allclose(x,X,rtol=1e-5,atol=1e-12) and np.allclose(w,W,rtol=1e-5,atol=1e-12)
    def relative_l2(axis, y, target):
        a = weights(axis)
        return float(np.sqrt(np.sum(a*(y-target)**2)/max(np.sum(a*target**2),1e-30)))
    return np.r_[relative_l2(X,b,a), relative_l2(W,t,s), np.abs(p-o)/np.maximum(np.abs(o),1e-30)]

candidate_errors = {}
width_ratios = {}
with tarfile.open(archive, 'r:') as tar:
    assert sha256(tar.extractfile('design.json').read()).hexdigest() == art['dataset']['design_sha256']
    ref = values(load(tar, anchor, verify=True))
    for j in matches:
        actual = errors(ref, values(load(tar,j,verify=True)))
        saved = [edges[anchor][j][k] for k in keys]
        assert np.max(np.abs(actual-saved)) <= 1e-5, (actual, saved)
    options = [j for j in records if records[j]['configuration_id'] != records[anchor]['configuration_id']
               and j not in art['labels_by_observation'][anchor]]
    for j in options:
        signal = values(load(tar,j))
        candidate_errors[j] = errors(ref, signal)
        width_ratios[j] = signal[-1][2] / ref[-1][2]
    def same_oc(j):
        return records[j]['oc_class'] == records[anchor]['oc_class']
    def select(gate, order):
        return min((j for j, e in candidate_errors.items() if gate(j,e)), key=order)
    n3 = 'cf12ae54442600c455de-23001'
    used = {records[n3]['configuration_id']}
    def visually_distinct(j, error):
        return (same_oc(j) and error[0] >= .25 and error[1] >= .36
                and records[j]['configuration_id'] not in used)

    n1 = select(lambda j,e: visually_distinct(j,e) and width_ratios[j] > 1,
                lambda j: abs(candidate_errors[j][0]-.48)+abs(candidate_errors[j][1]-.60))
    used.add(records[n1]['configuration_id'])
    n2 = select(lambda j,e: e[0] >= .31 and e[1] >= .36 and width_ratios[j] < .78 and records[j]["configuration_id"] not in used,
                lambda j: abs(candidate_errors[j][0]-.37)+abs(candidate_errors[j][1]-.45))
    assert all(np.min(candidate_errors[j][:2]) >= .25 for j in (n1,n2,n3))
    assert [anchor,*matches,n3] == [
        'c420b7a0da867798f24e-23002', '9635ba3e7968e5a58668-23001',
        '387192870a6b2f81c23a-23002', 'c64319f15ccf082dd7f9-23001',
        'cf12ae54442600c455de-23001',
    ]

    selected = dict(zip(['Anchor','P1','P2','P3','N1','N2','N3'], [anchor,*matches,n1,n2,n3]))
    arrays = {name: load(tar,j,verify=True) for name,j in selected.items()}

with (out/'selection.csv').open('w',encoding='utf-8-sig',newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['example','run_id','configuration_id','oc_percent','edf_m','smf_m','pump_mW',
                     'parameter_distance_pct_of_ranges','accepted','frozen_mode','max_error_pct',
                     *[k+'_error_pct' for k in keys],'source_payload_sha256'])
    for name, j in selected.items():
        if j == anchor:
            e = np.zeros(6)
        elif j in matches:
            e = np.asarray([edges[anchor][j][k] for k in keys])
        else:
            e = candidate_errors[j]
        assert (max(e)<=.05) == (j==anchor or j in matches)
        r = records[j]
        row = [name,j,r['configuration_id'],100*fractions[r['oc_class']],*r['parameters'],
               100*distance(anchor,j),j==anchor or j in matches,modes[anchor].get(j,''),
               100*max(e),*(100*e),r['payload_sha256']]
        writer.writerow(row)
        print(name, j, [round(x,4) for x in r['parameters']], row[3], round(row[7],2), np.round(100*e,2))

for filename, axis, signal in [
    ('autocorrelation.csv','ac_delay_ps','autocorrelation'),
    ('osa_spectrum.csv','osa_wavelength_nm','osa_linear_relative'),
    ('physical_time.csv','time_ps','time_power_W'),
    ('physical_spectrum.csv','wavelength_nm','spectrum_W_per_nm'),
]:
    x = arrays['Anchor'][axis]
    for run in arrays.values():
        assert np.array_equal(x,run[axis]) and np.isfinite(run[signal]).all()
    np.savetxt(out/filename,np.column_stack([x,*[r[signal] for r in arrays.values()]]),
               header=','.join([axis,*arrays]),comments='',delimiter=',',fmt='%.12g')

print('selected anchor labels:', art['labels_by_observation'][anchor])
print('frozen labels SHA-256:',sha256(frozen.read_bytes()).hexdigest())

