"""Calculate the widths in Figs. 5 and 6 and export the source data for panels b–d and Fig. S6.
Run with python analysis/manuscript/recalculate.py DATASET.zip EMPTY_OUTPUT_DIR.
"""
from pathlib import Path
import argparse, csv, io, json, zipfile, hashlib
import numpy as np
from width_definitions import width, edges, compare_box, shares
from refit_temporal import fit_trace

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('zip',type=Path)
p.add_argument('output', type=Path)
args=p.parse_args()
if not __debug__:
    raise RuntimeError('Run without -O to retain integrity checks.')
if args.output.exists() and any(args.output.iterdir()):
    p.error('Choose an empty output directory.')
args.output.mkdir(parents=True, exist_ok=True)
z=None if args.zip.is_dir() else zipfile.ZipFile(args.zip)
def raw(name):
    return (args.zip / name).read_bytes() if z is None else z.read('data/'+name)
layout='cases_audit/curve_distance/'
has_diagnostics=(args.zip/layout).is_dir() if z is None else 'data/'+layout+'long/cases.csv' in z.namelist()
diagnostics=layout if has_diagnostics else 'comparison/'
trace=io.BytesIO(raw('measured/short/0-2_post_EDFA_archived_samples.csv'))
fit=fit_trace(trace)
recorded=json.loads(raw('measured/bench.json'))['short']['ac_alignment']
for key, val in fit.items():
    np.testing.assert_allclose(val, recorded[key], atol=1e-6, rtol=0)
print('CS temporal trace FWHM (ps)', fit['ACF_FWHM_ps'])
def table(name):
    return list(csv.DictReader(io.StringIO(raw(name).decode('utf-8-sig'))))
def curve(name):
    return np.loadtxt(io.BytesIO(raw(name)),delimiter=',',skiprows=1).T
def write(name,vals):
    with (args.output / (name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=vals[0].keys())
        w.writeheader()
        w.writerows(vals)
def pct(x,r):
    return float(100*abs(x-r)/r)
def rel(y,r):
    return float(100*np.linalg.norm(y-r)/np.linalg.norm(r))
def med(q):
    return float(np.median(q))
def close(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=2.e-8)
def summarize(group):
    return {q:med([r[q] for r in group]) for q in group[0] if q.endswith(('_pct','_ps','_nm'))}
def bounds(x,y):
    i=y.argmax()
    a=np.flatnonzero(y[:i]<y[i]/2)[-1]
    b=i+np.flatnonzero(y[i+1:]<y[i]/2)[0]
    def root(j):
        return x[j]+(x[j+1]-x[j])*(y[i]/2-y[j])/(y[j+1]-y[j])
    close(root(b)-root(a),width(x,y))
    return float(root(a)),float(root(b))

def matrix(name,x,ref,columns,label,kind):
    h=label+','+kind+''.join(',config_'+str(k+1) for k in range(len(columns)))
    np.savetxt(args.output/(name+'.csv'),np.column_stack([x,ref,*columns]),header=h,delimiter=',',comments='',fmt='%.17g')
def score(v):
    a,b=v['measured_time_err_pct'],v['measured_band_err_pct']
    # Grid-equivalent bands can differ in floating-point subtraction by 1e-12 percentage point.
    return round(max(a,b),9),a+b,v['model'],v['number']
examples={5:[('M1',20),('M6b-C',9),('M6b-C',50)],6:[('M1',31),('M6b-C',12),('M1',34)]}
refrows=[]; seedrows=[]; groups=[]; totals=[]; controls=[]
for sys_id,fig in [('long',5),('short',6)]:
    ds=fig==5
    store='case_replay/'+sys_id+'/'
    comp=diagnostics+sys_id+'/'
    with np.load(io.BytesIO(raw(store+'target.npz')),allow_pickle=False) as f:
        x,ac,w,os=[f[c] for c in ('delay_ps','acf','wavelength_nm','osa')]
    tm,mt=curve(comp+'record_ac.csv')[:2]
    wm,ms=curve(comp+'record_osa.csv')[:2]
    meta=json.loads(raw(comp+'summary.json'))
    # The fitted temporal FWHM accounts for irregular sampling after the amplifier.
    t0=width(tm,mt) if ds else float(json.loads(raw('measured/bench.json'))['short']['ac_alignment']['ACF_FWHM_ps'])
    close(t0,meta['experimental']['temporal_FWHM_ps'])
    tmw=width(x,ac)
    mf=width(wm,ms); tf=width(w,os)
    close(mf,meta['experimental']['instrument_FWHM_nm' if ds else 'matched_FWHM_nm'])
    box0=edges(wm,ms) if ds else bounds(wm,ms)
    box1=edges(w,os) if ds else bounds(w,os)
    sw0=box0[1]-box0[0];sw1=box1[1]-box1[0]
    for name,tval,sval,sw,lim in [('measured',t0,mf,sw0,box0),('compiled_target',tmw,tf,sw1,box1)]:
        refrows.append(dict(figure=fig,reference=name,time_fwhm_ps=tval,spectrum_fwhm_nm=sval,
                            bandwidth_definition='steep_edges' if ds else 'FWHM',left_nm=lim[0],right_nm=lim[1],width_nm=sw))
    traces={}
    cands=table(comp+'cases.csv')
    inferred={(v['model'],v['number']):v for v in json.loads(raw(store+'inference.json'))['candidates']}
    source={(r['model'],int(r['number']),int(r['seed'])):r for r in table(store+'per_seed.csv')}
    assert len(cands)==100 and len(source)==300 and len({(v['model'],v['number'])for v in cands})==100
    assert all(sum(r['model']==m for r in cands)==50 for m in ('M1','M6b-C'))
    pool=[]
    for r in cands:
        mod=r['model'];num=int(r['number'])
        ident=dict(figure=fig,display=0,model=mod,number=num,OC_pct=100*float(r['OC']),
                   EDF_m=float(r['EDF_m']),SMF_m=float(r['SMF_m']),pump_mW=float(r['pump_mW']))
        prediction=inferred[mod,num]
        close([ident['EDF_m'],ident['SMF_m'],ident['pump_mW'],ident['OC_pct']],
              [*prediction['parameters'],100*prediction['oc']])
        trio=[]; yy=[]; zz=[]
        for sd in (20261001,20261002,20261003):
            key=(mod,num,sd)
            sr=source[key]
            payload=raw(store+f'propagation/{mod}_{num:02d}_{sd}.npz')
            sha=hashlib.sha256(payload).hexdigest()
            assert sha==sr['payload_sha256']
            details=json.loads(raw(store+f'propagation/{mod}_{num:02d}_{sd}.json'))
            assert details['payload_sha256']==sha and details['seed']==sd
            close(details['parameters'],prediction['parameters'])
            assert details['oc_class']==prediction['oc_class']
            assert bool(details['stable'])==(sr['stable'] in ('1','True'))
            with np.load(io.BytesIO(payload),allow_pickle=False) as fi:
                a,b=fi['acf'],fi['osa']
            assert np.isfinite(a).all() and np.isfinite(b).all()
            close([a.max(),b.max()],[1.,1.])
            av=np.interp(tm,x,a);bv=np.interp(wm,w,b)
            yy.append(a); zz.append(b)
            at=width(x,a); sf=width(w,b)
            close([at,sf],[float(sr['acf_fwhm']),float(sr['osa_fwhm'])])
            lim=edges(w,b) if ds else bounds(w,b)
            sw=lim[1]-lim[0]
            close([rel(a,ac),rel(b,os)],[100*float(sr['acf_L2']),100*float(sr['osa_L2'])])
            et,es=pct(at,t0),pct(sw,sw0)
            qt,qs=pct(at,tmw),pct(sw,sw1)
            stable=sr['stable'] in ('1','True')
            iou=100*compare_box(lim,box0)['iou'] if ds else None
            tilt=100*shares(wm,bv-ms,lim,box0)['tilt'] if ds else None
            u=dict(**ident,seed=sd,sha256=sha,stable=int(stable),time_fwhm_ps=at,spectrum_fwhm_nm=sf,
                   left_nm=lim[0],right_nm=lim[1],width_nm=sw,
                   measured_time_err_pct=et,measured_band_err_pct=es,measured_joint_pass=int(stable and max(et,es)<=5),
                   target_time_err_pct=qt,target_band_err_pct=qs,target_joint_pass=int(stable and max(qt,qs)<=5),
                   measured_spectrum_fwhm_err_pct=pct(sf,mf),target_spectrum_fwhm_err_pct=pct(sf,tf),
                   target_fwhm_pair_pass=int(stable and max(qt,pct(sf,tf))<=5),
                   measured_shape_time_L2_pct=rel(av,mt),measured_shape_spectrum_L2_pct=rel(bv,ms),
                   target_shape_time_L2_pct=rel(a,ac),target_shape_spectrum_L2_pct=rel(b,os),
                   box_IoU_pct=iou,tilt_share_squared_pct=tilt)
            trio.append(u);seedrows.append(u)
        summary=summarize([{q:v for q,v in u.items() if v is not None} for u in trio])
        close([summary[q]for q in ['measured_shape_time_L2_pct','measured_shape_spectrum_L2_pct','target_shape_time_L2_pct','target_shape_spectrum_L2_pct']],
              [100*float(r[q]) for q in ['measured_ac_relative','measured_osa_relative','acf_L2','osa_L2']])
        h={**ident,**summary}
        h['stable_count']=sum(u['stable'] for u in trio)
        h.setdefault('box_IoU_pct',None);h.setdefault('tilt_share_squared_pct',None)
        for what in ('measured','target','target_fwhm'):
            key=what+('_pair_pass' if what=='target_fwhm' else '_joint_pass')
            h[what+'_passing_runs']=sum(u[key] for u in trio)
            h[what+'_pass_2of3']=int(h[what+'_passing_runs']>=2)
        pool.append(h)
        traces[mod,num]=(np.median(yy,axis=0),np.median(zz,axis=0))
    # Only the displayed example and OC10 subgroup use this OC, not the 100-candidate pass rate.
    representative=min((r for r in pool if r['OC_pct']==10 and r['measured_pass_2of3']),key=score)
    keys=[(representative['model'],representative['number']),*examples[fig]]
    assert len(set(keys))==4
    for row in pool+seedrows:
        if row['figure']!=fig:continue
        k=(row['model'],row['number'])
        if k in keys:row['display']=keys.index(k)+1
    shown=sorted([r for r in pool if r['display']],key=lambda t:t['display'])
    assert len(shown)==4 and all(t['measured_pass_2of3'] for t in shown)
    A,B=zip(*(traces[key] for key in keys))
    matrix(f'Fig{fig}d1',x,ac,A,'delay_ps','target')
    matrix(f'Fig{fig}d2_spectra',w,os,B,'wavelength_nm','target')
    matrix(f'Fig{fig}d3',tm,mt,[np.interp(tm,x,A[0])],'delay_ps','measured')
    matrix(f'Fig{fig}d4_spectra',wm,ms,[np.interp(wm,w,B[0])],'wavelength_nm','measured')
    if ds:
        bands=[dict(trace='target',left_nm=box1[0],right_nm=box1[1],width_nm=sw1),
               dict(trace='measured',left_nm=box0[0],right_nm=box0[1],width_nm=sw0)]
        for r in shown:
            close(r['right_nm']-r['left_nm'],r['width_nm'])
            bands.append(dict(trace='config_'+str(r['display']),left_nm=r['left_nm'],right_nm=r['right_nm'],width_nm=r['width_nm']))
        write('Fig5d_bands',bands)
    print('Figure',fig,[(r['model'],r['number'],round(r['measured_time_err_pct'],3),round(r['measured_band_err_pct'],3)) for r in shown])
    for q in ['measured','target']:
        def ordering(r):
            a,b=r[q+'_time_err_pct'],r[q+'_band_err_pct']
            return (-int(r['stable_count']>=2),round(max(a,b),9),a+b,r['model'],r['number'])
        for n,r in enumerate(sorted(pool,key=ordering),1):
            r[q+'_width_rank']=n
    for label in ['both','M1','M6b-C','OC10']:
        pool2=[r for r in pool if label=='both' or r['model']==label or (label=='OC10' and r['OC_pct']==10)]
        for prefix in ('measured','target','target_fwhm'):
            passed=prefix+'_passing_runs'
            totals.append(dict(figure=fig,group=label,reference=prefix,candidates=len(pool2),
                    pass_2_or_3=sum(r[passed]>=2 for r in pool2),pass_all_3=sum(r[passed]==3 for r in pool2),
                    passing_runs=sum(r[passed] for r in pool2)))
    groups.extend(sorted(pool,key=lambda r:r['measured_width_rank']))
    fields='figure model number OC_pct EDF_m SMF_m pump_mW measured_time_err_pct measured_band_err_pct measured_passing_runs measured_pass_2of3'.split()
    write(f'Fig{fig}b',[{k:r[k] for k in fields}for r in sorted(pool,key=lambda t:(t['model'],t['number']))])
    if ds:
        xd,yd,*ctrl=curve('comparison/bench_control/bench_control_acf.csv')
        wd,sd,*sp=curve('comparison/bench_control/bench_control_osa.csv')
        for v0,v1 in zip([xd,yd,wd,sd],[tm,mt,wm,ms]):close(v0,v1)
        for j,(ta,sb) in enumerate(zip(ctrl,sp)):
            bt=width(xd,ta);bb=edges(wd,sb);bw=bb[1]-bb[0]
            controls.append(dict(seed=23201+j,time_fwhm_ps=bt,bandwidth_nm=bw,time_err_pct=pct(bt,t0),
                          bandwidth_err_pct=pct(bw,sw0),time_shape_pct=rel(ta,yd),spectrum_shape_pct=rel(sb,sd)))
for name,vals in [('reference',refrows),('candidates',groups),('seed_results',seedrows),('counts',totals),('control',controls),('shown',sorted([r for r in groups if r['display']],key=lambda r:(r['figure'],r['display'])))]:
    write(name,vals)
print('Verified replay files',len(seedrows))
assert len(seedrows)==600 and len(groups)==200
print('Matches',[(r['figure'],r['pass_2_or_3']) for r in totals if r['reference']=='measured' and r['group']=='both'])


if z is not None:
    z.close()
s12=[]
for fig, regime in ((5, 'DS'), (6, 'CS')):
    sel=sorted((r for r in groups if r['figure']==fig and r['display']),key=lambda r:r['display'])
    out=[]
    for r in sel:
        panel=f"{fig}c-{r['display']}"
        entry={'Pulse':regime, 'Model':r['model'], 'EDF (m)':format(r['EDF_m'],'.5f'),
               'SMF (m)':format(r['SMF_m'],'.5f'), 'Pump (mW)':format(r['pump_mW'],'.5f'),
               'OC':format(r['OC_pct'],'.0f')+'%', 'Panel':panel,
               'Time (%)':format(r['measured_time_err_pct'],'.2f'),
               'Band (%)':format(r['measured_band_err_pct'],'.2f')}
        s12.append(entry)
        out.append({k:r[k] for k in ('figure','display','model','EDF_m','SMF_m','pump_mW','OC_pct')})
    write(f'Fig{fig}c',out)
write('Table_S12',s12)
