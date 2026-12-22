"""Compare ranked replays with archived instruments. Never called by compilation or generation."""
import argparse
import csv
from pathlib import Path
import json
import numpy as np
from scipy.ndimage import gaussian_filter1d, percentile_filter
from fields import read, sha, unit, width
from rank import propagation_file,SEEDS,save_rows


def recorded(system, measured, delay, wavelength):
    """Fix the instrument alignment once per record, independently of any candidate."""
    root=measured/system
    bench=read(measured/"bench.json")[system]
    if system=="long":
        raw=np.loadtxt(root/"ds0814.txt")
        assert raw.shape[1]==2
        signs=np.sign(np.diff(raw[:,0]))
        turns=np.flatnonzero(signs[1:]!=signs[:-1])+1
        assert len(turns)==1 and signs[0]>0 and signs[-1]<0
        tx,signal=raw[turns[0]:][::-1].T
        high=percentile_filter(unit(signal-signal.min()),percentile=95,size=121,mode="nearest")
        smooth=gaussian_filter1d(high,sigma=18,mode="nearest")
        wing=max(32,len(smooth)//10)
        base=float(np.median(np.r_[smooth[:wing],smooth[-wing:]]))
        interp=np.interp(delay,tx,unit(smooth-base),left=0,right=0)
        shift=delay[int(interp.argmax())]
        centered=np.interp(delay+shift,delay,interp,left=0,right=0)
        ac=unit((centered+np.interp(-delay,delay,centered,left=0,right=0))/2)
        tx=delay
        content=(root/"W0010(1).CSV").read_bytes().replace(b"\0",b"").decode("latin1")
        trace=content.split('[TRACE DATA]"',1)[1]
        wl,dbm=np.loadtxt(trace.splitlines(),delimiter=",").T
        assert np.max(abs(wl-wavelength))<1e-6
        osa=unit(10**(dbm/10))
        details=dict(correlation_peak_shift_ps=float(shift),temporal_background=base,
                     temporal_FWHM_ps=width(tx,ac),instrument_FWHM_nm=width(wl,osa))
    else:
        values=np.loadtxt(root/"0-2_post_EDFA_archived_samples.csv",skiprows=1,delimiter=",")
        cal=bench["ac_alignment"]
        tx=values[:,0]-cal["center"]
        ac=(values[:,1]-cal["base"])/cal["amp"]
        order=np.argsort(tx,kind="stable");tx,ac=tx[order],ac[order]
        assert tx.min()>=delay.min() and tx.max()<=delay.max()
        raw_wave,power=np.loadtxt(root/"W0026_pre_EDFA_archived_samples.csv",delimiter=",",skiprows=1).T
        assert np.allclose(np.diff(raw_wave),.01)
        relative=unit(power-bench["baseline_raw_osa"])
        blur=np.sqrt(.2**2-bench["rbw_nm"]**2)
        matched=gaussian_filter1d(relative,blur/(np.sqrt(8*np.log(2))*.01),mode="nearest")
        wl=wavelength[(wavelength>=raw_wave.min())&(wavelength<=raw_wave.max())]
        osa=unit(np.interp(wl,raw_wave,matched))
        details=dict(correlation_peak_shift_ps=cal["center"],temporal_background=cal["base"],
                     temporal_FWHM_ps=cal["ACF_FWHM_ps"],instrument_FWHM_nm=width(raw_wave,relative),
                     matched_FWHM_nm=width(wl,osa))
        f,p=np.loadtxt(root/"de0_001_RF.csv",delimiter=",",skiprows=1).T
        assert f[p.argmax()]==bench["rf_peak_Hz"]
    if not all(np.isfinite(x).all() for x in (tx,ac,wl,osa)):
        raise ValueError("invalid experimental reference")
    return tx,ac,wl,osa,details


def errors(time,wave,refs):
    et=np.linalg.norm(time-refs[1])/np.linalg.norm(refs[1])
    es=np.linalg.norm(wave-refs[3])/np.linalg.norm(refs[3])
    return dict(ac_relative=float(et),osa_relative=float(es),
                ac_mae=float(np.mean(abs(time-refs[1]))),osa_mae=float(np.mean(abs(wave-refs[3]))))


def bench_error(kind,b,r):
    ref=[b["pump_mW"]];p=[r["pump_mW"]]
    if kind=="long":
        ref.extend((b["edf_m"],b["smf_m"]));p.extend((r["EDF_m"],r["SMF_m"]))
    else:
        freq=299792458./(b["group_index"]*(r["EDF_m"]+r["SMF_m"]))
        ref.append(b["rf_peak_Hz"]);p.append(freq)
        r["derived_MHz"]=freq/1e6
    return float(np.sqrt(np.mean(np.square(np.asarray(p)/np.asarray(ref)-1))))


def choose(ordered,system):
    """Keep both rankings intact. Pick two additional settings for the illustration only."""
    good=[g for g in ordered if g["eligible"]]
    ref=[g for g in good if g["oc_match"]]
    if not ref:raise ValueError("No stable candidate matches the documented OC.")
    match=min(ref,key=lambda g:(g["joint_distance"],g["target_rank"]))
    choices=[match]
    if good[0]!=match:choices.append(good[0])
    scales=np.array([2.,2.,70.] if system=="long" else [.05,.20,20.])
    def point(g):
        return np.array([g["EDF_m"],g["SMF_m"],g["pump_mW"]])/scales
    def distance(g):
        return min(np.linalg.norm(point(g)-point(h)) for h in choices)
    while len(choices)<4:
        pool=[g for g in good if g not in choices and distance(g)>=.025]
        if not pool:raise ValueError("Too few separated candidates for illustration.")
        new_oc=[g for g in pool if g["OC"] not in {h["OC"] for h in choices}]
        pool=new_oc or pool
        if len(choices)==3:
            new_model=[g for g in pool if g["model"] not in {h["model"] for h in choices}]
            choices.append(max(new_model or pool,key=distance))
        else:
            choices.append(pool[0])
    return choices


def get_rows(path):
    with path.open(encoding="utf8",newline="")as f:
        return [{k:(v if k=="model" else int(v) if k in {"number","source_index","stable_seeds","target_rank","eligible"} else float(v)) for k,v in row.items()}for row in csv.DictReader(f)]


def compare(system,root,measured,dest,*,settings_audit=False):
    dest.mkdir(parents=True,exist_ok=True)
    frozen=read(root/"selection_before_measurement.json")
    assert frozen["ranking_sha256"]==sha(root/"target_ranking.csv")
    assert frozen["target_sha256"]==sha(root/"target.npz") and frozen["seed_runs"]==300
    ordered=get_rows(root/"target_ranking.csv")
    assert len(ordered)==100
    assert ordered[0]["number"]==frozen["target_first"]["number"] and ordered[0]["model"]==frozen["target_first"]["model"]
    with np.load(root/"target.npz") as field:
        delay=field["delay_ps"];wave=field["wavelength_nm"]
        ac=field["acf"];osa=field["osa"]
    refs=recorded(system,measured,delay,wave)
    ta,ya,wl,ys,meta=refs
    if settings_audit:
        bench=read(measured/"bench.json")[system]
        required={"pump_mW","oc"} | ({"edf_m","smf_m"} if system=="long" else {"group_index","rf_peak_Hz"})
        if not required.issubset(bench):
            raise ValueError("The optional settings audit requires the full experimental metadata.")
    def project(y,s):
        return np.interp(ta,delay,y),np.interp(wl,wave,s)
    target_errors=errors(*project(ac,osa),refs)
    records=[]
    for r in ordered:
        runs=[]
        for seed in SEEDS:
            file=propagation_file(root,r["model"],r["number"],seed)
            with np.load(file) as z:
                cmp=errors(*project(z["acf"],z["osa"]),refs)
                peak_nm=float(wave[z["osa"].argmax()])
                runs.append({**cmp,"peak_nm":peak_nm})
                records.append(dict(model=r["model"],number=r["number"],seed=seed,**runs[-1]))
        for key in runs[0]:r["measured_"+key]=float(np.median([q[key] for q in runs]))
        if settings_audit:
            r["oc_match"]=r["OC"]==bench["oc"]
            r["parameter_distance"]=bench_error(system,bench,r)
            r["curve_distance"]=.5*(r["measured_ac_relative"]+r["measured_osa_relative"])
            r["joint_distance"]=r["parameter_distance"]+r["curve_distance"]
    if not settings_audit:
        # Reconstruct both instrumental curves before comparing widths, with no hardware ranking.
        report=dict(case=system,seed_runs=len(records),experimental=meta,target_vs_record=target_errors)
        (dest/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf8")
        save_rows(dest/"cases.csv",ordered)
        save_rows(dest/"comparison_per_seed.csv",records)
        for stem,x,y,axis in [("ac",ta,ya,"delay_ps"),("osa",wl,ys,"wavelength_nm")]:
            np.savetxt(dest/f"record_{stem}.csv",np.column_stack([x,y]),delimiter=",",
                       header=axis+",record",comments="",fmt="%.16g")
        return report
    chosen=choose(ordered,system)
    for n,z in enumerate(chosen,1):z["display"]=n
    for z in ordered:z.setdefault("display",0)
    consistent=[z for z in ordered if z["oc_match"] and z["eligible"]]
    out={"case":system,"seed_runs":len(records),"ranking_sha256":frozen["ranking_sha256"],
         "comparison":"Retrospective instrument match, separate from the target-only ranking.",
         "experimental":meta,"target_vs_record":target_errors,"oc_hits":sum(g["oc_match"] for g in ordered),
         "eligible_same_oc":len(consistent),"eligible":sum(g["eligible"] for g in ordered),
         "measured_peak_nm":float(wl[ys.argmax()]),"examples":chosen,
         "best_by_target":ordered[0],"nearest_by_settings":min(consistent,key=lambda g:g["parameter_distance"]),
         "nearest_by_measured_shape":min(consistent,key=lambda g:g["curve_distance"])}
    traced={p.name:sha(p)for p in sorted((measured/system).iterdir())if p.is_file()}
    out["measurement_hashes"]={**traced,"bench.json":sha(measured/"bench.json")}
    assert len(records)==300 and len({(r['model'],r['number'])for r in chosen})==4
    (dest/"summary.json").write_text(json.dumps(out,indent=2,allow_nan=False),encoding="utf8")
    save_rows(dest/"cases.csv",ordered);save_rows(dest/"comparison_per_seed.csv",records)
    # For the plots, use the pointwise median of every seed, without post-selection of a favourable seed.
    labels=[z["model"]+"_"+str(z["number"]) for z in chosen]
    time_curves=[delay,ac];spec_curves=[wave,osa]
    for r in chosen:
        rows=[]
        for seed in SEEDS:
            with np.load(propagation_file(root,r["model"],r["number"],seed)) as z:
                rows.append((z["acf"],z["osa"]))
        time_curves.append(np.median([x[0] for x in rows],axis=0))
        spec_curves.append(np.median([x[1] for x in rows],axis=0))
    for filename,columns,names in [
        ("target_ac",time_curves,["delay_ps","target"]+labels),
        ("target_osa",spec_curves,["wavelength_nm","target"]+labels),
        ("record_ac",[ta,ya,project(time_curves[2],spec_curves[2])[0]],["delay_ps","record","match"]),
        ("record_osa",[wl,ys,project(time_curves[2],spec_curves[2])[1]],["wavelength_nm","record","match"])]:
        np.savetxt(dest/(filename+".csv"),np.column_stack(columns),delimiter=",",header=",".join(names),comments="",fmt="%.16g")
    return out


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("case_replay",type=Path)
    a.add_argument("measured",type=Path)
    a.add_argument("output",type=Path)
    a.add_argument("--settings-audit",action="store_true",help="Reproduce the optional hardware-distance diagnostic with complete metadata.")
    args=a.parse_args()
    for name in ("long","short"):
        info=compare(name,args.case_replay/name,args.measured,args.output/name,settings_audit=args.settings_audit)
        print(name,info["seed_runs"],"simulations compared with the measured curves")
