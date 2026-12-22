"""Plot training-neighbour and curve-distance diagnostics. For paper figures use analysis/manuscript/plot_widths.py."""
from pathlib import Path
import argparse
import csv
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
from matplotlib import font_manager
from scipy.ndimage import gaussian_filter1d
from fields import C, read, sha, unit, width

COLORS=("#293986","#C38123","#008576","#AA267B")
MARKS=("o","s","^","D")
DASHES=((0,(6,2.7)),(1,(3.6,2.3)),(0,(5,2,1.5,2)),(3,(1.7,2.3)))
INK="#363940"
BLUE="#29317B"
font="Arial" if any(f.name=="Arial" for f in font_manager.fontManager.ttflist) else "DejaVu Sans"
plt.rcParams.update({"font.family":font,"font.size":14.5,"axes.labelsize":15.5,
    "axes.labelpad":3,"axes.linewidth":1.15,"axes.spines.top":False,"axes.spines.right":False,
    "xtick.direction":"out","ytick.direction":"out","xtick.major.width":1.05,"ytick.major.width":1.05,
    "xtick.major.size":4.4,"ytick.major.size":4.4,"xtick.major.pad":3.5,"ytick.major.pad":3.5,
    "pdf.fonttype":42,"ps.fonttype":42,"svg.fonttype":"path","svg.hashsalt":"case-study-v1",
    "path.simplify":False,"axes.unicode_minus":True})

def save(fig,folder,name):
    fig.canvas.draw()
    box=fig.get_tightbbox(fig.canvas.get_renderer())
    w,h=fig.get_size_inches()
    if min(box.xmin,box.ymin,w-box.xmax,h-box.ymax)<-.008:
        raise RuntimeError(f"cropped {name} {box.bounds} vs {(w,h)}")
    for ext in ["png","svg","pdf"]:
        fig.savefig(folder/(name+"."+ext),dpi=360,facecolor="white",
                    metadata={"Date":None} if ext=="svg" else {"CreationDate":None} if ext=="pdf" else {})
    plt.close(fig)


def library(root,folder,n):
    dataset=root/"case_replay"/("long" if n==5 else "short")/"library.csv"
    with dataset.open()as f:
        ds=list(csv.DictReader(f))
    assert len(ds)==(3200 if n==5 else 4307)
    assert ds==sorted(ds,key=lambda a:(float(a["sum_MAE"]),a["id"]))
    x,y=np.array([[100*float(a[k])for k in ("temporal_MAE","spectral_MAE")]for a in ds[:10]]).T
    with (folder/f"neighbours_{n}.csv").open('w',newline='',encoding='utf8')as f:
        w=csv.DictWriter(f,fieldnames=list(ds[0]));w.writeheader();w.writerows(ds[:10])
    fig=plt.figure(figsize=(297.06/72,283.66/72),dpi=120)
    ax=fig.add_axes([.247,.194,.70,.745])
    ax.scatter(x,y,s=52,c=BLUE,edgecolors='white',linewidths=.7)
    ax.margins(x=.09,y=.10)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=3,steps=[1,2,4,5,10]))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4,steps=[1,2,4,5,10]))
    for a in (ax.xaxis,ax.yaxis):a.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.set(xlabel="ACF MAE (%)",ylabel="Spectrum MAE (%)")
    save(fig,folder,f"neighbours_{n}")


def aperture(root,folder):
    out=root/"case_replay"/"short"
    info=read(out/"compiler.json")
    x=np.round(np.arange(1543.,1573.001,.01),6)
    band=info["solved"]["bandwidth_THz"]
    v=C/info["specification"]["center_nm"]-C/x
    power=(1/np.cosh(1.762747174*v/band)**2)*C/x**2
    fine=unit(gaussian_filter1d(power,.05/(np.sqrt(8*np.log(2))*.01),mode='nearest'))
    with np.load(out/"target.npz",allow_pickle=False)as z:
        wl=z["wavelength_nm"];coarse=z["osa"]
    assert abs(width(x,fine)-4.4)<1e-6
    assert abs(width(wl,coarse)-info["model_spectral_nm"])<1e-10
    keep=(wl>=1550.)&(wl<=1568.)
    ref=np.interp(wl[keep],x,fine);other=coarse[keep]
    diff=100*(other-ref)
    print("Fig. S5",width(x,fine),width(wl,coarse),np.max(abs(diff)),np.mean(abs(diff)))
    np.savetxt(folder/"Fig_S5_spectral_operators.csv",np.column_stack([wl[keep],ref,other,diff]),
               header="wavelength_nm,OSA_0.05_nm,OSA_0.20_nm,model_minus_fine_percent_peak",delimiter=",",comments="")
    np.savetxt(folder/"Fig_S5_fine.csv",np.column_stack([x,fine]),header="wavelength_nm,OSA_0.05_nm",delimiter=",",comments="")
    fig=plt.figure(figsize=(8.6,3.10),dpi=120)
    for i,left in enumerate([.092,.606]):
        ax=fig.add_axes([left,.235,.372,.685])
        ax.tick_params(labelsize=11,length=3.4,width=.9)
        ax.set_xlim(1550,1568);ax.set_xticks([1550,1556,1562,1568])
        ax.set_xlabel("Wavelength (nm)",fontsize=12)
        fig.text(left-.084,.913,"ab"[i],weight="bold",fontsize=15)
        if i==0:
            ax.plot(x,fine,color=BLUE,lw=2.25,label="0.05 nm")
            ax.plot(wl,coarse,color="#DE752C",lw=1.75,ls=(0,(4,2.4)),label="0.20 nm")
            ax.set(ylim=(-.02,1.07),yticks=[0,.5,1])
            ax.set_ylabel("Intensity (a.u.)",fontsize=12)
            ax.legend(frameon=False,loc='upper right',bbox_to_anchor=(1.075,1.035),fontsize=10,handlelength=1.5,handletextpad=.4)
        else:
            ax.axhline(0,color='#9C9DA4',lw=.75)
            ax.plot(wl[keep],diff,color="#007E74",lw=1.4)
            ax.set_ylabel("Difference (% of peak)",fontsize=12)
            ax.yaxis.set_major_locator(MaxNLocator(4))
    save(fig,folder,"figS5")


def configurations(chosen,folder,n):
    fig=plt.figure(figsize=(1215/72,201/72),dpi=120)
    for i,(left,key,lab) in enumerate(zip([.071,.407,.743],['EDF_m','SMF_m','pump_mW'],['EDF (m)','SMF (m)','Pump (mW)'])):
        ax=fig.add_axes([left,.261,.230,.575])
        x=np.arange(1,5);y=np.array([r[key] for r in chosen])
        ticks=MaxNLocator(nbins=4,min_n_ticks=3,steps=[1,2,2.5,4,5,10])
        gap=max(float(np.ptp(y)),.001 if n==5 else .0001)
        ax.set_ylim(y.min()-.12*gap,y.max()+.12*gap)
        ax.yaxis.set_major_locator(ticks)
        ax.ticklabel_format(axis="y",useOffset=False,style="plain")
        for k in range(4):
            ax.scatter(x[k],y[k],s=112,marker=MARKS[k],color=COLORS[k],edgecolor="white",lw=.65,zorder=3)
        ax.set(xticks=x,xlim=(.52,4.48),xlabel="Configuration",ylabel=lab)
        ax.tick_params(labelsize=14.3)
        fig.text(left-.028,.867,["(i)","(ii)","(iii)"][i],fontsize=16,weight="bold")
    save(fig,folder,f"curve_distance_{n}_parameters")


def one_curve(values,db):
    return 10*np.log10(np.maximum(values,1e-12)) if db else values


def curves(source,folder,n):
    # All errors use linear signals. A common display floor clips the low-power tails in dB only.
    for i,fn in enumerate(("target_ac","target_osa","record_ac","record_osa"),1):
        spectrum=i%2==0
        data=np.loadtxt(source/(fn+".csv"),delimiter=",",skiprows=1)
        x,y=data[:,0],one_curve(data[:,1],spectrum)
        long=n==5
        fig=plt.figure(figsize=(294/72,180/72),dpi=120)
        ax=fig.add_axes([.222,.270,.746,.671])
        if spectrum:
            xlim,tick=((1550,1580),[1552,1565,1578]) if long else ((1550,1568),[1551,1559,1567])
            ymin=-65 if long else -45
            ax.set(xlim=xlim,xticks=tick,ylim=(ymin,2),yticks=[-60,-30,0] if long else [-40,-20,0],
                   ylabel="Intensity (dB)",xlabel="Wavelength (nm)")
        else:
            ax.set(xlim=(-80,80)if long else (-2,2),xticks=[-50,0,50]if long else [-2,0,2],
                   ylim=(-.045,1.055)if i!=3 or long else (min(-.03,np.min(y)-.02),max(1.15,np.max(y)+.035)),
                   yticks=[0,.5,1.],ylabel="Intensity (a.u.)",xlabel="Delay (ps)")
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        ax.tick_params(labelsize=13.5)
        ax.xaxis.label.set_size(14)
        ax.yaxis.label.set_size(14)
        if i==3 and not long:
            ax.scatter(x,y,s=2.65,color="#454950",alpha=.68,lw=0)
        else:
            ax.plot(x,y,color=INK,lw=2.1 if i<3 else 1.25)
        for k in range(data.shape[1]-2):
            fit=one_curve(data[:,k+2],spectrum)
            kwargs={}
            if i<3:
                lo,hi=ax.get_xlim()
                marks=np.linspace(lo+.08*(hi-lo),hi-.06*(hi-lo),22)
                indices=np.argmin(abs(marks[k::4,None]-x[None,:]),axis=1).tolist()
                kwargs=dict(marker=MARKS[k],markevery=indices,markerfacecolor="white",
                            markersize=3.9,markeredgewidth=.85)
            ax.plot(x,fit,color=COLORS[k],lw=1.45 if i<3 else 2.,ls=DASHES[k],**kwargs)
        save(fig,folder,f"curve_distance_{n}_trace_{i}")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data",type=Path)
    ap.add_argument("dest",type=Path)
    ap.add_argument("--targets-only",action="store_true")
    args=ap.parse_args()
    root=args.data
    separate=root/"cases_audit"/"curve_distance"
    diagnostics=separate if separate.is_dir() else root/"comparison"
    args.dest.mkdir(parents=True,exist_ok=True)
    aperture(root,args.dest)
    for k,n in [('long',5),('short',6)]:
        library(root,args.dest,n)
        if args.targets_only:continue
        folder=diagnostics/k
        chosen=read(folder/"summary.json").get("examples")
        if chosen is None:
            print("Use analysis/manuscript/plot_widths.py for the width-based manuscript panels.")
            continue
        configurations(chosen,args.dest,n)
        curves(folder,args.dest,n)

if __name__=="__main__":main()

