"""Generate the plots in Figs. 5b–d, 6b–d and S6 from the width and curve tables."""
from pathlib import Path
import argparse
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator,FormatStrFormatter
from matplotlib import font_manager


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


def scatter(rows,chosen,folder,n):
    fig,ax=plt.subplots(figsize=(5.25,4.2))
    fig.subplots_adjust(left=.17,right=.96,bottom=.19,top=.84)
    ax.fill_between([0,5],0,5,color="#E3F2ED",linewidth=0)
    ax.plot([0,5,5],[5,5,0],color="#157569",lw=1.2,ls="--")
    assert len(rows)==100 and len({(q['model'],q['number']) for q in rows})==100
    x="measured_time_err_pct"
    y="measured_band_err_pct"
    for model,symbol,color in [("M1","o","#3965B1"),("M6b-C","^","#8C5594")]:
        group=[r for r in rows if r["model"]==model]
        assert len(group)==50
        ax.scatter([float(r[x])for r in group],[float(r[y])for r in group],
                   s=35,marker=symbol,c=color,edgecolors="white",lw=.55,label=model)
    ax.scatter(float(chosen[x]),float(chosen[y]),s=145,facecolors="none",
               edgecolors="#157569",lw=1.8,label="Config. 1")
    ax.set(xlabel="Temporal width error (%)",ylabel="Bandwidth error (%)" if n==5 else "Spectral width error (%)",
           xlim=(0,9 if n==5 else 22),ylim=(0,7 if n==5 else 10.5))
    ax.legend(frameon=False,ncol=3,loc="lower center",bbox_to_anchor=(.5,1.01),
              fontsize=11,columnspacing=1.2,handletextpad=.1)
    save(fig,folder,f"fig{n}b")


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
    save(fig,folder,f"fig{n}c")


def one_curve(values,db):
    return 10*np.log10(np.maximum(values,1e-12)) if db else values


def curves(source,folder,n):
    for i in (1,2,3,4):
        spectrum=i%2==0
        data=np.loadtxt(source/f"Fig{n}d{i}{'_spectra' if spectrum else ''}.csv",delimiter=",",skiprows=1)
        x=data[:,0]
        displayed=one_curve(data[:,1:].T,spectrum)
        y=displayed[0]
        long=n==5
        fig=plt.figure(figsize=(294/72,180/72),dpi=120)
        ax=fig.add_axes([.222,.270,.746,.671])
        if spectrum:
            xlim,tick=((1550,1580),[1552,1565,1578]) if long else ((1550,1568),[1551,1559,1567])
            ymin=-65 if long else -45
            ax.set(xlim=xlim,xticks=tick,ylim=(ymin,3 if long else 2),yticks=[-60,-30,0] if long else [-40,-20,0],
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
            fit=displayed[k+1]
            kwargs={}
            if i<3:
                lo,hi=ax.get_xlim()
                marks=np.linspace(lo+.08*(hi-lo),hi-.06*(hi-lo),22)
                indices=np.argmin(abs(marks[k::4,None]-x[None,:]),axis=1).tolist()
                kwargs=dict(marker=MARKS[k],markevery=indices,markerfacecolor="white",
                            markersize=3.9,markeredgewidth=.85)
            ax.plot(x,fit,color=COLORS[k],lw=1.45 if i<3 else 2.,ls=DASHES[k],**kwargs)
        if long and spectrum:
            bands=read_rows(source,'Fig5d_bands.csv')
            widths=[float(r['width_nm']) for r in bands]
            ref=0 if i==2 else 1
            x0=.5*(float(bands[ref]['left_nm'])+float(bands[ref]['right_nm']))
            note1=('Target' if i==2 else 'Measured')+f'\n{widths[ref]:.2f} nm'
            note2=f'Configs. 1–4\n{min(widths[2:]):.2f}–{max(widths[2:]):.2f} nm' if i==2 else f'Simulated\n{widths[2]:.2f} nm'
            for y0,lab,col in [(-19,note1,INK),(-42,note2,COLORS[0])]:
                ax.text(x0,y0,lab,ha='center',va='center',fontsize=11.4,linespacing=1.1,color=col)
        save(fig,folder,f"fig{n}d{i}")


def read_rows(src,name):
    with (src/name).open(encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))

def spectra(src,dest):
    fig=plt.figure(figsize=(8.55,5.55),dpi=120)
    keys=[('Target', ['1','2','3','4']),('Measured',['1'])]
    for i in range(4):
        col=i%2;top=i<2;tag='abcd'[i]
        ii=2 if col==0 else 4
        data=np.loadtxt(src/f'Fig5d{ii}_spectra.csv',skiprows=1,delimiter=',')
        x=data[:,0];ref,labels=keys[col]
        left=[.095,.595][col];bottom=.605 if top else .115
        ax=fig.add_axes([left,bottom,.381,.296])
        ax.tick_params(labelsize=10.5,pad=3,width=.9,length=3.5)
        ax.set_xlabel('Wavelength (nm)',fontsize=11.4)
        ax.set_ylabel('Intensity (dB)' if top else 'Normalized intensity',fontsize=11.4)
        ax.set(xlim=(1550,1580) if top else (1557,1575),xticks=[1550,1560,1570,1580] if top else [1558,1563,1568,1573],
               ylim=(-65,3)if top else (-.025,1.06),yticks=[-60,-40,-20,0] if top else [0,.5,1])
        for j,y in enumerate(data[:,1:].T):
            lab=ref if j==0 else f'Config. {labels[j-1]}'
            ax.plot(x,one_curve(y,top),lw=1.35 if j else 1.1,color=COLORS[j-1]if j else INK,ls=DASHES[j-1] if j else '-',label=lab)
        fig.text(left-.087,bottom+.332,tag,weight='bold',fontsize=15,va='center')
        if top:
            t=ax.legend(ncol=3 if not col else 2,loc='lower center',bbox_to_anchor=(.5,1.016),frameon=False,fontsize=9.1,borderaxespad=0,columnspacing=1,handletextpad=.45,handlelength=2.0)
    save(fig,dest,'figS6')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source',type=Path)
    ap.add_argument('output',type=Path)
    a=ap.parse_args()
    src=a.source;dest=a.output
    dest.mkdir(exist_ok=True,parents=True)
    rows=read_rows(src,'shown.csv')
    for n in (5,6):
        sel=[r for r in rows if int(r['figure'])==n]
        assert [int(r['display'])for r in sel]==[1,2,3,4]
        configurations([{k:float(v[k])for k in ['EDF_m','SMF_m','pump_mW']}for v in sel],dest,n)
        scatter(read_rows(src,f'Fig{n}b.csv'),sel[0],dest,n)
        curves(src,dest,n)
    spectra(src,dest)
    print('Exported',len(list(dest.glob('*.svg'))),'vector panels')
