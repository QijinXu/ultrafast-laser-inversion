"""Render numerical layers for Figures 2–4 and Supplementary Figures S2–S4."""
from pathlib import Path
import sys,csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.colors import PowerNorm
root=Path(sys.argv[1])
archive=root/"figures"
tables=root/"source_tables"
F2,F3=(archive/f"Fig{i}" for i in (2,3))
assets=Path(sys.argv[2]);assets.mkdir(parents=True,exist_ok=True)
def read(path): return json.loads(path.read_text(encoding='utf-8-sig'))
def records(path):
    with path.open(encoding='utf-8-sig') as f: return list(csv.DictReader(f))
def arr(path): return np.genfromtxt(path,names=True,delimiter=',',encoding='utf-8-sig')
def save(fig,name):
    for ext in ['png','svg']:
        fig.savefig(assets/f'{name}.{ext}',transparent=True,dpi=340)
    plt.close(fig)
def db(y): return 10*np.log10(np.maximum(np.asarray(y)/np.max(y),1e-12))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.linewidth':.7,
    'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'path','pdf.fonttype':42,
    'xtick.major.size':2.7,'ytick.major.size':2.7,
    'axes.labelpad':2,'xtick.major.pad':2,'ytick.major.pad':2})

plt.rcParams['svg.hashsalt']='NMI20261215'
# Physical axes and line samples retained for native PowerPoint paths.
paths={}
for domain,axis,zoom in [('time','delay_ps',(-2,2)),('spec','wavelength_nm',(1552,1568))]:
    t=arr(F2/f'fig2c_{axis}.csv');x=t[axis]
    good=(x>=zoom[0]-1e-10)&(x<=zoom[1]+1e-10)
    curves=[t[k] for k in ['target','config1','config2','config3']]
    if domain=='spec':curves=[db(y) for y in curves]
    paths[domain]=[np.column_stack([x[good],y[good]]).tolist() for y in curves]
(assets/'fig2c_paths.json').write_text(json.dumps(paths),encoding='utf8')
fig,axs=plt.subplots(1,2,figsize=(7.1,2.6))
for ax,key in zip(axs,paths):
    for i,p in enumerate(paths[key]):
        x,y=np.array(p).T
        ax.plot(x,y,color=['#344158','#343C8C','#07857F','#B05189'][i],ls=['--','-','--','-.'][i],
          lw=1.2,marker=[None,'o','s','D'][i],mfc='white',ms=3,markevery=(15*i,75),label=['Target','1','2','3'][i])
    ax.set(xlabel='Delay (ps)' if key=='time' else 'Wavelength (nm)',ylabel='Intensity (a.u.)' if key=='time' else 'Intensity (dB)')
axs[1].legend(frameon=False,ncol=2,fontsize=8);fig.tight_layout();save(fig,'fig2c')
def chart(w,h,ylabel='',xlabel='',left=.19,bottom=.2):
    fig,ax=plt.subplots(figsize=(w/72,h/72))
    fig.subplots_adjust(left=left,right=.96,top=.92,bottom=bottom)
    ax.set(xlabel=xlabel,ylabel=ylabel)
    return fig,ax
colors=list(read(F3/'palette.json')['series'].values())
models=['M0','M1','M2','M3']
def series(name): return [r for r in records(F3/name) if r.get('model') in models]
fig,ax=chart(294,214,'Valid candidates (%)','Model')
bars=ax.bar(models,[float(r['valid_percent']) for r in series('F3a.csv')],color=colors)
ax.set_ylim(0,13); ax.bar_label(bars,fmt='%.2f',fontsize=10,padding=2)
save(fig,'3-42')
fig,ax=chart(294,214,'Successful observations (%)','Model')
x=np.arange(4);d=series('F3b.csv')
for offset,key,c,label in [(-.18,'success1_percent',colors[0],'≥1 valid'),(.18,'success3_separated_percent',colors[1],'≥3 separated')]:
    ax.bar(x+offset,[float(r[key]) for r in d],.35,color=c,label=label)
ax.set(xticks=x,xticklabels=models,ylim=(0,100));ax.legend(frameon=False,fontsize=9,loc='upper left')
save(fig,'3-43')
fig,ax=chart(294,214,'Separated configurations','Model')
a=arr(F3/'F3c.csv')
b=ax.boxplot([a[m] for m in models],patch_artist=True,showfliers=False,widths=.45)
for box,c in zip(b['boxes'],colors): box.set(facecolor=c,alpha=.2)
rng=np.random.default_rng(76)
for i,(m,c) in enumerate(zip(models,colors),1):ax.scatter(i+rng.uniform(-.19,.19,len(a)),a[m],s=6,c=c,alpha=.8)
ax.set(xticks=range(1,5),xticklabels=models);save(fig,'3-48')
fig,ax=chart(294,214,'Successful observations (%)','Candidate budget')
steps=[1,3,5,10,20,50]
for r,c,m in zip(series('F3d.csv'),colors,'os^D'):ax.plot(steps,[float(r[str(k)]) for k in steps],label=r['model'],color=c,marker=m,ms=3.6,lw=1.65)
ax.set(ylim=(0,100),xticks=[1,10,20,50]);ax.legend(frameon=False,ncol=2,fontsize=9)
save(fig,'3-44')
fig,ax=chart(398,222,'Fraction of observations','Lowest physical score')
for r,c in zip(series('F3score.csv'),colors):
    ax.step([float(r[f'sorted_{i}']) for i in range(50)],np.arange(1,51)/50,where='post',lw=1.65,color=c,label=r['model'])
ax.legend(frameon=False,ncol=2,fontsize=10);save(fig,'3-45')
fig,ax=chart(398,222,'Valid candidates (%)','Separated valid configurations')
for m,c,mark in zip(models,colors,'os^D'):
    rows=[r for r in series('F3scatter.csv') if r['model']==m]
    ax.scatter([float(r['separated_count']) for r in rows],[float(r['valid_percent']) for r in rows],color=c,s=18,marker=mark,alpha=.88,label=m)
ax.legend(frameon=False,ncol=2,fontsize=10);save(fig,'3-46')
fig,ax=chart(398,222,'Known-configuration coverage (%)','')
x=np.arange(4);data=series('F3coverage.csv')
for offset,key,c,l in [(-.18,'coverage5',colors[0],'5% tolerance'),(.18,'coverage10',colors[1],'10% tolerance')]:
    ax.bar(x+offset,[float(r[key])*100 for r in data],.35,color=c,label=l)
ax.set(xticks=x,xticklabels=models,ylim=(0,105));ax.legend(frameon=False,ncol=2,fontsize=10);save(fig,'3-47')
metric_keys=['autocorrelation','osa','i0_time','i0_spectrum','width_time','width_spectrum']
metric_labels=[r'$T_{\mathrm{env}}$',r'$S_{\mathrm{env}}$',r'$T_{\mathrm{pk}}$',r'$S_{\mathrm{pk}}$',r'$T_{\mathrm{FWHM}}$',r'$S_{\mathrm{FWHM}}$']
for i,id in enumerate([815,816,817],1):
    fig,ax=chart(194,214,'Relative error (%)' if i==1 else '',left=.24 if i==1 else .18,bottom=.30)
    for row,color in zip(records(archive/f'Fig4/F4case{i}.csv'),['#283277','#BD8530','#A52A7B','#008C82']):
        ax.plot(range(6),[max(1e-4,float(row[k])) for k in metric_keys],color=color,lw=1.1,marker='o',ms=2.5)
    ax.axhline(5,ls='--',color='#725783',lw=.8)
    ax.set(yscale='log',ylim=(.01,150),xticks=range(6),xticklabels=metric_labels)
    ax.tick_params(axis='x',labelrotation=50,labelsize=8)
    save(fig,f'4-{id}')
rows=[r for r in records(tables/'Table_S11_model_observation_metrics.csv') if r['cavity']=='short']
ids=list(dict.fromkeys(r['model'] for r in rows))
assert len(ids)==20
mat=np.array([[int(r['valid_of_50']) for r in rows if r['model']==m] for m in ids])
fig,ax=chart(690,380,'Model','Frozen test observation',left=.1,bottom=.13)
im=ax.imshow(mat,aspect='auto',interpolation='nearest',cmap='Blues',norm=PowerNorm(.65,vmin=0,vmax=50))
ax.set(yticks=range(20),yticklabels=ids,xticks=[0,9,19,29,39,49],xticklabels=[1,10,20,30,40,50])
fig.colorbar(im,ax=ax,label='Valid candidates of 50',fraction=.035,pad=.025)
save(fig,'figS4')
rows=[r for r in records(tables/'first_dataset_summary.csv') if r['policy']=='strict_2of3' and r['subset']=='multireference']
ids=list(dict.fromkeys(r['model'] for r in rows))
budgets=sorted(set(int(r['n']) for r in rows))
if rows:
    mat=np.array([[100*float(next(r['valid_micro_recall'] for r in rows if r['model']==m and int(r['n'])==k)) for k in budgets] for m in ids])
    fig,ax=chart(670,390,'Model','Number of generated candidates',left=.12,bottom=.15)
    im=ax.imshow(mat,aspect='auto',interpolation='nearest',cmap='GnBu',vmin=0,vmax=100)
    ax.set(yticks=range(len(ids)),yticklabels=ids,xticks=range(len(budgets)),xticklabels=budgets)
    for i,j in np.ndindex(mat.shape):ax.text(j,i,f'{mat[i,j]:.0f}',ha='center',va='center',fontsize=8,color='white' if mat[i,j]>58 else '#222222')
    fig.colorbar(im,ax=ax,label='Valid reference coverage (%)',fraction=.035,pad=.025)
    save(fig,'figS2')
rows=[r for r in records(tables/'first_dataset_per_observation.csv')
      if r['position']=='13' and r['policy']=='strict_2of3' and r['n']=='50']
assert len(rows)==20
references=sorted(set(json.loads(next(r['valid_reference_ids'] for r in rows if r['model']=='M1'))))
from matplotlib.colors import ListedColormap
matrix=[[2 if x in json.loads(r['valid_reference_ids']) else 1 if x in json.loads(r['raw_reference_ids']) else 0 for x in references] for r in rows]
fig,ax=chart(430,500,'Model','Frozen observation position 13',left=.15,bottom=.11)
ax.imshow(matrix,cmap=ListedColormap(['#eff4fa','#bd963e','#008c82']),vmin=0,vmax=2,aspect='auto')
ax.set(xticks=[0,1],xticklabels=['Reference A','Reference C'],yticks=range(len(rows)),yticklabels=[r['model'] for r in rows])
for i,j in np.ndindex(np.shape(matrix)): ax.text(j,i,['None','Raw only','Valid'][matrix[i][j]],ha='center',va='center',fontsize=9,color='white' if matrix[i][j]==2 else '#222222')
save(fig,'figS3')
q=records(archive/'Fig4/F4paired.csv')
assert len(q)==50
fig,ax=chart(440,210,'Change in valid count','Model',left=.17)
ax.axhline(0,color='#555555',lw=.8,ls='--')
for k,key in enumerate(['M1_minus_M0','M2_minus_M0','M3_minus_M0']):
    values=np.array([float(v[key]) for v in q])
    order=np.argsort(values,kind='stable')
    dx=np.empty(len(q));dx[order]=np.linspace(-.15,.15,len(q))
    ax.scatter(k+dx,values,s=9,zorder=2,c=colors[k+1],alpha=.80)
    ax.hlines(values.mean(),k-.28,k+.28,color='#282828',lw=2.2,zorder=3)
ax.set(xticks=range(3),xticklabels=['M1','M2','M3'])
save(fig,'fig4c')
fig,axes=plt.subplots(1,4,figsize=(13,3.35))
for i,ax in enumerate(axes,1):
    rows=records(archive/f'Fig4/F4matrix{i}.csv')
    m=np.array([[float(r[k]) for k in ['none','sparse100','continuous1','sparse10']]for r in rows])
    a=ax.imshow(m,aspect='equal',cmap=['Blues','Purples','YlGn','Oranges'][i-1])
    ax.set(xticks=range(4),xticklabels=['None','S100','C1','S10'],yticks=range(4),yticklabels=[r['strategy'] for r in rows])
    ax.set_title(['Valid (%)','Success at 3 (%)','Separated count','Paired recovery (%)'][i-1])
    for k,l in np.ndindex(m.shape):
        ax.text(l,k,f'{m[k,l]:.2f}' if i in [1,3] else f'{m[k,l]:.0f}',ha='center',va='center',color='white' if a.norm(m[k,l])>.64 else '#212121',fontsize=9)
fig.tight_layout()
save(fig,'fig4f')

# More numerical panels from the original editable figure source.
src=F2/'instances'
for name in ['Anchor','P1','P2','P3','N1','N2','N3']:
    fig,axes=plt.subplots(1,2,figsize=(295.8/72,72.1/72))
    fig.subplots_adjust(left=.127,right=.925,top=.9,bottom=.26,wspace=.43)
    color={'A':'#24282D','P':'#007277','N':'#A53051'}[name[0]]
    for ax,(filename,limits,ticks) in zip(axes,[('autocorrelation.csv',(-128,128),[-100,0,100]),('osa_spectrum.csv',(1550,1580),[1552,1565,1578])]):
        a=arr(src/filename)
        assert np.isfinite(a[name]).all()
        ax.plot(a[a.dtype.names[0]],a[name],color=color,lw=1.2,ls='-' if name=='Anchor' else '--')
        ax.set(xlim=limits,ylim=(-.015,1.05),xticks=ticks,yticks=[0,.5,1])
        ax.tick_params(labelsize=11.8)
    save(fig,'2-'+name)

for i,k in enumerate([49,50,51],1):
    a=read(F3/f'F3case{i}.json')
    fig,axes=plt.subplots(1,3,figsize=(403/72,190/72))
    fig.subplots_adjust(left=.112,right=.986,top=.9,bottom=.24,wspace=.59)
    axes[0].plot(a['target_ac_axis_ps'],a['target_ac'],color='#38457C',lw=1.25)
    axes[0].set(xlim=(-100,100),xticks=[-60,0,60],ylim=(-.02,1.04),xlabel='Delay (ps)',ylabel='Intensity (a.u.)')
    axes[1].plot(a['target_osa_axis_nm'],db(a['target_osa']),color='#AC3269',lw=1.25)
    axes[1].set(xlim=(1550,1580),xticks=[1550,1565,1580],ylim=(-45,1),xlabel='Wavelength (nm)',ylabel='Intensity (dB)')
    values=np.column_stack((a['parameters'],a['oc_class']))
    values=(values-[14,10.5,25,0])/[2,2,70,7]
    for good in (False,True):
        for row in values[np.array(a['valid'],dtype=bool)==good]:
            axes[2].plot(row,color='#008C82' if good else '#999999',lw=.64,alpha=.47 if good else .21)
    axes[2].set(xticks=range(4),xticklabels=['EDF','SMF','Pump','OC'],ylim=(0,1),ylabel='Normalized value')
    axes[2].tick_params(axis='x',labelrotation=35)
    for j,ax in enumerate(axes):
        ax.text(.0,1.03,'('+['i','ii','iii','iv','v','vi','vii','viii','ix'][3*(i-1)+j]+')',transform=ax.transAxes,fontweight='bold')
    save(fig,f'3-{k}')
for k,z,cmap,label in [(53,np.column_stack([arr(F3/'F3map.csv')[m] for m in models]),'Blues','Valid candidates'),(54,np.array(read(F3/'F3recovery.json')['range_error'],dtype=float)[:,:4],'PuRd','Max. coordinate error')]:
    fig,ax=chart(389,192,'Test observation','',left=.14)
    fig.subplots_adjust(right=.86)
    kw={}
    if k==53:kw['norm']=PowerNorm(.62,vmin=0,vmax=max(1,z.max()))
    im=ax.imshow(z,aspect='auto',interpolation='nearest',cmap=cmap,**kw)
    ax.set(xticks=range(4),xticklabels=models,yticks=[0,9,19,29,39,49],yticklabels=[1,10,20,30,40,50])
    fig.colorbar(im,ax=ax,label=label,pad=.025,fraction=.09)
    save(fig,f'3-{k}')

# Fig. 3c individual errors. The publication slide has separate native equation labels.
d=records(F3/'F3errors.csv')
columns=['autocorrelation','osa','i0_time','i0_spectrum','width_time','width_spectrum']
values=np.array([[float(row[k])for k in columns]for row in d])
assert values.shape==(50,6)
labels=[r'$T_{\mathrm{env}}$',r'$S_{\mathrm{env}}$',r'$T_{\mathrm{pk}}$',r'$S_{\mathrm{pk}}$',r'$T_{\mathrm{FWHM}}$',r'$S_{\mathrm{FWHM}}$']
fig,ax=chart(398,230,'Relative error (%)','Error',left=.17,bottom=.26)
ax.boxplot(values,patch_artist=True,boxprops={'facecolor':'#E4E4E4','edgecolor':'#555555','linewidth':1.1},whiskerprops={'color':'#555555','linewidth':1.1},capprops={'color':'#555555','linewidth':1.1},medianprops={'color':'#555555','linewidth':1.4},flierprops={'marker':'o','markersize':5,'markerfacecolor':'#555555','markeredgecolor':'#555555','alpha':.8})
ax.set_xticks(range(1,7),labels)
ax.axhline(5,color='#B45094',ls='--',lw=1,label='5% threshold')
ax.legend(loc='upper left',frameon=False,fontsize=11.5)
ax.set_ylim(0,max(values.max()*1.08,31))
save(fig,'3-52')

# Fig. 4a uses one illustrative trace under each of three loss annotations.
from scipy.interpolate import PchipInterpolator
rec=read(archive/'Fig4/F4_loss_illustration.json')['autocorrelation']
fig,ax=plt.subplots(figsize=(164/72,112/72))
fig.subplots_adjust(left=.28,right=.98,bottom=.31,top=.96)
x=rec['axis']
xx=np.linspace(min(x),max(x),4096)
for k,color,style in [('target','#283277','-'),('simulated','#DCB776','--')]:
    ax.plot(xx,PchipInterpolator(x,rec[k])(xx),color=color,lw=1.1,ls=style)
ax.set(xlim=(-80,80),ylim=(0,1.05),xlabel='Delay (ps)',ylabel='Intensity (a.u.)',xticks=[-50,0,50],yticks=[0,1])
ax.tick_params(labelsize=11)
ax.xaxis.label.set_size(12)
ax.yaxis.label.set_size(12)
save(fig,'4-loss-example')
