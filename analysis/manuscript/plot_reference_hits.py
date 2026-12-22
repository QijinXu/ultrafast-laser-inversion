"""Regenerate Supplementary Figs. S2 and S3 from archived coverage and per-observation counts."""
from pathlib import Path
import sys,csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from zipfile import ZipFile
from io import TextIOWrapper
from matplotlib.colors import ListedColormap
from matplotlib.transforms import Bbox

with ZipFile(sys.argv[1]) as archive:
    with archive.open('data/source_tables/first_dataset_summary.csv') as table:
        summary = [r for r in csv.DictReader(TextIOWrapper(table,encoding='utf-8-sig'))
                   if r['policy']=='strict_2of3' and r['subset']=='multireference']
    with archive.open('data/source_tables/first_dataset_per_observation.csv') as table:
        rows = [r for r in csv.DictReader(TextIOWrapper(table,encoding='utf-8-sig'))
                if r['position']=='13' and r['policy']=='strict_2of3' and r['n']=='50']
assets=Path(sys.argv[2])
assets.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.linewidth':.7,
    'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'path','pdf.fonttype':42,
    'xtick.major.size':2.7,'ytick.major.size':2.7,
    'axes.labelpad':2,'xtick.major.pad':2,'ytick.major.pad':2})

plt.rcParams['svg.hashsalt']='NMI20261215'
def chart(w,h,ylabel='',xlabel='',left=.19,bottom=.2):
    fig,ax=plt.subplots(figsize=(w/72,h/72))
    fig.subplots_adjust(left=left,right=.96,top=.92,bottom=bottom)
    ax.set(xlabel=xlabel,ylabel=ylabel)
    return fig,ax
ids=list(dict.fromkeys(r['model'] for r in summary))
budgets=sorted(set(int(r['n']) for r in summary))
assert len(ids)==20 and budgets==[1,5,10,20,50] and len(summary)==100
mat=np.array([[100*float(next(r['valid_micro_recall'] for r in summary if r['model']==m and int(r['n'])==k)) for k in budgets] for m in ids])
fig,ax=chart(670,390,'Model','Number of generated candidates',left=.12,bottom=.15)
im=ax.imshow(mat,aspect='auto',interpolation='nearest',cmap='GnBu',vmin=0,vmax=100)
ax.set(yticks=range(len(ids)),yticklabels=ids,xticks=range(len(budgets)),xticklabels=budgets)
for i,j in np.ndindex(mat.shape):
    ax.text(j,i,f'{mat[i,j]:.0f}',ha='center',va='center',fontsize=8,color='white' if mat[i,j]>58 else '#222222')
fig.colorbar(im,ax=ax,label='Valid reference coverage (%)',fraction=.035,pad=.025)
# Centre the heatmap and its vertical colour bar title on the same canvas.
fig.savefig(assets/'figS2.png',transparent=True,dpi=340,bbox_inches=Bbox.from_bounds(88/340,0,670/72,390/72))
plt.close(fig)

assert len(rows)==20
references=sorted(set(json.loads(next(r['valid_reference_ids'] for r in rows if r['model']=='M1'))))
matrix=[[2 if x in json.loads(r['valid_reference_ids']) else 1 if x in json.loads(r['raw_reference_ids']) else 0 for x in references] for r in rows]
fig,ax=chart(430,500,'Model','',left=.15,bottom=.11)
ax.imshow(matrix,cmap=ListedColormap(['#eff4fa','#bd963e','#008c82']),vmin=0,vmax=2,aspect='auto')
ax.set(xticks=[0,1],xticklabels=['Reference A','Reference C'],yticks=range(len(rows)),yticklabels=[r['model'] for r in rows])
for i,j in np.ndindex(np.shape(matrix)): ax.text(j,i,['None','Raw only','Valid'][matrix[i][j]],ha='center',va='center',fontsize=9,color='white' if matrix[i][j]==2 else '#222222')
assert len(references)==2 and np.shape(matrix)==(20,2)
fig.savefig(assets/'figS3.png',transparent=True,dpi=340)
plt.close(fig)
