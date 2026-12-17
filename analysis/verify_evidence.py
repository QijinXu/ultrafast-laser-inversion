"""Recheck the summary metrics from the archived evaluation without rerunning simulations. Run with Python 3 and NumPy."""
import sys,hashlib,json
if not __debug__: raise RuntimeError('Use Python without -O to enable the checks.')
from pathlib import Path
from collections import Counter,defaultdict
import tarfile,csv,math,statistics
import numpy as np
target=Path(sys.argv[1])/'source_tables'
src=Path(sys.argv[1])/'formal'
with tarfile.open(src/'formal_evaluation_and_weights.tar.gz','r|gz') as archive:
    index=next(m for m in archive if m.name=='formal_run_index.json')
    ds=json.loads(archive.extractfile(index).read().decode('utf-8-sig'))['models']
fields=['autocorrelation','osa','i0_time','i0_spectrum','width_time','width_spectrum']
def val(v):return float(v)
def near(x,y):return math.isclose(float(x),float(y),rel_tol=1e-8,abs_tol=1e-10)
times=defaultdict(Counter);violations=Counter()
models={(e['cavity'],e['model']):e for e in ds}
assert len(models)==40
wfiles={m['checkpoint_member']:m for m in models.values()}
metrics={(r['cavity'],r['model'],int(r['position'])):r for r in csv.DictReader((target/'Table_S11_model_observation_metrics.csv').open(encoding='utf-8-sig'))}
assert len(metrics)==2000
with (target/'Table_S11.csv').open(encoding='utf-8-sig') as fh:summary11=list(csv.reader(fh))[1:]
assert len(summary11)==40
for t in summary11:
 c,m,step,valid,rate,mu,s1,s3,k1,k5=t
 a=[r for r in metrics.values() if r['cavity']==c.lower() and r['model']==m]
 assert {int(x['position']) for x in a}==set(range(50)) and len(a)==50
 assert {int(x['checkpoint_step']) for x in a}=={int(step.replace(',',''))},(m,c,step)
 v=sum(int(x['valid_of_50']) for x in a)
 K=[int(x['K_0.025']) for x in a]
 check=[v,f'{v/25:.2f}%',sum(K)/50,sum(x>=1 for x in K),sum(x>=3 for x in K),sum(int(x['K_0.01']) for x in a)/50,sum(int(x['K_0.05']) for x in a)/50]
 assert check==[int(valid),rate,float(mu),int(s1),int(s3),float(k1),float(k5)],(c,m,check,t)
counts=Counter();s14=[];fig2=[];checks=0;rows=[];fig3=[]
with tarfile.open(src/'formal_evaluation_and_weights.tar.gz','r|gz') as a:
 for f in a:
  if not f.isfile():continue
  if f.name in wfiles:
   assert hashlib.sha256(a.extractfile(f).read()).hexdigest()==wfiles[f.name]['checkpoint_sha256']
   checks+=1
  if not f.name.startswith('ledgers/') or not f.name.endswith('.json'):continue
  _,c,m,fn=f.name.split('/',3)
  if (c,m) not in models or not fn.startswith('observation_'):continue
  data=json.loads(a.extractfile(f).read())
  item=models[c,m]; ix=data['manifest_position'] if c=='long' else data['position']
  assert data['checkpoint_sha256']==item['checkpoint_sha256']
  assert int(data['checkpoint_step'])==int(item['checkpoint_step'])
  if c=='short':
   assert data['simulator_sha256']=='21a3f79171fb9e884f4efa13da0520411eab5b0b7acef6d6ccb8415f78a49161'
   assert data['evaluator_sha256']=='6d389746864812d5722a2bc7d7d113fb58e178f5be5ecf32ab558dc6379f2de8'
  good=0
  counts[c,m]+=1
  assert len(data['candidates'])==50
  for j,cand in enumerate(data['candidates']):
   allv=cand['seeds'];scores=[];stable=0;passed=0
   assert len(allv)==3
   for r in allv:
    errors=r['errors'];times[c][r['round_trips']]+=1
    score=sum((4 if e.startswith('i0') else 1)*val(errors[e]) for e in fields)
    if not near(score,r['score']):violations['score']+=1
    verdict=bool(r['stable_single_pulse'] and all(val(errors[e])<=0.05 for e in fields))
    if verdict!=r['passed']:violations['passed']+=1
    stable+=r['stable_single_pulse'];passed+=verdict;scores.append(score)
   if (passed>=2)!=cand['valid']:violations['accepted']+=1
   if not near(statistics.median(scores),cand['physical_score']):violations['physical_score']+=1
   good+=int(passed>=2)
   if c=='long' and m=='M6b-C':
    med=[statistics.median(v['errors'][e] for v in allv) for e in fields]
    s14.append(dict(position=ix,candidate_index=j,stable=stable>=2,valid=passed>=2,**dict(zip(fields,med)),Emax=max(med)))
   if (c=='short' and ix==31 and (m,j) in [('M1',23),('M6b-A',23),('M6c-A',18)]) or (c=='long' and ix==0 and m=='M1' and j in [2,6,0]):
    fig2.append(dict(cavity=c,position=ix,model=m,candidate_index=j,stable_seeds=stable,passed_seeds=passed,**{f'max_error_seed_{r["seed"]}':max(r['errors'].values()) for r in allv}))
  assert good==int(metrics[c,m,ix]['valid_of_50']),(c,m,ix,good)
  if c=='long' and m=='M1':fig3.append((ix,good-int(metrics[c,'M0',ix]['valid_of_50'])))
assert checks==40 and len(counts)==40 and set(counts.values())=={50}
assert not violations,violations
print('checks',checks,'identities',sum(counts.values()),'clock',[(k,min(v),max(v),sum(v.values()),v[min(v)]) for k,v in times.items()])
print('fig2',[(x['model'],x['candidate_index'],x['passed_seeds']) for x in fig2])
print('fig3',sum(i>0 for _,i in fig3),sum(i==0 for _,i in fig3),sum(i<0 for _,i in fig3))
def compare(n,records):
 with (target/n).open('r',newline='',encoding='utf-8-sig') as f:
  actual=list(csv.DictReader(f))
 assert actual==[{k:str(v) for k,v in row.items()}for row in records],n
compare('Table_S14_candidate_metrics.csv',s14)
compare('Fig2_seed_counts.csv',fig2)
compare('Table_S11_round_trips.csv',[dict(cavity=c,round_trips=rt,seed_runs=k) for c in ('long','short') for rt,k in sorted(times[c].items())])
compare('Table_S11_checkpoint_provenance.csv',[{k:r[k] for k in ('cavity','model','checkpoint_step','checkpoint_sha256','checkpoint_member')} for r in models.values()])
with (target/'Table_S14.csv').open(encoding='utf-8-sig') as f:t=list(csv.reader(f))
for ii,which in enumerate([None,'stable','valid']):
 a=[x for x in s14 if which==None or x[which]]
 for j,key in enumerate(['autocorrelation','osa','Emax']):
  res=np.percentile([x[key]*100 for x in a],[50,25,75,90])
  row=t[1+ii*3+j]
  actual=[f'{len(a):,}',f'{res[0]:.2f}',f'{res[1]:.2f}–{res[2]:.2f}',f'{res[3]:.2f}']
  assert [row[1],*row[3:]]==actual,(which,key,actual,row)
assert times['short'][1600]==139959 and sum(times['short'].values())==sum(times['long'].values())==150000
assert sorted(x['passed_seeds'] for x in fig2 if x['cavity']=='short')==[3,3,3]
assert sorted(x['passed_seeds'] for x in fig2 if x['cavity']=='long')==[0,3,3]
print('Verified both cavities, the examples in Fig. 2, all counts in Table S11 and all nine rows in Table S14.')

