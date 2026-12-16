"""Check the deposit and reconstruct trusted data folders without loading a checkpoint."""
import argparse
from pathlib import Path
import hashlib
import io
import json
import tarfile
from collections import defaultdict,Counter
from pathlib import PurePosixPath


def sha_file(f):
    h=hashlib.sha256()
    with f.open('rb') as a:
        for b in iter(lambda:a.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def digest(b):
    return hashlib.sha256(b).hexdigest()


def loads(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify_map(root):
    rows=(root/'SHA256SUMS').read_text(encoding="utf-8").splitlines()
    seen=set()
    for line in rows:
        h,filename=line.split("  ",1)
        within(root,filename)
        f=root/filename
        if filename in seen or not f.is_file() or h!=sha_file(f):
            raise ValueError(f"File missing, duplicate or changed: {filename}")
        seen.add(filename)
    print("File hashes verified",len(seen))


def within(root,name):
    candidate=PurePosixPath(name)
    if candidate.is_absolute() or '..' in candidate.parts or '\\' in name or ':' in name or any(p.endswith((' ','.')) for p in candidate.parts):
        raise ValueError(name)
    return (root/name).resolve().relative_to(root.resolve())


def unpack(path,out):
    if out.exists():
        raise FileExistsError(f"Choose an unused output directory: {out}")
    out.mkdir(parents=True)
    with tarfile.open(path,'r|*')as h:
        for f in h:
            within(out,f.name)
            if f.isdir():continue
            if not f.isfile() or f.size>250*1024**2:raise ValueError(f.name)
            dest=out/f.name
            dest.parent.mkdir(parents=True,exist_ok=True)
            with dest.open('xb')as w:w.write(h.extractfile(f).read())


def check_long(raw):
    design=loads(raw/'design.json')
    config={r['configuration_id']:r for r in design['configurations']}
    assert len(config)==len(design['configurations'])==4800
    outputs=Counter()
    groups=defaultdict(set)
    streams=defaultdict(set)
    ids=set()
    for row in design['runs']:
        key=row['run_id']
        assert key not in ids
        ids.add(key)
        rec=loads(raw/'records'/(key+'.json'))
        assert rec['status']=='completed' and rec['averaging_window']==400
        assert rec['configuration_id']==row['configuration_id']
        cfg=config[row['configuration_id']]
        assert row['split']==cfg['split']==rec['split'] and row['seed']==rec['seed']
        assert tuple(cfg[k] for k in ('edf_length_m','smf_length_m','pump_mW','output_fraction'))==tuple(rec[k] for k in ('edf_length_m','smf_length_m','pump_mW','output_fraction'))
        assert rec['relative_npz']=='raw/'+key+'.npz'
        assert sha_file(raw/rec['relative_npz'])==rec['file_sha256']
        groups[cfg['continuous_point_id']].add(cfg['split'])
        streams[row['configuration_id']].add(row['seed'])
        outputs[(row['split'],int(rec['stable_single_pulse']))]+=1
    assert len(ids)==10400 and len(groups)==600 and all(len(v)==1 for v in groups.values())
    assert len(streams)==4800 and all(len(v)==(3 if config[k]['split']=='test'else 2)for k,v in streams.items())
    assert outputs=={("train",0):3200,("train",1):3200,("validation",1):845,("validation",0):755,("test",1):1218,("test",0):1182}
    print("Long cavity",len(ids),"runs",len(streams),"configurations",dict(outputs))


def check_short(raw):
    main=raw/'04_结果'/'formal_main_20261017T1225Z'
    spec=loads(main/'manifest.json')
    assert spec['protocol']=='second-dataset-formal-batch-v1'
    hashes=loads(main/'SHA256SUMS.json')['files']
    assert len(hashes)==2*6144+3
    for k,h in hashes.items():
        within(main,k)
        assert sha_file(main/k)==h,k
    assert sha_file(main/spec['range_gate'])==spec['range_gate_sha256']
    ids=set()
    groups=defaultdict(set)
    streams=defaultdict(set)
    outputs=Counter()
    for row in spec['cases']:
        k=row['case_id']
        assert k not in ids
        ids.add(k)
        folder=main/'cases'/k
        record=loads(folder/'record.json')
        assert record['configuration_id']==row['configuration_id']
        assert record['split']==row['split'] and record['seed']==row['seed']
        assert record['curves_sha256']==hashes['cases/'+k+'/curves.npz']
        outputs[(row['split'],int(record['label']))]+=1
        groups[row['configuration_id']].add(row['split'])
        streams[row['configuration_id']].add(row['seed'])
    assert len(ids)==6144 and len(groups)==3072 and all(len(v)==1 for v in groups.values())
    assert all(len(s)==2 for s in streams.values()) and outputs=={("train",1):4307,("test",1):915,("validation",1):920,("test",0):1,("train",0):1}
    assert len(list((raw/'02_处理数据/steady_state_cache_pilot_20261019').glob('*.pt')))==4307
    print("Short cavity",len(ids),"runs",len(groups),"configurations",dict(outputs))


def check_eval(raw):
    index=loads(raw/'formal_run_index.json')
    assert index['evaluated_models']==len(index['models'])==40
    for x in index['models']:
        assert sha_file(raw/x['checkpoint_member'])==x['checkpoint_sha256']
        files=list((raw/'ledgers'/x['cavity']/x['model']).glob('observation_*.json'))
        assert len(files)==x['records']==50
    print('Verified 40 model checkpoints and 2,000 observation ledgers.')


def main():
    if not __debug__:raise RuntimeError('Run without -O to preserve assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('--unpack',type=Path,help='New folder outside the deposit. This extracts and verifies the three formal archives.')
    p.add_argument('--existing',type=Path,help='Check a previous extraction.')
    p.add_argument('--only',choices=['long','short','evaluation'])
    args=p.parse_args()
    verify_map(args.data)
    jobs=[('evaluation','formal_evaluation_and_weights.tar.gz',check_eval),
          ('long','long_cavity_69f8403.tar',check_long),
          ('short','short_cavity_formal_20261017.tar',check_short)]
    if args.unpack and args.existing:p.error("choose one of --unpack and --existing")
    dest=args.unpack or args.existing
    if not dest:return
    for key,nm,check in jobs:
        if args.only and args.only!=key:continue
        if args.unpack:unpack(args.data/'formal'/nm,dest/key)
        check(dest/key)


if __name__=='__main__':
    main()

