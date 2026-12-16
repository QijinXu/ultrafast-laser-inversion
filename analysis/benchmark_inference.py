"""Time the frozen NMI long-cavity EDM sampler without the physical validator."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import default_collate


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hardware(device):
    cpu = next((line.split(':', 1)[1].strip()
                for line in Path('/proc/cpuinfo').read_text().splitlines()
                if line.startswith('model name')), platform.processor())
    ram = int(Path('/proc/meminfo').read_text().splitlines()[0].split()[1])
    return dict(cpu=cpu, cpu_threads=__import__('os').cpu_count(), ram_KiB=ram,
                gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                gpu_memory_bytes=torch.cuda.get_device_properties(device).total_memory if device.type == 'cuda' else None,
                driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version',
                                                 '--format=csv,noheader'],text=True).splitlines()[0]
                if device.type == 'cuda' else None,
                device=str(device), python=platform.python_version(),
                torch=torch.__version__, cuda=torch.version.cuda, os=platform.platform(),
                torch_threads=torch.get_num_threads(),
                allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                matmul_precision=torch.get_float32_matmul_precision())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('project','dataset','index','manifest','out'):
        p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--release',type=Path,required=True,
                   help='Frozen long_cavity directory')
    p.add_argument('--device',default='cuda:0')
    args = p.parse_args()
    sys.path.insert(0,str(args.release.resolve()))
    from laser_inv.data.dispersion_design import OUTPUT_FRACTIONS
    from laser_inv.data.dispersion_inverse import DispersionInverseDataset
    from laser_inv.model.dispersion_posterior import DispersionPosterior
    from scripts.evaluate_dispersion_candidates import resolve_observations, manifest_sha256

    args.out.mkdir(exist_ok=True,parents=True)
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    mh = manifest_sha256(manifest)
    frozen = json.loads(args.index.read_text(encoding='utf-8'))['models']
    specs = {row['model']: row for row in frozen if row['cavity']=='long'}
    models = ('M0','M1','M2','M6b-A','M6b-C')
    dataset = DispersionInverseDataset(args.dataset,'test',include_physics=False)
    indices = resolve_observations(dataset,manifest=manifest)
    n = manifest['num_samples']
    assert len(indices)==n==50
    device = torch.device(args.device)
    targets = []
    for pos, index in enumerate(indices):
        item = dataset[index]
        assert item['run_id']==manifest['run_ids'][pos]
        assert item['payload_sha256']==manifest['payload_sha256'][pos]
        batch = default_collate([{k:item[k] for k in ('time','spectrum')}])
        targets.append({k:tuple(t.to(device) for t in v) for k,v in batch.items()})
    ratios = torch.tensor(OUTPUT_FRACTIONS,device=device,dtype=torch.float32)

    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)

    warmup, rounds = 20, 5
    meta = {'hardware':hardware(device),'manifest_sha256':mh,
            'source_manifest_sha256':digest(args.release.parent/'file_index.json'),
            'posterior_code_sha256':digest(args.release/'laser_inv/model/dispersion_posterior.py'),
            'edm_code_sha256':digest(args.release/'laser_inv/model/edm.py'),
            'observations':len(indices),'candidates_per_observation':n,
            'observation_batch_size':1,'sampling_rounds':rounds,'warmup_calls':warmup,
            'timing':'perf_counter synchronized before/after model.sample and output ratio lookup',
            'gpu_resident_inputs_and_outputs':True,'precision':'FP32 weights, conditions and candidates; FP64 EDM sigma-grid construction'}
    print(json.dumps(meta,ensure_ascii=False),flush=True)
    rows, totals, summaries = [], [], []
    for name in models:
        spec = specs[name]
        checkpoint = args.project / spec['checkpoint_member']
        assert digest(checkpoint)==spec['checkpoint_sha256'], name
        assert spec['test_manifest_sha256']==mh, name
        payload = torch.load(checkpoint,map_location='cpu',weights_only=True)
        m = payload['metadata']
        assert m['model_type']=='edm' and int(payload['step'])==spec['checkpoint_step']
        model = DispersionPosterior('edm',m['sigma_data']).to(device).eval()
        model.load_state_dict(payload['model'])
        assert next(model.parameters()).dtype==torch.float32
        del payload

        def sample(batch):
            out = model.sample(batch,n)
            return out['parameters'], ratios[out['oc_class']]

        measures = []
        with torch.inference_mode():
            calls = []
            hook = model.generator.net.register_forward_hook(lambda *_: calls.append(1))
            try:
                torch.manual_seed(20260924+indices[0])
                sample(targets[0])
            finally:
                hook.remove()
            assert len(calls)==35
            for j in range(warmup):
                torch.manual_seed(20260924+indices[j])
                sample(targets[j])
            sync()
            for round_id in range(1,rounds+1):
                times = []
                for pos,(index,batch) in enumerate(zip(indices,targets)):
                    torch.manual_seed(20260924+index)
                    sync()
                    t0 = perf_counter()
                    parameters, oc_ratio = sample(batch)
                    sync()
                    elapsed = perf_counter()-t0
                    assert parameters.shape==(1,n,3) and oc_ratio.shape==(1,n)
                    assert torch.isfinite(parameters).all().item()
                    times.append(elapsed)
                    rows.append([name,round_id,pos,index,manifest['run_ids'][pos],20260924+index,elapsed])
                totals.append([name,round_id,sum(times)])
                measures.extend(times)
                print(name,round_id,round(sum(times),6),'s (2500 candidates)',flush=True)
        total_times = [x[2] for x in totals if x[0]==name]
        q1, median, q3, p90 = np.percentile(measures,[25,50,75,90])
        target_means = np.asarray(measures).reshape(rounds,len(indices)).mean(0)
        summary = dict(model=name,step=spec['checkpoint_step'],checkpoint=spec['checkpoint_member'],
                       checkpoint_sha256=spec['checkpoint_sha256'],denoiser_calls=len(calls),
                       round_total_s=total_times, mean_total_s=float(np.mean(total_times)),
                       mean_target_s=float(np.mean(measures)),median_target_s=float(median),
                       q1_target_s=float(q1),q3_target_s=float(q3),p90_target_s=float(p90),
                       min_target_s=float(min(measures)),max_target_s=float(max(measures)),
                       mean_candidate_s=float(np.mean(measures)/n),
                       median_of_target_means_s=float(np.median(target_means)),
                       target_mean_s_by_position=target_means.tolist())
        summaries.append(summary)
        print(json.dumps({k:v for k,v in summary.items() if k!='target_mean_s_by_position'}),flush=True)

    def write_csv(name,header,records):
        with (args.out/name).open('w',encoding='utf-8',newline='') as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(records)

    write_csv('timing_targets.csv',['model','round','manifest_position','dataset_index',
                                    'run_id','sampling_seed','elapsed_s'],rows)
    write_csv('timing_rounds.csv',['model','round','inference_total_s'],totals)
    write_csv('timing_summary.csv',
              ['model','step','mean_total_s','mean_target_s','median_target_s','q1_target_s',
               'q3_target_s','p90_target_s','mean_candidate_s'],
              [[s[k] for k in ('model','step','mean_total_s','mean_target_s','median_target_s',
                               'q1_target_s','q3_target_s','p90_target_s','mean_candidate_s')]
               for s in summaries])
    (args.out/'timing_report.json').write_text(json.dumps(
        {'protocol':meta,'timing':summaries},indent=2),encoding='utf-8')


if __name__=='__main__':
    main()

