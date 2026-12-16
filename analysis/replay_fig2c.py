"""Replay the additional conventional-soliton example in Fig. 2c from its frozen evaluation ledger."""
from pathlib import Path
import hashlib, json, os, sys
os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
import numpy as np
import torch

def run(ledger, source, out):
    torch.set_num_threads(1)
    assert hashlib.sha256(ledger.read_bytes()).hexdigest() == 'bffe17bbbd9c7bfe83a7067f550d59e497f0f70a35743a557e57efc2f7e7b4f8'
    record = json.loads(ledger.read_text(encoding='utf-8'))
    solver = source / 'laser_inv/simulator/cnt_laser_torch.py'
    assert hashlib.sha256(solver.read_bytes()).hexdigest() == record['simulator_sha256']
    sys.path.insert(0, str(source))
    from laser_inv.simulator.cnt_laser_torch import simulate_cnt_laser, CNTLaserPhysics, CNTLaserConfig
    candidate = record['candidates'][18]
    assert candidate['valid'] and candidate['successful_seeds'] == 3 and record['position']==31
    seed = 20261001
    cfg = CNTLaserConfig(**{**record['frozen_simulation_config'], 'seed': seed})
    physics = CNTLaserPhysics(**{k: tuple(v) if isinstance(v, list) else v for k, v in record['frozen_hidden_physics'].items()})
    with torch.no_grad():
        result = simulate_cnt_laser(torch.tensor(candidate['parameters'],dtype=torch.float64),
                output_fraction=candidate['output_fraction'], config=cfg, physics=physics, mode='adaptive')
    assert result['diagnostics']['label']==1 and result['round_trips']==candidate['seeds'][0]['round_trips']
    curves = {k:v.detach().cpu().numpy() for k,v in result.items() if isinstance(v,torch.Tensor)}
    assert all(np.isfinite(v).all() for v in curves.values())
    out.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(out/'m6ca_c18_curves.npz',**curves)
    meta = dict(model='M6c-A',candidate_index=18,parameters=candidate['parameters'],output_fraction=candidate['output_fraction'],
                source_position=31,seed=seed,round_trips=result['round_trips'],solver_sha256=record['simulator_sha256'],
                source_ledger_sha256=hashlib.sha256(ledger.read_bytes()).hexdigest(),diagnostics=result['diagnostics'],
                formal_seeds=candidate['seeds'])
    (out/'m6ca_c18_report.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print('Completed',result['round_trips'],result['diagnostics'],flush=True)

if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))

