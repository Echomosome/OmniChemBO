"""Parallel independent replays; all proposals in a batch precede reveal."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import time
import traceback
import numpy as np
import torch
from .data import load_window
from .optimizer import UnifiedOptimizer

ROOT = Path(__file__).resolve().parents[1]


def code_hash():
    h = hashlib.sha256()
    for folder in ['unified_opt', 'lab_opt', 'reaction_opt']:
        for p in sorted((ROOT / folder).glob('*.py')):
            h.update(str(p.relative_to(ROOT)).encode() + p.read_bytes())
    return h.hexdigest()


def evaluate(task, encoding, method, seed, config, noise_sd=0., drift_sd=0.):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    space, truth, meta = load_window(task, encoding)
    n0, q, budget = [int(config[k]) for k in ['initial_n', 'batch_size', 'budget']]
    if budget > len(truth) or budget < n0 or (budget - n0) % q:
        raise ValueError('Invalid budget')
    opt = UnifiedOptimizer(space, method, config, seed)
    seen, traj, batches = [], [], []
    errors = {i: np.random.default_rng(int(hashlib.sha256(f'{seed}/{i}'.encode()).hexdigest()[:12], 16)).normal(0, noise_sd)
              for i in space.ids}
    rng = np.random.default_rng(seed + 88321)
    started = time.perf_counter()
    while len(seen) < budget:
        ids = opt.suggest(n0 if not seen else q)
        indices = [space.index[i] for i in ids]
        assert not set(indices) & set(seen)
        drift = float(rng.normal(0, drift_sd))
        rows = [{'experiment_id': i, 'measurement_id': f'{len(batches)}:{i}',
                 'yield': float(truth[k] + errors[i] + drift)} for i, k in zip(ids, indices)]
        opt.observe(rows)
        seen += indices
        rec = opt.recommend()
        best_observed_id = max(opt.observations, key=lambda r: r['yield'])['experiment_id']
        gap = float(truth.max() - truth[seen].max())
        traj.append({'n': len(seen), 'gap_pp': gap, 'normalized_gap': gap / float(np.ptp(truth)),
                     'recommendation_id': rec, 'recommendation_gap_pp': float(truth.max() - truth[space.index[rec]]),
                     'observed_best_id': best_observed_id,
                     'observed_best_gap_pp': float(truth.max() - truth[space.index[best_observed_id]])})
        batches.append({'ids': ids, 'observations': rows, 'diagnostics': opt.last_diagnostics})
    metrics = {'R': float(np.mean([r['normalized_gap'] for r in traj])),
               'R_common_15_30_45': float(np.mean([next(r['normalized_gap'] for r in reversed(traj) if r['n'] <= n)
                                                 for n in [15, 30, 45]])),
               'final_gap_pp': traj[-1]['gap_pp'], 'recommendation_gap_pp': traj[-1]['recommendation_gap_pp'],
               'observed_best_gap_pp': traj[-1]['observed_best_gap_pp'],
               'success_5pp': traj[-1]['gap_pp'] <= 5,
               'compute_seconds': time.perf_counter() - started}
    return {'task': task, 'encoding': encoding, 'method': method, 'seed': seed, 'config': config,
            'noise_sd': noise_sd, 'drift_sd': drift_sd, 'dataset': meta,
            'truth_sha256': hashlib.sha256(truth.tobytes()).hexdigest(), 'code_hash': code_hash(),
            'status': 'ok', 'initial_ids': batches[0]['ids'], 'batches': batches,
            'trajectory': traj, 'metrics': metrics, 'python': platform.python_version(), 'torch': torch.__version__}


def worker(job):
    try: return evaluate(**job)
    except Exception as exc:
        return {**job, 'status': 'failed', 'error': repr(exc), 'traceback': traceback.format_exc()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plan', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()
    plan = json.loads(Path(args.plan).read_text())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    manifest = {'plan': plan, 'code_hash': code_hash(), 'created_at': datetime.now(timezone.utc).isoformat(),
                'warning': 'Known public families; new seeds are not external chemistry validation'}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    for folder in ['unified_opt', 'lab_opt', 'reaction_opt']:
        shutil.copytree(ROOT / folder, out / 'source' / folder, ignore=shutil.ignore_patterns('__pycache__'))
    jobs = [{'task': t, 'encoding': m['encoding'], 'method': m['method'], 'seed': s,
             'config': {**plan['config'], **m.get('config_override', {})},
             'noise_sd': plan.get('noise_sd', 0.), 'drift_sd': plan.get('drift_sd', 0.)}
            for t in plan['tasks'] for s in plan['seeds'] for m in plan['methods']]
    bad = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        fs = {pool.submit(worker, job): job for job in jobs}
        for count, f in enumerate(as_completed(fs), 1):
            r = f.result()
            name = f"run_{r['task']}_{r['encoding']}_{r['method']}_{r['seed']}.json"
            (out / name).write_text(json.dumps(r, indent=2, allow_nan=False))
            bad += r['status'] != 'ok'
            if count % 10 == 0 or r['status'] != 'ok' or count == len(jobs):
                print(count, '/', len(jobs), 'failures', bad, flush=True)
    if bad: raise SystemExit(1)


if __name__ == '__main__': main()
