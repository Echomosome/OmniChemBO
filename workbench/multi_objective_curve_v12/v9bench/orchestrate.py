"""Bounded, once-only execution of a frozen V9 controlled-ablation plan.

Only an explicit frozen plan is executed. No failed job is automatically retried,
no timeout triggers different science, and failures keep stdout plus raw evidence.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from v9bench.runner import _atomic_json, _exclusive_json, _sync_directory


def _hash_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _relative_path(name):
    path = Path(name)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError(f'Expected safe relative source path: {name}')
    return path


def _snapshot_file(source, target):
    """One exact fsynced copy, or validate a previous identical snapshot."""
    raw = Path(source).read_bytes()
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if target.read_bytes() != raw:
            raise ValueError(f'Immutable execution snapshot mismatch: {target}')
        return
    with target.open('xb') as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    _sync_directory(target.parent)
    if target.read_bytes() != raw:
        raise OSError(f'Execution snapshot readback mismatch: {target}')


def _snapshot_plan(root, plan, code_root):
    canonical = json.dumps({k: v for k, v in plan.items() if k != 'manifest_sha256'},
                           ensure_ascii=False, sort_keys=True, separators=(',', ':'),
                           allow_nan=False).encode('utf-8')
    if hashlib.sha256(canonical).hexdigest() != plan.get('manifest_sha256'):
        raise ValueError('Frozen plan manifest does not match its content')
    if set(plan['world_ids']) != set(plan['worlds_sha256']):
        raise ValueError('Frozen world hash registry is incomplete')
    for wid, expected in plan['worlds_sha256'].items():
        if Path(wid).name != wid or wid in ('', '.', '..'):
            raise ValueError('World IDs must be safe single filenames')
        if _hash_file(root / 'worlds' / (wid + '.json')) != expected:
            raise ValueError('Frozen world bytes changed: ' + wid)
    snapshot = root / 'execution_snapshot'
    _snapshot_file(root / 'frozen_plan.json', snapshot / 'frozen_plan.json')
    sources = plan['scientific_source_sha256']
    if not isinstance(sources, dict) or not sources:
        raise ValueError('Plan must name frozen scientific_source_sha256')
    for name, expected in sources.items():
        rel = _relative_path(name)
        if _hash_file(code_root / rel) != expected:
            raise ValueError('Frozen scientific source changed: ' + name)
        _snapshot_file(code_root / rel, snapshot / 'code' / rel)
    receipt = dict(schema='v9-execution-snapshot-v1', manifest_sha256=plan['manifest_sha256'],
                   frozen_plan_file_sha256=_hash_file(root / 'frozen_plan.json'),
                   scientific_source_sha256=sources)
    path = snapshot / 'snapshot_receipt.json'
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8')) != receipt:
            raise ValueError('Execution snapshot receipt changed')
    else:
        _exclusive_json(path, receipt)


def _validate_terminal(out):
    """A raw completed flag is insufficient without its independent proof."""
    raw = out.read_bytes()
    record = json.loads(raw)
    if record.get('status') != 'completed':
        return record
    proof_path = out.with_name(out.stem + '.terminal.json')
    if not proof_path.exists():
        raise ValueError('Completed record lacks terminal proof: ' + out.name)
    proof = json.loads(proof_path.read_text(encoding='utf-8'))
    if (proof.get('record_sha256') != hashlib.sha256(raw).hexdigest()
            or proof.get('record_bytes') != len(raw)
            or proof.get('status') != 'completed'
            or proof.get('rounds_completed') != len(record.get('metrics', []))):
        raise ValueError('Terminal proof does not match completed record: ' + out.name)
    return record


def run_campaign(root, workers=4, groups=None):
    root = Path(root).resolve()
    plan = json.loads((root / 'frozen_plan.json').read_text(encoding='utf-8'))
    code_root = Path(__file__).resolve().parents[1]
    _snapshot_plan(root, plan, code_root)
    for name in ('runs', 'logs', 'specs', 'outcomes'):
        (root / name).mkdir(exist_ok=True)
    jobs = [job for job in plan['runs']
            if groups is None or set(groups) & set(job.get('comparisons', []))]
    identifiers = [job['run_id'] for job in jobs]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError('Frozen run IDs must be unique')
    if any(Path(rid).name != rid or rid in ('', '.', '..') for rid in identifiers):
        raise ValueError('Run IDs must be safe single filenames')
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')

    def worker(job):
        rid = job['run_id']
        out = root / 'runs' / (rid + '.json')
        outcome = root / 'outcomes' / (rid + '.json')
        started = time.monotonic()
        if (root / 'STOP').exists():
            return dict(run_id=rid, status='not_started_stop')
        if outcome.exists():
            prior = json.loads(outcome.read_text(encoding='utf-8'))
            if prior.get('manifest_sha256') != plan['manifest_sha256']:
                raise ValueError('Existing outcome manifest mismatch: ' + rid)
            if prior.get('status') == 'completed':
                _validate_terminal(out)
            return dict(prior, reused=True)
        if out.exists():
            old = _validate_terminal(out)
            if old.get('manifest_sha256') != plan['manifest_sha256']:
                raise ValueError('Existing record manifest mismatch: ' + rid)
            return dict(run_id=rid, status=old.get('status', 'failed'), reused=True,
                        error=old.get('error'), manifest_sha256=plan['manifest_sha256'])
        log = root / 'logs' / (rid + '.log')
        specpath = root / 'specs' / (rid + '.json')
        if log.exists() or specpath.exists():
            raise FileExistsError('Prior partial attempt evidence exists; refusing retry: ' + rid)
        for name, digest in plan['scientific_source_sha256'].items():
            if _hash_file(code_root / _relative_path(name)) != digest:
                raise ValueError('Frozen scientific source changed: ' + name)
        if _hash_file(root / 'worlds' / (job['world_id'] + '.json')) != plan['worlds_sha256'][job['world_id']]:
            raise ValueError('Frozen world changed before worker launch: ' + job['world_id'])
        _exclusive_json(specpath, dict(job['spec'], run_id=rid, comparisons=job.get('comparisons', [])))
        cmd = [sys.executable, '-m', 'v9bench.runner', '--world',
               str(root / 'worlds' / (job['world_id'] + '.json')), '--spec', str(specpath),
               '--output', str(out), '--manifest', plan['manifest_sha256']]
        hard_limit = int(job.get('timeout_seconds', plan.get('hard_timeout_seconds', 600)))
        if hard_limit <= 0:
            raise ValueError('Timeout must be positive')
        result = dict(run_id=rid, status='failed', manifest_sha256=plan['manifest_sha256'],
                      timeout_seconds=hard_limit, command=cmd)
        with log.open('x', encoding='utf-8') as stream:
            try:
                proc = subprocess.run(cmd, cwd=code_root, env=env, stdout=stream,
                                      stderr=subprocess.STDOUT, timeout=hard_limit)
                result['exit_code'] = proc.returncode
                if out.exists():
                    record = _validate_terminal(out)
                    result['status'] = record.get('status', 'failed')
                    result['error'] = record.get('error')
                    if record.get('status') == 'completed' and proc.returncode != 0:
                        result.update(status='failed', error='Completed raw record but worker exit was nonzero')
                else:
                    result['error'] = f'Worker returned {proc.returncode} without a record'
            except subprocess.TimeoutExpired:
                result.update(status='timeout', error=f'Hard wall-clock limit {hard_limit}s')
                stream.write('\n' + result['error'] + '\n')
            except Exception as exc:
                result.update(status='orchestrator_error', error=f'{type(exc).__name__}: {exc}')
                stream.write('\n' + result['error'] + '\n')
            finally:
                stream.flush()
                os.fsync(stream.fileno())
        result['wall_seconds'] = time.monotonic() - started
        # Do not rewrite worker records after failure: raw state and checkpoints
        # remain byte-identical evidence, while this records the outer outcome.
        _exclusive_json(outcome, result)
        return result

    started = time.monotonic()
    statuses = []

    def summarize(state):
        completed = sum(row.get('status') == 'completed' for row in statuses)
        stopped = sum(row.get('status') == 'not_started_stop' for row in statuses)
        return dict(state=state, manifest_sha256=plan['manifest_sha256'],
                    submitted=len(jobs), returned=len(statuses), completed=completed,
                    failures=len(statuses) - completed - stopped, stopped=stopped,
                    elapsed_seconds=time.monotonic() - started, records=statuses)

    _atomic_json(root / 'campaign_status.json', summarize('running'))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(worker, job): job for job in jobs}
        for future in as_completed(futures):
            job = futures[future]
            try:
                row = future.result()
            except Exception as exc:
                row = dict(run_id=job['run_id'], status='orchestrator_error',
                           error=f'{type(exc).__name__}: {exc}')
            statuses.append(row)
            summary = summarize('running')
            _atomic_json(root / 'campaign_status.json', summary)
            print(json.dumps({key: summary[key] for key in (
                'returned', 'submitted', 'completed', 'failures', 'elapsed_seconds')}), flush=True)
    summary = summarize('completed' if all(row['status'] == 'completed' for row in statuses)
                        else 'finished_with_failures_or_stops')
    _atomic_json(root / 'campaign_status.json', summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--groups', nargs='*')
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= 8:
        raise ValueError('workers must be 1..8')
    result = run_campaign(args.root, args.workers, args.groups)
    return 0 if result['state'] == 'completed' else 2


if __name__ == '__main__':
    raise SystemExit(main())
