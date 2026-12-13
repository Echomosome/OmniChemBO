"""Bounded, once-only execution of a frozen V11 controlled-ablation plan.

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

from v11bench.runner import _atomic_json, _exclusive_json, _sync_directory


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
    analysis_sources = plan.get('analysis_source_sha256')
    if not isinstance(analysis_sources, dict) or not analysis_sources:
        raise ValueError('Plan must freeze analysis_source_sha256 before execution')
    for name, expected in analysis_sources.items():
        rel = _relative_path(name)
        if _hash_file(code_root / rel) != expected:
            raise ValueError('Frozen analysis source changed: ' + name)
        _snapshot_file(code_root / rel, snapshot / 'analysis_code' / rel)
    application_sources = plan.get('application_source_sha256', {})
    for name, expected in application_sources.items():
        rel = _relative_path(name)
        if _hash_file(code_root / rel) != expected:
            raise ValueError('Frozen application source changed: ' + name)
        _snapshot_file(code_root / rel, snapshot / 'application_code' / rel)
    receipt = dict(schema='v11-execution-snapshot-v1', manifest_sha256=plan['manifest_sha256'],
                   frozen_plan_file_sha256=_hash_file(root / 'frozen_plan.json'),
                   scientific_source_sha256=sources, analysis_source_sha256=analysis_sources,
                   application_source_sha256=application_sources)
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


def _budget_reason(root, deadline, now=None):
    if (Path(root) / 'STOP').exists():
        return 'stop'
    if (time.monotonic() if now is None else now) >= deadline:
        return 'stage_budget'
    return None


def _remaining_limit(deadline, hard_limit, now=None):
    remaining = deadline - (time.monotonic() if now is None else now)
    return max(0., min(float(hard_limit), remaining))


def _terminate(proc):
    """Bounded child cleanup; never retry an optimizer after termination."""
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=2.)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2.)


def run_campaign(root, workers=6):
    from concurrent.futures import wait, FIRST_COMPLETED
    root = Path(root).resolve()
    plan = json.loads((root / 'frozen_plan.json').read_text(encoding='utf-8'))
    from v11bench.freeze import validate_plan
    validate_plan(plan)
    code_root = Path(__file__).resolve().parents[1]
    max_workers = int(plan['max_workers'])
    stage_cap = float(plan['stage_max_seconds'])
    if workers != max_workers or not 1 <= max_workers <= 8:
        raise ValueError('Worker count must match the frozen plan')
    if not 1 <= stage_cap <= 86400 or int(plan['hard_timeout_seconds']) != 600:
        raise ValueError('Invalid frozen stage or per-run time limit')
    receipt_path = root / 'stage_execution.json'
    if receipt_path.exists():
        raise FileExistsError('This stage was already started; refusing automatic resume or retry')
    started = time.monotonic()
    deadline = started + stage_cap
    _snapshot_plan(root, plan, code_root)
    for name in ('runs', 'logs', 'specs', 'outcomes'):
        (root / name).mkdir(exist_ok=True)
    jobs = plan['runs']
    identifiers = [job['run_id'] for job in jobs]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError('Frozen run IDs must be unique')
    if any(Path(rid).name != rid or rid in ('', '.', '..') for rid in identifiers):
        raise ValueError('Run IDs must be safe single filenames')
    if any((root / name / (rid + suffix)).exists()
           for rid in identifiers for name, suffix in
           (('runs', '.json'), ('runs', '.terminal.json'), ('outcomes', '.json'), ('specs', '.json'), ('logs', '.log'))):
        raise FileExistsError('Prior attempt evidence exists; refusing stage retry')
    _exclusive_json(receipt_path, dict(schema='v11-stage-execution-v1',
        manifest_sha256=plan['manifest_sha256'], max_workers=max_workers,
        stage_max_seconds=stage_cap, hard_timeout_seconds=600,
        started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        bounded_submission='at most max_workers active futures; no queued full matrix',
        automatic_retries=0))
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')

    def skipped(job, reason):
        result = dict(run_id=job['run_id'], status='not_started_' + reason,
                      manifest_sha256=plan['manifest_sha256'], wall_seconds=0.,
                      error='Frozen stage budget reached' if reason == 'stage_budget' else 'STOP requested')
        _exclusive_json(root / 'outcomes' / (job['run_id'] + '.json'), result)
        return result

    def worker(job):
        rid = job['run_id']
        out = root / 'runs' / (rid + '.json')
        outcome = root / 'outcomes' / (rid + '.json')
        worker_start = time.monotonic()
        reason = _budget_reason(root, deadline)
        if reason:
            return skipped(job, reason)
        result = dict(run_id=rid, status='orchestrator_error',
                      manifest_sha256=plan['manifest_sha256'], timeout_seconds=600)
        log = root / 'logs' / (rid + '.log')
        specpath = root / 'specs' / (rid + '.json')
        proc = None
        try:
            for name, digest in plan['scientific_source_sha256'].items():
                if _hash_file(code_root / _relative_path(name)) != digest:
                    raise ValueError('Frozen scientific source changed: ' + name)
            for name, digest in plan['analysis_source_sha256'].items():
                if _hash_file(code_root / _relative_path(name)) != digest:
                    raise ValueError('Frozen analysis source changed: ' + name)
            worldfile = root / 'worlds' / (job['world_id'] + '.json')
            if _hash_file(worldfile) != plan['worlds_sha256'][job['world_id']]:
                raise ValueError('Frozen world changed before worker launch: ' + job['world_id'])
            reason = _budget_reason(root, deadline)
            if reason:
                return skipped(job, reason)
            _exclusive_json(specpath, dict(job['spec'], run_id=rid,
                            comparisons=job.get('comparisons', [])))
            cmd = [sys.executable, '-m', 'v11bench.runner', '--world', str(worldfile),
                   '--spec', str(specpath), '--output', str(out), '--manifest', plan['manifest_sha256']]
            hard_limit = int(job.get('timeout_seconds', 600))
            if hard_limit != 600:
                raise ValueError('Every run must retain the frozen 600-second cap')
            limit = _remaining_limit(deadline, hard_limit)
            result.update(command=cmd, effective_timeout_seconds=limit)
            with log.open('x', encoding='utf-8') as stream:
                proc = subprocess.Popen(cmd, cwd=code_root, env=env, stdout=stream,
                                        stderr=subprocess.STDOUT)
                execution_start = time.monotonic()
                interrupted = None
                while proc.poll() is None:
                    reason = _budget_reason(root, deadline)
                    if reason:
                        interrupted = 'cancelled_stop' if reason == 'stop' else 'timeout_stage_budget'
                        break
                    if time.monotonic() - execution_start >= hard_limit:
                        interrupted = 'timeout'
                        break
                    time.sleep(.2)
                if interrupted:
                    _terminate(proc)
                    result.update(status=interrupted, exit_code=proc.returncode,
                                  error='STOP requested' if interrupted == 'cancelled_stop' else 'Frozen wall-clock limit reached')
                    stream.write('\n' + result['error'] + '\n')
                else:
                    result['exit_code'] = proc.returncode
                    if out.exists():
                        record = _validate_terminal(out)
                        result['status'] = record.get('status', 'failed')
                        result['error'] = record.get('error')
                        if record.get('status') == 'completed' and proc.returncode != 0:
                            result.update(status='failed', error='Completed raw record but nonzero worker exit')
                    else:
                        result.update(status='failed', error=f'Worker exited {proc.returncode} without a record')
                stream.flush()
                os.fsync(stream.fileno())
        except Exception as exc:
            if proc is not None:
                _terminate(proc)
            result.update(status='orchestrator_error', error=f'{type(exc).__name__}: {exc}')
        result['wall_seconds'] = time.monotonic() - worker_start
        # Raw scientific state is never rewritten after external termination.
        _exclusive_json(outcome, result)
        return result

    statuses = []
    def summarize(state):
        completed = sum(row.get('status') == 'completed' for row in statuses)
        stopped = sum(row.get('status', '').startswith('not_started_') for row in statuses)
        return dict(state=state, manifest_sha256=plan['manifest_sha256'],
                    submitted=len(jobs), returned=len(statuses), completed=completed,
                    failures=len(statuses)-completed-stopped, stopped=stopped,
                    stage_max_seconds=stage_cap, max_workers=max_workers,
                    elapsed_seconds=time.monotonic()-started, records=statuses)

    _atomic_json(root / 'campaign_status.json', summarize('running'))
    next_job = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        active = {}
        while next_job < len(jobs) or active:
            reason = _budget_reason(root, deadline)
            if reason:
                while next_job < len(jobs):
                    statuses.append(skipped(jobs[next_job], reason))
                    next_job += 1
            else:
                while next_job < len(jobs) and len(active) < max_workers:
                    job = jobs[next_job]
                    active[pool.submit(worker, job)] = job
                    next_job += 1
            if not active:
                break
            done, _ = wait(active, timeout=.5, return_when=FIRST_COMPLETED)
            for future in done:
                job = active.pop(future)
                try:
                    row = future.result()
                except Exception as exc:
                    row = dict(run_id=job['run_id'], status='orchestrator_error',
                               manifest_sha256=plan['manifest_sha256'],
                               error=f'{type(exc).__name__}: {exc}')
                    path = root / 'outcomes' / (job['run_id'] + '.json')
                    if not path.exists():
                        _exclusive_json(path, row)
                statuses.append(row)
            if done:
                summary = summarize('running')
                _atomic_json(root / 'campaign_status.json', summary)
                print(json.dumps({key: summary[key] for key in (
                    'returned', 'submitted', 'completed', 'failures', 'stopped', 'elapsed_seconds')}), flush=True)
    summary = summarize('completed' if len(statuses) == len(jobs) and all(row['status'] == 'completed' for row in statuses)
                        else 'finished_with_failures_or_stops')
    _atomic_json(root / 'campaign_status.json', summary)
    _exclusive_json(root / 'stage_terminal.json', dict(schema='v11-stage-terminal-v1',
        manifest_sha256=plan['manifest_sha256'], state=summary['state'],
        completed=summary['completed'], failures=summary['failures'], stopped=summary['stopped'],
        returned=summary['returned'], stage_max_seconds=stage_cap,
        elapsed_seconds=summary['elapsed_seconds'],
        termination_note='Stage cap bounds model execution; bounded child cleanup and evidence writes can add small overhead'))
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args(argv)
    result = run_campaign(args.root, args.workers)
    return 0 if result['state'] == 'completed' else 2


if __name__ == '__main__':
    raise SystemExit(main())
