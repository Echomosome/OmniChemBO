"""Bounded job supervisor. Each run has its own process and preserved evidence."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .store import atomic_json
from curve_opt.runner import _digest


def work(path):
    p=Path(path).resolve();manifest=json.loads((p/'manifest.json').read_text(encoding='utf-8'))
    root=Path(__file__).resolve().parents[1]
    done=returned=bad=0;total=len(manifest['plan'])
    def status(state,**extra):
        atomic_json(p/'status.json',{'state':state,'completed':done,'returned':returned,'failures':bad,'total':total,'job_id':p.name,**extra})
    identity=manifest.get('identity_sha256')
    payload={k:v for k,v in manifest.items() if k!='identity_sha256'}
    if _digest(payload)!=identity:
        status('failed',error='Frozen manifest identity mismatch.');return
    world=json.loads((p/'world.json').read_text(encoding='utf-8'))
    if _digest(world)!=manifest['world_sha256']:
        status('failed',error='Frozen measured table changed before launch.');return
    for item in manifest['plan']:
        rid=item['run_id']
        if not isinstance(rid,str) or not rid.replace('_','').isalnum():
            status('failed',error='Invalid run id in frozen plan.');return
        saved=json.loads((p/'specs'/(rid+'.json')).read_text(encoding='utf-8'))
        if saved!=item['spec']:
            status('failed',error=f'Frozen spec changed before launch: {rid}');return
    for rel,digest in manifest['source_sha256'].items():
        source=(root/rel).resolve()
        if not source.is_relative_to(root) or hashlib.sha256(source.read_bytes()).hexdigest()!=digest:
            status('failed',error=f'Frozen source changed before launch: {rel}');return
    env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    for item in manifest['plan']:
        if (p/'STOP').exists():status('cancelled');return
        rid=item['run_id'];out=p/'runs'/(rid+'.json');status('running',current_run=rid)
        started=time.monotonic();forced=None;cancel_since=None
        with (p/'logs'/(rid+'.log')).open('ab') as log:
            process=subprocess.Popen([sys.executable,'-m','v11bench.runner','--world',str(p/'world.json'),
                '--spec',str(p/'specs'/(rid+'.json')),'--output',str(out),'--manifest',manifest['identity_sha256']],
                cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            while process.poll() is None:
                now=time.monotonic()
                if (p/'STOP').exists():
                    cancel_since=now if cancel_since is None else cancel_since
                    if now-cancel_since>5:forced='cancelled'
                if now-started>item['spec']['max_seconds_per_run']:forced='timed_out'
                if forced:
                    process.terminate()
                    try:process.wait(timeout=5)
                    except subprocess.TimeoutExpired:process.kill();process.wait(timeout=5)
                    break
                time.sleep(.2)
        raw=json.loads(out.read_text(encoding='utf-8')) if out.exists() else {}
        state=forced or raw.get('status','failed')
        error=raw.get('error')
        if state=='completed':
            proof=out.with_name(out.stem+'.terminal.json')
            terminal=json.loads(proof.read_text(encoding='utf-8')) if proof.exists() else {}
            saved_bytes=out.read_bytes()
            if process.returncode!=0 or any([
                terminal.get('record_sha256')!=hashlib.sha256(saved_bytes).hexdigest(),
                terminal.get('record_bytes')!=len(saved_bytes), terminal.get('run_id')!=rid,
                terminal.get('status')!='completed', terminal.get('manifest_sha256')!=manifest['identity_sha256'],
                raw.get('run_id')!=rid, raw.get('manifest_sha256')!=manifest['identity_sha256'],
            ]):
                state='failed';error='Nonzero exit or missing/mismatched terminal proof.'
        outcome={'run_id':rid,'manifest_sha256':manifest['identity_sha256'],'status':state,'elapsed_seconds':time.monotonic()-started,'returncode':process.returncode,'error':error,'forced_termination':forced is not None}
        atomic_json(p/'outcomes'/(rid+'.json'),outcome)
        returned+=1;done+=state=='completed';bad+=state!='completed'
        status('running',current_run=rid)
        if state=='cancelled' or (p/'STOP').exists():status('cancelled');return
        if state!='completed':status('stopped_with_failure',error=error or state);return
    status('completed' if bad==0 else 'completed_with_failures')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--job',required=True,type=Path);args=parser.parse_args()
    try:work(args.job)
    except Exception as exc:
        from traceback import format_exc
        atomic_json(args.job/'worker_failure.json',{'error':str(exc),'traceback':format_exc()})
        prior=json.loads((args.job/'status.json').read_text(encoding='utf-8'))
        atomic_json(args.job/'status.json',{**prior,'state':'failed','error':str(exc)})
        raise

if __name__=='__main__':main()
