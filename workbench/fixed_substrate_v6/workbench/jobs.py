import json
import math
import os
from pathlib import Path
import subprocess
import sys
import uuid
from . import store
from .data import validate_dataset
from .engine import validate_protocol
from .registry import validate_spec


def job_dir(jid):
    import re
    if not re.fullmatch(r'[a-f0-9]{32}',jid):raise ValueError('无效任务编号。')
    return store.HOME/'jobs'/jid


def launch(dataset,truth,specs,config,seeds,noise_sd=0.,drift_sd=0.):
    spaces=validate_dataset(dataset);validate_protocol(config,len(next(iter(spaces.values())).ids))
    specs=[validate_spec(s) for s in specs]
    if not specs or len({s['id'] for s in specs})!=len(specs):raise ValueError('模型列表为空或ID重复。')
    if len({s['name'] for s in specs})!=len(specs):raise ValueError('同一比较中的模型显示名称不能重复。')
    if any(s['encoding'] not in spaces for s in specs):raise ValueError('缺少某个模型所需的描述符。')
    ids=next(iter(spaces.values())).ids
    if set(truth)!=set(ids):raise ValueError('答案表必须完整。')
    if any(not math.isfinite(float(v)) for v in truth.values()) or len(set(truth.values()))<2:raise ValueError('答案必须有限且不全相同。')
    if any(not math.isfinite(float(v)) or v<0 for v in [noise_sd,drift_sd]):raise ValueError('噪声与漂移必须是非负有限数。')
    if any(type(v) is not int or v<0 for v in seeds):raise ValueError('种子必须是非负整数。')
    if not seeds or len(set(seeds))!=len(seeds):raise ValueError('种子列表不能为空或重复。')
    jid=uuid.uuid4().hex;p=job_dir(jid);p.mkdir(parents=True)
    request={'dataset':dataset,'specs':specs,'config':config,'seeds':seeds,'noise_sd':float(noise_sd),'drift_sd':float(drift_sd)}
    store.atomic_json(p/'request.json',request)
    store.atomic_json(p/'evaluator_truth.json',truth)
    store.atomic_json(p/'status.json',{'state':'queued','completed':0,'total':len(specs)*len(seeds),'failures':0})
    env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    kwargs={'cwd':str(store.ROOT),'env':env}
    if os.name=='nt':kwargs['creationflags']=subprocess.CREATE_NO_WINDOW
    with open(p/'worker.log','wb') as log:
        proc=subprocess.Popen([sys.executable,'-m','workbench.worker',str(p.resolve())],stdout=log,stderr=subprocess.STDOUT,**kwargs)
    store.atomic_json(p/'process.json',{'pid':proc.pid})
    return jid


def request_stop(jid):
    (job_dir(jid)/'cancel.flag').touch()


def read_events(jid):
    path=job_dir(jid)/'events.jsonl'
    if not path.exists():return []
    events=[]
    for line in path.read_text(encoding='utf-8').splitlines():
        try:events.append(json.loads(line))
        except json.JSONDecodeError:continue
    return events


def list_jobs():
    return [p.parent.name for p in sorted((store.HOME/'jobs').glob('*/request.json'),key=lambda p:p.stat().st_mtime,reverse=True)]
