from datetime import datetime,timezone
import json
import os
from pathlib import Path
import re
import uuid
import time
from .engine import validate_project

ROOT=Path(__file__).resolve().parents[1]
HOME=Path(os.environ.get('SMBO_WORKBENCH_DATA',str(ROOT/'workbench_data')))


def _retry_windows_file_access(operation):
    """Retry transient Windows sharing/access errors; never delete the target.

    A reader may briefly open status.json without FILE_SHARE_DELETE. Replacing
    that file then fails on Windows. Permission problems that persist still
    raise after 20 attempts (under two seconds of total scheduled waiting).
    Fixed delays deliberately do not consume any model random-number state.
    """
    for attempt in range(20):
        try:
            return operation()
        except OSError as exc:
            if getattr(exc, 'winerror', None) not in (5, 32, 33) or attempt == 19:
                raise
            time.sleep(min(0.005 * (2 ** attempt), 0.1))


def atomic_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
        _retry_windows_file_access(lambda: os.replace(tmp,path))
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            # Preserve the original write error. A locked temporary file may
            # remain, but the last valid destination must never be removed.
            pass


def read_json(path):
    # Parsing happens only after the read handle has been closed.
    content = _retry_windows_file_access(lambda: Path(path).read_text(encoding='utf-8'))
    return json.loads(content)


def project_path(pid):
    if not re.fullmatch(r'[a-f0-9]{32}',pid):raise ValueError('无效项目编号。')
    return HOME/'projects'/pid/'project.json'


def create_project(p,name):
    validate_project(p);pid=uuid.uuid4().hex;path=project_path(pid)
    atomic_json(path,p);atomic_json(path.parent/'name.json',{'name':str(name)[:100] or pid})
    return pid


def save_project(pid,p,expected_revision):
    validate_project(p);path=project_path(pid);lock=path.parent/'write.lock'
    try:fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError:raise ValueError('项目正在写入，请稍后刷新。')
    try:
        os.close(fd);old=read_json(path)
        if old['revision']!=expected_revision:raise ValueError('项目已在其他页面更新，请刷新后重试。')
        if p['revision']!=expected_revision+1:raise ValueError('项目版本不连续。')
        stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        atomic_json(path.parent/'history'/f'{expected_revision}_{stamp}.json',old)
        atomic_json(path,p)
    finally:lock.unlink(missing_ok=True)


def projects():
    root=HOME/'projects'
    return [(p.parent.name,read_json(p.parent/'name.json')['name']) for p in sorted(root.glob('*/project.json'))]
