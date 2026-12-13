import json,os,time,uuid
from pathlib import Path

def atomic_json(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
        for attempt in range(20):
            try: os.replace(temp,path);break
            except OSError as exc:
                if getattr(exc,'winerror',None) not in (5,32,33) or attempt==19: raise
                time.sleep(min(.005*2**attempt,.1))
    finally:
        try: temp.unlink(missing_ok=True)
        except OSError: pass
