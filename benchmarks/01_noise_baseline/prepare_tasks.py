import hashlib
import json
import sys
from pathlib import Path
import numpy as np

def main(source, output):
    source,output=Path(source).resolve(),Path(output).resolve()
    sys.path.insert(0,str(source))
    from bench_v2.data import task_catalog,load_task
    output.mkdir(parents=True,exist_ok=True)
    metadata=[]
    for item in task_catalog():
        name=item['task']
        dft,truth,meta=load_task(name,'dft')
        ohe,truth2,_=load_task(name,'onehot')
        assert tuple(dft.ids)==tuple(ohe.ids) and np.array_equal(truth,truth2)
        target=output/(name+'.npz')
        np.savez_compressed(target, ids=np.asarray(dft.ids,dtype=str), truth=truth, dft=dft.z,
                            initialization=ohe.z, groups=np.asarray(json.dumps(dft.role_dims)), family=item['family'])
        metadata.append(dict(meta, prepared_sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
    (output/'catalog.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False),encoding='utf-8')
    print('Exported',len(metadata),'tasks',sum(row['n'] for row in metadata),'conditions')

if __name__=='__main__':
    main(*sys.argv[1:])

