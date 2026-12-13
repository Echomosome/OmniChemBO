"""Compare the original 10 paired seeds against the source archive supplied as an argument."""
import io,json,sys,zipfile
import numpy as np
from pathlib import Path
archive=Path(sys.argv[1]).resolve()
from storage import get_picks
from run import BASE, CASES
comparisons=[(0,0,"ei"),(0,1,"qnei"),(1,0,"role_mix")]
records=[]
with zipfile.ZipFile(archive) as z:
    ref=json.loads(z.read("raw/protocol.json"))
    scenarios=[p["name"] for p in ref["scenarios"]]
    assert scenarios==CASES
    for task in ref["tasks"]:
        with np.load(io.BytesIO(z.read("raw/"+task+".npz"))) as f:
            old=f["picks"]
        counts=np.zeros((3,2),dtype=int)
        for first in (0,4,8):
            with np.load(BASE/"raw"/f"{task}_{6200+first}.npz") as f:
                new=get_picks(f)
            n=min(4,10-first)
            for i,(gi,mi,label) in enumerate(comparisons):
                orig=old[first:first+n,:,ref["methods"].index(label)]
                same=np.all(orig==new[:n,:,gi,mi],axis=-1)
                counts[i]+=(int(same.sum()),same.size)
        records.append(counts)
totals=np.sum(records,axis=0)
out={label:dict(identical_ordered_batches=int(n),compared_batches=int(total)) for (_,_,label),(n,total) in zip(comparisons,totals)}
(BASE/"report"/"source_comparison.json").write_text(json.dumps(out,indent=2))
print(out)
