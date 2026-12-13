import hashlib
import numpy as np
from sklearn.cluster import KMeans
from unified_opt.data import encode_conditions
from bench_v2.data import task_catalog,load_task
from bench_v2.initialization import initial_ids
from .data import pack_space

def public_fixed(task):
    spaces={}
    for encoding in ['onehot','dft']:
        space,y,meta=load_task(task,encoding)
        packed=pack_space(space);packed['schema']={**packed['schema'],'fixed_conditions':meta['fixed_substrates'],'public_task':task}
        spaces[encoding]=packed
    return {'name':task,'spaces':spaces},dict(zip(space.ids,y.tolist()))

def choose_initial(space,strategy,q,seed,coverage=None):
    task=space.schema.get('public_task')
    if task and not coverage:
        ids=list(initial_ids(task,strategy,q,seed))
        if set(ids)<=set(space.ids):return ids
    geom=encode_conditions(space.frame,space.schema,'onehot');x=geom.z
    key=task or hashlib.sha256(space.frame.to_csv(index=False).encode()).hexdigest()
    actual=int(hashlib.sha256(f'init/{key}/{seed}'.encode()).hexdigest()[:8],16)
    if not 0<q<=len(space.ids):raise ValueError('首批数量超过候选池。')
    if strategy=='random':selected=np.random.default_rng(actual).permutation(len(x))[:q].tolist()
    elif strategy=='kmeans':
        km=KMeans(n_clusters=q,init='k-means++',n_init=10,max_iter=300,algorithm='lloyd',random_state=actual).fit(x)
        if len(set(km.labels_))!=q:raise ValueError('特征重合造成空簇，请检查条件编码。')
        selected=[min(np.flatnonzero(km.labels_==c),key=lambda i:(float(((x[i]-center)**2).sum()),space.ids[i])) for c,center in enumerate(km.cluster_centers_)]
        selected.sort(key=lambda i:space.ids[i])
    else:raise ValueError('未知初始化策略。')
    if coverage:
        if coverage not in space.frame:raise ValueError('覆盖变量不在条件表中。')
        groups=space.frame[coverage].astype(str).to_numpy();levels=sorted(set(groups))
        if len(levels)>q:raise ValueError('首批通量小于需覆盖的类别数。')
        # Deterministic replacement; only initialization is constrained.
        for level in levels:
            if any(groups[i]==level for i in selected):continue
            candidates=[i for i,g in enumerate(groups) if g==level]
            add=max(candidates,key=lambda i:(min(float(((x[i]-x[j])**2).sum()) for j in selected),space.ids[i]))
            removable=[i for i in selected if sum(groups[j]==groups[i] for j in selected)>1]
            drop=min(removable,key=lambda i:(min(float(((x[i]-x[j])**2).sum()) for j in selected if j!=i),space.ids[i]))
            selected[selected.index(drop)]=add
    return [space.ids[i] for i in selected]
