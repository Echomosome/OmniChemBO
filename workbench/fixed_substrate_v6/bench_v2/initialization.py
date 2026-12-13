from functools import lru_cache
import hashlib
import numpy as np
from sklearn.cluster import KMeans
from .data import initialization_features

@lru_cache(None)
def initial_ids(task, strategy, q, seed):
    ids,x=initialization_features(task)
    if not 0<q<=len(ids): raise ValueError('Invalid initial batch size')
    # Seed independent of q: Random q5/q10/q15 use nested prefixes.
    actual_seed=int(hashlib.sha256(f'init/{task}/{seed}'.encode()).hexdigest()[:8],16)
    if strategy=='random':
        selected=np.random.default_rng(actual_seed).permutation(len(ids))[:q].tolist()
    elif strategy=='kmeans':
        km=KMeans(n_clusters=q,init='k-means++',n_init=10,max_iter=300,algorithm='lloyd',random_state=actual_seed).fit(x)
        if len(set(km.labels_))!=q: raise ValueError('Empty K-means cluster; no silent replacement')
        selected=[]
        for c,center in enumerate(km.cluster_centers_):
            members=np.flatnonzero(km.labels_==c)
            selected.append(min(members,key=lambda i:(float(np.sum((x[i]-center)**2)),ids[i])))
        # Cluster labels have no physical order; preserve a deterministic ID order.
        selected=sorted(selected,key=lambda i:ids[i])
    else: raise ValueError('Unknown initialization')
    return tuple(ids[i] for i in selected)
