"""Exact residual flow check prevents greedy selections that cannot finish a batch."""
from collections import Counter
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow

class BatchRule:
    def __init__(self, space, q, quotas=None, block_capacity=None):
        self.space, self.q = space, int(q)
        self.quotas = quotas
        self.block_capacity = block_capacity
        if self.q <= 0: raise ValueError('q must be positive')
        if quotas is not None and (set(quotas)!=set(space.levels) or sum(quotas.values())!=q or any(v<0 for v in quotas.values())):
            raise ValueError('Quotas must give every group and sum to q')
        if block_capacity is not None and space.block_col is None: raise ValueError('Need block_col')

    def feasible(self, selected, available):
        selected, available = list(selected), list(available)
        if len(set(selected)) != len(selected) or set(selected)&set(available): return False
        left = self.q-len(selected)
        if left<0 or len(available)<left: return False
        gc, bc = Counter(self.space.groups[selected]), Counter(self.space.blocks[selected])
        if self.quotas and any(gc[g]>self.quotas[g] for g in gc): return False
        if self.block_capacity is not None and any(v>self.block_capacity for v in bc.values()): return False
        if left==0: return True
        groups = self.space.levels
        blocks = sorted(set(self.space.blocks))
        n = 2+len(groups)+len(blocks); sink=n-1
        a=np.zeros((n,n),dtype=np.int64)
        counts=Counter((self.space.groups[i],self.space.blocks[i]) for i in available)
        for gi,g in enumerate(groups):
            a[0,1+gi] = self.quotas[g]-gc[g] if self.quotas else left
            for bi,b in enumerate(blocks): a[1+gi,1+len(groups)+bi]=counts[g,b]
        for bi,b in enumerate(blocks):
            a[1+len(groups)+bi,sink] = self.block_capacity-bc[b] if self.block_capacity is not None else left
        return maximum_flow(csr_matrix(a),0,sink).flow_value>=left

    def allowed(self, selected, remaining):
        return [i for i in remaining if self.feasible(selected+[i],[j for j in remaining if j!=i])]

    def random_batch(self, available, rng):
        chosen=[];remaining=list(available)
        if not self.feasible([],remaining): raise ValueError('No feasible complete batch; change protocol explicitly')
        for _ in range(self.q):
            allowed=self.allowed(chosen,remaining)
            i=int(rng.choice(allowed)); chosen.append(i);remaining.remove(i)
        return chosen

def balanced_quotas(levels,q,round_index=0):
    return {g:q//len(levels)+int((i-round_index)%len(levels)<q%len(levels)) for i,g in enumerate(levels)}

def make_rule(space,config,q,round_index=0,initial=False):
    quota = balanced_quotas(space.levels,q,round_index) if initial or config.get('allocation')=='equal' else None
    return BatchRule(space,q,quota,config.get('block_capacity'))
