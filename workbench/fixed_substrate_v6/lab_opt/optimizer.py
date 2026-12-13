import copy,hashlib,json,warnings
from pathlib import Path
import numpy as np
import torch
from scipy.special import ndtr
from botorch.acquisition.logei import qLogNoisyExpectedImprovement
from botorch.acquisition.monte_carlo import qNoisyExpectedImprovement
from botorch.sampling.normal import SobolQMCNormalSampler
from .models import GP
from .protocol import make_rule

METHODS={
 'random':('onehot','random'),
 'onehot_eikb':('onehot','eikb'),
 'onehot_qnei':('onehot','qnei'),
 'onehot_qlog':('onehot','qlog'),
 'independent_qlog':('independent','qlog'),
 'shared_qlog':('shared','qlog'),
 'offset_shared_qlog':('offset_shared','qlog'),
 'gated_qlog':('gated','qlog'),
 'signed_qlog':('signed','qlog'),
 'signed_smooth_qlog':('signed_smooth','qlog'),
 'onehot_signedconfirm':('onehot','qlog'),
}
class Optimizer:
    def __init__(self,space,method='onehot_qlog',config=None,seed=0):
        if method not in METHODS:raise ValueError('Unknown method')
        self.space,self.method,self.config,self.seed=space,method,config or {},int(seed)
        self.observations=[];self.pending=[];self.round=0;self.last_diagnostics={}
    @property
    def observed_indices(self):return [self.space.index[r['experiment_id']] for r in self.observations]
    @property
    def available(self):return sorted(set(range(len(self.space.ids)))-set(self.observed_indices))
    def fit(self,architecture=None):
        if not self.observations:raise ValueError('No observations')
        se=[r.get('yield_se') for r in self.observations]
        if any(v is not None for v in se) and not all(v is not None for v in se):raise ValueError('Supply SE for all or none of the observations')
        gp=GP(self.space,architecture or METHODS[self.method][0],self.config.get('fit_steps',100),self.config.get('length_profile','legacy'))
        gp.fit(self.observed_indices,[r['yield'] for r in self.observations],se if all(v is not None for v in se) else None)
        self.last_diagnostics=gp.diagnostics
        return gp
    def suggest(self,q=None):
        if self.pending:raise ValueError('Complete pending batch before another suggestion')
        q=int(q or self.config.get('batch_size',15))
        rule=make_rule(self.space,self.config,q,self.round,initial=not self.observations)
        remaining=self.available
        if not rule.feasible([],remaining):raise ValueError('No feasible full batch under current quotas/capacity; stop or explicitly revise protocol')
        rng=np.random.default_rng(self.seed+1009*self.round)
        if not self.observations or self.method=='random':chosen=rule.random_batch(remaining,rng)
        else:
            gp=self.fit(); chosen=[];policy=METHODS[self.method][1]
            best=(max(r['yield'] for r in self.observations)-gp.center)/gp.scale
            for step in range(q):
                allowed=rule.allowed(chosen,remaining)
                if policy=='eikb':
                    with torch.no_grad():p=gp.model.posterior(gp.x[allowed]);mu=p.mean.flatten().numpy();sd=p.variance.flatten().sqrt().numpy()
                    delta=mu-best-.01;z=delta/np.maximum(sd,1e-12)
                    scores=delta*ndtr(z)+sd*np.exp(-.5*z*z)/np.sqrt(2*np.pi)
                else:
                    sampler=SobolQMCNormalSampler(torch.Size([self.config.get('mc_samples',64)]),seed=self.seed+1009*self.round+step)
                    cls=qLogNoisyExpectedImprovement if policy=='qlog' else qNoisyExpectedImprovement
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore')
                        acq=cls(gp.model,X_baseline=gp.model.train_inputs[0],sampler=sampler,
                            X_pending=gp.x[chosen] if chosen else None,prune_baseline=False,cache_root=True)
                    with torch.no_grad():scores=acq(gp.x[allowed].unsqueeze(-2)).numpy()
                if not np.isfinite(scores).all():raise FloatingPointError('Invalid acquisition scores')
                # Stable IDs break exact numerical ties independently of CSV row order.
                order=sorted(range(len(allowed)),key=lambda j:(-float(scores[j]),self.space.ids[allowed[j]]))
                i=int(allowed[order[0]]);chosen.append(i);remaining.remove(i)
                if policy=='eikb' and step<q-1:gp.believer(i)
        self.pending=[self.space.ids[i] for i in chosen]
        return self.pending.copy()
    def observe(self,rows,replicates=False):
        rows=[dict(r) for r in rows]
        ids=[str(r['experiment_id']) for r in rows]
        if not rows:raise ValueError('Empty observations')
        if replicates:
            if self.pending:raise ValueError('QC update only at a batch boundary')
            if any(i not in {r['experiment_id'] for r in self.observations} for i in ids):raise ValueError('Replicate must refer to an observed condition')
        elif len(ids)!=len(set(ids)) or set(ids)!=set(self.pending):raise ValueError('Upload exactly the full pending batch')
        existing={r['measurement_id'] for r in self.observations};clean=[]
        for r in rows:
            i=str(r['experiment_id']);mid=str(r['measurement_id']);v=float(r['yield'])
            if i not in self.space.index or not mid or mid in existing or not np.isfinite(v):raise ValueError('Unknown ID, duplicate measurement or nonfinite yield')
            if 'yield_se' in r and (not np.isfinite(float(r['yield_se'])) or float(r['yield_se'])<=0):raise ValueError('yield_se must be positive')
            existing.add(mid);clean.append({**r,'experiment_id':i,'measurement_id':mid,'yield':v})
        se=[r.get('yield_se') for r in self.observations+clean]
        if any(v is not None for v in se) and not all(v is not None for v in se):raise ValueError('SE must be supplied for all or none')
        self.observations+=clean
        if not replicates:self.pending=[];self.round+=1
    def recommend(self,rule=None):
        if not self.observations:raise ValueError('No observations')
        rule=rule or ('signed' if self.method=='onehot_signedconfirm' else 'model')
        if rule not in ['model','observed_best','signed']:raise ValueError('Unknown confirmation rule')
        if rule=='observed_best' or (self.method=='random' and rule=='model'):
            i=max(self.observations,key=lambda r:r['yield'])['experiment_id'];return i
        gp=self.fit('signed' if rule=='signed' else None); inds=sorted(set(self.observed_indices));mu,_=gp.predict(inds)
        return self.space.ids[inds[int(np.argmax(mu))]]
    def save_state(self,path):
        payload={'version':2,'fingerprint':self.space.fingerprint,'method':self.method,'config':self.config,
            'seed':self.seed,'observations':self.observations,'pending':self.pending,'round':self.round}
        Path(path).write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
    @classmethod
    def load_state(cls,space,path):
        d=json.loads(Path(path).read_text(encoding='utf-8'))
        if d['fingerprint']!=space.fingerprint:raise ValueError('Condition table/schema changed')
        obj=cls(space,d['method'],d['config'],d['seed'])
        obj.observations=d['observations'];obj.pending=d['pending'];obj.round=d['round'];return obj
