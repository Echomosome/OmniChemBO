"""Common website-style interface, independent of the benchmark oracle."""
from __future__ import annotations
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from .data import Space,ROOT
from .surrogates import GPSurrogate,TreeSurrogate,TabPFNSurrogate,Prediction
from .acquisition import ei,diverse_top,nature_kb,qlog_batch,mixture_ei,rollout_batch,rank_mixture,pool_qnei_batch,gibbon_batch,shortlist

@dataclass(frozen=True)
class Method:
    predictor: str
    policy: str
    encoding: str = 'onehot'
    adaptive: bool = False
    diversity: float = 0.
    tabpfn_estimators: int = 4
    mc_samples: int = 64
    adaptive_rate: float = .25

METHODS = {
    'random': Method('none','random'),
    'nature_dft': Method('nature','nature','dft'),
    'nature_ohe': Method('nature','nature'),
    'gp_qlog': Method('gp','qlog'),
    'gp_qlog_dft': Method('gp','qlog','dft'),
    'rf_ei_v0': Method('rf','ei'),
    'et_ei_v1': Method('et','ei',diversity=.08),
    'tabpfn_ei': Method('tabpfn','ei',diversity=.08),
    'structured_ei': Method('structured','ei',diversity=.08),
    'gp_rollout': Method('gp','rollout'),
    'fusion_uniform': Method('fusion','ei',diversity=.08),
    'fusion_adaptive': Method('fusion','ei',adaptive=True,diversity=.08),
    'fusion_rollout': Method('fusion_gp','rollout',adaptive=True,diversity=.08),
    'fusion_all': Method('fusion_all','ei',adaptive=True,diversity=.08),
    'rf_ucb_v1': Method('rf','ucb',diversity=.08),
    'tabpfn_exact4': Method('tabpfn_exact','ei',diversity=.08,tabpfn_estimators=4),
    'tabpfn_exact2': Method('tabpfn_exact','ei',diversity=.08,tabpfn_estimators=2),
    'gp_gibbon': Method('gp','gibbon'),
    'gp_marginal_ei': Method('gp','ei',diversity=.08),
    'gp_pool_qnei': Method('gp','pool_qnei'),
    'structured_rollout': Method('structured','rollout'),
    'fusion_gp_uniform': Method('fusion_gp','ei',diversity=.08),
    'fusion_gp_adaptive': Method('fusion_gp','ei',adaptive=True,diversity=.08),
    'fusion_rank': Method('fusion','rank',adaptive=True,diversity=.08),
    'fusion_pool_qnei': Method('fusion_gp','pool_qnei',adaptive=True),
    'fusion_budget': Method('fusion_gp','budget',adaptive=True),
    'fusion_budget_fast': Method('fusion_gp','budget',adaptive=True,adaptive_rate=1.),
    'tabpfn_fusion_cascade': Method('fusion_all_exact','cascade',adaptive=True,diversity=.08,tabpfn_estimators=2),
}

class Optimizer:
    def __init__(self,space:Space,method=None,seed=0):
        if method is None:
            selection=ROOT/'configs'/'selection.json'
            method=json.loads(selection.read_text())['default_method'] if selection.exists() else 'gp_qlog'
        if method not in METHODS:raise ValueError(f'Unknown method: {method}')
        self.space,self.method,self.spec,self.seed=space,method,METHODS[method],int(seed)
        if self.spec.encoding=='dft' and space.encoding!='dft':
            raise ValueError('This method requires an explicit DFT descriptor matrix')
        self.observed=[]
        self.y=[]
        self.models=[]
        self.weights=None
        self.weight_history=[]
        self.pending=None
        self.last_prediction=None
        self.round=0
        self.diagnostics={}

    def initialize(self,n=5):
        if self.observed:raise ValueError('Already initialized')
        if not 0<n<=len(self.space.frame):raise ValueError('Invalid initial size')
        return self.space.frame.sample(n=n,random_state=self.seed).experiment_id.tolist()

    def observe(self,rows):
        """rows: records with experiment_id and measured yield. Atomic validation."""
        parsed=[]
        for row in rows:
            key=str(row['experiment_id'])
            if key not in self.space.id_to_index:raise ValueError(f'Unknown experiment ID: {key}')
            index=self.space.id_to_index[key]
            y=float(row['yield'])
            if not np.isfinite(y):raise ValueError('Measured yield must be finite')
            if index in self.observed or index in [i for i,_ in parsed]:
                raise ValueError('Duplicate measurement; explicit replicate support is not enabled')
            parsed.append((index,y))
        if self.pending and {i for i,_ in parsed}!=set(self.pending[0]):
            raise ValueError('This synchronous protocol requires the complete pending batch')
        if self.pending and self.spec.adaptive:
            pending_ids,predictions=self.pending
            ix={index:j for j,index in enumerate(pending_ids)}
            matched=[(ix[index],y) for index,y in parsed if index in ix]
            if matched:
                loc=np.array([j for j,_ in matched]); actual=np.array([y for _,y in matched])
                logscore=[]
                for p in predictions:
                    v=np.maximum(p.observation_variance[loc],4.)
                    residual=actual-p.mean[loc]
                    logscore.append(float(np.mean(-.5*(np.log(2*np.pi*v)+residual**2/v))))
                logw=np.log(self.weights)+self.spec.adaptive_rate*np.clip(logscore,-20.,5.)
                learned=np.exp(logw-logsumexp(logw))
                self.weights=.9*learned+.1/len(learned)
                self.weight_history.append({'round':self.round,'weights':self.weights.tolist(),'predictive_logscore':logscore})
        self.observed.extend(i for i,_ in parsed)
        self.y.extend(y for _,y in parsed)
        self.pending=None

    def _fit(self):
        kw={'seed':self.seed+self.round*1009}
        kind=self.spec.predictor
        if kind=='none':self.models=[];return
        if kind in ['nature','gp','structured']:
            models=[GPSurrogate(self.space,nature=kind=='nature',structure=kind=='structured',**kw)]
        elif kind in ['rf','et']:
            models=[TreeSurrogate(self.space,variant=kind,**kw)]
        elif kind in ['tabpfn','tabpfn_exact']:
            models=[TabPFNSurrogate(self.space,estimators=self.spec.tabpfn_estimators,exact_ei=kind=='tabpfn_exact',**kw)]
        else:
            models=[GPSurrogate(self.space,**kw),GPSurrogate(self.space,structure=True,**kw)]
            if kind!='fusion_gp':models.append(TreeSurrogate(self.space,variant='et',**kw))
            if kind in ['fusion_all','fusion_all_exact']:
                models.append(TabPFNSurrogate(self.space,estimators=2,exact_ei=kind=='fusion_all_exact',**kw))
        self.models=[m.fit(self.observed,self.y) for m in models]
        if self.weights is None:self.weights=np.ones(len(models))/len(models)
        self.diagnostics={'models':[m.diagnostics for m in models],'weights':self.weights.tolist()}

    def suggest(self,batch_size=5,remaining_budget=None):
        if not self.observed: return self.initialize(batch_size)
        available=np.setdiff1d(np.arange(len(self.space.frame)),self.observed)
        if batch_size<1 or batch_size>len(available):raise ValueError('Batch exceeds available conditions')
        if remaining_budget is not None and remaining_budget<batch_size:
            raise ValueError('Remaining budget must include the next batch')
        remaining_budget=min(remaining_budget if remaining_budget is not None else 2*batch_size,len(available))
        if self.pending:raise ValueError('Upload the pending batch before requesting another batch')
        self._fit()
        rng=np.random.default_rng(self.seed+10007*(self.round+1))
        q=batch_size
        policy=self.spec.policy
        if policy=='random':
            chosen=rng.choice(available,q,replace=False).tolist()
        elif policy=='nature':
            # Save honest pre-decision predictions before KB temporarily changes GP training data.
            all_predictions=[m.predict(available) for m in self.models]
            chosen=nature_kb(self.models[0],available,q,max(self.y))
        elif policy=='qlog':
            chosen=qlog_batch(self.models[0],available,q,self.seed+100*self.round,self.spec.mc_samples)
        elif policy=='gibbon':
            chosen=gibbon_batch(self.models[0],available,q,self.seed+100*self.round)
        elif policy=='pool_qnei' or (policy=='budget' and (len(self.y)<10 or (remaining_budget is not None and remaining_budget<=q))):
            chosen=pool_qnei_batch(self.models,self.weights,available,self.observed,self.y,q,rng)
        elif policy in ['rollout','budget']:
            chosen=rollout_batch(self.space,self.models,self.weights,available,self.observed,self.y,q,rng,
                                 remaining_budget if remaining_budget is not None else 2*q)
        else:
            if policy=='cascade':
                cheap=[m.predict(available) for m in self.models[:-1]]
                weights=self.weights[:-1]/self.weights[:-1].sum()
                available=shortlist(available,cheap,weights,max(self.y),rng,size=192)
            predictions=[m.predict(available) for m in self.models]
            if policy in ['rank','cascade']:score=rank_mixture(predictions,self.weights,max(self.y))
            elif policy=='ucb':
                p=predictions[0];score=p.mean+np.sqrt(p.variance)
                score=score-score.min()+1e-9
            else:score=mixture_ei(predictions,self.weights,max(self.y))
            chosen=diverse_top(self.space,available,score,q,self.spec.diversity)
            all_predictions=predictions
        if len(set(chosen))!=q or set(chosen)&set(self.observed):
            raise AssertionError('Invalid batch produced')
        if self.models:
            if policy in ['nature','ei','rank','ucb','cascade']:
                lookup={int(index):j for j,index in enumerate(available)}
                loc=[lookup[index] for index in chosen]
                predictions=[Prediction(p.mean[loc],p.variance[loc],p.noise[loc]) for p in all_predictions]
            else:predictions=[m.predict(chosen) for m in self.models]
            self.pending=(chosen,predictions)
            self.last_prediction=self._combine(predictions)
        else:
            self.pending=(chosen,[])
            self.last_prediction=None
        self.round+=1
        return self.space.frame.iloc[chosen].experiment_id.tolist()

    def _combine(self,predictions):
        mean=sum(w*p.mean for w,p in zip(self.weights,predictions))
        variance=sum(w*(p.variance+p.mean**2) for w,p in zip(self.weights,predictions))-mean**2
        noise=sum(w*p.noise for w,p in zip(self.weights,predictions))
        return Prediction(mean,np.maximum(variance,1e-10),noise)

    def predict(self,candidate_ids):
        if not self.observed:raise ValueError('Observe initial results first')
        # Refit to real observations, discarding any KB fantasy state.
        self._fit()
        if not self.models:raise ValueError('Random baseline has no predictor')
        indices=[self.space.id_to_index[str(i)] for i in candidate_ids]
        p=self._combine([m.predict(indices) for m in self.models])
        return [{'experiment_id':str(key),'pred_mean':float(mu),'pred_std':float(np.sqrt(v))}
                for key,mu,v in zip(candidate_ids,p.mean,p.variance)]

    def state_dict(self):
        pending=None
        if self.pending:
            ids,preds=self.pending
            pending={'indices':ids,'predictions':[{'mean':p.mean.tolist(),'variance':p.variance.tolist(),
                                                  'noise':p.noise.tolist()} for p in preds]}
        return {'version':1,'space_fingerprint':self.space.fingerprint,'method':self.method,'seed':self.seed,'round':self.round,
                'observed':[str(self.space.frame.experiment_id.iloc[i]) for i in self.observed],
                'y':self.y,'weights':None if self.weights is None else self.weights.tolist(),
                'weight_history':self.weight_history,'pending':pending}

    def save_state(self,path):
        path=Path(path)
        path.write_text(json.dumps(self.state_dict(),indent=2,ensure_ascii=False),encoding='utf-8')

    @classmethod
    def load_state(cls,space,path):
        state=json.loads(Path(path).read_text(encoding='utf-8'))
        if state['space_fingerprint']!=space.fingerprint:raise ValueError('State belongs to a different reaction space')
        obj=cls(space,state['method'],state['seed'])
        obj.observed=[space.id_to_index[key] for key in state['observed']]
        obj.y=state['y'];obj.round=state['round'];obj.weight_history=state['weight_history']
        obj.weights=np.array(state['weights']) if state['weights'] is not None else None
        if state['pending']:
            p=state['pending']
            obj.pending=(p['indices'],[Prediction(np.array(v['mean']),np.array(v['variance']),np.array(v['noise'])) for v in p['predictions']])
        return obj
