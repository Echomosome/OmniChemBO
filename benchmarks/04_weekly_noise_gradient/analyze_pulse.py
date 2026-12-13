"""Audit paired weekly pulses, score trajectories, and export factorial and pooled estimates."""
from run import BASE,CASES,SIGMAS,INITS,GPS,METHODS,PLANS,SEEDS
from run_week_matrix import independent_label_noise
from storage import get_picks
import json
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize,TwoSlopeNorm

OUT=BASE/'report'
OUT.mkdir(exist_ok=True)
catalog=json.loads((BASE/'tasks/catalog.json').read_text())
levels=np.array([np.repeat(p['levels'],10) for p in PLANS])
noise_week=np.array([0]+[w for sd in SIGMAS for w in range(1,8)])
sigmas=np.array([0]+[sd for sd in SIGMAS for w in range(1,8)])
metric_names=[f'best_w{i}' for i in range(1,8)]+['observed','posterior','hit1','next_overlap']
shape=(32,2,2,3,len(CASES),len(metric_names))
families=sorted(set(t['family'] for t in catalog))
fam_sum={f:np.zeros(shape) for f in families}
rng=np.random.default_rng(20261129)
boot=rng.multinomial(32,np.full(32,1/32),size=5000)/32
ntraj=0
for t in catalog:
    name=t['task']
    result=np.empty(shape)
    with np.load(BASE/'tasks'/f'{name}.npz') as d:
        truth,ids=d['truth'],d['ids']
    for i in range(0,32,4):
        path=BASE/'raw'/f'{name}_{SEEDS[i]}.npz'
        if '--wait-for-simulation' in __import__('sys').argv:
            import time
            for attempt in range(600):
                if path.exists(): break
                time.sleep(1)
        with np.load(path) as d:
            p=get_picks(d)
            final=d['posterior_choice']
        flat=p.reshape(*p.shape[:-2],70)
        assert flat.min()>=0 and flat.max()<len(ids)
        assert (np.diff(np.sort(flat,axis=-1),axis=-1)>0).all()
        assert (flat==final[...,None]).any(axis=-1).all()
        scores=truth[flat]
        m=result[i:i+4]
        m[...,0:7]=truth.max()-np.maximum.accumulate(truth[p].max(axis=-1),axis=-1)
        for j in range(4):
            z=independent_label_noise(name,SEEDS[i+j],ids)
            y=scores[j]+z[flat[j]]*levels
            max_reading=np.take_along_axis(scores[j],y.argmax(axis=-1)[...,None],axis=-1)[...,0]
            m[j,...,7]=truth.max()-max_reading
        m[...,8]=truth.max()-truth[final]
        m[...,9]=(m[...,6]<=1).astype(float)
        m[...,10]=np.nan
        for c,w in enumerate(noise_week[1:],1):
            assert np.array_equal(p[...,c,:w,:],p[...,0,:w,:])
            if w<7:
                left=p[...,c,w,:]
                right=p[...,0,w,:]
                overlap=(left[...,None]==right[...,None,:]).any(axis=-1).sum(axis=-1)
                m[...,c,10]=overlap
        ntraj+=np.prod(p.shape[:-2])
    fam_sum[t['family']]+=result
assert ntraj==len(catalog)*np.prod(shape[:-1])
for f in families: fam_sum[f]/=sum(t['family']==f for t in catalog)
pooled=np.mean(list(fam_sum.values()),axis=0)

def report(arr,filename,by_setup):
    keys=['init','gp','acq','case'] if by_setup else ['case']
    index=pd.MultiIndex.from_product(([INITS,GPS,METHODS] if by_setup else [])+[CASES],names=keys)
    rows=index.to_frame(index=False)
    means=arr.mean(axis=0)
    delta=arr-arr[...,0:1,:]
    # Overlap is already an absolute paired comparison with the clean batch.
    delta[...,10]=arr[...,10]
    for j,name in enumerate(metric_names):
        rows[name]=means[...,j].ravel()
        vals=delta[...,j].reshape(32,-1)
        estimates=boot@vals
        prefix='overlap' if j==10 else 'delta_'+name
        rows[prefix]=vals.mean(axis=0)
        rows[prefix+'_lo'],rows[prefix+'_hi']=np.quantile(estimates,[.025,.975],axis=0)
    rows['sigma']=np.tile(sigmas,len(rows)//len(CASES))
    rows['pulse_week']=np.tile(noise_week,len(rows)//len(CASES))
    rows.to_csv(OUT/filename,index=False,float_format='%.8g')
    return rows
full=report(pooled,'by_algorithm.csv',True)
grand=report(pooled.mean(axis=(1,2,3)),'overall.csv',False)
family=[]
for f in families:
    m=fam_sum[f].mean(axis=(0,1,2,3))
    tab=pd.DataFrame(m,columns=metric_names)
    tab['case']=CASES
    tab['family']=f
    family.append(tab)
pd.concat(family).to_csv(OUT/'by_family.csv',index=False,float_format='%.8g')
np.savez_compressed(OUT/'family_weighted_seed_means.npz',data=pooled,metrics=metric_names,seeds=SEEDS,cases=CASES,gps=GPS,initializations=INITS,acquisitions=METHODS)
# Direct paired week contrasts use the same task, seed, model and perturbation draw.
av=pooled.mean(axis=(1,2,3))
contrasts=[]
for sd in SIGMAS:
    for w in range(1,8):
        for v in range(w+1,8):
            for k in [3,6,7,8]:
                diff=av[:,CASES.index(f'w{w}_{sd}'),k]-av[:,CASES.index(f'w{v}_{sd}'),k]
                lo,hi=np.quantile(boot@diff,[.025,.975])
                contrasts.append((sd,w,v,metric_names[k],diff.mean(),lo,hi))
pd.DataFrame(contrasts,columns=['sigma','week_a','week_b','metric','a_minus_b','lo','hi']).to_csv(OUT/'paired_week_contrasts.csv',index=False)
panels=[('delta_best_w7','A   Best condition tested','Extra yield gap (pp)','RdBu_r'),('delta_observed','B   Highest reading','Extra yield gap (pp)','YlOrRd'),('delta_posterior','C   Highest GP mean','Extra yield gap (pp)','YlOrRd'),('next_overlap','D   Next batch','Shared conditions (out of 10)','viridis')]
fig,axes=plt.subplots(2,2,figsize=(13.4,11),layout='constrained')
for ax,(key,title,unit,cmap) in zip(axes.flat,panels):
    mat=grand[grand.sigma>0].pivot(index='sigma',columns='pulse_week',values=key).loc[SIGMAS].values
    if key=='next_overlap': norm=Normalize(0,10)
    elif key.startswith('delta_') and np.nanmin(mat)<0: norm=TwoSlopeNorm(vmin=np.nanmin(mat),vcenter=0,vmax=np.nanmax(mat))
    else: norm=Normalize(0,np.nanmax(mat))
    im=ax.imshow(mat,aspect='auto',cmap=cmap,norm=norm)
    ax.set(xticks=range(7),xticklabels=range(1,8),yticks=range(10),yticklabels=SIGMAS,xlabel='Week receiving noise',ylabel='Noise SD (yield pp)',title=title)
    fig.colorbar(im,ax=ax,shrink=.76,label=unit)
    for row,col in product(range(10),range(7)):
        val=mat[row,col]
        rgb=im.cmap(norm(val))[:3] if np.isfinite(val) else (1,1,1)
        color='black' if np.dot(rgb,[.299,.587,.114])>.52 else 'white'
        label=(f'{val:.2f}' if key=='delta_best_w7' else f'{val:.1f}') if np.isfinite(val) else '–'
        ax.text(col,row,label,ha='center',va='center',fontsize=8,color=color)
fig.savefig(OUT/'weekly_noise.png',dpi=170)
(OUT/'audit.json').write_text(json.dumps(dict(tasks=len(catalog),seeds=len(SEEDS),trajectories=int(ntraj),conditions=71,matched_prefixes=True,unique_picks=True,bootstrap_seed=20261129,bootstrap_replicates=5000),indent=2))
