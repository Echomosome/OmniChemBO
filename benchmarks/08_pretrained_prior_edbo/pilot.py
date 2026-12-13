"""Paired replay of pretrained means under fixed GP kernels and EI+KB."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import io
import json
from pathlib import Path
from zipfile import ZipFile

from batch10_core import BATCH, WEEKS, covariance_matrices, suggest
from run_week_matrix import independent_label_noise, posterior, hashed_seed
from storage import get_picks
import numpy as np
from rdkit import Chem
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr

BASE = Path(__file__).resolve().parent
TASKS = json.loads((BASE / "tasks" / "catalog.json").read_text())
TARGETS = [t for t in TASKS if t["family"] != "direct_arylation"]
SEEDS = list(range(6200, 6232))
KERNELS = ["ordinary", "role_mix"]
INITS = ["random", "kmeans"]
SCENARIOS = ["clean", "week2_sd20"]
FOLDS = ["task_holdout", "substrate_holdout"]
POLICIES = ["constant", "ridge_prior", "mlp_prior", "half_mlp_prior", "shuffled_mlp_prior"]
METRICS = ["gap", "hit1", "rmse_unseen", "coverage90_unseen"]
ARCHIVE = BASE.parent / "00_Archive" / "SMBO_Weekly_Noise_Gradient.zip"
MLP_SEEDS = (23, 101, 211)
H = Chem.MolFromSmarts("[Cl,Br,I]-[c]")

def aryl_group(task):
    """Ignore the attached aryl halogen but keep substituents and their positions."""
    molecule = Chem.MolFromSmiles(task["fixed_substrates"]["Aryl_halide_SMILES"])
    edit = Chem.RWMol(molecule)
    for i in sorted({i for i, _ in molecule.GetSubstructMatches(H)},reverse=True):
        edit.RemoveAtom(i)
    result = edit.GetMol()
    Chem.SanitizeMol(result)
    return Chem.MolToSmiles(result)

def subset(target, family, strict):
    sources = [item for item in family if item["task"] != target["task"]]
    if not strict:
        return sources
    if target["family"] == "aryl_amination":
        return [item for item in sources if aryl_group(item) != aryl_group(target)]
    roles = ("Electrophile_SMILES","Nucleophile_SMILES")
    return [item for item in sources if all(
        Chem.CanonSmiles(item["fixed_substrates"][key]) !=
        Chem.CanonSmiles(target["fixed_substrates"][key]) for key in roles)]

def aligned(task, cols):
    lookup = {name:i for i,name in enumerate(task["feature_names"])}
    with np.load(BASE / "tasks" / (task["task"]+".npz")) as data:
        return data["dft"][:,[lookup[col] for col in cols]], data["truth"]

def fit_mlp(x, y, target_x):
    predictions = []
    for seed in MLP_SEEDS:
        m = MLPRegressor(hidden_layer_sizes=(32,16), activation="relu", solver="adam",
                         alpha=0.03, batch_size=128, learning_rate_init=0.002,
                         max_iter=220, tol=0.0001, n_iter_no_change=18, random_state=seed)
        m.fit(x, y)
        predictions.append(m.predict(target_x))
    return np.mean(predictions,axis=0)

def train_priors(target, sources, cols):
    xy = [aligned(src, cols) for src in sources]
    x = np.concatenate([row[0] for row in xy])
    y = np.concatenate([row[1] for row in xy])
    shuffled = np.concatenate([np.random.default_rng(hashed_seed("shuffle/"+src["task"])).permutation(row[1])
                               for src,row in zip(sources,xy)])
    target_x,_ = aligned(target,cols)
    scaler = StandardScaler().fit(x)
    x,target_x = scaler.transform(x),scaler.transform(target_x)
    center,scale = y.mean(),max(y.std(),1.)
    ridge = Ridge(alpha=30).fit(x, (y-center)/scale).predict(target_x)*scale+center
    m = fit_mlp(x, (y-center)/scale, target_x)*scale+center
    shuffled_m = fit_mlp(x, (shuffled-center)/scale,target_x)*scale+center
    return np.array([np.zeros(len(target_x)),ridge,m,0.5*m,shuffled_m])

def old_batches(target):
    archive = ARCHIVE if ARCHIVE.exists() else BASE/"SMBO_Weekly_Noise_Gradient.zip"
    with ZipFile(archive) as z:
        saved = []
        for first in SEEDS[::4]:
            with np.load(io.BytesIO(z.read(f"raw/{target['task']}_{first}.npz"))) as a:
                # Case order is clean, then seven pulse weeks per noise level.
                saved.append(get_picks(a)[:,:,:,0][:,:,:,[0,23]])
    return np.concatenate(saved)

def replay(kernel, truth, z, case, start, expected, prior, tie_order):
    y = truth.copy()
    # A common intercept estimated once on the first ten target labels.
    # Centering each source prior on exactly those inputs keeps its relative profile.
    adjusted = prior + (y[start]-prior[start]).mean()
    visited = start.copy()
    blocked = np.zeros(len(y),bool)
    blocked[visited]=True
    picks = [start]
    rows = []
    target_best = truth.max()
    for week in range(WEEKS):
        delta = target_best-truth[visited].max()
        mu,var,proj,_ = posterior(kernel,visited,y[visited]-adjusted[visited],0.)
        mu += adjusted
        eligible = ~blocked
        error = truth[eligible]-mu[eligible]
        spread=np.sqrt(var[eligible])
        rows.append([delta,float(delta<=1),np.sqrt((error**2).mean()),
                     (np.abs(error)<=1.6448536269514722*spread).mean()])
        if week+1==WEEKS:
            break
        chosen = suggest(kernel,mu,var,proj,y[visited].max(),blocked,tie_order)
        blocked[chosen]=True
        picks.append(chosen)
        if case and week==0:
            y[chosen] += 20*z[chosen]
        visited=np.r_[visited,chosen]
    picks = np.asarray(picks,dtype=np.int16)
    if expected is not None:
        np.testing.assert_array_equal(picks,expected)
    return picks,np.array(rows)

def work(target):
    name=target["task"]
    with np.load(BASE / "tasks" / (name+".npz")) as data:
        ids, truth, x = data["ids"],data["truth"],data["dft"]
        groups=json.loads(str(data["groups"]))
    family=[d for d in TARGETS if d["family"]==target["family"]]
    cols=sorted(set.intersection(*(set(d["feature_names"]) for d in family)))
    sources=[subset(target,family,split=="substrate_holdout") for split in FOLDS]
    assert all(s and target not in s for s in sources)
    priors=np.array([train_priors(target,s,cols) for s in sources])
    prior_stats=np.array([[spearmanr(row,truth).statistic if row.std()>1e-10 else np.nan
                           for row in fold] for fold in priors])
    kernels=covariance_matrices(x,groups)
    baseline=old_batches(target)
    order=np.argsort(ids)
    shape=(len(SEEDS),len(INITS),len(KERNELS),len(SCENARIOS),len(FOLDS),len(POLICIES),WEEKS)
    trajectories=np.empty((*shape,BATCH),dtype=np.int16)
    metrics=np.empty((*shape,len(METRICS)))
    for si,seed in enumerate(SEEDS):
        z=independent_label_noise(name,seed,ids)
        for ii in range(len(INITS)):
            for ki,k in enumerate(kernels.values()):
                for ci in range(len(SCENARIOS)):
                    expected=baseline[si,ii,ki,ci]
                    start=expected[0]
                    for fi,fold in enumerate(priors):
                        for pi,prior in enumerate(fold):
                            key=(si,ii,ki,ci,fi,pi)
                            if pi==0 and fi>0:
                                previous=(si,ii,ki,ci,0,0)
                                trajectories[key],metrics[key]=trajectories[previous],metrics[previous]
                                continue
                            # Feedback is occurrence-dependent. During the pulse only the
                            # second batch gets noisy labels, never all labels of a candidate.
                            out,rows=replay(k,truth,z,ci,start,expected if pi==0 else None,prior,order)
                            trajectories[key],metrics[key]=out,rows
    manifest=dict(task=name,family=target["family"],feature_count=len(cols),
                  sources={fold:[d["task"] for d in s] for fold,s in zip(FOLDS,sources)})
    path=BASE/"raw"/f"{name}.npz"
    tmp=path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,picks=trajectories,scores=metrics,priors=priors,prior_spearman=prior_stats,
                        manifest=json.dumps(manifest))
    tmp.replace(path)
    return name

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=10)
    parser.add_argument("--task",action="append")
    args=parser.parse_args()
    (BASE/"raw").mkdir(exist_ok=True)
    tasks=[t for t in TARGETS if not (BASE/"raw"/f"{t['task']}.npz").exists() and
           (not args.task or t["task"] in args.task)]
    with ProcessPoolExecutor(args.workers) as pool:
        futures=[pool.submit(work,t) for t in tasks]
        for i,result in enumerate(as_completed(futures),1):
            print(f"{i}/{len(futures)} {result.result()}",flush=True)
