"""Compute paired next-batch, horizon, and final-report metrics against the keep policy."""
import argparse
import io
import json
import time
from zipfile import ZipFile

from run_compensation import (BASE, RAW, SOURCE, POLICIES, CASES, SIGMAS, SEEDS, GPS, METHODS,
                              INITS, STARTS_PER_FILE)
from run_week_matrix import independent_label_noise
from storage import get_picks
from run_hybrid import HYBRID
import numpy as np
import pandas as pd

N_WEEKS, BATCH = 7, 10
PULSE_WEEKS = np.tile(np.arange(N_WEEKS), len(SIGMAS))
NOISE = np.repeat(SIGMAS, N_WEEKS)
MASK = np.arange(N_WEEKS)[None,:] != PULSE_WEEKS[:,None]
FULL_MASK = np.repeat(MASK, BATCH, axis=1)
METRICS = ["next_batch_gap", "through_next_gap", "week4_gap", "week7_gap",
           "week7_hit1", "report_raw_gap", "report_gp_gap", "next_overlap_keep",
           "next_overlap_clean", "week7_win_vs_keep", "week7_loss_vs_keep"]
REPORT_METRICS = ["keep_raw", "keep_gp", "discard_raw_at_end", "discard_gp_at_end", "freeze_before_gp"]
REPORT = BASE/"report"
ARMS = POLICIES+["keep_once"]

def load_file(path, wait):
    if wait:
        for attempt in range(600):
            if path.exists():
                break
            time.sleep(1)
    return np.load(path)

def simulate_score(task, start, archive, wait):
    filename = f"{task}_{SEEDS[start]}.npz"
    with np.load(BASE/"tasks"/f"{task}.npz") as data:
        truth, ids = data["truth"], data["ids"]
    with np.load(io.BytesIO(archive.read("raw/"+filename))) as data:
        all_keep = get_picks(data)
        keep, clean = all_keep[...,1:,:,:], all_keep[...,0,:,:]
        keep_final = data["posterior_choice"][...,1:]
    with load_file(RAW/filename, wait) as data:
        batches = data["batches"]
        exclude = batches[data["exclude_index"]][...,PULSE_WEEKS,:,:]
        defer = batches[data["defer_index"]]
        final = np.stack([keep_final, data["exclude_final"][...,PULSE_WEEKS], data["defer_final"]], axis=-1)
        final_revised = data["keep_then_exclude"]
        frozen = data["before"][...,PULSE_WEEKS]
        reused = int(data["reused"])
    with load_file(HYBRID/filename,wait) as data:
        hybrid = get_picks(data)
        final = np.concatenate([final,data["final"][...,None]],axis=-1)
    paths = np.stack([keep, exclude, defer, hybrid], axis=-3)
    flat = paths.reshape(*paths.shape[:-2], N_WEEKS*BATCH)
    assert flat.min() >= 0 and flat.max() < len(truth)
    assert (np.diff(np.sort(flat,axis=-1),axis=-1)>0).all()
    assert (flat==final[...,None]).any(axis=-1).all()
    for i,w in enumerate(PULSE_WEEKS):
        assert np.array_equal(keep[...,i,:w+1,:], clean[...,:w+1,:])
        assert (paths[...,i,:,:w+1,:]==keep[...,i,None,:w+1,:]).all()
        through = min(w+2, N_WEEKS)
        assert np.array_equal(defer[...,i,:through,:],exclude[...,i,:through,:])
        assert np.array_equal(hybrid[...,i,:through,:],keep[...,i,:through,:])
    assert np.array_equal(keep[...,6::7,:,:],exclude[...,6::7,:,:])
    assert np.array_equal(keep[...,6::7,:,:],defer[...,6::7,:,:])
    assert np.array_equal(keep[...,6::7,:,:],hybrid[...,6::7,:,:])
    assert np.array_equal(final_revised[...,6::7],frozen[...,6::7])
    assert np.array_equal(final[...,6::7,1],frozen[...,6::7])
    scores = truth[flat]
    best = truth.max()
    week_best = truth[paths].max(axis=-1)
    week_gap = best - np.maximum.accumulate(week_best, axis=-1)
    result = np.full((*flat.shape[:-1],len(METRICS)), np.nan)
    terminal = np.full((*keep_final.shape,len(REPORT_METRICS)), np.nan)
    result[...,2] = week_gap[...,3]
    result[...,3] = week_gap[...,6]
    result[...,4] = (week_gap[...,6]<=1).astype(float)
    result[...,6] = best-truth[final]
    result[...,9] = (result[...,3]<result[...,:1,3]-1e-10)
    result[...,10] = (result[...,3]>result[...,:1,3]+1e-10)
    valid = FULL_MASK[:,None,:].copy()
    scales = np.repeat(np.where(MASK, 0, NOISE[:,None]), BATCH, axis=1)
    for si,seed in enumerate(SEEDS[start:start+STARTS_PER_FILE]):
        z = independent_label_noise(task, seed, ids)
        obs = scores[si] + scales[:,None,:]*z[flat[si]]
        for arm in (1,3):
            obs[...,arm,:] = np.where(valid[:,0,:], scores[si,...,arm,:], -np.inf)
        raw_index = obs.argmax(axis=-1)
        raw_choice = np.take_along_axis(scores[si],raw_index[...,None],axis=-1)[...,0]
        result[si,...,5] = best-raw_choice
        terminal[si,...,0] = result[si,...,0,5]
        terminal[si,...,1] = result[si,...,0,6]
        revised_index = np.where(valid[:,0,:], scores[si,...,0,:], -np.inf).argmax(axis=-1)
        revised_raw = np.take_along_axis(scores[si,...,0,:],revised_index[...,None],axis=-1)[...,0]
        terminal[si,...,2] = best-revised_raw
        terminal[si,...,3] = best-truth[final_revised[si]]
        terminal[si,...,4] = np.where(frozen[si]>=0,best-truth[frozen[si]],np.nan)
    for i,w in enumerate(PULSE_WEEKS):
        if w == N_WEEKS-1:
            continue
        result[...,i,:,0] = best-week_best[...,i,:,w+1]
        result[...,i,:,1] = week_gap[...,i,:,w+1]
        batch = paths[...,i,:,w+1,:]
        keep_batch = keep[...,i,None,w+1,:]
        clean_batch = clean[...,None,w+1,:]
        result[...,i,:,7] = (batch[...,None]==keep_batch[...,None,:]).any(axis=-1).sum(axis=-1)
        result[...,i,:,8] = (batch[...,None]==clean_batch[...,None,:]).any(axis=-1).sum(axis=-1)
    return result, terminal, reused

def summarize(data, names, arms, include_algorithm, reference):
    axes = [INITS,GPS,METHODS,CASES[1:],arms] if include_algorithm else [CASES[1:],arms]
    keys = ["init","gp","acq","case","strategy"] if include_algorithm else ["case","strategy"]
    result = pd.MultiIndex.from_product(axes, names=keys).to_frame(index=False)
    sigmas = dict(zip(CASES[1:],NOISE))
    weeks = dict(zip(CASES[1:],PULSE_WEEKS+1))
    result["sigma"] = result.case.map(sigmas)
    result["flagged_week"] = result.case.map(weeks)
    # The final-report analysis compares rules on exactly the same keep trajectories.
    reference_indices = np.array(reference)
    delta = data - data[...,reference_indices,:]
    for j,metric in enumerate(names):
        values = data[...,j].reshape(len(SEEDS),-1)
        diff = delta[...,j].reshape(len(SEEDS),-1)
        result[metric] = values.mean(axis=0)
        result[metric+"_delta"] = diff.mean(axis=0)
        lo, hi = np.quantile(BOOT@diff,[.025,.975],axis=0)
        result[metric+"_delta_lo"] = lo
        result[metric+"_delta_hi"] = hi
    return result

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait",action="store_true",help="Wait for the running replay to write each chunk.")
    settings = parser.parse_args()
    catalog = json.loads((BASE/"tasks"/"catalog.json").read_text())
    # Keep each seed paired across all tasks, reporting rules and algorithm choices.
    families = sorted({task["family"] for task in catalog})
    parts = {family:[] for family in families}
    reused = 0
    REPORT.mkdir(exist_ok=True)
    with ZipFile(SOURCE) as archive:
        for task in catalog:
            scores, choices = [], []
            for start in range(0,len(SEEDS),STARTS_PER_FILE):
                score, choice, unchanged = simulate_score(task["task"],start,archive,settings.wait)
                scores.append(score)
                choices.append(choice)
                reused += unchanged
            pair = np.concatenate(scores), np.concatenate(choices)
            parts[task["family"]].append(pair)
        old = pd.read_csv(archive.open("report/by_algorithm.csv"))
    by_family = {f:tuple(np.mean(x,axis=0) for x in zip(*parts[f])) for f in families}
    metrics, choices = (np.mean(x,axis=0) for x in zip(*by_family.values()))
    full = summarize(metrics,METRICS,ARMS,True,[0,0,0,0])
    pooled = summarize(metrics.mean(axis=(1,2,3)),METRICS,ARMS,False,[0,0,0,0])
    # compare all GP rules with keep_gp and raw rules with keep_raw
    reports = summarize(choices[...,None],["gap"],REPORT_METRICS,True,[0,1,0,1,1])
    pooled_reports = summarize(choices.mean(axis=(1,2,3))[...,None],["gap"],REPORT_METRICS,False,[0,1,0,1,1])
    overlap = full[full.strategy=="keep"].merge(old,on=["init","gp","acq","case"],suffixes=("","_old"))
    assert len(overlap)==12*70
    for col, previous in [("week4_gap","best_w4"),("week7_gap","best_w7"),("report_raw_gap","observed"),("report_gp_gap","posterior")]:
        np.testing.assert_allclose(overlap[col],overlap[previous],atol=1e-6,rtol=0)
    for filename, frame in [("by_algorithm.csv",full),("overall.csv",pooled),
                            ("final_reporting_by_algorithm.csv",reports),("final_reporting.csv",pooled_reports)]:
        frame.to_csv(REPORT/filename,float_format="%.8g",index=False)
    # A direct comparison of permanent exclusion with one-batch delay.
    direct = summarize(metrics[..., [2,1], :].mean(axis=(1,2,3)), METRICS, ["defer","exclude"],False,[0,0])
    direct[direct.strategy=="exclude"].to_csv(REPORT/"exclude_vs_defer.csv",index=False,float_format="%.8g")
    use_after = summarize(metrics[..., [1,3], :].mean(axis=(1,2,3)),METRICS,["exclude","keep_once"],False,[0,0])
    use_after[use_after.strategy=="keep_once"].to_csv(REPORT/"after_vs_before_given_exclusion.csv",index=False,float_format="%.8g")
    family_tables = []
    for family,(blocks,_) in by_family.items():
        table = summarize(blocks.mean(axis=(1,2,3)),METRICS,ARMS,False,[0,0,0,0])
        table.insert(0,"family",family)
        family_tables.append(table)
    pd.concat(family_tables).to_csv(REPORT/"by_family.csv",index=False,float_format="%.8g")
    np.savez_compressed(REPORT/"paired_seed_scores.npz",metrics=metrics,reporting=choices,
                        metric_names=METRICS,report_names=REPORT_METRICS,policy_names=ARMS,
                        cases=CASES[1:],seeds=SEEDS,initializations=INITS,gps=GPS,acquisitions=METHODS)
    audit=dict(tasks=len(catalog), algorithms=len(INITS)*len(GPS)*len(METHODS), seeds=len(SEEDS),
               pulse_scenarios=len(CASES)-1, policies=len(ARMS), reused_delays=reused,
               matched_original_summary_rows=len(overlap), unique_picks=True, common_prefix=True,
               same_exclude_defer_immediate_batch=True, week7_all_trajectories_identical=True,
               same_keep_hybrid_immediate_batch=True,
               bootstrap_repeats=len(BOOT))
    (REPORT/"audit.json").write_text(json.dumps(audit,indent=2))
    print(json.dumps(audit))

BOOT = np.random.default_rng(20261129).multinomial(len(SEEDS), np.full(len(SEEDS),1/len(SEEDS)),size=5000)/len(SEEDS)
if __name__ == "__main__":
    main()
