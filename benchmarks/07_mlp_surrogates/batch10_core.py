from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import platform

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.spatial.distance import cdist
from scipy.special import ndtr
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

BATCH, WEEKS = 10, 7
SEED_START, N_SEEDS = 6200, 10
SCALE, OBS_SD, LENGTH = 25.0, 4.0, 0.5
SCENARIOS = {
    "clean": ("clean", 0),
    "pulse_5": ("pulse", 5), "pulse_10": ("pulse", 10), "pulse_20": ("pulse", 20),
    "persistent_5": ("persistent", 5), "persistent_10": ("persistent", 10),
    "persistent_20": ("persistent", 20),
    "one_low": ("one", -35), "one_high": ("one", 35), "batch_low": ("batch", -15),
}
RECOVERY_SCENARIOS = ("one_low", "batch_low")
RECOVERY_POLICIES = ("exclude_flagged", "downweight_flagged", "delay_one_week")
MODELS = ("ordinary", "role_mix", "random")
INITS = ("random", "kmeans")
FIELDS = ("task", "family", "split", "initialization", "seed", "model", "scenario", "policy",
          "week", "n", "best_reference", "gap_pp", "identified_gap_pp", "normalized_gap",
          "hit_1pp", "hit_2pp", "hit_5pp", "batch_ids", "observed_yields")
DIAG_FIELDS = ("task", "family", "split", "initialization", "seed", "model", "scenario",
               "batch_overlap_count", "winner_mu_percentile", "winner_sd_percentile",
               "full_vs_mu_top10", "full_vs_sd_top10", "clean_vs_mean_change_top10",
               "clean_vs_incumbent_change_top10", "clean_vs_joint_change_top10",
               "incumbent_shift_pp", "posterior_sd_max_change_pp")


def initial_batch(name, ids, features, mode, seed):
    # Same seed derivation and representative cluster member as frozen Batch10.
    actual_seed = int(hashlib.sha256(f"init/{name}/{seed}".encode()).hexdigest()[:8], 16)
    if mode == "random":
        return np.random.default_rng(actual_seed).permutation(len(ids))[:BATCH]
    clusters = KMeans(n_clusters=BATCH, init="k-means++", n_init=10, max_iter=300,
                      algorithm="lloyd", random_state=actual_seed).fit(features)
    selected = []
    for cluster, center in enumerate(clusters.cluster_centers_):
        members = np.flatnonzero(clusters.labels_ == cluster)
        selected.append(min(members, key=lambda i: (float(np.sum((features[i] - center)**2)), ids[i])))
    return np.asarray(sorted(selected, key=lambda i: ids[i]))


def matern(distance):
    r = np.sqrt(5.0) * distance / LENGTH
    return (1.0 + r + r*r/3.0) * np.exp(-r)


def covariance_matrices(dft, groups):
    ordinary = matern(cdist(dft, dft) / np.sqrt(dft.shape[1]))
    additive = np.zeros_like(ordinary)
    interaction = np.ones_like(ordinary)
    for group in groups:
        features = dft[:, group]
        part = matern(cdist(features, features) / np.sqrt(features.shape[1]))
        additive += part
        interaction *= part
    return {"ordinary": SCALE**2 * ordinary,
            "role_mix": SCALE**2 * (0.5 * additive / len(groups) + 0.5 * interaction)}


def observed_feedback(truth, ids, week, scenario, z, outlier):
    kind, size = SCENARIOS[scenario]
    feedback = truth[ids].copy()
    if week == 1:
        return feedback
    if kind == "persistent" or (kind == "pulse" and week == 2):
        feedback += size * z[ids]
    if week == 2 and kind == "one":
        feedback[outlier] += size
    if week == 2 and kind == "batch":
        feedback += size
    return feedback


def training_inputs(visited, labels, week, scenario, policy, outlier):
    retained = np.ones(len(visited), dtype=bool)
    flags = np.zeros(len(visited), dtype=bool)
    if scenario == "one_low":
        flags[BATCH + outlier] = True
    elif scenario == "batch_low":
        flags[BATCH:2*BATCH] = True
    if policy == "delay_one_week" and week == 3:
        retained[BATCH:2*BATCH] = False
    if policy == "exclude_flagged":
        retained &= ~flags
    flagged = flags[retained] if policy == "downweight_flagged" else np.zeros(retained.sum(), dtype=bool)
    return visited[retained], labels[retained], flagged


def posterior(kernel, points, labels, prior, flags, scenario):
    train = kernel[np.ix_(points, points)].copy()
    train[np.diag_indices_from(train)] += OBS_SD**2
    high_error = np.flatnonzero(flags)
    if len(high_error) == 1:
        train[high_error[0], high_error[0]] += 25.0**2
    elif len(high_error):
        assert scenario == "batch_low"
        train[np.ix_(high_error, high_error)] += 20.0**2
    factor = cholesky(train, lower=True, check_finite=False)
    projection = solve_triangular(factor, kernel[points, :], lower=True, check_finite=False)
    scaled = solve_triangular(factor, labels - prior, lower=True, check_finite=False)
    mean = prior + projection.T @ scaled
    variance = np.maximum(SCALE**2 - np.einsum("ij,ij->j", projection, projection), 0.0)
    return mean, variance, projection


def expected_improvement(mean, deviation, incumbent):
    deviation = np.maximum(deviation, 1e-8)
    advantage = mean - incumbent
    z = advantage / deviation
    return advantage * ndtr(z) + deviation * np.exp(-0.5*z*z)/np.sqrt(2.0*np.pi)


def suggest(kernel, mean, variance, projection, incumbent, blocked, tie_order, batch_size=BATCH):
    # With fixed hyperparameters, conditioning on each Kriging Believer mean
    # leaves the remaining means unchanged and applies a covariance downdate.
    variance = variance.copy()
    blocked = blocked.copy()
    picks, updates = [], []
    for step in range(batch_size):
        scores = expected_improvement(mean, np.sqrt(np.maximum(variance, 0.0)), incumbent)
        scores[blocked] = -np.inf
        chosen = tie_order[np.argmax(scores[tie_order])]
        blocked[chosen] = True
        picks.append(chosen)
        if step + 1 == batch_size:
            break
        update = kernel[chosen, :] - projection[:, chosen] @ projection
        for previous in updates:
            update -= previous[chosen] * previous
        update /= np.sqrt(max(variance[chosen], 0.0) + OBS_SD**2)
        updates.append(update)
        variance -= update*update
    return np.asarray(picks)


def top_set(scores, eligible):
    return set(eligible[np.argsort(-scores[eligible], kind="stable")[:BATCH]].tolist())


def summarize_decision(base, noisy, batch, base_batch, blocked, tie_order):
    mean0, sd0, threshold0 = base
    mean, sd, threshold = noisy
    order = tie_order[~blocked[tie_order]]
    top = lambda mu, std, ystar: top_set(expected_improvement(mu, std, ystar), order)
    baseline = top(mean0, sd0, threshold0)
    full = top(mean, sd, threshold)
    chosen = batch[0]
    percentile = lambda values: 100.0 * (np.count_nonzero(values[order] < values[chosen]) +
                                        0.5*np.count_nonzero(values[order] == values[chosen])) / len(order)
    return (len(set(batch)&set(base_batch)), percentile(mean), percentile(sd),
            len(full & top(mean, np.median(sd[order]), threshold)),
            len(full & top(np.median(mean[order]), sd, threshold)),
            len(baseline & top(mean, sd0, threshold0)),
            len(baseline & top(mean0, sd0, threshold)),
            len(baseline & full), threshold-threshold0, np.max(np.abs(sd-sd0)))


def trajectory(kernel, mode, task_ids, truth, start, first, scenario, policy, z, outlier,
               seed, tie_order, prefix):
    observed = np.array([], dtype=int)
    labels = np.array([], dtype=float)
    blocked = np.zeros(len(truth), dtype=bool)
    goal, span = truth.max(), np.ptp(truth)
    prior = truth[start].mean()
    rows = []
    week3 = None
    for week in range(1, WEEKS+1):
        if week <= 2:
            batch = start if week == 1 else first
        elif mode == "random":
            batch = np.random.default_rng(seed+1009*(week-1)).choice(np.flatnonzero(~blocked), BATCH,
                                                                     replace=False)
        else:
            train, values, flags = training_inputs(observed, labels, week, scenario, policy, outlier)
            mean, variance, projection = posterior(kernel, train, values, prior, flags, scenario)
            threshold = max(values)
            batch = suggest(kernel, mean, variance, projection, threshold, blocked, tie_order)
            if week == 3 and policy == "keep":
                week3 = ((mean, np.sqrt(variance), threshold), batch, blocked.copy())
        if len(batch) != BATCH or len(set(batch)) != BATCH or blocked[batch].any():
            raise ValueError("Repeated or incomplete experiment batch")
        feedback = observed_feedback(truth, batch, week, scenario, z, outlier)
        blocked[batch] = True
        observed = np.r_[observed, batch]
        labels = np.r_[labels, feedback]
        best = truth[observed].max()
        gap = goal-best
        qualified = (gap <= 1, gap <= 2, gap <= 5)
        reported = goal-truth[observed[np.argmax(labels)]]
        rows.append((*prefix, mode, scenario, policy, week, len(observed), best, gap, reported,
                     gap/span, *map(int, qualified), "|".join(task_ids[batch]),
                     "|".join(format(value, ".12g") for value in feedback)))
    return rows, week3


def run_task(job):
    source, out, seeds = job
    with threadpool_limits(limits=1):
        with np.load(source, allow_pickle=False) as task:
            name, family = source.stem, str(task["family"])
            ids, truth, dft, features = (task[key] for key in ("ids", "truth", "dft", "initialization"))
            groups = json.loads(str(task["groups"]))
        meta = json.loads((source.parent/"catalog.json").read_text(encoding="utf-8"))
        split = next(row["split"] for row in meta if row["task"] == name)
        if not np.isfinite(truth).all() or np.ptp(truth) <= 0:
            raise ValueError(f"Invalid reference yields for {name}")
        kernels = covariance_matrices(dft, groups)
        order = np.argsort(ids)
        lines, diagnostics = 0, 0
        with (out/f"{name}.csv").open("w", newline="", encoding="utf-8") as lfile, \
                (out/f"{name}.diag.csv").open("w", newline="", encoding="utf-8") as dfile:
            log, diag = csv.writer(lfile), csv.writer(dfile)
            log.writerow(FIELDS)
            diag.writerow(DIAG_FIELDS)
            for seed in seeds:
                z=np.empty(len(ids))
                for i, experiment in enumerate(ids):
                    noise_seed = int(hashlib.sha256(f"{name}/{seed}/{experiment}".encode()).hexdigest()[:16], 16)
                    z[i] = np.random.default_rng(noise_seed).standard_normal()
                outlier = int(np.random.default_rng(seed+15001).integers(BATCH))
                for initialization in INITS:
                    start=initial_batch(name, ids, features, initialization, seed)
                    prefix=(name, family, split, initialization, seed)
                    ineligible = np.zeros(len(ids), dtype=bool)
                    ineligible[start] = True
                    for model in MODELS:
                        kernel = kernels.get(model)
                        if model == "random":
                            first=np.random.default_rng(seed+1009).choice(np.flatnonzero(~ineligible),
                                                                           BATCH, replace=False)
                        else:
                            y0=truth[start]
                            mu,v,p=posterior(kernel,start,y0,y0.mean(),np.zeros(BATCH,bool),"clean")
                            first=suggest(kernel,mu,v,p,y0.max(),ineligible,order)
                        for scenario in SCENARIOS:
                            policies = ("keep", *RECOVERY_POLICIES) if scenario in RECOVERY_SCENARIOS \
                                and model != "random" else ("keep",)
                            for policy in policies:
                                rows, results = trajectory(kernel, model, ids, truth, start, first,
                                                           scenario, policy, z, outlier, seed, order, prefix)
                                log.writerows(rows)
                                lines += len(rows)
                                if results is None:
                                    continue
                                state, selected, blocked = results
                                if scenario == "clean":
                                    baseline, baseline_batch = state, selected
                                stats = summarize_decision(baseline, state, selected, baseline_batch,
                                                           blocked, order)
                                diag.writerow((*prefix, model, scenario, *stats))
                                diagnostics += 1
        return name, lines, diagnostics


def main():
    parser=argparse.ArgumentParser(description="Paired finite-pool SMBO noise benchmark")
    parser.add_argument("--tasks", type=Path, default=Path("tasks"))
    parser.add_argument("--out", type=Path, default=Path("raw"))
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--seeds", type=int, default=N_SEEDS)
    parser.add_argument("--limit", type=int)
    args=parser.parse_args()
    data=sorted(args.tasks.glob("*.npz"))[:args.limit]
    if not data or min(args.seeds,args.workers)<1:
        raise ValueError("Require valid tasks, worker count, and seed count")
    args.out.mkdir(parents=True, exist_ok=False)
    seeds=range(SEED_START,SEED_START+args.seeds)
    plan={"tasks":[p.stem for p in data], "seeds":list(seeds), "batch":BATCH, "weeks":WEEKS,
          "initializations":INITS, "models":MODELS, "scenarios":SCENARIOS, "policies":RECOVERY_POLICIES,
          "principal_acquisition":"Analytic EI + Kriging Believer",
          "reference_truth":"Original lookup-table yields used only after batch selection",
          "incumbent":"Max usable observed yield", "amplitude":SCALE, "observation_sd":OBS_SD,
          "lengthscale_on_rms_descriptors":LENGTH, "role_mix_interaction_weight":0.5,
          "runner_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
          "catalog_sha256":hashlib.sha256((args.tasks/"catalog.json").read_bytes()).hexdigest(),
          "python":platform.python_version(), "numpy":np.__version__}
    (args.out/"plan.json").write_text(json.dumps(plan,indent=2),encoding="utf-8")
    jobs=[(p,args.out,seeds) for p in data]
    if args.workers == 1:
        for job in jobs:
            print(*run_task(job),flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for result in pool.map(run_task,jobs):
                print(*result,flush=True)

if __name__=="__main__":
    main()

