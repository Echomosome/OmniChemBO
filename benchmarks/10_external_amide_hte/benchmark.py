"""Paired BO replays on independently collected amide coupling HTE."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import itertools
import json
from pathlib import Path

from batch10_core import BATCH, WEEKS, SCALE, initial_batch, matern, suggest
from run_week_matrix import independent_label_noise, posterior

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from scipy.linalg import solve_triangular
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
DATA = HERE / "data" / "all_HTE_with_condition.csv"
BLOB = "778db5176ed6a1b3b11cbb80da4eacbd40ea74c5"
AMINE, ACID, PRODUCT = "sub_1_smiles", "sub_2_smiles", "product_smiles"
ROLES = ["Activation_ID", "Additive_ID", "Base_ID"]
CONDITION = "condition"
SEEDS = tuple(range(6200, 6232))
MLP_SEEDS = (23, 101, 211)
INITIALIZATIONS = ("random", "kmeans")
SCENARIOS = ("clean", "week2_sd20")
POLICIES = ("constant", "half_mlp", "full_mlp", "fit_first10")
WIDTH = 3


def bucket(molecules, role):
    ordered = sorted(molecules, key=lambda s: hashlib.sha256(f"{role}/{s}".encode()).digest())
    return {s: i % WIDTH for i, s in enumerate(ordered)}


def read_data():
    content = DATA.read_bytes()
    blob = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
    if blob != BLOB:
        raise ValueError(f"Unexpected source blob {blob}")
    raw = pd.read_csv(DATA, usecols=[AMINE, ACID, PRODUCT, *ROLES, "yield"])
    for col in (AMINE, ACID, PRODUCT):
        raw[col] = raw[col].map({s: Chem.CanonSmiles(s) for s in raw[col].unique()})
    assert raw["yield"].between(0, 1).all()
    assert len(raw[[AMINE, ACID, PRODUCT]].drop_duplicates()) == len(raw[[AMINE, ACID]].drop_duplicates())
    assert len(raw[[AMINE, ACID, PRODUCT]].drop_duplicates()) == raw[PRODUCT].nunique()
    raw[CONDITION] = raw[ROLES].agg("/".join, axis=1)
    raw["yield_pp"] = 100 * raw["yield"]
    means = raw.groupby([AMINE, ACID, PRODUCT, CONDITION], as_index=False).agg(
        yield_pp=("yield_pp", "mean"), measurement_count=("yield_pp", "size")
    )
    pairs = means.groupby([AMINE, ACID], sort=True).size().rename("n_conditions").reset_index()
    pairs.insert(0, "task", [f"amide_{i:03d}" for i in range(len(pairs))])
    pairs["amine_bucket"] = pairs[AMINE].map(bucket(pairs[AMINE].unique(), AMINE))
    pairs["acid_bucket"] = pairs[ACID].map(bucket(pairs[ACID].unique(), ACID))
    pairs["eligible"] = pairs["n_conditions"] >= BATCH * WEEKS
    return means.merge(pairs, on=[AMINE, ACID], validate="many_to_one"), pairs


def design_matrix(rows):
    featurizer = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=256)
    features = []
    for col in (AMINE, ACID):
        lookup = {s: featurizer.GetFingerprintAsNumPy(Chem.MolFromSmiles(s))
                  for s in rows[col].unique()}
        features.append(np.stack([lookup[s] for s in rows[col]]))
    condition_ids = pd.Series(rows[CONDITION].unique()).sort_values()
    roles = condition_ids.str.split("/", expand=True).set_axis(condition_ids, axis=0)
    condition_features = pd.get_dummies(roles, columns=list(roles.columns), dtype=np.float64)
    features.append(condition_features.loc[rows[CONDITION]].to_numpy())
    return np.ascontiguousarray(np.column_stack(features)), condition_features


def fit_fold(data, x, i, j):
    target_mask = (data["amine_bucket"] == i) & (data["acid_bucket"] == j)
    source_mask = (data["amine_bucket"] != i) & (data["acid_bucket"] != j)
    source = data.loc[source_mask]
    target = data.loc[target_mask & data["eligible"]].copy()
    assert set(source[AMINE]).isdisjoint(target[AMINE])
    assert set(source[ACID]).isdisjoint(target[ACID])
    assert set(source[PRODUCT]).isdisjoint(target[PRODUCT])
    train_x = x[source_mask]
    scaler = StandardScaler().fit(train_x)
    train_x = scaler.transform(train_x)
    target_x = scaler.transform(x[target.index])
    # A condition role unseen in this source fold has no learned coefficient.
    condition_columns = slice(2 * 256, None)
    novel = (scaler.var_[condition_columns] == 0) & (scaler.mean_[condition_columns] == 0)
    target_x[:, condition_columns][:, novel] = 0
    train_y = source["yield_pp"].to_numpy()
    center, scale = train_y.mean(), max(train_y.std(), 1.0)
    predictions, iterations = [], []
    for seed in MLP_SEEDS:
        model = MLPRegressor(hidden_layer_sizes=(32, 16), activation="relu", solver="adam",
                             alpha=0.03, batch_size=128, learning_rate_init=0.002,
                             max_iter=220, tol=0.0001, n_iter_no_change=18, random_state=seed)
        model.fit(train_x, (train_y - center) / scale)
        predictions.append(model.predict(target_x) * scale + center)
        iterations.append(model.n_iter_)
    target["prior"] = np.mean(predictions, axis=0)
    stats = dict(fold=[i, j], source_conditions=len(source), source_pairs=source["task"].nunique(),
                 target_pairs=target["task"].nunique(), iterations=iterations,
                 unseen_condition_combinations=sorted(set(target[CONDITION]) - set(source[CONDITION])),
                 source_amines=sorted(source[AMINE].unique()),
                 source_acids=sorted(source[ACID].unique()))
    return target, stats


def fit_weight(chol, profile, observed):
    """MAP after whitening and removing a free intercept, as in the EDBO replay."""
    vectors = np.column_stack((np.ones(len(observed)), profile, observed))
    intercept, signal, labels = solve_triangular(chol, vectors, lower=True, check_finite=False).T
    signal -= intercept * (intercept @ signal) / (intercept @ intercept)
    labels -= intercept * (intercept @ labels) / (intercept @ intercept)
    return np.clip((signal @ labels + 2.0) / (signal @ signal + 4.0), 0.0, 1.0)


def replay(kernel, truth, noise, dirty, start, profile, policy):
    labels = truth.copy()
    center = truth[start].mean()
    profile = profile - profile[start].mean()
    mask = np.zeros(len(truth), dtype=bool)
    mask[start] = True
    picks = [start]
    gap = [truth.max() - truth[start].max()]
    alpha = {"constant": 0.0, "half_mlp": 0.5, "full_mlp": 1.0, "fit_first10": None}[policy]
    order = np.arange(len(truth))
    for week in range(1, WEEKS):
        visited = np.concatenate(picks)
        current = labels[visited]
        mean, var, projection, chol = posterior(kernel, visited, current, center)
        if alpha is None:
            alpha = fit_weight(chol, profile[visited], current)
        if alpha:
            scaled = solve_triangular(chol, profile[visited], lower=True, check_finite=False)
            mean += alpha * (profile - scaled @ projection)
        picked = suggest(kernel, mean, var, projection, current.max(), mask, order)
        mask[picked] = True
        if dirty and week == 1:
            labels[picked] += 20.0 * noise[picked]
        picks.append(picked)
        gap.append(truth.max() - truth[mask].max())
    return np.array(picks), np.array(gap), alpha


def run_task(task, rows, design):
    rows = rows.sort_values(CONDITION)
    ids = rows[CONDITION].to_numpy(dtype=str)
    x = design.loc[ids].to_numpy()
    truth = rows["yield_pp"].to_numpy()
    prior = rows["prior"].to_numpy()
    kernel = SCALE**2 * matern(cdist(x, x) / np.sqrt(len(ROLES)))
    shape = (len(SEEDS), len(INITIALIZATIONS), len(SCENARIOS), len(POLICIES))
    picks = np.empty((*shape, WEEKS, BATCH), dtype=np.uint8)
    gap = np.empty((*shape, WEEKS))
    alpha = np.empty(shape)
    for si, seed in enumerate(SEEDS):
        noise = independent_label_noise(task, seed, ids)
        for ii, initialization in enumerate(INITIALIZATIONS):
            start = initial_batch(task, ids, x, initialization, seed)
            for mi, policy in enumerate(POLICIES):
                for ci in range(len(SCENARIOS)):
                    key = (si, ii, ci, mi)
                    picks[key], gap[key], alpha[key] = replay(
                        kernel, truth, noise, ci == 1, start, prior, policy
                    )
    assert np.array_equal(picks[:, :, 0, :, :2], picks[:, :, 1, :, :2])
    assert (picks[..., 0, :] == picks[:, :, :1, :1, 0, :]).all()
    assert (np.diff(np.sort(picks.reshape(*shape, WEEKS * BATCH)), axis=-1) > 0).all()
    assert (np.diff(gap, axis=-1) <= 0).all()
    assert np.array_equal(alpha[:, :, 0], alpha[:, :, 1])
    temporary = RAW / f"{task}.tmp.npz"
    np.savez_compressed(temporary, picks=picks, gap=gap, alpha=alpha, ids=ids,
                        truth=truth, prior=prior, measurement_count=rows["measurement_count"].to_numpy(),
                        zero_shot=spearmanr(truth, prior).statistic)
    temporary.replace(RAW / f"{task}.npz")


def run_fold(i, j):
    rows, _ = read_data()
    x, design = design_matrix(rows)
    fold_file = RAW / f"fold_{i}_{j}.csv"
    audit_file = RAW / f"fold_{i}_{j}.json"
    if fold_file.exists() and audit_file.exists():
        target = pd.read_csv(fold_file, float_precision="round_trip")
        stats = json.loads(audit_file.read_text())
    else:
        target, stats = fit_fold(rows, x, i, j)
        target.to_csv(fold_file, index=False)
        audit_file.write_text(json.dumps(stats, indent=2))
    print(f"Fold {i},{j}: trained, {stats['source_conditions']} rows, "
          f"{stats['target_pairs']} target pairs, MLP iterations {stats['iterations']}", flush=True)
    tasks = list(target.groupby("task", sort=True))
    for n, (task, part) in enumerate(tasks, 1):
        if not (RAW / f"{task}.npz").exists():
            run_task(task, part, design)
        if n % 10 == 0 or n == len(tasks):
            print(f"Fold {i},{j}: {n}/{len(tasks)} replays complete", flush=True)
    return i, j


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=9)
    parser.add_argument("--fold", nargs=2, type=int, choices=range(WIDTH))
    args = parser.parse_args()
    RAW.mkdir(exist_ok=True)
    data, pairs = read_data()
    pairs = pairs.merge(data[["task", PRODUCT]].drop_duplicates(), on="task", validate="one_to_one")
    pairs.to_csv(RAW / "tasks.csv", index=False)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        folds = [args.fold] if args.fold else itertools.product(range(WIDTH), repeat=2)
        jobs = [pool.submit(run_fold, i, j) for i, j in folds]
        for completed in as_completed(jobs):
            print("Complete", completed.result(), flush=True)
