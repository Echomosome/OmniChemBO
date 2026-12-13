"""Replay delayed and excluded pulse feedback, paired with the archived keep trajectories."""
import argparse
import ctypes
import io
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from zipfile import ZipFile

from run import BASE, CASES, SIGMAS, GPS, METHODS, INITS, SEEDS, LIB, prepare
from batch10_core import BATCH, WEEKS, initial_batch, suggest
from run_week_matrix import independent_label_noise, posterior, qnei_draws
from storage import get_picks
import numpy as np
from scipy.linalg import solve_triangular
from threadpoolctl import threadpool_limits

SOURCE = BASE / "SMBO_Weekly_Noise_Gradient.zip"
if not SOURCE.is_file():
    SOURCE = BASE.parent / "00_Archive" / SOURCE.name
RAW = BASE / "comp_raw"
POLICIES = ["keep", "exclude", "defer"]
STARTS_PER_FILE = 4

def select(kernel, visited, trusted, labels, method, order, draws, chooser):
    mu, variance, projection, chol = posterior(kernel, trusted, labels, labels[:BATCH].mean())
    blocked = np.zeros(len(mu), dtype=np.uint8)
    blocked[visited] = 1
    if method == "ei":
        return suggest(kernel, mu, variance, projection, labels.max(), blocked.astype(bool), order)
    prior, error = draws
    correction = solve_triangular(chol, (prior[:, trusted] + error[:, trusted]).T,
                                  lower=True, check_finite=False)
    paths = np.ascontiguousarray(prior - correction.T @ projection + mu)
    baseline = np.ascontiguousarray(paths[:, trusted].max(axis=1))
    chosen = np.empty(BATCH, dtype=np.int32)
    chooser(paths.ctypes.data, baseline.ctypes.data, blocked.ctypes.data, order.ctypes.data,
            len(paths), len(mu), BATCH, int(method == "qlognei"), chosen.ctypes.data)
    if np.any(chosen < 0):
        raise ValueError("No eligible candidate with a finite acquisition score.")
    return chosen

def recommend(kernel, indices, labels):
    subset = kernel[np.ix_(indices, indices)]
    mu = posterior(subset, np.arange(len(indices)), labels, labels[:BATCH].mean())[0]
    return indices[mu.argmax()]

def follow_branch(base, first, flagged, kernel, truth, method, order, draws, chooser, read_pulse):
    """Use the same first post-pulse batch, then omit or restore the pulse."""
    path = base.copy()
    if flagged + 1 < WEEKS:
        path[flagged + 1] = first
    for week in range(flagged + 2, WEEKS):
        visited = path[:week].ravel()
        if read_pulse is None:
            trusted = np.delete(visited, np.s_[flagged*BATCH:(flagged+1)*BATCH])
            labels = truth[trusted]
        else:
            trusted = visited
            labels = truth[trusted].copy()
            labels[flagged*BATCH:(flagged+1)*BATCH] = read_pulse
        path[week] = select(kernel, visited, trusted, labels, method, order, draws[week+1], chooser)
    return path

def job(task, start):
    chooser = ctypes.CDLL(str(LIB)).choose
    chooser.argtypes = [ctypes.c_void_p]*4 + [ctypes.c_int]*4 + [ctypes.c_void_p]
    chooser.restype = None
    with np.load(BASE/"tasks"/f"{task}.npz") as data:
        ids, truth, features = (data[k] for k in ("ids", "truth", "initialization"))
    order = np.argsort(ids).astype(np.int32)
    seeds = SEEDS[start:start+STARTS_PER_FILE]
    name = f"{task}_{seeds[0]}.npz"
    with ZipFile(SOURCE) as archive, np.load(io.BytesIO(archive.read("raw/"+name))) as data:
        keep = get_picks(data)
        keep_native = data["posterior_choice"]
    drop = np.empty((*keep.shape[:4], WEEKS, WEEKS, BATCH), dtype=np.int16)
    defer = np.empty_like(keep[:, :, :, :, 1:])
    drop_final = np.empty(drop.shape[:-2], dtype=np.int16)
    defer_final = np.empty(defer.shape[:-2], dtype=np.int16)
    keep_revised = np.empty_like(defer_final)
    before = np.full(drop.shape[:-2], -1, dtype=np.int16)
    keep_path_unchanged = 0
    for ii, init in enumerate(INITS):
        for gi, gp in enumerate(GPS):
            cache = BASE/"cache"/(task+"_"+gp)
            kernel = np.load(str(cache)+"_kernel.npy", mmap_mode="r")
            root = np.load(str(cache)+"_root.npy", mmap_mode="r")
            for si, seed in enumerate(seeds):
                z = independent_label_noise(task, seed, ids)
                initial = keep[si, ii, gi, 0, 0, 0]
                eligible = np.setdiff1d(np.arange(len(ids)), initial)
                backup = eligible[initial_batch(task, ids[eligible], features[eligible], init, seed+100000)]
                draws = dict(qnei_draws(task, seed, root))
                for mi, method in enumerate(METHODS):
                    index = (si, ii, gi, mi)
                    clean = keep[index + (0,)]
                    for w in range(WEEKS):
                        old = clean[:w].ravel()
                        trusted_mask = np.repeat(np.arange(WEEKS) != w, BATCH)
                        if w:
                            before[index+(w,)] = recommend(kernel, old, truth[old])
                        if w == WEEKS-1:
                            next_batch = None
                        elif w == 0:
                            next_batch = backup
                        else:
                            next_batch = select(kernel, clean[:w+1].ravel(), old, truth[old],
                                                method, order, draws[w+2], chooser)
                        excluded = follow_branch(clean, next_batch, w, kernel, truth, method,
                                                 order, draws, chooser, read_pulse=None)
                        drop[index+(w,)] = excluded
                        trusted = excluded.ravel()[trusted_mask]
                        drop_final[index+(w,)] = recommend(kernel, trusted, truth[trusted])
                        for sd_i, sd in enumerate(SIGMAS):
                            case = sd_i*WEEKS+w
                            carried = keep[index+(case+1,)]
                            reuse = w == WEEKS-1 or np.array_equal(carried[w+1], next_batch)
                            if reuse:
                                delayed = carried
                                delayed_winner = keep_native[index+(case+1,)]
                                keep_path_unchanged += 1
                            else:
                                pulse = truth[clean[w]] + sd*z[clean[w]]
                                delayed = follow_branch(clean, next_batch, w, kernel, truth, method,
                                                        order, draws, chooser, read_pulse=pulse)
                                labels = truth[delayed.ravel()].copy()
                                labels[w*BATCH:(w+1)*BATCH] = pulse
                                delayed_winner = recommend(kernel, delayed.ravel(), labels)
                            defer[index+(case,)] = delayed
                            defer_final[index+(case,)] = delayed_winner
                            trusted_keep = carried.ravel()[trusted_mask]
                            keep_revised[index+(case,)] = recommend(kernel, trusted_keep, truth[trusted_keep])
    path = RAW/name
    temp = path.with_suffix(".tmp.npz")
    # Deduplicate ordered batches across all pulse strengths and both rerun policies.
    all_batches = np.concatenate([drop.reshape(-1,BATCH), defer.reshape(-1,BATCH)])
    batches, index = np.unique(all_batches, axis=0, return_inverse=True)
    index = index.astype(np.uint16 if len(batches) < 65536 else np.uint32)
    cut = drop.size//BATCH
    np.savez_compressed(temp, batches=batches, exclude_index=index[:cut].reshape(drop.shape[:-1]),
                        defer_index=index[cut:].reshape(defer.shape[:-1]), exclude_final=drop_final,
                        defer_final=defer_final, keep_then_exclude=keep_revised, before=before,
                        reused=keep_path_unchanged)
    temp.replace(path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    options = parser.parse_args()
    RAW.mkdir(exist_ok=True)
    with threadpool_limits(limits=1):
        prepare()
    tasks = json.loads((BASE/"tasks"/"catalog.json").read_text())
    specs = [(task["task"], start) for task in tasks for start in range(0, len(SEEDS), STARTS_PER_FILE)
             if not (RAW/f"{task['task']}_{SEEDS[start]}.npz").exists()]
    with ProcessPoolExecutor(options.workers) as pool:
        jobs = [pool.submit(job, *spec) for spec in specs]
        for n, future in enumerate(as_completed(jobs), 1):
            future.result()
            if n%16 == 0 or n == len(jobs):
                print(f"{n}/{len(jobs)} chunks", flush=True)
