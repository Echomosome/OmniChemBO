# -*- coding: utf-8 -*-
"""Populate local tasks/ folders for benchmarks 01..09 from the shared data/edbo_28tasks/
directory before re-running any benchmark script from scratch.
"""
import shutil
from pathlib import Path

EDBO_MODULES = [
    "01_noise_baseline",
    "02_noise_timing",
    "03_factorial_32seeds",
    "04_weekly_noise_gradient",
    "05_noise_compensation",
    "06_exploration_dominance",
    "07_mlp_surrogates",
    "08_pretrained_prior_edbo",
    "09_adaptive_prior_edbo",
]

def main():
    bench_dir = Path(__file__).resolve().parent
    shared = bench_dir.parent / "data" / "edbo_28tasks"
    if not shared.exists():
        raise FileNotFoundError(f"Shared EDBO tasks not found at {shared}")
    for mod in EDBO_MODULES:
        dst = bench_dir / mod / "tasks"
        dst.mkdir(parents=True, exist_ok=True)
        for f in shared.glob("*.npz"):
            shutil.copy2(f, dst / f.name)
        cat = shared / "catalog.json"
        if cat.exists():
            shutil.copy2(cat, dst / "catalog.json")
        print(f"Synced 28 EDBO tasks -> benchmarks/{mod}/tasks/")

if __name__ == "__main__":
    main()
