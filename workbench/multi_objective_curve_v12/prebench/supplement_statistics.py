"""Reproduce supplementary paired statistics from an existing round_metrics.csv.

No worlds, observations, GP models, acquisitions, or benchmark runners are
imported or executed. The input CSV is read-only. With no --output, print CSV;
with --output, create a NEW CSV and refuse to overwrite an existing file.

Example (run only when the user wants to reproduce the saved statistics):
python -m prebench.supplement_statistics \
  --input prebenchmark_results/campaign/report/round_metrics.csv \
  --output sensitivity_paired_differences_reproduced.csv

The frozen campaign has four worlds and ten seeds. Initializer contrasts use
all ten seeds at round4. Throughput sensitivity excludes seed6100 across all
four worlds and all three batch sizes, leaving nine paired seeds at round7.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import t


def mean_ci(values):
    values=np.asarray(values,dtype=float)
    if values.ndim!=1 or len(values)<2 or not np.isfinite(values).all():
        raise ValueError("A paired t interval needs at least two finite seed differences")
    mean=float(values.mean())
    radius=float(t.ppf(.975,len(values)-1)*values.std(ddof=1)/math.sqrt(len(values)))
    return dict(n=len(values),mean=mean,lo=mean-radius,hi=mean+radius)


def paired_differences(panel, field, candidate, baseline, *, expected_seeds):
    panel=panel[panel[field].isin([candidate,baseline])].copy()
    if panel.empty or panel.duplicated(["world_id","seed",field]).any():
        raise ValueError("Empty or duplicate world/seed/variant rows in this contrast")
    worlds=sorted(panel.world_id.unique())
    seeds=sorted(panel.seed.unique())
    if len(worlds)!=4 or len(seeds)!=expected_seeds:
        raise ValueError(f"Expected four fixed worlds and {expected_seeds} paired seeds")
    expected={(world,seed,variant) for world in worlds for seed in seeds for variant in [candidate,baseline]}
    found=set(map(tuple,panel[["world_id","seed",field]].itertuples(index=False,name=None)))
    if expected!=found:
        raise ValueError("Incomplete paired panel: missing counterparts are not dropped silently")
    result={}
    for metric in ("hvr","yield_gap"):
        numeric=pd.to_numeric(panel[metric],errors="raise")
        if not np.isfinite(numeric).all():
            raise ValueError(f"Nonfinite {metric} in saved results")
        # Each seed contributes one equal-world average, never four falsely
        # independent chemistry replicates.
        per_seed=panel.groupby(["seed",field])[metric].mean().unstack()
        result[metric]=mean_ci(per_seed[candidate]-per_seed[baseline])
    return result


def summarize(input_csv):
    frame=pd.read_csv(input_csv)
    required={"model","policy","domain","batch_size","round","initialization","seed","world_id","hvr","yield_gap"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Missing columns: {sorted(required-set(frame.columns))}")
    common=frame[(frame.model=="ordinary")&(frame.policy=="curve_nehvi")&(frame.domain=="free")]
    initial=common[(common.batch_size==10)&(common["round"]==4)&common.initialization.isin(["coverage_kmeans","coverage_random"])]
    output=[]
    for metric,stats in paired_differences(initial,"initialization","coverage_kmeans","coverage_random",expected_seeds=10).items():
        output.append(dict(group="initialization",contrast="coverage_kmeans - coverage_random",metric=metric,
                           round=4,excluded_seed=None,**stats))
    throughput=common[(common.initialization=="coverage_maximin")&(common["round"]==7)
                      &common.batch_size.isin([5,10,15])&(common.seed!=6100)]
    if set(throughput.seed)!=set(range(6101,6110)):
        raise ValueError("Sensitivity panel must contain exactly seeds6101 through6109")
    # Keep the same metric-major order as the saved supplementary CSV.
    pairs={batch:paired_differences(throughput,"batch_size",batch,10,expected_seeds=9) for batch in [5,15]}
    for metric in ("hvr","yield_gap"):
        for batch in (5,15):
            output.append(dict(group="throughput",contrast=f"q{batch} - q10",metric=metric,
                               round=7,excluded_seed=6100,**pairs[batch][metric]))
    return pd.DataFrame(output)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,required=True,help="Existing final round_metrics.csv; never modified")
    parser.add_argument("--output",type=Path,help="Optional NEW CSV; existing paths are rejected")
    args=parser.parse_args(argv)
    if args.output is not None and args.output.exists():
        parser.error("Output already exists; choose a new filename to preserve evidence")
    result=summarize(args.input)
    if args.output is None:
        result.to_csv(sys.stdout,index=False)
    else:
        with args.output.open("x",encoding="utf-8",newline="") as stream:
            result.to_csv(stream,index=False)


if __name__=="__main__":
    main()
