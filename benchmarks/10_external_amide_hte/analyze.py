"""Aggregate the external replay and audit the 32-seed paired comparisons."""
import json

from benchmark import HERE, RAW, INITIALIZATIONS, POLICIES, SCENARIOS, SEEDS, WEEKS, BATCH

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPORT = HERE / "report"
PAIRS = [("half_mlp", "constant"), ("full_mlp", "constant"),
         ("fit_first10", "constant"), ("fit_first10", "half_mlp"), ("fit_first10", "full_mlp")]
BUDGETS = (np.arange(WEEKS) + 1) * BATCH


def collect():
    tasks = pd.read_csv(RAW / "tasks.csv")
    tasks = tasks.loc[tasks["eligible"]].reset_index(drop=True)
    gap_list, alpha_list, correlation = [], [], []
    for row in tasks.itertuples(index=False):
        with np.load(RAW / f"{row.task}.npz") as case:
            gap, alpha = case["gap"], case["alpha"]
            assert gap.shape == (len(SEEDS), len(INITIALIZATIONS), len(SCENARIOS),
                                 len(POLICIES), WEEKS)
            truth, picks = case["truth"], case["picks"]
            assert len(truth) == row.n_conditions
            for w in range(WEEKS):
                seen = truth[picks[..., :w + 1, :]]
                np.testing.assert_allclose(gap[..., w], truth.max() - seen.max(axis=(-2, -1)))
            gap_list.append(gap)
            alpha_list.append(alpha)
            correlation.append(float(case["zero_shot"]))
    tasks["prior_spearman"] = correlation
    return tasks, np.stack(gap_list), np.stack(alpha_list)


def summarize(tasks, gap, alpha):
    rng = np.random.default_rng(17415)
    seed_reps = rng.integers(len(SEEDS), size=(5000, len(SEEDS)))
    means, paired, extremes = [], [], []
    for ii, initialization in enumerate(("pooled", *INITIALIZATIONS)):
        selected = gap if ii == 0 else gap[:, :, ii - 1:ii]
        for ci, scenario in enumerate(SCENARIOS):
            g = selected[:, :, :, ci]
            h = 100.0 * (g <= 1.0)
            for w, budget in enumerate(BUDGETS):
                key = dict(initialization=initialization, scenario=scenario, budget=budget)
                for mi, method in enumerate(POLICIES):
                    means.append(dict(**key, policy=method, gap_pp=g[..., mi, w].mean(),
                                      hit_1pp_pct=h[..., mi, w].mean()))
                for method, reference in PAIRS:
                    mi, ri = POLICIES.index(method), POLICIES.index(reference)
                    d = g[..., mi, w] - g[..., ri, w]
                    dh = h[..., mi, w] - h[..., ri, w]
                    d_boot = d.mean(axis=(0, 2))[seed_reps].mean(axis=1)
                    h_boot = dh.mean(axis=(0, 2))[seed_reps].mean(axis=1)
                    dlo, dhi = np.quantile(d_boot, (0.025, 0.975))
                    hlo, hhi = np.quantile(h_boot, (0.025, 0.975))
                    by_task = d.mean(axis=(1, 2))
                    paired.append(dict(**key, policy=method, reference=reference,
                                       change_gap_pp=d.mean(), low_gap_pp=dlo, high_gap_pp=dhi,
                                       change_hit_pct=dh.mean(), low_hit_pct=hlo, high_hit_pct=hhi,
                                       n_tasks_better=int((by_task < -1e-9).sum()),
                                       n_tasks_worse=int((by_task > 1e-9).sum())))
                    if ii == 0:
                        worst = int(by_task.argmax())
                        extremes.append(dict(**key, policy=method, reference=reference,
                                             task=tasks.loc[worst, "task"], worst_delta_pp=by_task[worst],
                                             policy_gap_pp=g[worst, ..., mi, w].mean(),
                                             reference_gap_pp=g[worst, ..., ri, w].mean()))
    by_task = tasks.copy()
    for ci, scenario in enumerate(SCENARIOS):
        for mi, method in enumerate(POLICIES):
            for w in [2, WEEKS - 1]:
                key = f"{scenario}_{BUDGETS[w]}_{method}"
                rows = gap[:, :, :, ci, mi, w]
                by_task[key + "_gap_pp"] = rows.mean(axis=(1, 2))
                by_task[key + "_hit_1pp_pct"] = 100.0 * (rows <= 1).mean(axis=(1, 2))
    estimated = alpha[:, :, :, 0, POLICIES.index("fit_first10")]
    by_task["fit_first10_mean_alpha"] = estimated.mean(axis=(1, 2))
    by_task["fit_first10_fraction_alpha_0"] = (estimated == 0).mean(axis=(1, 2))
    by_task["fit_first10_fraction_alpha_1"] = (estimated == 1).mean(axis=(1, 2))
    return pd.DataFrame(means), pd.DataFrame(paired), by_task, pd.DataFrame(extremes)


def plot(summary):
    labels = ("Constant GP", "Half MLP", "Full MLP", "First-10 weight")
    colors = ("#3f4653", "#2451a3", "#a05439", "#07836a")
    fig, panels = plt.subplots(2, 2, figsize=(9.3, 6.1), layout="constrained", sharex=True)
    for col, (scenario, title) in enumerate(zip(SCENARIOS, ("Clean", "Batch 2 noise (SD 20 pp)"))):
        data = summary[(summary["initialization"] == "pooled") & (summary["scenario"] == scenario)]
        panels[0, col].set_title(title)
        for mi, policy in enumerate(POLICIES):
            row = data[data["policy"] == policy]
            for ri, metric in enumerate(("gap_pp", "hit_1pp_pct")):
                panels[ri, col].plot(row["budget"], row[metric], marker="o", lw=1.7, ms=3.6,
                                     color=colors[mi], label=labels[mi])
        for ri in range(2):
            panels[ri, col].grid(axis="y", alpha=0.23)
            panels[ri, col].set_xticks(BUDGETS)
        panels[1, col].set_xlabel("Experiments measured")
    panels[0, 0].set_ylabel("Mean gap to best measured yield (pp)")
    panels[1, 0].set_ylabel("Within 1 pp of best measured yield (%)")
    panels[0, 1].legend(frameon=False)
    fig.savefig(REPORT / "amide_learning_curves.png", dpi=175)


if __name__ == "__main__":
    REPORT.mkdir(exist_ok=True)
    tasks, gap, alpha = collect()
    summary, paired, by_task, extremes = summarize(tasks, gap, alpha)
    summary.to_csv(REPORT / "summary.csv", index=False)
    paired.to_csv(REPORT / "paired_effects.csv", index=False)
    by_task.to_csv(REPORT / "by_task.csv", index=False)
    extremes.to_csv(REPORT / "worst_transfer.csv", index=False)
    audit = dict(tasks=len(tasks), seeds=list(SEEDS), trajectories=int(np.prod(gap.shape[:-1])),
                 min_target_conditions=int(tasks["n_conditions"].min()),
                 max_target_conditions=int(tasks["n_conditions"].max()),
                 mean_zero_shot_spearman=float(tasks["prior_spearman"].mean()),
                 fold_details=[json.loads(p.read_text()) for p in sorted(RAW.glob("fold_*.json"))])
    (REPORT / "audit.json").write_text(json.dumps(audit, indent=2))
    plot(summary)
    print(summary.query("initialization == 'pooled' and budget in [20,30,70]").to_string(index=False))
    print(paired.query("initialization == 'pooled' and budget == 30").to_string(index=False))
    print(extremes.query("budget == 30").to_string(index=False))
