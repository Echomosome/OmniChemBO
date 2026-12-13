"""Page 3: Noise Robustness & Remediation Benchmarks Explorer (Suites 01-05)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from omnichembo_ui.data_loaders import load_benchmark_csv
from omnichembo_ui.theme import PALETTE, color_for, pretty_label, style_plotly


def _tab_noise_gradient(st: Any) -> None:
    st.subheader("Suite 04 · 10-Level Single-Week Noise Gradient (σ = 5–100 pp × Weeks 1–7)")
    overall = load_benchmark_csv("04_weekly_noise_gradient", "overall.csv")
    by_alg = load_benchmark_csv("04_weekly_noise_gradient", "by_algorithm.csv")
    by_fam = load_benchmark_csv("04_weekly_noise_gradient", "by_family.csv")

    metric_map = {
        "delta_best_w7": "Δ Discovery Gap at Week 7 vs. Clean (pp)",
        "best_w7": "Discovery Gap at Week 7 (pp)",
        "delta_observed": "Δ Raw Final Selection Error vs. Clean (pp)",
        "observed": "Raw Final Selection Error (pp)",
        "delta_posterior": "Δ GP Posterior Selection Error vs. Clean (pp)",
        "posterior": "GP Posterior Selection Error (pp)",
        "best_w4": "Discovery Gap at Week 4 (pp)",
    }

    c1, c2, c3 = st.columns([1.6, 1.2, 1.4])
    metric = c1.selectbox("Metric", list(metric_map.keys()), format_func=lambda k: metric_map[k], key="s04_metric")
    scope = c2.radio("Slice", ["Overall Pooled", "By Algorithm", "By Family"], horizontal=True, key="s04_scope")

    if scope == "Overall Pooled":
        df = overall.copy()
        subtitle = "Pooled across 28 EDBO tasks × 2 inits × 2 GPs × 3 acquisitions × 32 seeds"
    elif scope == "By Algorithm":
        a1, a2, a3 = c3.columns(3)
        init_v = a1.selectbox("Init", sorted(by_alg["init"].unique()), key="s04_init")
        gp_v = a2.selectbox("GP", sorted(by_alg["gp"].unique()), key="s04_gp")
        acq_v = a3.selectbox("Acq", sorted(by_alg["acq"].unique()), key="s04_acq")
        df = by_alg[(by_alg["init"] == init_v) & (by_alg["gp"] == gp_v) & (by_alg["acq"] == acq_v)].copy()
        subtitle = f"{init_v} · {pretty_label(gp_v)} · {pretty_label(acq_v)}"
    else:
        fam_v = c3.selectbox("Reaction Family", sorted(by_fam["family"].unique()), format_func=pretty_label, key="s04_fam")
        fam_df = by_fam[by_fam["family"] == fam_v].copy()
        # Attach sigma and pulse_week from overall
        meta = overall[["case", "sigma", "pulse_week"]].drop_duplicates()
        df = fam_df.merge(meta, on="case", how="left")
        clean_row = df[df["case"] == "clean"].iloc[0]
        for base_col in ("best_w7", "observed", "posterior"):
            df[f"delta_{base_col}"] = df[base_col] - float(clean_row[base_col])
        subtitle = pretty_label(fam_v)

    noisy = df[df["pulse_week"] > 0].copy()
    pivot = noisy.pivot_table(index="sigma", columns="pulse_week", values=metric, aggfunc="mean").sort_index()

    left, right = st.columns([1.25, 1.0])
    with left:
        fig_hm = go.Figure(
            go.Heatmap(
                z=pivot.values,
                x=[f"Week {int(w)}" for w in pivot.columns],
                y=[f"σ = {int(s)} pp" for s in pivot.index],
                colorscale="YlOrRd",
                text=np.round(pivot.values, 2),
                texttemplate="%{text:.2f}",
                colorbar=dict(title="pp"),
                hovertemplate="Injected %{x} · %{y}<br>Value: %{z:.2f} pp<extra></extra>",
            )
        )
        style_plotly(fig_hm, f"{metric_map[metric]} — {subtitle}", height=430)
        fig_hm.update_xaxes(title_text="Single-Week Noise Injection Timing")
        fig_hm.update_yaxes(title_text="Gaussian Label Noise Magnitude σ")
        st.plotly_chart(fig_hm, use_container_width=True)

    with right:
        selected_weeks = st.multiselect(
            "Compare timing curves across σ",
            [1, 2, 3, 4, 5, 6, 7],
            default=[1, 2, 4, 7],
            format_func=lambda w: f"Inject Week {w}",
            key="s04_weeks",
        )
        fig_line = go.Figure()
        for idx, w in enumerate(selected_weeks):
            sub = noisy[noisy["pulse_week"] == w].sort_values("sigma")
            if sub.empty:
                continue
            fig_line.add_trace(
                go.Scatter(
                    x=sub["sigma"],
                    y=sub[metric],
                    mode="lines+markers",
                    name=f"Week {w} pulse",
                    line=dict(color=color_for(str(w), idx), width=2.4),
                    marker=dict(size=6),
                )
            )
        style_plotly(fig_line, "Scaling with Noise Magnitude σ by Injection Week", height=380)
        fig_line.update_xaxes(title_text="Noise Magnitude σ (pp)")
        fig_line.update_yaxes(title_text=metric_map[metric])
        st.plotly_chart(fig_line, use_container_width=True)

    with st.expander("View & Download Suite 04 Table"):
        st.dataframe(noisy[["case", "sigma", "pulse_week", "best_w4", "best_w7", "observed", "posterior"]], hide_index=True, use_container_width=True)
        st.download_button("Download Suite 04 CSV", noisy.to_csv(index=False).encode("utf-8"), "suite04_noise_gradient.csv", "text/csv", key="dl_s04")


def _tab_remediation(st: Any) -> None:
    st.subheader("Suite 05 · Flagged-Batch Remediation (70 Noisy Scenarios)")
    overall = load_benchmark_csv("05_noise_compensation", "overall.csv")
    final_rep = load_benchmark_csv("05_noise_compensation", "final_reporting.csv")

    c1, c2, c3 = st.columns([1.2, 1.2, 1.6])
    flagged_week = int(c1.selectbox("Flagged Noisy Week", [1, 2, 3, 4, 5, 6, 7], index=6, key="s05_week"))
    sigma_focus = int(c2.selectbox("Highlight σ (pp) for CI Bar Plot", sorted(overall["sigma"].unique()), index=3, key="s05_sigma"))
    search_metric = c3.selectbox(
        "Search-Phase Metric",
        ["report_raw_gap", "report_gp_gap", "week7_gap", "week4_gap", "through_next_gap"],
        format_func=lambda k: {
            "report_raw_gap": "Final Selection Error · Raw (pp)",
            "report_gp_gap": "Final Selection Error · GP Mean (pp)",
            "week7_gap": "Week-7 Discovery Gap (pp)",
            "week4_gap": "Week-4 Discovery Gap (pp)",
            "through_next_gap": "Through-Next-Round Discovery Gap (pp)",
        }[k],
        key="s05_metric",
    )

    col_l, col_r = st.columns(2)
    with col_l:
        sub = overall[overall["flagged_week"] == flagged_week].copy()
        fig_s = go.Figure()
        for idx, strat in enumerate(["keep", "keep_once", "defer", "exclude"]):
            s = sub[sub["strategy"] == strat].sort_values("sigma")
            if s.empty:
                continue
            fig_s.add_trace(
                go.Scatter(
                    x=s["sigma"],
                    y=s[search_metric],
                    mode="lines+markers",
                    name=pretty_label(strat),
                    line=dict(color=color_for(strat, idx), width=2.5),
                    marker=dict(size=6),
                )
            )
        style_plotly(fig_s, f"Search-Phase Policies (Flagged Week {flagged_week})", height=390)
        fig_s.update_xaxes(title_text="Flagged-Batch Noise σ (pp)")
        fig_s.update_yaxes(title_text="Gap / Error (pp, lower is better)")
        st.plotly_chart(fig_s, use_container_width=True)

    with col_r:
        fr_sub = final_rep[(final_rep["flagged_week"] == flagged_week) & (final_rep["sigma"] == sigma_focus)].copy()
        fr_sub["label"] = fr_sub["strategy"].map(pretty_label)
        fig_bar = go.Figure(
            go.Bar(
                x=fr_sub["label"],
                y=fr_sub["gap"],
                marker_color=[color_for(s, i) for i, s in enumerate(fr_sub["strategy"])],
                text=[f"{v:.2f} pp" for v in fr_sub["gap"]],
                textposition="outside",
            )
        )
        style_plotly(fig_bar, f"Final Reporting Policies · Week {flagged_week}, σ = {sigma_focus} pp", height=390)
        fig_bar.update_yaxes(title_text="Final Selection Error (pp)")
        st.plotly_chart(fig_bar, use_container_width=True)

    # Paired Delta vs Keep with 95% CI
    delta_col = f"{search_metric}_delta"
    lo_col = f"{search_metric}_delta_lo"
    hi_col = f"{search_metric}_delta_hi"
    ci_sub = overall[(overall["flagged_week"] == flagged_week) & (overall["sigma"] == sigma_focus) & (overall["strategy"] != "keep")].copy()
    if not ci_sub.empty and delta_col in ci_sub.columns:
        fig_ci = go.Figure()
        fig_ci.add_trace(
            go.Scatter(
                x=ci_sub[delta_col],
                y=ci_sub["strategy"].map(pretty_label),
                mode="markers",
                marker=dict(size=10, color=[color_for(s, i) for i, s in enumerate(ci_sub["strategy"])]),
                error_x=dict(
                    type="data",
                    symmetric=False,
                    array=(ci_sub[hi_col] - ci_sub[delta_col]).to_numpy(),
                    arrayminus=(ci_sub[delta_col] - ci_sub[lo_col]).to_numpy(),
                    color=PALETTE["navy"],
                    thickness=2,
                ),
                name="Paired Δ vs. Retain (95% CI)",
            )
        )
        fig_ci.add_vline(x=0.0, line_dash="dash", line_color=PALETTE["slate"])
        style_plotly(fig_ci, f"Paired Effect vs. Retain (95% CI) · Week {flagged_week}, σ = {sigma_focus} pp (< 0 Improves)", height=260)
        fig_ci.update_xaxes(title_text="Δ Metric vs. Retain (pp)")
        st.plotly_chart(fig_ci, use_container_width=True)

    with st.expander("View & Download Suite 05 Tables"):
        st.dataframe(fr_sub[["case", "strategy", "sigma", "flagged_week", "gap", "gap_delta", "gap_delta_lo", "gap_delta_hi"]], hide_index=True, use_container_width=True)
        st.download_button("Download Suite 05 Final Reporting CSV", final_rep.to_csv(index=False).encode("utf-8"), "suite05_final_reporting.csv", "text/csv", key="dl_s05")


def _tab_factorial_32(st: Any) -> None:
    st.subheader("Suite 03 · 32-Seed Full Factorial (Init × GP × Acquisition × 37 Cases)")
    summary = load_benchmark_csv("03_factorial_32seeds", "summary.csv")
    paired = load_benchmark_csv("03_factorial_32seeds", "paired_effects.csv")

    c1, c2, c3 = st.columns([1.3, 1.2, 1.5])
    cases = sorted(summary["case"].unique())
    default_case = cases.index("w2_20") if "w2_20" in cases else 0
    case_v = c1.selectbox("Noise Scenario", cases, index=default_case, key="s03_case")
    init_v = c2.selectbox("Initialization", sorted(summary["init"].unique()), key="s03_init")
    metric_v = c3.selectbox(
        "Evaluation Metric",
        ["gap_w7", "gap_w4", "observed_gap", "posterior_gap", "hit1"],
        format_func=lambda k: {
            "gap_w7": "Week-7 Discovery Gap (pp)",
            "gap_w4": "Week-4 Discovery Gap (pp)",
            "observed_gap": "Final Selection Error · Raw (pp)",
            "posterior_gap": "Final Selection Error · GP Mean (pp)",
            "hit1": "Hit ≤ 1 pp Rate",
        }[k],
        key="s03_metric",
    )

    sub = summary[(summary["case"] == case_v) & (summary["init"] == init_v)].copy()
    sub["combo"] = sub["gp"].map(pretty_label) + " + " + sub["acq"].map(pretty_label)

    col_l, col_r = st.columns([1.2, 1.0])
    with col_l:
        fig = go.Figure(
            go.Bar(
                x=sub["combo"],
                y=sub[metric_v],
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=(sub[f"{metric_v}_hi"] - sub[metric_v]).to_numpy(),
                    arrayminus=(sub[metric_v] - sub[f"{metric_v}_lo"]).to_numpy(),
                    color=PALETTE["navy"],
                ),
                marker_color=[color_for(a, i) for i, a in enumerate(sub["acq"])],
                text=[f"{v:.2f}" for v in sub[metric_v]],
                textposition="outside",
            )
        )
        style_plotly(fig, f"32-Seed Factorial ({case_v}, {init_v} init) with 95% CIs", height=400)
        fig.update_yaxes(title_text=metric_v)
        st.plotly_chart(fig, use_container_width=True)

    with col_r:
        pf = paired[(paired["case"] == case_v) & (paired["scope"] == "marginal")].copy()
        if pf.empty:
            pf = paired[paired["case"] == case_v].head(12).copy()
        pf["contrast"] = pf["factor"].astype(str) + ": " + pf["left"].astype(str) + " − " + pf["right"].astype(str)
        fig_p = go.Figure(
            go.Scatter(
                x=pf[metric_v],
                y=pf["contrast"],
                mode="markers",
                marker=dict(size=9, color=PALETTE["teal"]),
                error_x=dict(
                    type="data",
                    symmetric=False,
                    array=(pf[f"{metric_v}_hi"] - pf[metric_v]).to_numpy(),
                    arrayminus=(pf[metric_v] - pf[f"{metric_v}_lo"]).to_numpy(),
                    color=PALETTE["navy"],
                    thickness=2,
                ),
            )
        )
        fig_p.add_vline(x=0.0, line_dash="dash", line_color=PALETTE["slate"])
        style_plotly(fig_p, f"Paired Contrasts (95% CI) · {case_v}", height=400)
        fig_p.update_xaxes(title_text=f"Δ {metric_v}")
        st.plotly_chart(fig_p, use_container_width=True)

    with st.expander("View & Download Suite 03 Summary CSV"):
        st.dataframe(sub, hide_index=True, use_container_width=True)
        st.download_button("Download Suite 03 CSV", summary.to_csv(index=False).encode("utf-8"), "suite03_factorial_32seeds.csv", "text/csv", key="dl_s03")


def _tab_baseline_and_timing(st: Any) -> None:
    st.subheader("Suites 01 & 02 · Baseline Noise Taxonomy & Acquisition Timing Asymmetry")
    s01 = load_benchmark_csv("01_noise_baseline", "summary.csv")
    s02 = load_benchmark_csv("02_noise_timing", "summary.csv")

    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown("**Suite 01 · Noise Taxonomy (10 Scenarios × Weeks 1–7)**")
        m_choice = st.selectbox("Surrogate (Suite 01)", ["ordinary", "role_mix", "random"], format_func=pretty_label, key="s01_model")
        scen_choices = st.multiselect(
            "Scenarios",
            sorted(s01["scenario"].unique()),
            default=["clean", "pulse_20", "persistent_20", "batch_low", "one_high"],
            key="s01_scens",
        )
        sub1 = s01[(s01["model"] == m_choice) & (s01["policy"] == "keep") & (s01["scenario"].isin(scen_choices))]
        fig1 = go.Figure()
        for idx, scen in enumerate(scen_choices):
            d = sub1[sub1["scenario"] == scen].sort_values("week")
            if d.empty:
                continue
            fig1.add_trace(
                go.Scatter(
                    x=d["week"],
                    y=d["gap_pp"],
                    mode="lines+markers",
                    name=scen,
                    line=dict(color=color_for(scen, idx), width=2.4),
                )
            )
        style_plotly(fig1, f"Discovery Gap by Noise Type ({pretty_label(m_choice)})", height=370)
        fig1.update_xaxes(title_text="Optimization Week", dtick=1)
        fig1.update_yaxes(title_text="Discovery Gap (pp)")
        st.plotly_chart(fig1, use_container_width=True)

    with col_r:
        st.markdown("**Suite 02 · Acquisition Comparison Across Timings**")
        sig_v = float(st.selectbox("Noise σ (pp, Suite 02)", [5.0, 10.0, 20.0], index=2, key="s02_sigma"))
        metric2 = st.radio("Metric (Week 7)", ["gap_pp", "reported_gap_pp"], format_func=lambda k: "Discovery Gap (pp)" if k == "gap_pp" else "Reported Final Error (pp)", horizontal=True, key="s02_metric")
        timings = ["w1", "w2", "w3", "w4", "w5", "w6", "w7", "w2plus", "all"]
        sub2 = s02[(s02["week"] == 7) & (s02["sigma"] == sig_v) & (s02["timing"].isin(timings))].copy()
        sub2["timing"] = pd.Categorical(sub2["timing"], categories=timings, ordered=True)
        fig2 = go.Figure()
        for idx, meth in enumerate(["ei", "posterior_ei", "qnei", "role_mix", "ucb", "random"]):
            d = sub2[sub2["method"] == meth].sort_values("timing")
            if d.empty:
                continue
            fig2.add_trace(
                go.Scatter(
                    x=d["timing"].astype(str),
                    y=d[metric2],
                    mode="lines+markers",
                    name=pretty_label(meth),
                    line=dict(color=color_for(meth, idx), width=2.3),
                )
            )
        style_plotly(fig2, f"Timing Asymmetry at σ = {int(sig_v)} pp (Week 7)", height=330)
        fig2.update_xaxes(title_text="Noise Injection Timing")
        fig2.update_yaxes(title_text="Error / Gap (pp)")
        st.plotly_chart(fig2, use_container_width=True)


def render(st: Any) -> None:
    st.markdown('<div class="omni-eyebrow">BENCHMARK EXPLORER · SUITES 01–05</div>', unsafe_allow_html=True)
    st.title("Noise Robustness & Flagged-Batch Remediation Benchmarks")
    st.write(
        "Interactive visual analytics across all five OmniChemBO noise-robustness suites on the 28 public "
        "EDBO reaction optimization tasks. All curves, heatmaps, and 95% confidence intervals are read live "
        "from the curated CSV artifacts."
    )

    t1, t2, t3, t4 = st.tabs(
        [
            "04 · 10-Level Noise Gradient",
            "05 · Flagged-Batch Remediation",
            "03 · 32-Seed Full Factorial",
            "01–02 · Taxonomy & Timing",
        ]
    )
    with t1:
        _tab_noise_gradient(st)
    with t2:
        _tab_remediation(st)
    with t3:
        _tab_factorial_32(st)
    with t4:
        _tab_baseline_and_timing(st)
