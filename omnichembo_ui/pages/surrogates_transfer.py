"""Page 4: Surrogates, Acquisition Dominance & Cross-Substrate Transfer (Suites 06-10)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from omnichembo_ui.data_loaders import load_benchmark_csv
from omnichembo_ui.theme import PALETTE, color_for, pretty_label, style_plotly


def _tab_dominance(st: Any) -> None:
    st.subheader("Suite 06 · Exploitation–Exploration Dominance Decomposition")
    df = load_benchmark_csv("06_exploration_dominance", "benchmark_summary.csv")

    c1, c2, c3 = st.columns(3)
    fam = c1.selectbox("Reaction Family", ["all", "aryl_amination", "direct_arylation", "suzuki"], format_func=pretty_label, key="s06_fam")
    scen = c2.selectbox("Noise Scenario", sorted(df["scenario"].unique()), index=0, key="s06_scen")
    gp_v = c3.selectbox("GP Kernel", ["pooled", "ordinary", "role_mix"], format_func=pretty_label, key="s06_gp")

    sub = df[(df["family"] == fam) & (df["init"] == "pooled") & (df["gp"] == gp_v) & (df["scenario"] == scen)].copy()
    if sub.empty:
        sub = df[(df["family"] == fam) & (df["scenario"] == scen)].groupby(["policy", "week"], as_index=False).mean(numeric_only=True)

    col_l, col_r = st.columns(2)
    with col_l:
        fig1 = go.Figure()
        for idx, pol in enumerate(["EI", "EI_posterior_incumbent", "mean", "variance", "random"]):
            d = sub[sub["policy"] == pol].sort_values("week")
            if d.empty:
                continue
            fig1.add_trace(
                go.Scatter(
                    x=d["week"],
                    y=d["gap"],
                    mode="lines+markers",
                    name=pretty_label(pol),
                    line=dict(color=color_for(pol, idx), width=2.5),
                    marker=dict(size=6),
                )
            )
        style_plotly(fig1, f"Discovery Gap by Acquisition Policy ({scen})", height=380)
        fig1.update_xaxes(title_text="Optimization Week", dtick=1)
        fig1.update_yaxes(title_text="Discovery Gap (pp)")
        st.plotly_chart(fig1, use_container_width=True)

    with col_r:
        ei_sub = sub[(sub["policy"] == "EI") & (sub["week"] >= 2)].sort_values("week")
        fig2 = go.Figure()
        if not ei_sub.empty:
            fig2.add_trace(
                go.Scatter(
                    x=ei_sub["week"],
                    y=100.0 * ei_sub["mean_top5"],
                    mode="lines+markers",
                    name="EI picks in Top-5% Posterior Mean",
                    line=dict(color=PALETTE["navy"], width=2.8),
                    marker=dict(size=7),
                )
            )
            fig2.add_trace(
                go.Scatter(
                    x=ei_sub["week"],
                    y=100.0 * ei_sub["variance_top5"],
                    mode="lines+markers",
                    name="EI picks in Top-5% Posterior Variance",
                    line=dict(color=PALETTE["crimson"], width=2.8, dash="dash"),
                    marker=dict(size=7),
                )
            )
        style_plotly(fig2, "Why EI Is Exploitation-Dominated Early (Top-5% Overlap)", height=380)
        fig2.update_xaxes(title_text="Optimization Week", dtick=1)
        fig2.update_yaxes(title_text="Fraction of EI Batch Picks (%)", range=[0, 105])
        st.plotly_chart(fig2, use_container_width=True)

    with st.expander("View & Download Suite 06 Data"):
        st.dataframe(sub[["policy", "week", "gap", "hit1", "mean_top5", "variance_top5", "batch_diversity"]], hide_index=True, use_container_width=True)
        st.download_button("Download Suite 06 CSV", sub.to_csv(index=False).encode("utf-8"), "suite06_dominance.csv", "text/csv", key="dl_s06")


def _tab_direct_mlp(st: Any) -> None:
    st.subheader("Suite 07 · Direct Small-Data MLP Surrogates vs. Matérn GPs")
    grid = load_benchmark_csv("07_mlp_surrogates", "surrogate_acquisition_grid.csv")
    dom = load_benchmark_csv("07_mlp_surrogates", "dominance.csv")

    c1, c2, c3 = st.columns(3)
    grp = c1.selectbox("Group / Family", ["overall", "aryl_amination", "direct_arylation", "suzuki"], format_func=pretty_label, key="s07_grp")
    case_v = c2.selectbox("Noise Regime", ["clean", "w2_20", "w4_20", "w2_50", "all20"], key="s07_case")
    acq_v = c3.selectbox("Acquisition", ["ei", "qnei", "qlognei", "mean", "variance"], format_func=pretty_label, key="s07_acq")

    sub = grid[(grid["group"] == grp) & (grid["case"] == case_v) & (grid["policy"] == acq_v)].copy()

    col_l, col_r = st.columns(2)
    with col_l:
        # Learning curves across weeks 1..7 for each surrogate
        fig_lc = go.Figure()
        weeks = list(range(1, 8))
        for idx, model in enumerate(["ordinary_gp", "role_mix_gp", "random_feature_mlp", "trained_hidden_mlp"]):
            row = sub[sub["model"] == model]
            if row.empty:
                continue
            vals = [float(row[f"gap_w{w}"].iloc[0]) for w in weeks]
            fig_lc.add_trace(
                go.Scatter(
                    x=weeks,
                    y=vals,
                    mode="lines+markers",
                    name=pretty_label(model),
                    line=dict(color=color_for(model, idx), width=2.6),
                    marker=dict(size=7),
                )
            )
        style_plotly(fig_lc, f"Discovery Gap Weeks 1–7 ({case_v}, {pretty_label(acq_v)})", height=380)
        fig_lc.update_xaxes(title_text="Optimization Week", dtick=1)
        fig_lc.update_yaxes(title_text="Discovery Gap (pp)")
        st.plotly_chart(fig_lc, use_container_width=True)

    with col_r:
        # Side-by-side grouped bar: Week-7 Discovery Gap vs Final Posterior Selection Error
        models_order = [m for m in ["ordinary_gp", "role_mix_gp", "random_feature_mlp", "trained_hidden_mlp"] if m in set(sub["model"])]
        sub_ord = sub.set_index("model").loc[models_order].reset_index()
        labels = [pretty_label(m) for m in sub_ord["model"]]
        fig_bar = go.Figure()
        fig_bar.add_trace(
            go.Bar(
                x=labels,
                y=sub_ord["gap_w7"],
                name="Week-7 Discovery Gap (pp)",
                marker_color=PALETTE["navy"],
                text=[f"{v:.2f}" for v in sub_ord["gap_w7"]],
                textposition="outside",
            )
        )
        fig_bar.add_trace(
            go.Bar(
                x=labels,
                y=sub_ord["final_posterior_gap"],
                name="Final Posterior Selection Error (pp)",
                marker_color=PALETTE["amber"],
                text=[f"{v:.2f}" for v in sub_ord["final_posterior_gap"]],
                textposition="outside",
            )
        )
        fig_bar.update_layout(barmode="group")
        style_plotly(fig_bar, f"Discovery Gap vs. Posterior Selection Error ({case_v})", height=380)
        fig_bar.update_yaxes(title_text="Yield Gap / Error (pp)")
        st.plotly_chart(fig_bar, use_container_width=True)

    with st.expander("Surrogate Dominance & Full Grid Table"):
        st.dataframe(sub[["model", "gap_w3", "gap_w7", "hit1_w7", "final_raw_gap", "final_posterior_gap", "gap_w7_delta", "gap_w7_lo", "gap_w7_hi"]], hide_index=True, use_container_width=True)
        dom_sub = dom[(dom["group"] == grp) & (dom["case"] == case_v)]
        if not dom_sub.empty:
            st.caption("Mean vs. SD Top-5% dominance across surrogates:")
            st.dataframe(dom_sub, hide_index=True, use_container_width=True)
        st.download_button("Download Suite 07 Grid CSV", grid.to_csv(index=False).encode("utf-8"), "suite07_mlp_vs_gp.csv", "text/csv", key="dl_s07")


def _tab_edbo_priors(st: Any) -> None:
    st.subheader("Suites 08 & 09 · Cross-Substrate Pretrained & Adaptive Priors (27 EDBO Tasks)")
    s08 = load_benchmark_csv("08_pretrained_prior_edbo", "summary.csv")
    s09 = load_benchmark_csv("09_adaptive_prior_edbo", "summary.csv")
    w09 = load_benchmark_csv("09_adaptive_prior_edbo", "weights.csv")

    c1, c2, c3 = st.columns(3)
    grp = c1.selectbox("Reaction Family", ["overall", "aryl_amination", "suzuki"], format_func=pretty_label, key="s089_grp")
    split = c2.selectbox("Holdout Protocol", ["task_holdout", "substrate_holdout"], format_func=pretty_label, key="s089_split")
    scen = c3.selectbox("Noise Scenario", ["clean", "week2_sd20"], format_func=lambda s: "Clean (σ = 0)" if s == "clean" else "Week-2 Pulse (σ = 20 pp)", key="s089_scen")

    col_l, col_r = st.columns(2)
    with col_l:
        sub8 = s08[(s08["group"] == grp) & (s08["split"] == split) & (s08["scenario"] == scen)].copy()
        fig8 = go.Figure()
        for idx, pol in enumerate(["constant", "half_mlp_prior", "mlp_prior", "ridge_prior", "shuffled_mlp_prior"]):
            d = sub8[sub8["policy"] == pol].sort_values("week")
            if d.empty:
                continue
            fig8.add_trace(
                go.Scatter(
                    x=d["week"] * 10,
                    y=d["gap"],
                    mode="lines+markers",
                    name=pretty_label(pol),
                    line=dict(color=color_for(pol, idx), width=2.5, dash="dot" if pol == "shuffled_mlp_prior" else "solid"),
                    marker=dict(size=6),
                )
            )
        style_plotly(fig8, f"Suite 08 · Static Prior Comparison ({pretty_label(split)})", height=380)
        fig8.update_xaxes(title_text="Cumulative Reactions Evaluated")
        fig8.update_yaxes(title_text="Mean Discovery Gap (pp)")
        st.plotly_chart(fig8, use_container_width=True)

    with col_r:
        sub9 = s09[(s09["group"] == grp) & (s09["split"] == split) & (s09["case"] == scen)].copy()
        fig9 = go.Figure()
        for idx, strat in enumerate(["constant", "half_mlp", "full_mlp", "fit_first10", "fit_each_week"]):
            d = sub9[sub9["strategy"] == strat].sort_values("budget")
            if d.empty:
                continue
            fig9.add_trace(
                go.Scatter(
                    x=d["budget"],
                    y=d["gap"],
                    mode="lines+markers",
                    name=pretty_label(strat),
                    line=dict(color=color_for(strat, idx), width=2.5),
                    marker=dict(size=6),
                )
            )
        style_plotly(fig9, f"Suite 09 · Adaptive Shrinkage Prior ({scen})", height=380)
        fig9.update_xaxes(title_text="Cumulative Reactions Evaluated")
        fig9.update_yaxes(title_text="Mean Discovery Gap (pp)")
        st.plotly_chart(fig9, use_container_width=True)

    # Adaptive alpha weight evolution
    wsub = w09[(w09["group"] == grp) & (w09["split"] == split) & (w09["case"] == scen)].copy()
    if not wsub.empty:
        fig_w = go.Figure()
        for idx, strat in enumerate(sorted(wsub["strategy"].unique())):
            d = wsub[wsub["strategy"] == strat].sort_values("labels_available")
            fig_w.add_trace(
                go.Scatter(
                    x=d["labels_available"],
                    y=d["alpha_mean"],
                    mode="lines+markers",
                    name=f"{pretty_label(strat)} · Mean α̂",
                    line=dict(color=color_for(strat, idx), width=2.5),
                )
            )
        style_plotly(fig_w, "Empirical-Bayes Prior Shrinkage Weight α̂ vs. Target Labels Available", height=290)
        fig_w.update_xaxes(title_text="Target Labels Available")
        fig_w.update_yaxes(title_text="Mean Learned Weight α̂", range=[0, 1.05])
        st.plotly_chart(fig_w, use_container_width=True)

    with st.expander("View & Download Suites 08–09 Tables"):
        st.dataframe(sub9, hide_index=True, use_container_width=True)
        st.download_button("Download Suite 09 CSV", s09.to_csv(index=False).encode("utf-8"), "suite09_adaptive_prior.csv", "text/csv", key="dl_s09")


def _tab_amide_hte(st: Any) -> None:
    st.subheader("Suite 10 · External Amide HTE Validation (418 Substrate Pairs, ~35k Reactions)")
    summary = load_benchmark_csv("10_external_amide_hte", "summary.csv")
    paired = load_benchmark_csv("10_external_amide_hte", "paired_effects.csv")
    by_task = load_benchmark_csv("10_external_amide_hte", "by_task.csv")
    worst = load_benchmark_csv("10_external_amide_hte", "worst_transfer.csv")

    c1, c2, c3 = st.columns(3)
    init_v = c1.selectbox("Initialization", ["pooled", "kmeans", "random"], key="s10_init")
    scen_v = c2.selectbox("Scenario", ["clean", "week2_sd20"], format_func=lambda s: "Clean (σ = 0)" if s == "clean" else "Week-2 Pulse (σ = 20 pp)", key="s10_scen")
    metric_v = c3.radio("Metric", ["gap_pp", "hit_1pp_pct"], format_func=lambda k: "Mean Discovery Gap (pp)" if k == "gap_pp" else "Hit ≤ 1 pp Rate (%)", horizontal=True, key="s10_metric")

    col_l, col_r = st.columns(2)
    with col_l:
        sub = summary[(summary["initialization"] == init_v) & (summary["scenario"] == scen_v)].copy()
        fig1 = go.Figure()
        for idx, pol in enumerate(["constant", "half_mlp", "fit_first10", "full_mlp"]):
            d = sub[sub["policy"] == pol].sort_values("budget")
            if d.empty:
                continue
            fig1.add_trace(
                go.Scatter(
                    x=d["budget"],
                    y=d[metric_v],
                    mode="lines+markers",
                    name=pretty_label(pol),
                    line=dict(color=color_for(pol, idx), width=2.6),
                    marker=dict(size=7),
                )
            )
        style_plotly(fig1, f"418-Pair Amide HTE Learning Curves ({scen_v}, {init_v})", height=380)
        fig1.update_xaxes(title_text="Cumulative Reactions Evaluated")
        fig1.update_yaxes(title_text="Discovery Gap (pp)" if metric_v == "gap_pp" else "Hit ≤ 1 pp (%)")
        st.plotly_chart(fig1, use_container_width=True)

    with col_r:
        pe = paired[
            (paired["initialization"] == init_v)
            & (paired["scenario"] == scen_v)
            & (paired["reference"] == "constant")
        ].copy()
        fig2 = go.Figure()
        for idx, pol in enumerate(["half_mlp", "fit_first10", "full_mlp"]):
            d = pe[pe["policy"] == pol].sort_values("budget")
            if d.empty:
                continue
            fig2.add_trace(
                go.Scatter(
                    x=d["budget"],
                    y=d["change_gap_pp"],
                    mode="lines+markers",
                    name=f"{pretty_label(pol)} − Constant",
                    line=dict(color=color_for(pol, idx), width=2.4),
                    error_y=dict(
                        type="data",
                        symmetric=False,
                        array=(d["high_gap_pp"] - d["change_gap_pp"]).to_numpy(),
                        arrayminus=(d["change_gap_pp"] - d["low_gap_pp"]).to_numpy(),
                        thickness=1.6,
                    ),
                )
            )
        fig2.add_hline(y=0.0, line_dash="dash", line_color=PALETTE["slate"])
        style_plotly(fig2, "Paired Δ Gap vs. Constant GP Prior (95% CI, < 0 = Speedup)", height=380)
        fig2.update_xaxes(title_text="Cumulative Reactions Evaluated")
        fig2.update_yaxes(title_text="Δ Discovery Gap (pp)")
        st.plotly_chart(fig2, use_container_width=True)

    # Interactive 418-substrate negative-transfer explorer
    st.markdown("#### Interactive 418-Substrate Transfer Explorer (Prior Quality vs. Transfer Gain)")
    e1, e2, e3 = st.columns([1.2, 1.0, 1.8])
    policy_exp = e1.selectbox("Prior Policy", ["half_mlp", "fit_first10", "full_mlp"], format_func=pretty_label, key="s10_pol_exp")
    budget_exp = int(e2.selectbox("Budget", [30, 70], key="s10_bud_exp"))
    smiles_query = e3.text_input("Filter by Substrate / Product SMILES substring (optional)", "", key="s10_query")

    pol_col = f"{scen_v}_{budget_exp}_{policy_exp}_gap_pp"
    ref_col = f"{scen_v}_{budget_exp}_constant_gap_pp"
    if pol_col in by_task.columns and ref_col in by_task.columns:
        exp_df = by_task.copy()
        exp_df["delta_gap_pp"] = exp_df[pol_col] - exp_df[ref_col]
        if smiles_query.strip():
            q = smiles_query.strip().lower()
            mask = (
                exp_df["sub_1_smiles"].astype(str).str.lower().str.contains(q, regex=False)
                | exp_df["sub_2_smiles"].astype(str).str.lower().str.contains(q, regex=False)
                | exp_df["product_smiles"].astype(str).str.lower().str.contains(q, regex=False)
                | exp_df["task"].astype(str).str.lower().str.contains(q, regex=False)
            )
            exp_df = exp_df[mask]

        n_better = int((exp_df["delta_gap_pp"] < -1e-6).sum())
        n_worse = int((exp_df["delta_gap_pp"] > 1e-6).sum())
        worst_val = float(exp_df["delta_gap_pp"].max()) if len(exp_df) else 0.0
        best_val = float(exp_df["delta_gap_pp"].min()) if len(exp_df) else 0.0

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Matching Substrate Pairs", f"{len(exp_df)}")
        k2.metric("Improved Pairs (Δ < 0)", f"{n_better}", f"{100.0 * n_better / max(len(exp_df), 1):.1f}%")
        k3.metric("Best Speedup (Δ Gap)", f"{best_val:+.2f} pp")
        k4.metric("Worst Negative Transfer", f"{worst_val:+.2f} pp", f"{n_worse} pairs Δ > 0")

        fig_sc = go.Figure(
            go.Scatter(
                x=exp_df["prior_spearman"],
                y=exp_df["delta_gap_pp"],
                mode="markers",
                marker=dict(
                    size=7,
                    color=exp_df["delta_gap_pp"],
                    colorscale="Tealrose",
                    cmid=0.0,
                    colorbar=dict(title="Δ Gap (pp)"),
                    line=dict(width=0.5, color="#FFFFFF"),
                ),
                customdata=np.stack(
                    [
                        exp_df["task"],
                        exp_df["sub_1_smiles"],
                        exp_df["sub_2_smiles"],
                        exp_df["fit_first10_mean_alpha"],
                    ],
                    axis=-1,
                ),
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "Prior Spearman ρ: %{x:.3f}<br>"
                    "Δ Gap: %{y:+.2f} pp<br>"
                    "Amine: %{customdata[1]}<br>"
                    "Acid: %{customdata[2]}<br>"
                    "Mean α̂: %{customdata[3]:.2f}<extra></extra>"
                ),
            )
        )
        fig_sc.add_hline(y=0.0, line_dash="dash", line_color=PALETTE["navy"])
        style_plotly(
            fig_sc,
            f"Per-Substrate Transfer Gain vs. Prior Rank Correlation ({pretty_label(policy_exp)}, N={budget_exp})",
            height=410,
        )
        fig_sc.update_xaxes(title_text="Pretrained Prior Spearman ρ on Target Substrate")
        fig_sc.update_yaxes(title_text="Δ Discovery Gap (Policy − Constant, pp; < 0 = Gain)")
        st.plotly_chart(fig_sc, use_container_width=True)

    with st.expander("Worst-Case Negative Transfer Records & Full CSV Download"):
        w_sub = worst[(worst["initialization"] == init_v) & (worst["scenario"] == scen_v) & (worst["reference"] == "constant")]
        st.dataframe(w_sub, hide_index=True, use_container_width=True)
        st.download_button("Download 418-Substrate CSV", by_task.to_csv(index=False).encode("utf-8"), "suite10_amide_418_by_task.csv", "text/csv", key="dl_s10")


def render(st: Any) -> None:
    st.markdown('<div class="omni-eyebrow">BENCHMARK EXPLORER · SUITES 06–10</div>', unsafe_allow_html=True)
    st.title("Surrogates, Acquisition Dominance & Cross-Substrate Transfer")
    st.write(
        "Compare exploitation–exploration dynamics (Suite 06), direct small-data MLPs vs. Matérn GPs (Suite 07), "
        "cross-substrate pretrained and adaptive priors on 27 EDBO tasks (Suites 08–09), and all 418 external "
        "amide coupling substrate pairs (Suite 10)."
    )

    t1, t2, t3, t4 = st.tabs(
        [
            "10 · External Amide HTE (418 Pairs)",
            "08–09 · EDBO Pretrained & Adaptive Priors",
            "07 · Direct Small-Data MLP vs. GP",
            "06 · Exploration Dominance",
        ]
    )
    with t1:
        _tab_amide_hte(st)
    with t2:
        _tab_edbo_priors(st)
    with t3:
        _tab_direct_mlp(st)
    with t4:
        _tab_dominance(st)
