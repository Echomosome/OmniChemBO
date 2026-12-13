"""Page 1: Platform Overview, Model/Acquisition Registry, and Headline Findings."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go

from omnichembo_ui.data_loaders import (
    ACQUISITION_REGISTRY,
    BENCHMARK_REGISTRY,
    MODEL_REGISTRY,
    available_assets,
    env_capabilities,
    load_benchmark_csv,
    load_doc_markdown,
    load_edbo_catalog,
)
from omnichembo_ui.theme import PALETTE, color_for, pretty_label, style_plotly


def _headline_metrics() -> dict[str, Any]:
    """Read key summary metrics directly from curated benchmark CSVs."""
    catalog = load_edbo_catalog()
    out: dict[str, Any] = {
        "n_edbo": len(catalog),
        "n_amide": 418,
        "keep_final_err": None,
        "drop_final_err": None,
        "amide_half_gain30": None,
    }
    try:
        amide = load_benchmark_csv("10_external_amide_hte", "by_task.csv")
        out["n_amide"] = int(len(amide))
    except Exception:
        pass
    try:
        fr = load_benchmark_csv("05_noise_compensation", "final_reporting.csv")
        w7_50 = fr[(fr["flagged_week"] == 7) & (fr["sigma"] == 20)]
        keep_row = w7_50[w7_50["strategy"] == "keep_raw"]
        drop_row = w7_50[w7_50["strategy"] == "discard_raw_at_end"]
        if len(keep_row) and len(drop_row):
            out["keep_final_err"] = float(keep_row["gap"].iloc[0])
            out["drop_final_err"] = float(drop_row["gap"].iloc[0])
    except Exception:
        pass
    try:
        pe = load_benchmark_csv("10_external_amide_hte", "paired_effects.csv")
        row = pe[
            (pe["initialization"] == "pooled")
            & (pe["scenario"] == "clean")
            & (pe["budget"] == 30)
            & (pe["policy"] == "half_mlp")
            & (pe["reference"] == "constant")
        ]
        if len(row):
            out["amide_half_gain30"] = float(row["change_gap_pp"].iloc[0])
    except Exception:
        pass
    return out


def render(st: Any) -> None:
    st.markdown(
        """
        <div class="omni-hero">
            <div style="font-size:0.78rem;letter-spacing:0.14em;text-transform:uppercase;opacity:0.85;margin-bottom:0.3rem;">
                Unified Application Layer · Surrogates · Acquisitions · Benchmarks · Workbenches
            </div>
            <h1>OmniChemBO</h1>
            <p>
                One unified visual cockpit integrating structured Gaussian Processes, direct &amp; pretrained-prior MLPs,
                batch acquisition policies, noise-remediation strategies, 10 public benchmark suites, and both closed-loop
                chemical reaction workbenches (Fixed-Substrate SMBO v6 &amp; Multi-Objective Whole-Curve v12).
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    metrics = _headline_metrics()
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Public EDBO Tasks", f"{metrics['n_edbo']}", "3 reaction families")
    c2.metric("External Amide Pairs", f"{metrics['n_amide']}", "~35k HTE reactions")
    c3.metric("Benchmark Suites", f"{len(BENCHMARK_REGISTRY)}", "Curated CSV + CIs")
    c4.metric("Surrogate Models", f"{len(MODEL_REGISTRY)}", "GP + Neural + Transfer")
    if metrics["keep_final_err"] is not None and metrics["drop_final_err"] is not None:
        delta_err = metrics["drop_final_err"] - metrics["keep_final_err"]
        c5.metric(
            "W7 σ=20 Drop-Flagged Err",
            f"{metrics['drop_final_err']:.2f} pp",
            f"{delta_err:+.2f} pp vs retain",
            delta_color="inverse",
        )
    else:
        c5.metric("Acquisitions", f"{len(ACQUISITION_REGISTRY)}", "Single & Multi-Obj")

    st.markdown("### Unified Workspace Map")
    w1, w2, w3 = st.columns(3)
    with w1:
        st.markdown(
            """
            <div class="omni-card">
                <span class="omni-pill">Interactive</span><strong>Live BO &amp; Noise Playground</strong>
                <p style="margin:0.45rem 0 0 0;font-size:0.88rem;color:#475569;">
                    Run live closed-loop optimizations on all 28 EDBO tasks. Compare Matérn GP, Role-Mix GP,
                    Cross-Substrate Pretrained MLP Priors, and Direct MLPs with real-time noise pulses and remediation rules.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="omni-card">
                <span class="omni-pill">Suites 01–05</span><strong>Noise &amp; Remediation Benchmarks</strong>
                <p style="margin:0.45rem 0 0 0;font-size:0.88rem;color:#475569;">
                    Explore the 10-level × 7-week noise gradient heatmap, 32-seed acquisition factorials,
                    timing asymmetry, and 70-scenario flagged-batch remediation comparisons with 95% CIs.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with w2:
        st.markdown(
            """
            <div class="omni-card">
                <span class="omni-pill">Suites 06–10</span><strong>Surrogates &amp; Transfer Benchmarks</strong>
                <p style="margin:0.45rem 0 0 0;font-size:0.88rem;color:#475569;">
                    Inspect EI exploitation–exploration decomposition, Direct MLP vs. GP failures,
                    adaptive prior weight α̂ trajectories, and all 418 External Amide HTE transfer pairs.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="omni-card">
                <span class="omni-pill">Workbench v6</span><strong>Fixed-Substrate SMBO Studio</strong>
                <p style="margin:0.45rem 0 0 0;font-size:0.88rem;color:#475569;">
                    Manage real human-in-the-loop campaigns, upload custom candidate grids, compare Ordinary /
                    Role-Mix / Signed GP proposals side-by-side, and inspect plugin adapters.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with w3:
        st.markdown(
            """
            <div class="omni-card">
                <span class="omni-pill">Workbench v12</span><strong>Whole-Curve Multi-Obj Studio</strong>
                <p style="margin:0.45rem 0 0 0;font-size:0.88rem;color:#475569;">
                    Explore 4 synthetic 5-point yield–time kinetic worlds (40–120 min), Pareto fronts,
                    hypervolume trajectories, and the 4 GP × whole-curve MC-NEHVI / qLogNEHVI matrix.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        caps = env_capabilities()
        bo_ready = caps["botorch"] and caps["gpytorch"] and caps["torch"]
        pill = (
            '<span class="omni-pill">Full BoTorch Engine Active</span>'
            if bo_ready
            else '<span class="omni-pill-warn">Core NumPy/SciPy Mode (BoTorch optional)</span>'
        )
        st.markdown(
            f"""
            <div class="omni-card">
                {pill}<strong>Runtime Capabilities</strong>
                <p style="margin:0.45rem 0 0 0;font-size:0.88rem;color:#475569;">
                    Core Playground &amp; all 10 Benchmark Explorers run natively on NumPy/SciPy/scikit-learn.
                    Live BoTorch fitting in v6/v12 Studios activates automatically when <code>torch</code>,
                    <code>gpytorch</code>, and <code>botorch</code> are present.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Headline cross-benchmark visual summary (live Plotly from CSVs)
    st.markdown("### Headline Empirical Findings (Live from Benchmark Reports)")
    col_l, col_r = st.columns(2)

    with col_l:
        try:
            fr = load_benchmark_csv("05_noise_compensation", "final_reporting.csv")
            sub = fr[fr["flagged_week"] == 7].copy()
            fig = go.Figure()
            for idx, strat in enumerate(["keep_raw", "keep_gp", "discard_raw_at_end", "discard_gp_at_end"]):
                s = sub[sub["strategy"] == strat].sort_values("sigma")
                if s.empty:
                    continue
                fig.add_trace(
                    go.Scatter(
                        x=s["sigma"],
                        y=s["gap"],
                        mode="lines+markers",
                        name=pretty_label(strat),
                        line=dict(color=color_for(strat, idx), width=2.5),
                        marker=dict(size=6),
                    )
                )
            style_plotly(fig, "Late-Round Noise (Week 7): Final Selection Error vs. σ", height=360)
            fig.update_xaxes(title_text="Injected Week-7 Label Noise σ (pp)")
            fig.update_yaxes(title_text="Final Selection Error (pp, lower is better)")
            st.plotly_chart(fig, use_container_width=True)
        except Exception as exc:
            st.info(f"Could not load Suite 05 headline chart: {exc}")

    with col_r:
        try:
            am = load_benchmark_csv("10_external_amide_hte", "summary.csv")
            sub = am[(am["initialization"] == "pooled") & (am["scenario"] == "clean")].copy()
            fig2 = go.Figure()
            for idx, pol in enumerate(["constant", "half_mlp", "fit_first10", "full_mlp"]):
                s = sub[sub["policy"] == pol].sort_values("budget")
                if s.empty:
                    continue
                fig2.add_trace(
                    go.Scatter(
                        x=s["budget"],
                        y=s["gap_pp"],
                        mode="lines+markers",
                        name=pretty_label(pol),
                        line=dict(color=color_for(pol, idx), width=2.5),
                        marker=dict(size=6),
                    )
                )
            style_plotly(fig2, "External Amide HTE (418 Substrate Pairs): Pretrained Prior Speedup", height=360)
            fig2.update_xaxes(title_text="Cumulative Reactions Evaluated")
            fig2.update_yaxes(title_text="Mean Discovery Gap (pp, lower is better)")
            st.plotly_chart(fig2, use_container_width=True)
        except Exception as exc:
            st.info(f"Could not load Suite 10 headline chart: {exc}")

    # Unified Model, Acquisition & Benchmark Registries
    tab_m, tab_a, tab_b, tab_env, tab_docs = st.tabs(
        [
            "Surrogate Model Registry (7)",
            "Acquisition Policies (7)",
            "Benchmark Suites (10)",
            "Environment & Assets",
            "Research Summary Doc",
        ]
    )

    with tab_m:
        df_m = pd.DataFrame(MODEL_REGISTRY)
        fam_filter = st.multiselect(
            "Filter by surrogate family",
            options=sorted(df_m["family"].unique()),
            default=sorted(df_m["family"].unique()),
            key="overview_model_fam",
        )
        st.dataframe(
            df_m[df_m["family"].isin(fam_filter)][
                ["name", "family", "structure", "live_playground", "workbench", "takeaway"]
            ],
            hide_index=True,
            use_container_width=True,
        )

    with tab_a:
        st.dataframe(
            pd.DataFrame(ACQUISITION_REGISTRY)[["name", "batch_mechanism", "domain", "takeaway"]],
            hide_index=True,
            use_container_width=True,
        )

    with tab_b:
        st.dataframe(
            pd.DataFrame(BENCHMARK_REGISTRY)[["title", "scope", "focus"]],
            hide_index=True,
            use_container_width=True,
        )

    with tab_env:
        caps = env_capabilities()
        cap_df = pd.DataFrame(
            [{"Package": k, "Installed": "Available" if v else "Not installed"} for k, v in caps.items()]
        )
        c_left, c_right = st.columns([1, 2])
        with c_left:
            st.dataframe(cap_df, hide_index=True, use_container_width=True)
        with c_right:
            assets = available_assets()
            if assets:
                chosen = st.selectbox("Inspect curated repository figure (`assets/`)", [p.name for p in assets])
                st.image(str(next(p for p in assets if p.name == chosen)), use_container_width=True)
            else:
                st.info("No PNG assets found in `assets/`.")

    with tab_docs:
        st.markdown(load_doc_markdown("RESEARCH_SUMMARY.md"))
