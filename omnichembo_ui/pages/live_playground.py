"""Page 2: Live Interactive BO, Transfer-Prior & Noise Remediation Simulator."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from omnichembo_ui.data_loaders import load_edbo_catalog, load_edbo_task
from omnichembo_ui.live_simulator import (
    ACQUISITION_OPTIONS,
    NOISE_MODES,
    REMEDIATION_OPTIONS,
    SURROGATE_OPTIONS,
    SimulationConfig,
    SimulationResult,
    run_live_simulation,
)
from omnichembo_ui.theme import PALETTE, color_for, pretty_label, style_plotly


def _render_results(st: Any, results: list[SimulationResult], task_name: str, noise_mode: str, noise_round: int) -> None:
    task = load_edbo_task(task_name)
    goal = float(task["truth"].max())

    # Summary KPI cards
    summary_rows = []
    for res in results:
        last = res.history.iloc[-1]
        r3 = res.history[res.history["round"] == min(3, len(res.history))].iloc[0]
        summary_rows.append(
            {
                "Strategy": res.config.label,
                "Surrogate": SURROGATE_OPTIONS.get(res.config.surrogate, res.config.surrogate),
                "Acquisition": ACQUISITION_OPTIONS.get(res.config.acquisition, res.config.acquisition),
                "Remediation": REMEDIATION_OPTIONS.get(res.config.remediation, res.config.remediation),
                "Round-3 Gap (pp)": round(float(r3["discovery_gap_pp"]), 2),
                "Final Discovery Gap (pp)": round(float(last["discovery_gap_pp"]), 2),
                "Raw Selection Err (pp)": round(float(last["raw_selection_error_pp"]), 2),
                "GP Mean Selection Err (pp)": round(float(last["gp_selection_error_pp"]), 2),
                "Best Visited (%)": round(float(last["true_best_visited"]), 2),
                "Prior α": round(float(res.alpha_used), 3) if res.alpha_used is not None else "—",
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    best_row = summary_df.sort_values("Final Discovery Gap (pp)").iloc[0]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Task Pool Size", f"{len(task['truth'])}", pretty_label(task["family"]))
    m2.metric("Oracle Max Yield", f"{goal:.2f}%", f"Median {float(np.median(task['truth'])):.1f}%")
    m3.metric("Lowest Discovery Gap", f"{best_row['Final Discovery Gap (pp)']:.2f} pp", str(best_row["Strategy"]))
    m4.metric("Best Visited Yield", f"{best_row['Best Visited (%)']:.2f}%", f"Hit ≤1 pp: {'Yes' if best_row['Final Discovery Gap (pp)'] <= 1.0 else 'No'}")

    # Notes from cross-substrate priors
    seen_notes = []
    for res in results:
        for note in res.notes:
            if note not in seen_notes:
                seen_notes.append(note)
    if seen_notes:
        st.caption(" · ".join(seen_notes))

    # Charts Row 1: Discovery Gap & Selection Error
    c1, c2 = st.columns(2)
    with c1:
        fig_gap = go.Figure()
        for idx, res in enumerate(results):
            color = color_for(res.config.surrogate if len({r.config.surrogate for r in results}) > 1 else res.config.remediation, idx)
            fig_gap.add_trace(
                go.Scatter(
                    x=res.history["n_observed"],
                    y=res.history["discovery_gap_pp"],
                    mode="lines+markers",
                    name=res.config.label,
                    line=dict(color=color, width=2.5),
                    marker=dict(size=7),
                )
            )
        if noise_mode in ("single_pulse", "batch_bias", "single_outlier") and len(results[0].history) >= noise_round:
            x_noise = int(results[0].history[results[0].history["round"] == noise_round]["n_observed"].iloc[0])
            fig_gap.add_vline(
                x=x_noise,
                line_dash="dot",
                line_color=PALETTE["crimson"],
                annotation_text=f"Noise injected (R{noise_round})",
                annotation_position="top right",
            )
        style_plotly(fig_gap, "Discovery Gap vs. Cumulative Evaluations (Lower = Better)", height=390)
        fig_gap.update_xaxes(title_text="Cumulative Reactions Evaluated")
        fig_gap.update_yaxes(title_text="Discovery Gap (pp)")
        st.plotly_chart(fig_gap, use_container_width=True)

    with c2:
        err_metric = st.radio(
            "Final Selection Error Definition",
            ["raw_selection_error_pp", "gp_selection_error_pp"],
            format_func=lambda k: "Raw Observed Argmax Error (pp)" if k.startswith("raw") else "GP Posterior Mean Argmax Error (pp)",
            horizontal=True,
            key="live_err_metric",
        )
        fig_err = go.Figure()
        for idx, res in enumerate(results):
            color = color_for(res.config.surrogate if len({r.config.surrogate for r in results}) > 1 else res.config.remediation, idx)
            fig_err.add_trace(
                go.Scatter(
                    x=res.history["n_observed"],
                    y=res.history[err_metric],
                    mode="lines+markers",
                    name=res.config.label,
                    line=dict(color=color, width=2.5),
                    marker=dict(size=7),
                )
            )
        style_plotly(fig_err, "Final Selection Error Across Rounds (Lower = Better)", height=350)
        fig_err.update_xaxes(title_text="Cumulative Reactions Evaluated")
        fig_err.update_yaxes(title_text="Selection Error (pp)")
        st.plotly_chart(fig_err, use_container_width=True)

    st.markdown("#### Paired Summary Table")
    st.dataframe(summary_df, hide_index=True, use_container_width=True)

    # Posterior calibration scatter inspector
    st.markdown("#### Surrogate Posterior Inspection (Final Round)")
    pick_label = st.selectbox(
        "Inspect final posterior predictions for strategy",
        [r.config.label for r in results],
        key="live_inspect_strategy",
    )
    chosen_res = next(r for r in results if r.config.label == pick_label)
    visited_mask = np.zeros(len(task["truth"]), dtype=bool)
    visited_mask[chosen_res.visited_indices] = True

    fig_cal = go.Figure()
    unv = ~visited_mask
    if np.any(unv):
        fig_cal.add_trace(
            go.Scatter(
                x=task["truth"][unv],
                y=chosen_res.final_mean[unv],
                mode="markers",
                name="Unvisited candidates",
                marker=dict(color="#94A3B8", size=6, opacity=0.55),
                text=[f"ID: {i}<br>SD: {s:.1f} pp" for i, s in zip(task["ids"][unv], chosen_res.final_sd[unv])],
                hovertemplate="True: %{x:.1f}%<br>Pred: %{y:.1f}%<br>%{text}<extra></extra>",
            )
        )
    if np.any(visited_mask):
        fig_cal.add_trace(
            go.Scatter(
                x=task["truth"][visited_mask],
                y=chosen_res.final_mean[visited_mask],
                mode="markers",
                name="Evaluated candidates",
                marker=dict(color=PALETTE["teal"], size=9, line=dict(width=1, color="#FFFFFF")),
                text=[f"ID: {i}<br>SD: {s:.1f} pp" for i, s in zip(task["ids"][visited_mask], chosen_res.final_sd[visited_mask])],
                hovertemplate="True: %{x:.1f}%<br>Pred: %{y:.1f}%<br>%{text}<extra></extra>",
            )
        )
    lo = float(min(task["truth"].min(), chosen_res.final_mean.min())) - 2.0
    hi = float(max(task["truth"].max(), chosen_res.final_mean.max())) + 2.0
    fig_cal.add_trace(
        go.Scatter(
            x=[lo, hi],
            y=[lo, hi],
            mode="lines",
            name="Ideal y = x",
            line=dict(color=PALETTE["navy"], dash="dash", width=1.5),
        )
    )
    style_plotly(fig_cal, f"Predicted vs. True Yield — {chosen_res.config.label}", height=380)
    fig_cal.update_xaxes(title_text="True Reaction Yield (%)")
    fig_cal.update_yaxes(title_text="Surrogate Posterior Mean (%)")
    st.plotly_chart(fig_cal, use_container_width=True)

    with st.expander("Per-Round Trajectory Details & CSV Export"):
        st.dataframe(chosen_res.history, hide_index=True, use_container_width=True)
        st.download_button(
            "Download Trajectory CSV",
            chosen_res.history.to_csv(index=False).encode("utf-8"),
            file_name=f"omnichembo_live_{task_name}.csv",
            mime="text/csv",
            key="live_download_csv",
        )


def render(st: Any) -> None:
    st.markdown('<div class="omni-eyebrow">INTERACTIVE LIVE SIMULATOR · 28 PUBLIC EDBO TASKS</div>', unsafe_allow_html=True)
    st.title("Live BO, Transfer-Prior & Noise Remediation Playground")
    st.write(
        "Run live paired closed-loop optimizations directly in your browser using the exact Matérn 5/2 GP, "
        "Role-Mix GP, Cross-Substrate Pretrained MLP/Ridge Priors, Direct Small-Data MLPs, and remediation "
        "policies studied across OmniChemBO."
    )

    catalog = load_edbo_catalog()
    if not catalog:
        st.error("EDBO task catalog not found under `data/edbo_28tasks/catalog.json`.")
        return

    families = sorted({item["family"] for item in catalog})
    c1, c2, c3, c4 = st.columns([1.3, 1.8, 1.0, 1.0])
    family = c1.selectbox(
        "Reaction Family",
        families,
        format_func=pretty_label,
        index=families.index("suzuki") if "suzuki" in families else 0,
        key="live_family",
    )
    fam_tasks = [item["task"] for item in catalog if item["family"] == family]
    task_name = c2.selectbox("Reaction Task", fam_tasks, key="live_task")
    init_mode = c3.selectbox("Initialization", ["kmeans", "random"], format_func=lambda s: "K-means++" if s == "kmeans" else "Random", key="live_init")
    seed = int(c4.number_input("Paired Seed", min_value=0, max_value=99999, value=6200, step=1, key="live_seed"))

    p1, p2, p3 = st.columns([1.0, 1.0, 2.0])
    batch_size = int(p1.slider("Batch Size (q)", 4, 20, 10, key="live_batch"))
    rounds = int(p2.slider("Optimization Rounds", 3, 10, 7, key="live_rounds"))
    arena_mode = p3.radio(
        "Comparison Arena",
        ["model_arena", "remediation_arena"],
        format_func=lambda m: "Compare Surrogates & Acquisitions" if m == "model_arena" else "Compare Flagged-Batch Remediation Policies",
        horizontal=True,
        key="live_arena_mode",
    )

    st.markdown("#### Noise Injection Controls")
    n1, n2, n3 = st.columns([1.6, 1.2, 1.2])
    default_noise_idx = 1 if arena_mode == "remediation_arena" else 0
    noise_mode = n1.selectbox(
        "Noise Mechanism",
        list(NOISE_MODES.keys()),
        index=default_noise_idx,
        format_func=lambda k: NOISE_MODES[k],
        key="live_noise_mode",
    )
    sigma_label = "Shift Δ (pp)" if noise_mode in ("batch_bias", "single_outlier") else "Noise SD σ (pp)"
    min_sig = -50.0 if noise_mode in ("batch_bias", "single_outlier") else 0.0
    default_sig = -20.0 if noise_mode in ("batch_bias", "single_outlier") else (20.0 if noise_mode != "clean" else 0.0)
    noise_sigma = float(n2.slider(sigma_label, min_sig, 100.0, default_sig, step=5.0, key="live_noise_sigma"))
    noise_round = int(n3.slider("Injection / Flagged Round", 1, rounds, min(2, rounds), key="live_noise_round"))

    configs: list[SimulationConfig] = []
    if arena_mode == "model_arena":
        s1, s2, s3 = st.columns([2.2, 1.3, 1.3])
        chosen_surrogates = s1.multiselect(
            "Surrogates to Compare (paired on same initial batch & noise draw)",
            list(SURROGATE_OPTIONS.keys()),
            default=["ordinary_gp", "role_mix_gp", "mlp_prior_half", "random_feature_mlp", "random"],
            format_func=lambda k: SURROGATE_OPTIONS[k],
            key="live_surrogates",
        )
        acquisition = s2.selectbox(
            "Acquisition Policy",
            list(ACQUISITION_OPTIONS.keys()),
            index=0,
            format_func=lambda k: ACQUISITION_OPTIONS[k],
            key="live_acq",
        )
        remediation = s3.selectbox(
            "Flagged-Batch Handling",
            list(REMEDIATION_OPTIONS.keys()),
            index=0,
            format_func=lambda k: REMEDIATION_OPTIONS[k],
            key="live_rem_single",
        )
        for surr in chosen_surrogates:
            configs.append(
                SimulationConfig(
                    task_name=task_name,
                    surrogate=surr,
                    acquisition="random" if surr == "random" else acquisition,
                    initialization=init_mode,
                    batch_size=batch_size,
                    rounds=rounds,
                    seed=seed,
                    noise_mode=noise_mode,
                    noise_sigma=noise_sigma,
                    noise_round=noise_round,
                    remediation=remediation,
                    label=SURROGATE_OPTIONS[surr],
                )
            )
    else:
        r1, r2, r3 = st.columns([1.4, 1.4, 2.2])
        surrogate = r1.selectbox(
            "Fixed Surrogate",
            [k for k in SURROGATE_OPTIONS if k != "random"],
            index=0,
            format_func=lambda k: SURROGATE_OPTIONS[k],
            key="live_rem_surrogate",
        )
        acquisition = r2.selectbox(
            "Acquisition Policy",
            [k for k in ACQUISITION_OPTIONS if k != "random"],
            index=0,
            format_func=lambda k: ACQUISITION_OPTIONS[k],
            key="live_rem_acq",
        )
        chosen_rems = r3.multiselect(
            "Remediation Policies to Compare",
            list(REMEDIATION_OPTIONS.keys()),
            default=["keep", "keep_once", "defer", "exclude", "downweight"],
            format_func=lambda k: REMEDIATION_OPTIONS[k],
            key="live_rems",
        )
        for rem in chosen_rems:
            configs.append(
                SimulationConfig(
                    task_name=task_name,
                    surrogate=surrogate,
                    acquisition=acquisition,
                    initialization=init_mode,
                    batch_size=batch_size,
                    rounds=rounds,
                    seed=seed,
                    noise_mode=noise_mode,
                    noise_sigma=noise_sigma,
                    noise_round=noise_round,
                    remediation=rem,
                    label=REMEDIATION_OPTIONS[rem],
                )
            )

    run_clicked = st.button("Run Paired Simulation", type="primary", disabled=not configs, key="live_run_btn")
    if run_clicked and configs:
        with st.spinner("Running paired closed-loop simulations..."):
            results = [run_live_simulation(cfg) for cfg in configs]
        st.session_state["live_sim_bundle"] = (task_name, noise_mode, noise_round, results)

    bundle = st.session_state.get("live_sim_bundle")
    if bundle:
        b_task, b_mode, b_round, b_results = bundle
        _render_results(st, b_results, b_task, b_mode, b_round)
    else:
        st.info("Configure your task, surrogates, and optional noise pulse above, then click **Run Paired Simulation**.")
