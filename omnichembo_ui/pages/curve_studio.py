"""Page 6: Whole-Curve Multi-Objective GP Studio (integrating workbench/multi_objective_curve_v12)."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from scipy.linalg import cholesky, solve_triangular
from scipy.spatial.distance import cdist

from omnichembo_ui.data_loaders import (
    V12_ROOT,
    ensure_sys_path,
    env_capabilities,
    load_doc_markdown,
)
from omnichembo_ui.theme import PALETTE, color_for, style_plotly

WORLD_DESCRIPTIONS = {
    "fast_plateau": "Fast Plateau — High yields reached early (40–60 min); strong speed advantage.",
    "slow_high_yield": "Slow High-Yield — Partial yield vs. time conflict; steep Pareto frontier.",
    "transient_degradation": "Transient Degradation — Yield peaks mid-run then decays by 120 min (endpoint BO misses optimum!).",
    "induction_regime": "Induction Regime — Nonlinear induction lag before rapid rise; tests non-separable time kernels.",
}


def _load_v12_world(family: str, seed: int) -> dict[str, Any]:
    ensure_sys_path(V12_ROOT)
    from prebench.worlds import make_world  # type: ignore

    return make_world(family, int(seed))


def _fast_curve_bo_preview(
    world: dict[str, Any],
    rounds: int = 5,
    batch_size: int = 6,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Fast pure-NumPy whole-curve multi-objective preview vs. 120-min endpoint BO & Random."""
    ensure_sys_path(V12_ROOT)
    from curve_opt.metrics import curve_metrics, hypervolume  # type: ignore
    from curve_opt.space import BOUNDS, ELECTRODES, NUMERIC  # type: ignore

    frame = pd.DataFrame(world["conditions"])
    truth = np.asarray(world["truth"], dtype=float)
    n = len(frame)

    # Encode 6 factors cleanly (5 scaled numeric + 4 one-hot electrodes)
    num_x = np.column_stack(
        [(frame[k].to_numpy(float) - BOUNDS[k][0]) / (BOUNDS[k][1] - BOUNDS[k][0]) for k in NUMERIC]
    )
    elec_x = np.column_stack([(frame["electrode"].to_numpy() == e).astype(float) for e in ELECTRODES])
    x = np.hstack([num_x, 0.5 * elec_x])

    # Precompute lightweight Matérn 5/2 kernel on conditions
    dist = cdist(x, x) / np.sqrt(x.shape[1])
    r = np.sqrt(5.0) * dist / 0.45
    k_cond = (25.0**2) * (1.0 + r + (r * r) / 3.0) * np.exp(-r)

    rng0 = np.random.default_rng(seed)
    init_idx = rng0.choice(n, size=batch_size, replace=False).tolist()

    def run_policy(mode: str) -> pd.DataFrame:
        obs = list(init_idx)
        blocked = np.zeros(n, dtype=bool)
        blocked[obs] = True
        rng = np.random.default_rng(seed + (11 if mode == "curve" else 23 if mode == "endpoint" else 37))
        rows = []
        for rd in range(1, rounds + 1):
            if rd > 1:
                avail = np.flatnonzero(~blocked)
                if mode == "random":
                    picks = rng.choice(avail, size=min(batch_size, len(avail)), replace=False).tolist()
                else:
                    # Independent multi-output GP across the 5 times sharing k_cond
                    obs_arr = np.asarray(obs, dtype=int)
                    train_k = k_cond[np.ix_(obs_arr, obs_arr)].copy()
                    train_k[np.diag_indices_from(train_k)] += 3.0**2
                    chol = cholesky(train_k, lower=True, check_finite=False)
                    proj = solve_triangular(chol, k_cond[obs_arr, :], lower=True, check_finite=False)
                    var = np.maximum(np.diag(k_cond) - np.einsum("ij,ij->j", proj, proj), 0.0)
                    sd = np.sqrt(var)

                    # Predict all 5 time points simultaneously
                    y_obs = truth[obs_arr]  # (m, 5)
                    means_t = y_obs.mean(axis=0, keepdims=True)
                    alpha = solve_triangular(chol, y_obs - means_t, lower=True, check_finite=False)
                    mu = means_t + proj.T @ alpha  # (n, 5)

                    picks = []
                    cand_mask = blocked.copy()
                    if mode == "endpoint":
                        # Optimize 120-min yield UCB only
                        scores = mu[:, -1] + 1.5 * sd
                        for _ in range(min(batch_size, int((~cand_mask).sum()))):
                            s_masked = np.where(cand_mask, -np.inf, scores)
                            p = int(np.argmax(s_masked))
                            picks.append(p)
                            cand_mask[p] = True
                    else:
                        # Whole-curve greedy UCB-hypervolume marginal gain
                        cur_curves = truth[obs_arr].copy()
                        ucb_curves = mu + 1.2 * sd[:, None]
                        cur_hv = hypervolume(cur_curves)
                        for _ in range(min(batch_size, int((~cand_mask).sum()))):
                            # Fast vectorized HV gain over candidate pool
                            cur_best_t = np.maximum(cur_curves.max(axis=0), 0.0) / 100.0
                            cur_cum = np.maximum.accumulate(cur_best_t)
                            cand_y = np.maximum(ucb_curves, 0.0) / 100.0
                            merged = np.maximum(cand_y, cur_best_t[None, :])
                            merged_cum = np.maximum.accumulate(merged, axis=1)
                            gains = merged_cum @ np.array([0.2, 0.2, 0.2, 0.2, 0.1]) - cur_hv
                            gains = np.where(cand_mask, -np.inf, gains)
                            p = int(np.argmax(gains))
                            picks.append(p)
                            cand_mask[p] = True
                            cur_curves = np.vstack([cur_curves, ucb_curves[p : p + 1]])
                            cur_hv = hypervolume(cur_curves)
                obs.extend(picks)
                blocked[picks] = True

            stats = curve_metrics(truth[obs], truth)
            rows.append(
                {
                    "round": rd,
                    "tubes": len(obs),
                    "hypervolume": stats["hypervolume"],
                    "hvr": stats["hvr"],
                    "best_yield": stats["best_yield"],
                    "best_40min": stats["best_by_time"][0],
                    "best_120min": stats["best_by_time"][-1],
                }
            )
        return pd.DataFrame(rows)

    return {
        "Whole-Curve Multi-Obj GP": run_policy("curve"),
        "120-min Endpoint GP": run_policy("endpoint"),
        "Random Baseline": run_policy("random"),
    }


def render(st: Any) -> None:
    import plotly.graph_objects as go

    st.markdown('<div class="omni-eyebrow">WORKBENCH v12 · WHOLE-CURVE MULTI-OBJECTIVE GP STUDIO</div>', unsafe_allow_html=True)
    st.title("Whole-Curve Multi-Objective Yield–Time GP Studio")
    st.write(
        "Jointly optimize high reaction yield AND short reaction time across 5-point kinetic sampling profiles "
        "(40, 60, 80, 100, 120 min), integrating `workbench/multi_objective_curve_v12` (`prebench`, `curve_opt`, `v12workbench`)."
    )

    ensure_sys_path(V12_ROOT)
    from curve_opt.metrics import curve_metrics, pareto_points  # type: ignore
    from v12workbench.dashboard import (  # type: ignore
        FACTORS,
        TIMES,
        normalize_run,
        progress_frame,
        read_json_bytes,
        research_matrix,
    )

    tab_world, tab_sim, tab_replay, tab_math = st.tabs(
        [
            "Synthetic 5-Point Kinetic Worlds",
            "Live Whole-Curve vs. Endpoint Preview",
            "v7–v12 Run JSON Replay",
            "4 GP × Acquisition Matrix & Math Specs",
        ]
    )

    with tab_world:
        c1, c2 = st.columns([2.2, 1.0])
        family = c1.selectbox(
            "Kinetic Regime Family",
            list(WORLD_DESCRIPTIONS.keys()),
            index=2,
            format_func=lambda k: WORLD_DESCRIPTIONS[k],
            key="v12_world_fam",
        )
        world_seed = int(c2.number_input("World Seed", 0, 999, 0, key="v12_world_seed"))
        world = _load_v12_world(family, world_seed)
        frame = pd.DataFrame(world["conditions"])
        truth = np.asarray(world["truth"], dtype=float)
        stats = curve_metrics(truth, truth)
        p_pts = pareto_points(truth.ravel(), np.tile(TIMES, len(frame)))

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Candidate Recipes", f"{len(frame):,}", "6 factors × 5 times")
        m2.metric("Oracle Max Yield", f"{stats['goal_best_yield']:.2f}%", f"40 min max: {stats['goal_by_time'][0]:.1f}%")
        m3.metric("Oracle Hypervolume", f"{stats['goal_hypervolume']:.4f}", "Ref (0%, 130 min)")
        m4.metric("Pareto-Optimal Points", f"{len(p_pts)}", f"120 min max: {stats['goal_by_time'][-1]:.1f}%")

        col_l, col_r = st.columns([1.25, 1.0])
        with col_l:
            sort_mode = st.radio(
                "Heatmap Top-35 Recipes Sorted By",
                ["Peak Yield Across Times", "Fast 40-min Yield", "Yield Loss (Peak − 120 min)"],
                horizontal=True,
                key="v12_hm_sort",
            )
            if sort_mode == "Peak Yield Across Times":
                order = np.argsort(-truth.max(axis=1))[:35]
            elif sort_mode == "Fast 40-min Yield":
                order = np.argsort(-truth[:, 0])[:35]
            else:
                order = np.argsort(-(truth.max(axis=1) - truth[:, -1]))[:35]

            hover_txt = frame.iloc[order][FACTORS].astype(str).agg(" | ".join, axis=1).to_numpy()
            custom = np.repeat(hover_txt[:, None], 5, axis=1)
            fig_hm = go.Figure(
                go.Heatmap(
                    z=truth[order],
                    x=[f"{int(t)} min" for t in TIMES],
                    y=frame.iloc[order]["recipe_id"].astype(str),
                    customdata=custom,
                    colorscale="Teal",
                    zmin=0,
                    zmax=100,
                    colorbar=dict(title="Yield (%)"),
                    hovertemplate="%{y} · %{x}<br>Yield: %{z:.2f}%<br>%{customdata}<extra></extra>",
                )
            )
            style_plotly(fig_hm, f"Condition × Time Heatmap — {world['world_id']}", height=460)
            fig_hm.update_xaxes(title_text="Sampling Time")
            fig_hm.update_yaxes(title_text="Recipe ID")
            st.plotly_chart(fig_hm, use_container_width=True)

        with col_r:
            # Pareto front + 5-point example trajectories
            fig_pf = go.Figure()
            fig_pf.add_trace(
                go.Scatter(
                    x=p_pts[:, 0],
                    y=p_pts[:, 1],
                    mode="lines+markers",
                    name="True Yield–Time Pareto Front",
                    line=dict(color=PALETTE["teal"], width=2.8),
                    marker=dict(size=9),
                )
            )
            fig_pf.add_trace(
                go.Scatter(
                    x=TIMES,
                    y=stats["goal_by_time"],
                    mode="lines+markers",
                    name="Per-Time Upper Envelope",
                    line=dict(color=PALETTE["navy"], dash="dash", width=2.0),
                )
            )
            style_plotly(fig_pf, "Yield–Time Pareto Frontier", height=240)
            fig_pf.update_xaxes(title_text="Reaction Time (min, lower = better)", dtick=20)
            fig_pf.update_yaxes(title_text="Yield (%)")
            st.plotly_chart(fig_pf, use_container_width=True)

            # Top 5 curves
            top5 = order[:5]
            fig_c = go.Figure()
            for idx, r_i in enumerate(top5):
                fig_c.add_trace(
                    go.Scatter(
                        x=TIMES,
                        y=truth[r_i],
                        mode="lines+markers",
                        name=str(frame.iloc[r_i]["recipe_id"]),
                        line=dict(color=color_for(str(idx), idx), width=2.2),
                    )
                )
            style_plotly(fig_c, "Top-5 Recipe Kinetic Profiles (40–120 min)", height=240)
            fig_c.update_xaxes(title_text="Sampling Time (min)", dtick=20)
            fig_c.update_yaxes(title_text="Yield (%)")
            st.plotly_chart(fig_c, use_container_width=True)

    with tab_sim:
        st.subheader("Live Whole-Curve Multi-Objective GP vs. 120-min Endpoint GP Preview")
        st.write(
            "Demonstrates why whole-curve multi-objective acquisition captures high-yield early-time solutions "
            "(especially under `transient_degradation` and `fast_plateau` worlds) that 120-min endpoint BO overlooks."
        )
        s1, s2, s3 = st.columns(3)
        sim_rounds = int(s1.slider("Rounds", 3, 8, 5, key="v12_sim_rounds"))
        sim_q = int(s2.slider("Tubes per Round", 4, 10, 6, key="v12_sim_q"))
        sim_seed = int(s3.number_input("Seed", 0, 9999, 42, key="v12_sim_seed"))

        if st.button("Run Whole-Curve vs. Endpoint Preview", type="primary", key="v12_run_preview"):
            with st.spinner("Running 5-point kinetic BO comparison..."):
                w = _load_v12_world(family, world_seed)
                st.session_state["v12_preview_res"] = (w["world_id"], _fast_curve_bo_preview(w, sim_rounds, sim_q, sim_seed))

        preview = st.session_state.get("v12_preview_res")
        if preview:
            wid, res_map = preview
            p_l, p_r = st.columns(2)
            with p_l:
                fig_hv = go.Figure()
                for idx, (name, df) in enumerate(res_map.items()):
                    fig_hv.add_trace(
                        go.Scatter(
                            x=df["tubes"],
                            y=df["hvr"],
                            mode="lines+markers",
                            name=name,
                            line=dict(color=color_for(name, idx), width=2.6),
                            marker=dict(size=7),
                        )
                    )
                style_plotly(fig_hv, f"Normalized Hypervolume Regret (HVR ↓) · {wid}", height=360)
                fig_hv.update_xaxes(title_text="Cumulative Reaction Tubes Evaluated")
                fig_hv.update_yaxes(title_text="Normalized Hypervolume Regret")
                st.plotly_chart(fig_hv, use_container_width=True)

            with p_r:
                fig_y = go.Figure()
                for idx, (name, df) in enumerate(res_map.items()):
                    fig_y.add_trace(
                        go.Scatter(
                            x=df["tubes"],
                            y=df["best_yield"],
                            mode="lines+markers",
                            name=name,
                            line=dict(color=color_for(name, idx), width=2.6),
                            marker=dict(size=7),
                        )
                    )
                style_plotly(fig_y, f"Best Observed Yield Across All 5 Times (%) · {wid}", height=360)
                fig_y.update_xaxes(title_text="Cumulative Reaction Tubes Evaluated")
                fig_y.update_yaxes(title_text="Best Yield (%)")
                st.plotly_chart(fig_y, use_container_width=True)
        else:
            st.info("Click **Run Whole-Curve vs. Endpoint Preview** to compare Whole-Curve GP against 120-min Endpoint GP on the active kinetic world.")

    with tab_replay:
        st.subheader("Upload & Inspect Saved v7–v12 Curve Run JSON")
        up = st.file_uploader("Upload a v7–v12 run JSON record", type=["json"], key="v12_upload_json")
        if up is not None:
            try:
                run = read_json_bytes(up.getvalue())
                r_frame, r_truth, r_events = normalize_run(run)
                pf = progress_frame(run, evaluator=False)
                st.success(f"Loaded valid `{run.get('schema')}` record · {len(r_frame)} recipes · {len(r_events)} events · status={run.get('status')}")
                if not pf.empty:
                    fig_r = go.Figure(
                        go.Scatter(x=pf["tubes"], y=pf["best_yield"], mode="lines+markers", name="Best Yield", line=dict(color=PALETTE["teal"], width=2.5))
                    )
                    style_plotly(fig_r, "Uploaded Run Progress", height=320)
                    st.plotly_chart(fig_r, use_container_width=True)
                    st.dataframe(pf, hide_index=True, use_container_width=True)
            except Exception as exc:
                st.error(f"Invalid run JSON: {exc}")
        else:
            st.caption("Accepts plain JSON records adhering to schemas `curve-run-v7-rebuilt` through `curve-run-v12`.")

    with tab_math:
        st.subheader("v12 Research Matrix: 4 GP Structures × Whole-Curve Acquisitions")
        st.dataframe(research_matrix(), hide_index=True, use_container_width=True)

        caps = env_capabilities()
        if caps["botorch"] and caps["gpytorch"] and caps["torch"]:
            st.success("Full BoTorch/GPyTorch engine is available for launching full v12 multi-seed benchmarks.")
        else:
            st.info("Install `torch`, `gpytorch`, and `botorch` to execute full BoTorch qLogNEHVI / MC-NEHVI runs.")
        st.code("streamlit run workbench/multi_objective_curve_v12/workbench_v12.py", language="bash")

        with st.expander("Full Mathematical Specification — `docs/V12_MATH_FINAL.md`"):
            st.markdown(load_doc_markdown("V12_MATH_FINAL.md"))
        with st.expander("Unified Surrogate Math Reference — `docs/MODEL_MATH.md`"):
            st.markdown(load_doc_markdown("MODEL_MATH.md"))
