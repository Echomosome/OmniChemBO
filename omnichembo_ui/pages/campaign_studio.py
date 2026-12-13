"""Page 5: Fixed-Substrate SMBO Campaign Studio (integrating workbench/fixed_substrate_v6)."""

from __future__ import annotations

import io
import json
from typing import Any

import numpy as np
import pandas as pd

from omnichembo_ui.data_loaders import (
    V6_ROOT,
    ensure_sys_path,
    env_capabilities,
    load_edbo_catalog,
    load_edbo_task,
)
from omnichembo_ui.live_simulator import (
    compute_gp_kernels,
    select_initial_batch,
    _gp_posterior,
    _select_batch_kb,
)
from omnichembo_ui.theme import PALETTE, pretty_label, style_plotly


def _v6_specs_table() -> pd.DataFrame:
    ensure_sys_path(V6_ROOT)
    from workbench import registry  # type: ignore

    specs = registry.defaults()
    return pd.DataFrame(
        [
            {
                "Spec ID": s["id"],
                "Display Name": s["name"],
                "Encoding": s["encoding"],
                "Method": s["method"],
                "Backend": s["backend"],
            }
            for s in specs
        ]
    )


def _init_session_campaign(st: Any, task_name: str, batch_size: int, init_mode: str, seed: int) -> None:
    task = load_edbo_task(task_name)
    st.session_state["v6_campaign"] = {
        "task_name": task_name,
        "family": task["family"],
        "batch_size": batch_size,
        "init_mode": init_mode,
        "seed": seed,
        "round": 0,
        "observed_ids": [],
        "observed_yields": [],
        "observed_rounds": [],
        "pending_ids": [],
        "pending_model": "",
        "reveal_history": [],
    }


def _propose_next_batch(
    campaign: dict[str, Any],
    surrogate_choice: str,
    acquisition_choice: str,
    use_botorch: bool,
) -> tuple[list[str], dict[str, Any] | None]:
    task = load_edbo_task(campaign["task_name"])
    ids = task["ids"]
    id_to_idx = {str(cid): i for i, cid in enumerate(ids)}
    q = int(campaign["batch_size"])
    obs_ids = list(campaign["observed_ids"])
    obs_y = np.asarray(campaign["observed_yields"], dtype=float)
    n_total = len(ids)

    if not obs_ids:
        picks = select_initial_batch(
            campaign["task_name"],
            ids,
            task["initialization"],
            campaign["init_mode"],
            q,
            int(campaign["seed"]),
        )
        return [str(ids[i]) for i in picks], None

    # Use BoTorch v6 UnifiedOptimizer if explicitly selected & available
    if use_botorch and surrogate_choice in ("v6_signed_qlog", "v6_role_mix_qlog", "v6_onehot_qlog", "v6_onehot_eikb"):
        ensure_sys_path(V6_ROOT)
        from bench_v2.optimizer import WeeklyOptimizer  # type: ignore
        from lab_opt.space import Space  # type: ignore

        method_map = {
            "v6_signed_qlog": "signed_qlog",
            "v6_role_mix_qlog": "role_mix_qlog",
            "v6_onehot_qlog": "onehot_qlog",
            "v6_onehot_eikb": "onehot_eikb",
        }
        # Derive genuine per-role categorical identities from DFT descriptor blocks
        x = task["dft"]
        groups = task["groups"] if task["groups"] else [list(range(x.shape[1]))]
        cols_dict: dict[str, Any] = {"experiment_id": ids}
        cat_cols: list[str] = []
        for g_idx, g_cols in enumerate(groups):
            col_name = f"role_{g_idx}"
            sigs = [tuple(np.round(row, 6)) for row in x[:, g_cols]]
            uniq = {sig: f"R{g_idx}_{k:02d}" for k, sig in enumerate(sorted(set(sigs)))}
            cols_dict[col_name] = [uniq[s] for s in sigs]
            cat_cols.append(col_name)
        if len(cat_cols) < 2:
            cols_dict["cond_index"] = np.arange(n_total, dtype=float)
            factors = cat_cols + ["cond_index"]
        else:
            factors = list(cat_cols)
        frame = pd.DataFrame(cols_dict)
        if frame.duplicated(factors).any():
            frame["cond_index"] = np.arange(n_total, dtype=float)
            factors.append("cond_index")
        schema = {
            "group_col": cat_cols[0],
            "factors": factors,
            "categorical": cat_cols,
        }
        space = Space(frame, schema)
        space.z = space.onehot = x
        space.mixed = np.column_stack([x, space.codes])
        space.role_dims = groups
        space.feature_names = (
            task["feature_names"]
            if len(task["feature_names"]) == x.shape[1]
            else [f"f{i}" for i in range(x.shape[1])]
        )
        space.encoding = "dft"

        cfg = {
            "protocol": "weekly-v2",
            "allocation": "global",
            "initial_n": q,
            "batch_size": q,
            "budget": max(len(obs_ids) + q, q * 7),
            "rounds": max((len(obs_ids) + q) // q, 7),
            "fit_steps": 60,
            "mc_samples": 32,
        }
        opt = WeeklyOptimizer(space, method_map[surrogate_choice], cfg, int(campaign["seed"]), obs_ids[:q])
        opt.observations = [
            {"experiment_id": cid, "measurement_id": f"r{r}:{cid}", "yield": float(y)}
            for cid, y, r in zip(obs_ids, obs_y, campaign["observed_rounds"])
        ]
        opt.round = int(campaign["round"])
        opt.pending = []
        pred_dict = None
        if hasattr(opt, "fit"):
            gp = opt.fit()
            if hasattr(gp, "predict"):
                mu, var = gp.predict(range(n_total))
                pred_dict = {"mean": np.asarray(mu, dtype=float), "sd": np.sqrt(np.maximum(np.asarray(var, dtype=float), 0.0))}
        chosen_ids = list(opt.suggest(q))
        return chosen_ids, pred_dict

    # Fast exact NumPy/SciPy GP engine (Ordinary or Role-Mix Matérn 5/2 + EI/Post-EI/UCB)
    kernels = compute_gp_kernels(campaign["task_name"])
    kernel = kernels["role_mix_gp"] if surrogate_choice == "role_mix_gp" else kernels["ordinary_gp"]
    obs_idx = np.asarray([id_to_idx[cid] for cid in obs_ids], dtype=int)
    blocked = np.zeros(n_total, dtype=bool)
    blocked[obs_idx] = True
    prior_vec = np.full(n_total, float(obs_y.mean()), dtype=float)
    mean, var, proj = _gp_posterior(kernel, obs_idx, obs_y, prior_vec)
    incumbent = float(mean[obs_idx].max()) if acquisition_choice == "posterior_ei" else float(obs_y.max())
    tie_order = np.argsort(ids).astype(int)
    rng = np.random.default_rng(int(campaign["seed"]) + 101 * int(campaign["round"]))
    picks = _select_batch_kb(kernel, mean, var, proj, incumbent, blocked, tie_order, acquisition_choice, q, rng)
    return [str(ids[i]) for i in picks], {"mean": mean, "sd": np.sqrt(np.maximum(var, 0.0))}


def render(st: Any) -> None:
    import plotly.graph_objects as go

    st.markdown('<div class="omni-eyebrow">WORKBENCH v6 · FIXED-SUBSTRATE CLOSED-LOOP SMBO STUDIO</div>', unsafe_allow_html=True)
    st.title("Fixed-Substrate SMBO Campaign Studio")
    st.write(
        "Human-in-the-loop batch recommendation studio integrating `workbench/fixed_substrate_v6`. "
        "Create a closed-loop campaign, generate candidate batches, inspect posterior mean ± uncertainty, "
        "upload real yield feedback CSVs (or simulate feedback on public EDBO benchmarks), and manage custom model plugins."
    )

    caps = env_capabilities()
    has_botorch = bool(caps["torch"] and caps["gpytorch"] and caps["botorch"])
    if has_botorch:
        st.success("BoTorch / GPyTorch backend detected — both Fast Matérn GP and Full BoTorch v6 models (Signed GP, Role-Mix qLogNEI, Ordinary qLogNEI) are enabled.")
    else:
        st.info("Running in Core Pure-Python GP mode (Ordinary & Role-Mix Matérn 5/2 + EI/Post-EI/UCB). Install `torch`, `gpytorch`, and `botorch` to additionally enable BoTorch `qLogNEI` and `Signed GP`.")

    tab_loop, tab_registry, tab_plugin = st.tabs(
        [
            "Interactive Human-in-the-Loop Campaign",
            "v6 Model Spec Registry (14 Built-in)",
            "Custom Plugin Interface & Standalone Launch",
        ]
    )

    with tab_loop:
        catalog = load_edbo_catalog()
        task_names = [item["task"] for item in catalog]
        with st.expander("Initialize / Reset Campaign Workspace", expanded="v6_campaign" not in st.session_state):
            c1, c2, c3, c4 = st.columns([2.0, 1.0, 1.0, 1.0])
            sel_task = c1.selectbox("Candidate Space (Public EDBO Task)", task_names, index=0, key="v6_init_task")
            sel_q = int(c2.number_input("Batch Size (q)", 4, 20, 8, key="v6_init_q"))
            sel_init = c3.selectbox("Initial Batch", ["kmeans", "random"], key="v6_init_mode")
            sel_seed = int(c4.number_input("Seed", 0, 99999, 6200, key="v6_init_seed"))
            if st.button("Start New Campaign", type="primary", key="v6_start_btn"):
                _init_session_campaign(st, sel_task, sel_q, sel_init, sel_seed)
                st.session_state.pop("v6_last_pred", None)

        campaign = st.session_state.get("v6_campaign")
        if not campaign:
            st.info("Click **Start New Campaign** above to initialize an interactive closed-loop workspace.")
        else:
            task = load_edbo_task(campaign["task_name"])
            ids = task["ids"]
            truth = task["truth"]
            id_to_idx = {str(cid): i for i, cid in enumerate(ids)}

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Active Pool", campaign["task_name"], f"{len(ids)} candidates")
            k2.metric("Completed Rounds", f"{campaign['round']}", f"{len(campaign['observed_ids'])} evaluated")
            k3.metric("Pending Batch", f"{len(campaign['pending_ids'])}", campaign["pending_model"] or "Idle")
            best_obs = max(campaign["observed_yields"]) if campaign["observed_yields"] else None
            k4.metric("Best Observed Yield", f"{best_obs:.2f}%" if best_obs is not None else "—", pretty_label(campaign["family"]))

            left, right = st.columns([1.15, 1.0])
            with left:
                if campaign["pending_ids"]:
                    st.subheader("Pending Batch Awaiting Experimental Feedback")
                    pending_df = pd.DataFrame(
                        {
                            "experiment_id": campaign["pending_ids"],
                            "measurement_id": [f"r{campaign['round'] + 1}:{cid}" for cid in campaign["pending_ids"]],
                            "yield": [np.nan] * len(campaign["pending_ids"]),
                        }
                    )
                    st.dataframe(pending_df, hide_index=True, use_container_width=True)
                    st.download_button(
                        "Download Pending Feedback CSV Template",
                        pending_df.to_csv(index=False).encode("utf-8"),
                        file_name=f"v6_round{campaign['round'] + 1}_template.csv",
                        mime="text/csv",
                        key="v6_dl_template",
                    )

                    up = st.file_uploader("Upload Completed Yield CSV (`experiment_id`, `yield`)", type=["csv"], key=f"v6_up_{campaign['round']}")
                    b_col1, b_col2 = st.columns(2)
                    if up is not None and b_col1.button("Commit Uploaded CSV Results", type="primary", key="v6_commit_up"):
                        df_fb = pd.read_csv(io.BytesIO(up.getvalue()))
                        if not {"experiment_id", "yield"} <= set(df_fb.columns):
                            st.error("CSV must contain `experiment_id` and `yield` columns.")
                        else:
                            lookup = dict(zip(df_fb["experiment_id"].astype(str), pd.to_numeric(df_fb["yield"], errors="raise")))
                            missing = [cid for cid in campaign["pending_ids"] if cid not in lookup or not np.isfinite(lookup[cid])]
                            if missing:
                                st.error(f"Missing or non-finite yields for: {', '.join(missing[:5])}")
                            else:
                                campaign["round"] += 1
                                for cid in campaign["pending_ids"]:
                                    campaign["observed_ids"].append(cid)
                                    campaign["observed_yields"].append(float(lookup[cid]))
                                    campaign["observed_rounds"].append(campaign["round"])
                                campaign["reveal_history"].append(
                                    {"round": campaign["round"], "n": len(campaign["observed_ids"]), "best_observed": max(campaign["observed_yields"])}
                                )
                                campaign["pending_ids"] = []
                                st.rerun()

                    if b_col2.button("Simulate Public Benchmark Feedback (Demo)", key="v6_sim_fb"):
                        campaign["round"] += 1
                        for cid in campaign["pending_ids"]:
                            campaign["observed_ids"].append(cid)
                            campaign["observed_yields"].append(float(truth[id_to_idx[cid]]))
                            campaign["observed_rounds"].append(campaign["round"])
                        campaign["reveal_history"].append(
                            {"round": campaign["round"], "n": len(campaign["observed_ids"]), "best_observed": max(campaign["observed_yields"])}
                        )
                        campaign["pending_ids"] = []
                        st.rerun()
                else:
                    st.subheader("Propose Next Experimental Batch")
                    model_opts = {
                        "ordinary_gp": "Ordinary Matérn 5/2 GP (Fast SciPy)",
                        "role_mix_gp": "Role-Mix Component GP (Fast SciPy)",
                    }
                    if has_botorch:
                        model_opts.update(
                            {
                                "v6_onehot_qlog": "v6 BoTorch · Ordinary GP + qLogNEI",
                                "v6_role_mix_qlog": "v6 BoTorch · Role-Mix GP + qLogNEI",
                                "v6_signed_qlog": "v6 BoTorch · Signed GP + qLogNEI",
                                "v6_onehot_eikb": "v6 BoTorch · Ordinary GP + EI+KB",
                            }
                        )
                    sel_model = st.selectbox("Surrogate Model", list(model_opts.keys()), format_func=lambda k: model_opts[k], key="v6_prop_model")
                    sel_acq = st.selectbox(
                        "Acquisition (Fast SciPy models)",
                        ["ei", "posterior_ei", "ucb", "mean", "variance"],
                        format_func=pretty_label,
                        disabled=sel_model.startswith("v6_"),
                        key="v6_prop_acq",
                    )
                    if st.button("Generate Next Batch Recommendation", type="primary", key="v6_gen_btn"):
                        with st.spinner("Fitting surrogate and selecting next batch..."):
                            picks, pred = _propose_next_batch(campaign, sel_model, sel_acq, use_botorch=has_botorch)
                        campaign["pending_ids"] = picks
                        campaign["pending_model"] = model_opts[sel_model]
                        st.session_state["v6_last_pred"] = pred
                        st.rerun()

            with right:
                if campaign["reveal_history"]:
                    hist_df = pd.DataFrame(campaign["reveal_history"])
                    fig_prog = go.Figure(
                        go.Scatter(
                            x=hist_df["n"],
                            y=hist_df["best_observed"],
                            mode="lines+markers",
                            name="Best Observed Yield (%)",
                            line=dict(color=PALETTE["teal"], width=2.8),
                            marker=dict(size=8),
                        )
                    )
                    style_plotly(fig_prog, "Closed-Loop Campaign Progress", height=320)
                    fig_prog.update_xaxes(title_text="Cumulative Evaluated Reactions")
                    fig_prog.update_yaxes(title_text="Best Observed Yield (%)")
                    st.plotly_chart(fig_prog, use_container_width=True)
                else:
                    st.info("Generate and evaluate Round 1 to display live campaign convergence and surrogate posterior plots.")

                pred = st.session_state.get("v6_last_pred")
                if pred is not None:
                    top_idx = np.argsort(-pred["mean"])[:20]
                    fig_p = go.Figure(
                        go.Bar(
                            x=[str(ids[i]) for i in top_idx],
                            y=pred["mean"][top_idx],
                            error_y=dict(type="data", array=pred["sd"][top_idx], visible=True, color=PALETTE["navy"]),
                            marker_color=[
                                PALETTE["amber"] if str(ids[i]) in campaign["pending_ids"] else PALETTE["teal"]
                                for i in top_idx
                            ],
                        )
                    )
                    style_plotly(fig_p, "Top-20 Candidate Posterior Predictions (Amber = Pending Batch)", height=310)
                    fig_p.update_yaxes(title_text="Predicted Yield ± SD (%)")
                    st.plotly_chart(fig_p, use_container_width=True)

            if campaign["observed_ids"]:
                with st.expander("All Observed Campaign Data & JSON Export"):
                    obs_df = pd.DataFrame(
                        {
                            "round": campaign["observed_rounds"],
                            "experiment_id": campaign["observed_ids"],
                            "observed_yield": campaign["observed_yields"],
                        }
                    ).sort_values("observed_yield", ascending=False)
                    st.dataframe(obs_df, hide_index=True, use_container_width=True)
                    st.download_button(
                        "Export Campaign State JSON",
                        json.dumps(campaign, indent=2).encode("utf-8"),
                        file_name=f"omnichembo_v6_campaign_{campaign['task_name']}.json",
                        mime="application/json",
                        key="v6_export_json",
                    )

    with tab_registry:
        st.subheader("Built-in v6 Fixed-Substrate Model Specifications")
        try:
            st.dataframe(_v6_specs_table(), hide_index=True, use_container_width=True)
        except Exception as exc:
            st.warning(f"Could not inspect v6 registry: {exc}")

    with tab_plugin:
        st.subheader("Custom Model Plugin Adapter Contract")
        st.write(
            "Place a vetted Python module inside `workbench/fixed_substrate_v6/model_plugins/<name>.py` "
            "implementing `build_optimizer(space, method, config, seed)` returning an optimizer with "
            "`suggest(q)`, `observe(rows)`, `recommend()`, and optional `fit().predict(indices)`."
        )
        example_path = V6_ROOT / "model_plugins" / "example.py"
        if example_path.exists():
            st.code(example_path.read_text(encoding="utf-8"), language="python")
        st.markdown("**Standalone v6 Workbench Command** (legacy 6-page local app with background worker jobs):")
        st.code("streamlit run workbench/fixed_substrate_v6/workbench_app.py", language="bash")
