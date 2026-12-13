"""Automated verification suite for the unified OmniChemBO application."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from omnichembo_ui.data_loaders import (
    BENCHMARK_REGISTRY,
    env_capabilities,
    list_benchmark_csvs,
    load_benchmark_csv,
    load_edbo_catalog,
    load_edbo_task,
)
from omnichembo_ui.live_simulator import SimulationConfig, run_live_simulation
from omnichembo_ui.pages import campaign_studio, curve_studio

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_edbo_catalog_and_tasks_load() -> None:
    catalog = load_edbo_catalog()
    assert len(catalog) == 28
    families = {item["family"] for item in catalog}
    assert {"aryl_amination", "direct_arylation", "suzuki"} <= families

    # Spot-check one task from each reaction family
    for fam in ("aryl_amination", "direct_arylation", "suzuki"):
        sample = next(item["task"] for item in catalog if item["family"] == fam)
        task = load_edbo_task(sample)
        assert len(task["ids"]) == len(task["truth"]) == task["dft"].shape[0]
        assert np.isfinite(task["truth"]).all()
        assert np.isfinite(task["dft"]).all()


def test_all_ten_benchmark_suites_load() -> None:
    assert len(BENCHMARK_REGISTRY) == 10
    for suite in BENCHMARK_REGISTRY:
        sid = suite["id"]
        csvs = list_benchmark_csvs(sid)
        assert len(csvs) >= 1, f"No report CSVs found for {sid}"
        for fname in csvs:
            df = load_benchmark_csv(sid, fname)
            assert len(df) > 0, f"Empty CSV: {sid}/{fname}"


@pytest.mark.parametrize(
    "surrogate,acquisition",
    [
        ("ordinary_gp", "ei"),
        ("role_mix_gp", "posterior_ei"),
        ("mlp_prior_half", "ei"),
        ("mlp_prior_adaptive", "ei"),
        ("ridge_prior", "ucb"),
        ("random_feature_mlp", "mean"),
        ("trained_hidden_mlp", "variance"),
        ("random", "random"),
    ],
)
def test_live_simulator_surrogates_and_acquisitions(surrogate: str, acquisition: str) -> None:
    res = run_live_simulation(
        SimulationConfig(
            task_name="suzuki__s00",
            surrogate=surrogate,
            acquisition=acquisition,
            initialization="kmeans",
            batch_size=8,
            rounds=4,
            seed=6200,
            noise_mode="clean",
            label=f"{surrogate}+{acquisition}",
        )
    )
    assert len(res.history) == 4
    assert np.isfinite(res.history["discovery_gap_pp"]).all()
    assert np.isfinite(res.final_mean).all()
    assert np.isfinite(res.final_sd).all()
    # Discovery gap must be monotonically non-increasing
    gaps = res.history["discovery_gap_pp"].to_numpy()
    assert np.all(np.diff(gaps) <= 1e-9)
    if surrogate == "mlp_prior_adaptive":
        assert res.alpha_used is not None and 0.0 <= res.alpha_used <= 1.0


@pytest.mark.parametrize("remediation", ["keep", "keep_once", "defer", "exclude", "downweight"])
@pytest.mark.parametrize("noise_mode", ["single_pulse", "batch_bias", "single_outlier"])
def test_live_simulator_noise_and_remediation(remediation: str, noise_mode: str) -> None:
    res = run_live_simulation(
        SimulationConfig(
            task_name="aryl_amination__s00",
            surrogate="ordinary_gp",
            acquisition="ei",
            initialization="random",
            batch_size=6,
            rounds=4,
            seed=6201,
            noise_mode=noise_mode,
            noise_sigma=20.0,
            noise_round=2,
            remediation=remediation,
            label=remediation,
        )
    )
    assert len(res.history) == 4
    assert np.isfinite(res.history["raw_selection_error_pp"]).all()
    assert np.isfinite(res.history["gp_selection_error_pp"]).all()


def test_v6_registry_and_v12_curve_integration() -> None:
    v6_df = campaign_studio._v6_specs_table()
    assert len(v6_df) == 14

    for fam in ("fast_plateau", "slow_high_yield", "transient_degradation", "induction_regime"):
        world = curve_studio._load_v12_world(fam, 0)
        assert len(world["conditions"]) == 2160
        assert np.asarray(world["truth"]).shape == (2160, 5)

    world = curve_studio._load_v12_world("transient_degradation", 0)
    preview = curve_studio._fast_curve_bo_preview(world, rounds=3, batch_size=5, seed=7)
    assert set(preview.keys()) == {"Whole-Curve Multi-Obj GP", "120-min Endpoint GP", "Random Baseline"}
    for df in preview.values():
        assert len(df) == 3
        assert np.isfinite(df["hvr"]).all()


@pytest.mark.skipif(not env_capabilities()["streamlit"], reason="streamlit not installed in this Python env")
def test_streamlit_apptest_all_six_pages() -> None:
    from streamlit.testing.v1 import AppTest

    app_file = str(REPO_ROOT / "app.py")
    pages = [
        "Overview & Model Registry",
        "Live BO & Noise Playground",
        "Benchmarks: Noise & Remediation (01–05)",
        "Benchmarks: Surrogates & Transfer (06–10)",
        "Fixed-Substrate SMBO Studio (v6)",
        "Whole-Curve Multi-Obj Studio (v12)",
    ]

    at = AppTest.from_file(app_file, default_timeout=60)
    at.run()
    assert len(at.exception) == 0, f"Overview exception: {at.exception}"
    assert len(at.error) == 0, f"Overview error: {at.error}"

    for page_name in pages:
        at.sidebar.radio(key="omnichembo_nav").set_value(page_name).run()
        assert len(at.exception) == 0, f"{page_name} exception: {at.exception}"
        assert len(at.error) == 0, f"{page_name} error: {at.error}"

    # Exercise Live Playground button click (both Model Arena & Remediation Arena)
    at.sidebar.radio(key="omnichembo_nav").set_value("Live BO & Noise Playground").run()
    at.button(key="live_run_btn").click().run()
    assert len(at.exception) == 0, f"Live Playground run exception: {at.exception}"
    assert len(at.error) == 0, f"Live Playground run error: {at.error}"
    at.radio(key="live_arena_mode").set_value("remediation_arena").run()
    at.button(key="live_run_btn").click().run()
    assert len(at.exception) == 0, f"Live Remediation Arena exception: {at.exception}"
    assert len(at.error) == 0, f"Live Remediation Arena error: {at.error}"

    # Exercise Fixed-Substrate SMBO Studio full closed loop (init -> propose -> simulate feedback -> propose round 2)
    at.sidebar.radio(key="omnichembo_nav").set_value("Fixed-Substrate SMBO Studio (v6)").run()
    at.button(key="v6_start_btn").click().run()
    assert len(at.exception) == 0
    at.button(key="v6_gen_btn").click().run()
    assert len(at.exception) == 0
    at.button(key="v6_sim_fb").click().run()
    assert len(at.exception) == 0
    at.button(key="v6_gen_btn").click().run()
    assert len(at.exception) == 0
    assert len(at.error) == 0

    # Exercise Whole-Curve Multi-Obj Studio live preview button
    at.sidebar.radio(key="omnichembo_nav").set_value("Whole-Curve Multi-Obj Studio (v12)").run()
    at.button(key="v12_run_preview").click().run()
    assert len(at.exception) == 0, f"v12 preview exception: {at.exception}"
    assert len(at.error) == 0, f"v12 preview error: {at.error}"


@pytest.mark.skipif(
    not (env_capabilities()["torch"] and env_capabilities()["gpytorch"] and env_capabilities()["botorch"]),
    reason="BoTorch stack not installed in this Python env",
)
def test_v6_botorch_models_live_proposal() -> None:
    task = load_edbo_task("suzuki__s00")
    camp = {
        "task_name": "suzuki__s00",
        "family": "suzuki",
        "batch_size": 4,
        "init_mode": "kmeans",
        "seed": 6200,
        "round": 1,
        "observed_ids": task["ids"][:4].tolist(),
        "observed_yields": task["truth"][:4].tolist(),
        "observed_rounds": [1] * 4,
        "pending_ids": [],
    }
    for model_key in ("v6_onehot_qlog", "v6_role_mix_qlog", "v6_signed_qlog", "v6_onehot_eikb"):
        picks, pred = campaign_studio._propose_next_batch(camp, model_key, "ei", use_botorch=True)
        assert len(picks) == 4
        assert len(set(picks)) == 4
        assert not (set(picks) & set(camp["observed_ids"]))
        assert pred is not None and len(pred["mean"]) == len(task["ids"])

