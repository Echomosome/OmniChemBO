"""Name GP architecture, fitting and acquisition separately, without changing them.

The V12 research grid is four GP kernels crossed with two whole-curve policies.
Two endpoint-only policies and random are controls, not alternative definitions
of the primary yield-time objective. Implementation delegates to V11 exactly.
"""
from __future__ import annotations

from copy import deepcopy

from v11opt.strategy import (
    MODELS, POLICIES, DEFAULTS,
    catalog as historical_catalog,
    validate_strategy as historical_validate,
    propose_batch as historical_propose,
)

CORE_MODELS = ("ordinary", "role_mix", "signed", "joint_time")
CORE_POLICIES = ("curve_nehvi", "pareto")
BASELINE_ID = "ordinary_curve240"

MODEL_NAMES = {
    "ordinary": "Ordinary GP", "role_mix": "Role-mix GP",
    "signed": "Signed GP", "joint_time": "Joint-time GP", "random": "Random",
}
POLICY_NAMES = {
    "curve_nehvi": "整曲线 MC NEHVI",
    "pareto": "整曲线 BoTorch qLogNEHVI",
    "endpoint": "120 min BoTorch qLogNEI",
}


def _preset(identifier, model, policy="curve_nehvi"):
    name = ("Random · 全候选池随机对照" if model == "random" else
            f"{MODEL_NAMES[model]} · {POLICY_NAMES[policy]} · Adam240 · MC128")
    return dict(id=identifier, name=name, model=model, policy=policy,
                fit_steps=240, mc_samples=128, tau_pp=.5, chunk_size=32,
                fit_method="adam", polish_evals=0)


RESEARCH_PRESETS = tuple(
    _preset(f"{model}_{'curve' if policy == 'curve_nehvi' else 'qlognehvi'}240", model, policy)
    for model in CORE_MODELS for policy in CORE_POLICIES
) + (
    _preset("ordinary_endpoint240", "ordinary", "endpoint"),
    _preset("role_mix_endpoint240", "role_mix", "endpoint"),
    _preset("random", "random"),
)
PRESETS = RESEARCH_PRESETS


def research_catalog():
    """The eleven explicitly budget-matched research presets only."""
    return deepcopy(list(RESEARCH_PRESETS))


def legacy_catalog():
    """All earlier presets, including their unmodified historical IDs."""
    return deepcopy(historical_catalog())


def catalog():
    """Research grid first, then earlier choices not sharing a research ID."""
    ids = {item["id"] for item in RESEARCH_PRESETS}
    return research_catalog() + [item for item in legacy_catalog() if item["id"] not in ids]


def validate_strategy(settings):
    """Resolve exactly the same eight scientific fields as V11."""
    return historical_validate(settings)


def strategy_components(settings):
    """Descriptive metadata only; never an extra fitting/acquisition input."""
    config = validate_strategy(settings)
    random = config["model"] == "random"
    policy = config["policy"]
    objective = ("random selection; yield-time evaluator only" if random else
                 "yield at 120 min" if policy == "endpoint" else
                 "yield-time hypervolume over all five nominal time points")
    implementation = ("seeded complete-pool permutation" if random else {
        "curve_nehvi": "custom exact-grid MC NEHVI, log after averaging",
        "pareto": "botorch.acquisition.multi_objective.logei.qLogNoisyExpectedHypervolumeImprovement",
        "endpoint": "botorch.acquisition.logei.qLogNoisyExpectedImprovement",
        "curve_log_softplus": "historical smooth whole-curve approximation",
        "curve_rb": "historical conditional integration whole-curve policy",
    }[policy])
    return dict(schema="v12_strategy_components_v1",
        gp=dict(kind=config["model"], fitted=not random,
                input_encoding="five normalized operating variables + normalized time + electrode category expanded internally; no DFT"),
        fitting=dict(method=None if random else config["fit_method"],
                     adam_steps=0 if random else config["fit_steps"],
                     polish_evaluation_cap=0 if random else config["polish_evals"],
                     configured_but_unused_for_random=random),
        acquisition=dict(policy="random" if random else policy,
                         implementation=implementation, objective=objective,
                         decision_unit="one physical tube with five observations"),
        numerical_integration=dict(mc_samples=None if random else config["mc_samples"],
                                   physical_experiment_count=False),
        inherited_algorithm_implementation="v11opt.strategy.propose_batch")


def propose_batch(train_X, train_y, tube_ids, candidate_X, X_baseline, q,
                  settings, seed, allowed_callback=None):
    """Delegate unchanged observed-data-only selection and annotate its layers."""
    selected, diagnostics = historical_propose(
        train_X, train_y, tube_ids, candidate_X, X_baseline, q, settings, seed,
        allowed_callback=allowed_callback)
    # A new outer dictionary avoids mutating the historical dispatch result.
    return selected, dict(diagnostics, strategy_components=strategy_components(settings))
