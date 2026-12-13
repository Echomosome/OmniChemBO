"""One bounded L-BFGS polish of an already initialized model, without retries.

The call budget is enforced inside the closure, including line-search trials.
Only explicitly identified numerical failures are recovered; programming errors
are re-raised after restoring the best state.
"""
from __future__ import annotations

from copy import deepcopy
import math
from numbers import Integral

import torch
from linear_operator.utils.errors import NanError, NotPSDError


class EvaluationBudgetReached(Exception):
    """Internal bounded-stop sentinel, not a numerical model failure."""


class NonfiniteEvaluation(FloatingPointError):
    """A counted objective or gradient evaluation was nonfinite."""


def polish(model, objective, initial_best_loss, evaluation_cap=120, max_iterations=60):
    """Refine raw parameters and restore the best finite evaluated state.

``initial_best_loss`` is the already evaluated objective of the starting model.
No uncounted score or gradient evaluations are made for final diagnostics.
The first closure recomputes that state and consumes one budget unit.
"""
    for value, name, upper in ((evaluation_cap, "evaluation_cap", 120),
                               (max_iterations, "max_iterations", 60)):
        if isinstance(value, bool) or not isinstance(value, Integral) or not 1 <= value <= upper:
            raise ValueError(f"{name} must be an integer between 1 and {upper}.")
    if not math.isfinite(initial_best_loss):
        raise ValueError("The initial best objective must be finite.")
    parameters = [p for p in model.parameters() if p.requires_grad]
    if not parameters:
        raise ValueError("No trainable parameters.")
    optimizer = torch.optim.LBFGS(parameters, lr=1.0, max_iter=int(max_iterations),
                                  max_eval=int(evaluation_cap), history_size=10,
                                  tolerance_grad=1e-5, tolerance_change=1e-9,
                                  line_search_fn="strong_wolfe")
    best_loss, best_state = float(initial_best_loss), deepcopy(model.state_dict())
    best_evaluation, best_gradient = None, None
    evaluations, gradients, history, outcomes = 0, 0, [], []
    reason, failure = "optimizer_returned", None

    def closure():
        nonlocal evaluations, gradients, best_loss, best_state, best_evaluation, best_gradient
        if evaluations >= evaluation_cap:
            raise EvaluationBudgetReached()
        evaluations += 1
        outcome = dict(evaluation=evaluations, objective=None, gradient_finite=False,
                       gradient_inf=None, status="evaluation_started")
        outcomes.append(outcome)
        optimizer.zero_grad(set_to_none=True)
        loss = objective()
        if loss.numel() != 1:
            raise ValueError("The fitting objective must be scalar.")
        if not bool(torch.isfinite(loss)):
            outcome["status"] = "nonfinite_objective"
            raise NonfiniteEvaluation("Nonfinite objective during L-BFGS polish.")
        value = float(loss.detach())
        outcome["objective"] = value
        loss.backward()
        gradients += 1
        active = [p.grad.detach() for p in parameters if p.grad is not None]
        if not active:
            raise ValueError("The fitting objective has no parameter gradients.")
        if any(not bool(torch.isfinite(g).all()) for g in active):
            outcome["status"] = "nonfinite_gradient"
            raise NonfiniteEvaluation("Nonfinite gradient during L-BFGS polish.")
        gradient = max(float(g.abs().max()) for g in active)
        history.append(value)
        outcome.update(status="finite", gradient_finite=True, gradient_inf=gradient)
        if value < best_loss:
            best_loss, best_state = value, deepcopy(model.state_dict())
            best_evaluation, best_gradient = evaluations, gradient
        elif evaluations == 1 and value == best_loss:
            # Equality is expected at the unchanged starting model. Its gradient
            # belongs to the restored state, without a free diagnostic call.
            best_gradient = gradient
        return loss

    try:
        optimizer.step(closure)
        state = optimizer.state[parameters[0]]
        if evaluations >= evaluation_cap:
            reason = "evaluation_budget_exhausted"
        elif int(state.get("n_iter", 0)) >= max_iterations:
            reason = "iteration_budget_exhausted"
        elif best_gradient is not None and best_gradient <= 1e-5:
            reason = "raw_gradient_tolerance"
        # Otherwise PyTorch returned on a progress/line-search tolerance; it
        # exposes no exact reason. Do not manufacture a convergence assertion.
    except EvaluationBudgetReached:
        reason = "evaluation_budget_exhausted"
    except (NonfiniteEvaluation, NotPSDError, NanError, torch.linalg.LinAlgError) as exc:
        reason = "numerical_failure_restored_best"
        failure = {"type": type(exc).__name__, "message": str(exc)}
        if outcomes and outcomes[-1]["status"] == "evaluation_started":
            outcomes[-1]["status"] = "numerical_exception"
    finally:
        model.load_state_dict(best_state)
        optimizer.zero_grad(set_to_none=True)
    state = optimizer.state[parameters[0]]
    return dict(
        polish_evaluation_cap=int(evaluation_cap), polish_objective_evaluations=evaluations,
        polish_gradient_evaluations=gradients, polish_loss_history=history,
        polish_evaluation_outcomes=outcomes,
        invalid_evaluation_indices=[r["evaluation"] for r in outcomes if r["status"] != "finite"],
        optimizer_iterations=int(state.get("n_iter", 0)), optimizer_iteration_cap=int(max_iterations),
        termination_reason=reason, numerical_failure=failure,
        best_polish_evaluation=best_evaluation, best_gradient_inf=best_gradient,
        gradient_parameterization="raw unconstrained parameters",
        warmup_best_objective=float(initial_best_loss), best_objective=best_loss,
        objective_improvement=float(initial_best_loss) - best_loss,
        optimizer="torch.optim.LBFGS", history_size=10, line_search="strong_wolfe",
        global_convergence_proven=False, extra_diagnostic_evaluations=0,
    )
