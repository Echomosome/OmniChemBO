"""V12 runner with unchanged V7 controls and durable independent round evidence.

Only selected observations enter fitting. Full lookup curves belong to
the evaluator and result artifact, never to the shared strategy engine.
Synthetic and measured tables have explicit, different provenance. Import has no work
side effects. The campaign orchestrator owns process timeouts and parallelism.
"""
from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
import traceback
import uuid

import numpy as np
import pandas as pd

from curve_opt.runner import _digest, _integer, _jsonable, initial_selection
from curve_opt.space import ELECTRODES, FACTORS, TIMES, encode, feasible_schedule, maximum_tubes, validate_space
from curve_opt.metrics import curve_metrics


def _sync_directory(path):
    """POSIX directory fsync; Windows supports the file fsync used below."""
    if os.name != "nt":
        fd = os.open(str(Path(path)), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _atomic_json(path, value):
    """Fsync then replace, with three bounded PermissionError attempts.

    A failed temporary file is retained as evidence. No write error is ignored.
    This helper changes persistence only, never optimization decisions.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with temp.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(_jsonable(value), stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    for attempt in range(3):
        try:
            os.replace(temp, path)
            _sync_directory(path.parent)
            return
        except PermissionError:
            if attempt == 2:
                raise
            time.sleep(.02 * (2 ** attempt))


def _exclusive_json(path, value):
    """Create one immutable proof, refusing overwrite; verify exact saved bytes.

    A process interruption may leave a partial proof; it remains evidence and
    is never treated as a complete round unless JSON and digest validation pass.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(_jsonable(value), ensure_ascii=False, sort_keys=True,
                     separators=(",", ":"), allow_nan=False).encode("utf-8")
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    _sync_directory(path.parent)
    saved = path.read_bytes()
    if saved != raw:
        raise OSError(f"Immutable proof readback mismatch: {path}")
    return hashlib.sha256(saved).hexdigest()


def _round_checkpoint(path, record):
    """Store all complete revealed events and metrics without full world tables."""
    checkpoint = Path(path).parent / "round_checkpoints" / Path(path).stem / f"round_{record['current_round']:03d}.json"
    evidence = {key: record.get(key) for key in (
        "run_id", "config", "seed", "world_id", "manifest_sha256", "world_sha256",
        "observation_table_sha256", "initial_indices", "selected_indices", "current_round",
        "events", "metrics", "elapsed_seconds", "forecast_checkpoints")}
    evidence.update(schema="curve-v12-round-proof-v1", phase="revealed",
                    previous_checkpoint_sha256=record.get("last_checkpoint_sha256"))
    digest = _exclusive_json(checkpoint, evidence)
    record["last_checkpoint_sha256"] = digest
    record.setdefault("round_checkpoints", []).append({
        "round": record["current_round"],
        "path": str(checkpoint.relative_to(Path(path).parent)), "sha256": digest})


def _forecast_checkpoint(path, record, chosen, positions, forecast, model_diagnostics, observed_hash):
    """Persist predictions before evaluator reveals any new outcomes."""
    checkpoint = Path(path).parent / "forecast_checkpoints" / Path(path).stem / f"round_{record['current_round']:03d}.json"
    evidence = {key: record.get(key) for key in (
        "run_id", "config", "seed", "world_id", "manifest_sha256", "world_sha256",
        "observation_table_sha256", "initial_indices", "current_round")}
    evidence.update(schema="curve-v12-forecast-proof-v1",
                    previous_checkpoint_sha256=record.get("last_checkpoint_sha256"),
                    observed_indices=list(record.get("selected_indices", [])),
                    proposed_indices=list(chosen), selected_positions=list(positions),
                    observations_hash_before=observed_hash, forecast=forecast,
                    model_diagnostics=model_diagnostics)
    digest = _exclusive_json(checkpoint, evidence)
    entry = {"round": record["current_round"],
             "path": str(checkpoint.relative_to(Path(path).parent)), "sha256": digest}
    record["forecast_checkpoints"].append(entry)
    return entry


def _terminal_proof(path, record):
    """Separate terminal state proof after final raw-record persistence."""
    path = Path(path)
    saved = path.read_bytes()
    decoded = json.loads(saved)
    if decoded["status"] != record["status"] or decoded["metrics"] != _jsonable(record["metrics"]):
        raise OSError("Final run record readback differs from in-memory terminal state")
    proof = {key: record.get(key) for key in (
        "run_id", "config", "world_id", "manifest_sha256", "status", "phase",
        "finished_utc", "elapsed_seconds", "selected_indices", "last_checkpoint_sha256", "error")}
    proof.update(schema="curve-v12-terminal-proof-v1", record_file=path.name,
                 record_sha256=hashlib.sha256(saved).hexdigest(), record_bytes=len(saved),
                 rounds_completed=len(record["metrics"]),
                 final_metric=record["metrics"][-1] if record["metrics"] else None,
                 events_count=len(record["events"]))
    return _exclusive_json(path.with_name(path.stem + ".terminal.json"), proof)


def validate_spec(spec):
    if not isinstance(spec, dict):
        raise ValueError("spec must be an object")
    result = dict(model="ordinary", policy="curve_nehvi", initialization="coverage_maximin",
                  initial_n=12, batch_size=10, rounds=4, seed=6100, fit_steps=240,
                  mc_samples=128, domain="free", noise="moderate", settings={}, fit_method="adam", polish_evals=0)
    result.update(spec)
    result.setdefault("variant", "custom")
    result.setdefault("chunk_size", 32)
    result.setdefault("tau_pp", 0.5)
    if not isinstance(result["variant"], str) or not result["variant"].strip():
        raise ValueError("variant must be a nonempty string")
    if isinstance(result["tau_pp"], bool) or not np.isfinite(result["tau_pp"]) or result["tau_pp"] <= 0:
        raise ValueError("tau_pp must be finite and positive")
    result["tau_pp"] = float(result["tau_pp"])
    for field, low, high in (("initial_n", 1, 2160), ("batch_size", 1, 2160),
                            ("rounds", 1, 100), ("seed", 0, 2**31-1),
                            ("fit_steps", 0, 2000), ("mc_samples", 2, 65536), ("chunk_size", 1, 65536)):
        result[field] = _integer(result[field], field, low, high)
    from v12opt.strategy import validate_strategy
    validated_strategy = validate_strategy({k: result[k] for k in ("model", "policy", "fit_steps", "mc_samples", "tau_pp", "chunk_size", "fit_method", "polish_evals")})
    result.update(validated_strategy)
    if result["initialization"] not in {"planned_week1", *(f"{p}_{a}" for p in ("free", "coverage") for a in ("random", "maximin", "kmeans"))}:
        raise ValueError("Unsupported initialization")
    if result["domain"] not in {"free", "device"} or result["noise"] not in {"moderate", "none"}:
        raise ValueError("Unsupported domain or noise mode")
    if not isinstance(result["settings"], dict):
        raise ValueError("settings must be an object")
    if result["domain"] == "device":
        if not result["settings"].get("equal_area_confirmed", False):
            raise ValueError("Device comparison requires explicit equal_area_confirmed=true")
        if result["initialization"] != "planned_week1" or result["initial_n"] != 12:
            raise ValueError("Device comparison uses the planned 12-tube first batch")
    return result


def device_callback(frame, settings):
    """Exact cached count test; no DataFrame construction inside greedy scoring."""
    if not settings.get("equal_area_confirmed", False):
        raise ValueError("Device domain requires equal immersed areas")
    devices = _integer(settings.get("devices", 3), "devices", 1, 100)
    slots = _integer(settings.get("slots_per_device", 5), "slots", 1, 100)
    inventory = settings.get("inventory", {e: 3 for e in ELECTRODES})
    if not isinstance(inventory, dict) or set(inventory) - set(ELECTRODES):
        raise ValueError("Invalid electrode inventory")
    inventory = {e: _integer(inventory.get(e, 0), f"inventory[{e}]", 0, 1000) for e in ELECTRODES}
    categories = frame.electrode.to_numpy()
    keys = ["current_density"] + (["temperature"] if settings.get("share_temperature", True) else [])
    groups = list(map(tuple, frame[keys].to_numpy(float)))

    @lru_cache(maxsize=8192)
    def check(indices):
        if len(set(indices)) != len(indices) or any(i < 0 or i >= len(frame) for i in indices):
            return False
        counts = Counter(categories[i] for i in indices)
        if any(counts[e] > inventory[e] for e in counts):
            return False
        group_sizes = Counter(groups[i] for i in indices)
        return sum((n + slots - 1) // slots for n in group_sizes.values()) <= devices

    return lambda indices: check(tuple(sorted(int(i) for i in indices)))


def _peak_rss_mb():
    try:
        import resource
        size = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return float(size / (1024**2 if sys.platform == "darwin" else 1024))
    except (ImportError, AttributeError):
        return None


def _check_stop(path, start, spec):
    for marker in (path.with_suffix(".STOP"), path.parent / "STOP", path.parent.parent / "STOP"):
        if marker.exists():
            raise InterruptedError(f"Stop requested via {marker.name}")
    if "max_seconds_per_run" in spec and time.monotonic() - start > float(spec["max_seconds_per_run"]):
        raise TimeoutError("Time budget exceeded between optimization phases")


def run_one(world: dict, spec: dict, output_path, manifest_sha256: str):
    """Run one complete-pool repetition; persist every phase and return status.

    Caller must provide a new output path: existing records are never replaced.
    Resume/retries require a separate attempt path controlled by orchestrator.
    Latent/noisy tables are distinct, and recipe-indexed noise is paired across
    all methods with identical world and seed. No candidate subsampling.
    """
    path = Path(output_path)
    if path.exists() or path.with_name(path.stem + ".terminal.json").exists() or (path.parent / "round_checkpoints" / path.stem).exists() or (path.parent / "forecast_checkpoints" / path.stem).exists():
        raise FileExistsError(f"Refusing to overwrite run evidence: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    record = dict(schema="curve-run-v12", runner_version="v12-factorial-strategy", status="running", phase="validation",
                  reference_kind=("measured_lookup" if world.get("schema") == "measured-curve-world-v1" else "synthetic_latent"),
                  provenance=("MEASURED TABLE REPLAY; lookup maximum is not the unknown real chemistry optimum" if world.get("schema") == "measured-curve-world-v1" else "SYNTHETIC PREBENCHMARK; NOT chemical measurements; NOT recovered old v7 evidence"),
                  run_id=path.stem, config=dict(spec), seed=spec.get("seed"),
                  world_id=world.get("world_id"), family=world.get("family"), world_seed=world.get("world_seed"),
                  manifest_sha256=manifest_sha256, events=[], metrics=[], initial_indices=[], forecast_checkpoints=[], error=None,
                  started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                  runtime=dict(python=sys.version, platform=platform.platform(), pid=os.getpid(),
                               thread_limit=1, dtype="float64", device="cpu"))
    _atomic_json(path, record)
    try:
        spec = validate_spec(spec)
        record["config"] = spec
        record["seed"] = spec["seed"]
        schema = world.get("schema")
        if schema not in {"synthetic-curve-world-v1", "measured-curve-world-v1"}:
            raise ValueError("Explicit synthetic or measured curve-world schema required")
        synthetic = schema == "synthetic-curve-world-v1"
        frame = validate_space(pd.DataFrame(world["conditions"]))
        truth = np.asarray(world["truth"], dtype=float)
        if truth.shape != (len(frame), 5) or len(frame) < 1:
            raise ValueError("Every candidate requires five complete time points")
        if synthetic and len(frame) != 2160:
            raise ValueError("Synthetic prebenchmark requires all 2160 recipes")
        if not np.array_equal(np.asarray(world["times"], dtype=float), TIMES):
            raise ValueError("World must use the five nominal times")
        if not np.isfinite(truth).all() or np.any((truth < 0) | (truth > 100)):
            raise ValueError("Reference yield table must be finite and within [0,100]")
        if synthetic:
            from prebench.worlds import noise_table
            observed_table = np.asarray(noise_table(world, spec["seed"], mode=spec["noise"]), dtype=float)
        else:
            if spec["noise"] != "none":
                raise ValueError("Measured replay requires noise=none; no artificial measurement noise is added")
            observed_table = truth.copy()
            record.update(reference_kind="measured_lookup",
                          provenance="MEASURED TABLE REPLAY; lookup maximum is not the unknown real chemistry optimum")
        if observed_table.shape != truth.shape or not np.isfinite(observed_table).all() or np.any((observed_table < 0) | (observed_table > 100)):
            raise ValueError("Invalid noisy observation table")
        record.update(conditions=frame.to_dict("records"), truth=truth.tolist(),
                      observations_table=observed_table.tolist(), times=TIMES.tolist(),
                      world_sha256=_digest(world), world_parameters=world.get("parameters", {}),
                      observation_table_sha256=_digest(observed_table),
                      noise_pairing=("same world+seed => same full pre-drawn noisy table; no benchmark replicates" if synthetic else "fixed supplied measured table; no additional noise"),
                      metric_semantics=("primary latent discovered-set performance; observed maxima are secondary" if synthetic else "best discovered measured lookup values; no latent chemical truth available"))
        if spec["model"] != "random":
            import torch
            torch.set_num_threads(1)
        all_x = encode(frame)
        selected = []
        cumulative_fit, cumulative_acq = 0.0, 0.0
        first_round = {str(t): None for t in (1, 2, 5)}
        first_tubes = dict(first_round)
        for round_number in range(1, spec["rounds"] + 1):
            _check_stop(path, started, spec)
            round_start = time.monotonic()
            seen = set(selected)
            remaining = [i for i in range(len(frame)) if i not in seen]
            if not remaining:
                record["stop_reason"] = "candidate_pool_exhausted"
                break
            fit_seconds = acq_seconds = 0.0
            acq_diag = {}
            selected_forecast = None
            record.update(phase="initialization" if round_number == 1 else "fitting", current_round=round_number,
                          elapsed_seconds=time.monotonic() - started)
            _atomic_json(path, record)
            if round_number == 1:
                chosen = initial_selection(frame, spec, spec["seed"])
                record["initial_indices"] = chosen.copy()
                diagnostics = dict(phase="initialization", method=spec["initialization"], truth_used=False)
            else:
                requested = min(spec["batch_size"], len(remaining))
                callback = None
                if spec["domain"] == "device":
                    requested = min(requested, maximum_tubes(dict(spec["settings"], device_mode=True)))
                    callback = device_callback(frame.iloc[remaining].reset_index(drop=True), spec["settings"])
                round_seed = int((spec["seed"] + 100003 * round_number) % (2**31 - 1))
                from v12opt.strategy import propose_batch
                # The only targets that leave the evaluator are already revealed.
                train_y = observed_table[selected].reshape(-1).copy()
                tube_ids = np.repeat(frame.iloc[selected].recipe_id.astype(str).to_numpy(), len(TIMES)).tolist()
                positions, shared_diagnostics = propose_batch(
                    train_X=all_x[selected].reshape(-1, 7), train_y=train_y,
                    tube_ids=tube_ids, candidate_X=all_x[remaining],
                    X_baseline=all_x[selected].reshape(-1, 7), q=requested,
                    settings={k: spec[k] for k in ("model", "policy", "fit_steps", "mc_samples", "tau_pp", "chunk_size", "fit_method", "polish_evals")},
                    seed=round_seed, allowed_callback=callback)
                fit_seconds = float(shared_diagnostics["fit_seconds"])
                acq_seconds = float(shared_diagnostics["acquisition_seconds"])
                acq_diag = shared_diagnostics["acquisition"]
                selected_forecast = shared_diagnostics.get("selected_forecast")
                if spec["model"] != "random" and selected_forecast is None:
                    raise ValueError("Fitted v12 strategy omitted its prospective forecast")
                diagnostics = dict(model=shared_diagnostics["fit"], acquisition=acq_diag,
                                   strategy=shared_diagnostics["strategy"], forecast=selected_forecast,
                                   forecast_seconds=float(shared_diagnostics.get("forecast_seconds", 0.0)),
                                   strategy_components=shared_diagnostics.get("strategy_components"))
                _check_stop(path, started, spec)
                if any(not isinstance(p, (int, np.integer)) or p < 0 or p >= len(remaining) for p in positions):
                    raise ValueError("Acquisition returned invalid candidate positions")
                chosen = [remaining[int(p)] for p in positions]
                diagnostics.update(requested_batch_size=spec["batch_size"], capacity_limited_request=requested,
                                   actual_batch_size=len(chosen), candidate_pool_size=len(remaining))
                if not chosen:
                    raise ValueError("No feasible unobserved tube selected")
            if len(chosen) != len(set(chosen)) or set(chosen) & set(selected):
                raise ValueError("Selection must contain distinct unobserved whole tubes")
            conditions = frame.iloc[chosen][["recipe_id", *FACTORS]].to_dict("records")
            if spec["domain"] == "device":
                diagnostics["schedule"] = feasible_schedule(frame.iloc[chosen], dict(spec["settings"], device_mode=True)).to_dict("records")
            diagnostics.update(fit_seconds=fit_seconds, acquisition_seconds=acq_seconds)
            record["events"].append(dict(kind="propose", round=round_number, indices=chosen,
                                         observed_indices=selected.copy(), conditions=conditions, diagnostics=diagnostics))
            if selected_forecast is not None:
                entry = _forecast_checkpoint(path, record, chosen, positions, selected_forecast,
                                             diagnostics["model"], _digest(observed_table[selected]))
                record["events"][-1]["forecast_checkpoint"] = entry
            record["phase"] = "proposed"
            _atomic_json(path, record)
            _check_stop(path, started, spec)
            selected.extend(chosen)
            record["events"].append(dict(kind="reveal", round=round_number, indices=chosen,
                                         observed_indices=selected.copy(), conditions=conditions,
                                         yields=observed_table[chosen].tolist(), latent_yields=truth[chosen].tolist(),
                                         diagnostics={"whole_curves": True, "yield_semantics": "noisy observations" if synthetic else "supplied measured values", "latent_yields_evaluator_only": synthetic}))
            if not synthetic:
                revealed = record["events"][-1]
                revealed["reference_yields"] = revealed.pop("latent_yields")
            calibration = None
            if selected_forecast is not None:
                from v11bench.calibration import evaluate_forecast
                calibration = evaluate_forecast(selected_forecast, observed_table[chosen], chosen,
                                                latent=truth[chosen] if synthetic else None)
                record["events"][-1]["forward_calibration"] = calibration
            metric = curve_metrics(truth[selected], truth)
            gap = float(truth.max() - truth[selected].max())
            # Identify the apparent winner using measured values only; latent
            # lookup evaluates that choice without informing the optimizer.
            local_winner, winner_time = np.unravel_index(np.argmax(observed_table[selected]), (len(selected), 5))
            winner_index = selected[int(local_winner)]
            identified_latent = float(truth[winner_index, int(winner_time)])
            cumulative_fit += fit_seconds
            cumulative_acq += acq_seconds
            for tolerance in (1, 2, 5):
                if gap <= tolerance and first_round[str(tolerance)] is None:
                    first_round[str(tolerance)] = round_number
                    first_tubes[str(tolerance)] = len(selected)
            metric.update(round=round_number, tubes=len(selected), observations=len(selected)*5,
                          new_tubes=len(chosen), requested_batch_size=spec["initial_n"] if round_number == 1 else spec["batch_size"],
                          goal_yield_by_time=truth.max(axis=0).tolist(), best_yield_by_time=truth[selected].max(axis=0).tolist(),
                          goal_yield=float(truth.max()), gap_percentage_points=gap,
                          within_1pp=gap <= 1, within_2pp=gap <= 2, within_5pp=gap <= 5,
                          observed_best_yield=float(observed_table[selected].max()),
                          observed_best_yield_by_time=observed_table[selected].max(axis=0).tolist(),
                          observed_argmax_recipe_id=str(frame.iloc[winner_index].recipe_id),
                          observed_argmax_time_min=float(TIMES[int(winner_time)]),
                          observed_argmax_latent_yield=identified_latent,
                          identified_yield_gap=float(truth.max()-identified_latent),
                          fit_seconds=fit_seconds, acquisition_seconds=acq_seconds,
                          cumulative_fit_seconds=cumulative_fit, cumulative_acquisition_seconds=cumulative_acq,
                          round_seconds=time.monotonic()-round_start, elapsed_seconds=time.monotonic()-started,
                          peak_rss_mb=_peak_rss_mb(), all_mc_zero_fraction=acq_diag.get("all_mc_zero_fraction"),
                          all_mc_zero_count=acq_diag.get("all_mc_zero_count"), scored_candidates=acq_diag.get("scored_candidates"),
                          all_zero_steps=sum(s.get("all_mc_zero_count") == s["eligible_candidates"] for s in acq_diag.get("steps", [])),
                          threshold_first_round=first_round.copy(), threshold_first_tubes=first_tubes.copy())
            if not synthetic:
                metric["observed_argmax_reference_yield"] = metric.pop("observed_argmax_latent_yield")
                metric["reference_kind"] = "measured_lookup"
            for name in ("latent_rmse_pp", "latent_coverage95", "observation_coverage95",
                         "observation_joint_nlpd_per_point", "latent_width95_pp", "observation_width95_pp"):
                metric["forecast_" + name] = calibration[name] if calibration is not None else None
            record["metrics"].append(metric)
            record.update(phase="revealed", selected_indices=selected.copy(), elapsed_seconds=time.monotonic()-started)
            _round_checkpoint(path, record)
            _atomic_json(path, record)
        record.update(status="completed", phase="completed")
    except (KeyboardInterrupt, InterruptedError) as exc:
        record.update(status="cancelled", error=str(exc), traceback=traceback.format_exc())
    except TimeoutError as exc:
        record.update(status="timed_out", error=str(exc), traceback=traceback.format_exc())
    except Exception as exc:
        record.update(status="failed", error=str(exc), traceback=traceback.format_exc())
    record.update(elapsed_seconds=time.monotonic()-started, peak_rss_mb=_peak_rss_mb(),
                  finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    _atomic_json(path, record)
    _terminal_proof(path, record)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worldfile", "--world", dest="worldfile", type=Path, required=True)
    parser.add_argument("--spec", required=True, help="JSON object or path to JSON spec")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", required=True, help="Frozen manifest SHA256 or JSON manifest path")
    args = parser.parse_args(argv)
    world = json.loads(args.worldfile.read_text(encoding="utf-8"))
    spec_text = args.spec if args.spec.lstrip().startswith("{") else Path(args.spec).read_text(encoding="utf-8")
    manifest_hash = args.manifest
    if len(manifest_hash) != 64 or any(c not in "0123456789abcdef" for c in manifest_hash.lower()):
        raw = Path(args.manifest).read_bytes()
        manifest_hash = json.loads(raw).get("identity_sha256") or hashlib.sha256(raw).hexdigest()
    result = run_one(world, json.loads(spec_text), args.output, manifest_hash)
    print(json.dumps({"run_id": result["run_id"], "status": result["status"],
                      "rounds_completed": len(result["metrics"]), "elapsed_seconds": result["elapsed_seconds"],
                      "error": result.get("error")}, ensure_ascii=False))
    return 0 if result["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
