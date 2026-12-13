"""Explicit, resumable replay of a complete measured trajectory table.

Importing this module never fits a model, simulates chemistry, or runs a benchmark.
The evaluator retains the full table; the optimizer receives selected observations
and unlabelled candidate conditions only. See docs/BENCHMARK_FROM_SCRATCH.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
import uuid

import numpy as np
import pandas as pd

MODELS = ("ordinary", "signed", "role_mix", "role_add", "role_product", "random")
INITIALIZERS = ("coverage_maximin", "coverage_random", "coverage_kmeans", "free_random", "free_maximin", "free_kmeans", "planned_week1")
POLICIES = ("curve_nehvi", "endpoint", "pareto")
SCHEMA = "curve-run-v7-rebuilt"


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Non-finite values cannot be written as benchmark evidence")
    return value


def _digest(value):
    return hashlib.sha256(json.dumps(_jsonable(value), ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def _atomic_json(path, value):
    """Bounded retry only; keeps the previous complete record on failure."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temp.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(_jsonable(value), stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        for attempt in range(6):
            try:
                os.replace(temp, path)
                return
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(min(0.02 * 2 ** attempt, 0.25))
    finally:
        temp.unlink(missing_ok=True)


def _integer(value, name, low, high):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or not low <= int(value) <= high:
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")
    return int(value)


def validate_config(config):
    """Normalize a one-factor-at-a-time comparison; reject implicit confounding."""
    if not isinstance(config, dict):
        raise ValueError("config must be a JSON object")
    allowed = {"mode", "models", "model", "initializations", "initialization", "batch_sizes", "batch_size", "initial_n", "rounds", "seeds", "fit_steps", "mc_samples", "policy", "domain", "settings", "initial_recipe_ids", "max_seconds_per_run"}
    unknown = set(config) - allowed
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    mode = config.get("mode", "models")
    if mode not in ("models", "initialization", "throughput"):
        raise ValueError("mode must be models, initialization, or throughput")
    varying_key = {"models": "models", "initialization": "initializations", "throughput": "batch_sizes"}[mode]
    for key in ("models", "initializations", "batch_sizes"):
        if key in config and key != varying_key:
            raise ValueError(f"{mode} comparison cannot also vary {key}")
    c = dict(mode=mode, model=config.get("model", "ordinary"), initialization=config.get("initialization", "coverage_maximin"), policy=config.get("policy", "curve_nehvi"), domain=config.get("domain", "free"), settings=config.get("settings", {}))
    for name, default, low, high in [("batch_size", 15, 1, 100), ("initial_n", 12, 1, 10000), ("rounds", 7 if mode == "throughput" else 4, 1, 100), ("fit_steps", 60, 0, 2000), ("mc_samples", 128, 2, 65536), ("max_seconds_per_run", 3600, 1, 86400)]:
        c[name] = _integer(config.get(name, default), name, low, high)
    if c["model"] not in MODELS or c["initialization"] not in INITIALIZERS or c["policy"] not in POLICIES:
        raise ValueError("Unsupported model, initialization, or acquisition policy")
    if c["domain"] not in ("free", "device") or not isinstance(c["settings"], dict):
        raise ValueError("domain must be free/device and settings must be an object")
    seeds = config.get("seeds", list(range(6100, 6110)))
    if not isinstance(seeds, list) or not seeds or len(seeds) > 1000:
        raise ValueError("seeds must be a nonempty list with at most 1000 entries")
    c["seeds"] = [_integer(s, "seed", 0, 2**31 - 1) for s in seeds]
    if len(c["seeds"]) != len(set(c["seeds"])):
        raise ValueError("Repeated seeds would falsely inflate replication")
    defaults = {"models": ["random", "ordinary", "signed", "role_mix"], "initializations": ["coverage_random", "coverage_kmeans"], "batch_sizes": [5, 10, 15]}
    choices = config.get(varying_key, defaults[varying_key])
    if not isinstance(choices, list) or not choices or len({str(v) for v in choices}) != len(choices):
        raise ValueError(f"{varying_key} must be a nonempty, unique list")
    if mode == "models" and any(v not in MODELS for v in choices):
        raise ValueError("Unsupported model")
    if mode == "initialization" and any(v not in INITIALIZERS for v in choices):
        raise ValueError("Unsupported initialization")
    if mode == "throughput":
        choices = [_integer(v, "batch size", 1, 100) for v in choices]
    c[varying_key] = choices
    if "initial_recipe_ids" in config:
        ids = config["initial_recipe_ids"]
        if not isinstance(ids, list) or len(ids) != c["initial_n"] or len(set(ids)) != len(ids) or not all(isinstance(v, str) for v in ids):
            raise ValueError("initial_recipe_ids must contain initial_n unique string IDs")
        if mode == "initialization":
            raise ValueError("Fixed initial IDs make an initialization comparison meaningless")
        c["initial_recipe_ids"] = ids
    if c["domain"] == "device":
        if mode == "initialization":
            raise ValueError("Initializer comparisons use the free domain; device starts must be explicitly feasible")
        if not c["settings"].get("equal_area_confirmed", False):
            raise ValueError("Device domain requires explicit equal_area_confirmed=true")
        if "initial_recipe_ids" not in c and c["initialization"] != "planned_week1":
            raise ValueError("Device domain requires initial_recipe_ids or initialization=planned_week1")
        if c["initialization"] == "planned_week1" and c["initial_n"] != 12:
            raise ValueError("planned_week1 is exactly 12 tubes")
    return c


def build_plan(config):
    c = validate_config(config)
    key = {"models": "models", "initialization": "initializations", "throughput": "batch_sizes"}[c["mode"]]
    field = {"models": "model", "initialization": "initialization", "throughput": "batch_size"}[c["mode"]]
    plan = []
    for choice in c[key]:
        spec = {k: v for k, v in c.items() if k not in (key, "seeds")}
        spec[field] = choice
        spec["comparison_value"] = choice
        for seed in c["seeds"]:
            run_id = f"{field}-{choice}_seed-{seed}"
            plan.append(dict(run_id=run_id, seed=seed, config=spec))
    return plan


def _frame(value):
    return value.copy() if isinstance(value, pd.DataFrame) else pd.read_csv(value, dtype={"recipe_id": str})


def load_inputs(conditions, data):
    """Accept complete MEASURED curves only. Missing/extra/duplicate rows fail."""
    from .space import TIMES, validate_space
    frame = validate_space(_frame(conditions)).reset_index(drop=True)
    table = _frame(data)
    required = {"recipe_id", "nominal_time", "yield_percent"}
    if not required.issubset(table):
        raise ValueError(f"Trajectory table needs {sorted(required)}")
    if "actual_time" in table and not np.allclose(pd.to_numeric(table["actual_time"], errors="coerce"), pd.to_numeric(table["nominal_time"], errors="coerce"), rtol=0, atol=1e-8):
        raise ValueError("Benchmark replay requires measurements on the common nominal grid; no silent time interpolation")
    if table[list(required)].isna().any().any():
        raise ValueError("Missing trajectory cells are not zero yields")
    table["recipe_id"] = table["recipe_id"].astype(str)
    if set(table.recipe_id) != set(frame.recipe_id.astype(str)):
        raise ValueError("Conditions and trajectories must contain exactly the same recipe IDs")
    if table.duplicated(["recipe_id", "nominal_time"]).any():
        raise ValueError("Duplicate recipe/time observations: predefine replicate aggregation before benchmark")
    times = pd.to_numeric(table.nominal_time, errors="coerce").to_numpy(float)
    ys = pd.to_numeric(table.yield_percent, errors="coerce").to_numpy(float)
    if not np.isfinite(times).all() or not np.isfinite(ys).all() or np.any((ys < 0) | (ys > 100)):
        raise ValueError("Finite time and calibrated yield_percent in [0,100] are required")
    table["nominal_time"] = times
    table["yield_percent"] = ys
    if set(times) != set(np.asarray(TIMES, float)) or len(table) != len(frame) * len(TIMES):
        raise ValueError("Every recipe must have exactly 40/60/80/100/120 min measurements")
    if table.duplicated(["recipe_id", "nominal_time"]).any():
        raise ValueError("Duplicate recipe/time after numeric normalization")
    truth = table.pivot(index="recipe_id", columns="nominal_time", values="yield_percent").reindex(index=frame.recipe_id.astype(str), columns=TIMES).to_numpy(float)
    if not np.isfinite(truth).all():
        raise ValueError("Incomplete trajectory grid")
    return frame, truth


def initial_selection(frame, spec, seed):
    from .space import initial_indices, planned_week1_indices, feasible_schedule
    if spec["initial_n"] > len(frame):
        raise ValueError("initial_n exceeds candidate pool")
    if "initial_recipe_ids" in spec:
        positions = {str(v): i for i, v in enumerate(frame.recipe_id)}
        try:
            selected = [positions[v] for v in spec["initial_recipe_ids"]]
        except KeyError as exc:
            raise ValueError(f"Unknown initial recipe ID {exc.args[0]}") from exc
    elif spec["initialization"] == "planned_week1":
        selected = planned_week1_indices(frame)
    else:
        selected = initial_indices(frame, spec["initial_n"], seed=seed, method=spec["initialization"])
    if len(selected) != spec["initial_n"] or len(set(selected)) != len(selected):
        raise ValueError("Initializer did not return the exact number of distinct tubes")
    if spec["domain"] == "device":
        settings = dict(spec["settings"], device_mode=True)
        feasible_schedule(frame.iloc[selected], settings)
        if set(frame.iloc[selected].electrode) != set(frame.electrode):
            raise ValueError("Device initial batch must cover all electrodes in the declared pool")
    return list(map(int, selected))


def plan_summary(conditions, data, config):
    frame, truth = load_inputs(conditions, data)
    c = validate_config(config)
    plans = build_plan(c)
    starts = {}
    for item in plans:
        key = (item["seed"], item["config"]["initialization"])
        if key not in starts:
            starts[key] = initial_selection(frame, item["config"], item["seed"])
    from .space import maximum_tubes
    capacity = maximum_tubes(dict(c["settings"], device_mode=True)) if c["domain"] == "device" else None
    return dict(status="NOT_RUN", schema="curve-plan-v7-rebuilt", recipes=len(frame), measurements=int(truth.size), runs=len(plans), rounds=c["rounds"], initial_n=c["initial_n"], initial_counts_as_round=1, domain=c["domain"], device_capacity=capacity, paired_initial_sets=len(starts), nominal_tubes_per_run=[dict(run_id=p["run_id"], requested=p["config"]["initial_n"] + (p["config"]["rounds"] - 1) * p["config"]["batch_size"]) for p in plans], warning="Measured-table replay only; reference maximum is not the unknown optimum of real chemistry.")


def _source_files():
    root = Path(__file__).resolve().parents[1]
    files = sorted((root / "curve_opt").glob("*.py"))
    app = root / "workbench_v7.py"
    if app.exists():
        files.append(app)
    return root, files


def source_fingerprint():
    root, files = _source_files()
    hashes = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
    return dict(sha256=_digest(hashes), files=hashes)


def _make_manifest(frame, truth, config):
    import platform
    from importlib.metadata import PackageNotFoundError, version
    environment = dict(python=sys.version, platform=platform.platform(), dependencies={})
    for name in ("numpy", "pandas", "torch", "gpytorch", "botorch"):
        try:
            environment["dependencies"][name] = version(name)
        except PackageNotFoundError:
            environment["dependencies"][name] = "NOT_INSTALLED"
    data_hash = _digest(dict(conditions=frame.to_dict("records"), truth=truth.tolist()))
    source = source_fingerprint()
    identity = dict(config=config, input_sha256=data_hash, source_sha256=source["sha256"], environment_sha256=_digest(environment))
    return dict(schema="curve-benchmark-manifest-v7-rebuilt", identity_sha256=_digest(identity), **identity, source=source, environment=environment, reference="complete measured trajectory table; no synthetic generator and no additional measurement-noise simulation", reproducibility="Exact floating point equality across operating systems is not guaranteed.")


def _device_callback(frame, settings):
    from .space import feasible_schedule
    cache = {}
    def allowed(indices):
        key = tuple(sorted(map(int, indices)))
        if key not in cache:
            try:
                feasible_schedule(frame.iloc[list(key)], dict(settings, device_mode=True))
                cache[key] = True
            except ValueError:
                cache[key] = False
        return cache[key]
    return allowed


def _stop_requested(output, started, limit):
    if (output / "STOP").exists():
        raise InterruptedError("STOP file detected between bounded optimization phases")
    if time.monotonic() - started > limit:
        raise TimeoutError("Per-run time limit reached between optimization phases")


def _run_one(frame, truth, item, path, output, manifest):
    # Lazy imports make plan validation usable without a PyTorch installation.
    from .space import TIMES, FACTORS, encode, feasible_schedule, maximum_tubes
    from .metrics import curve_metrics
    spec, seed = item["config"], item["seed"]
    all_x = encode(frame)
    record = dict(schema=SCHEMA, status="running", run_id=item["run_id"], config=spec, seed=seed, conditions=frame.to_dict("records"), truth=truth.tolist(), events=[], metrics=[], error=None, manifest_sha256=manifest["identity_sha256"], reference_kind="fixed_measured_table", initial_indices=[])
    selected_all = []
    started = time.monotonic()
    try:
        for round_number in range(1, spec["rounds"] + 1):
            _stop_requested(output, started, spec["max_seconds_per_run"])
            remaining = [i for i in range(len(frame)) if i not in set(selected_all)]
            if not remaining:
                record["stop_reason"] = "candidate_pool_exhausted"
                break
            if round_number == 1:
                chosen = initial_selection(frame, spec, seed)
                record["initial_indices"] = chosen
                diagnostics = dict(phase="initialization", method=spec["initialization"], truth_used=False)
            else:
                requested = min(spec["batch_size"], len(remaining))
                callback = None
                if spec["domain"] == "device":
                    requested = min(requested, maximum_tubes(dict(spec["settings"], device_mode=True)))
                    callback = _device_callback(frame.iloc[remaining].reset_index(drop=True), spec["settings"])
                if requested < 1:
                    raise ValueError("No feasible device capacity")
                round_seed = int((seed + 100003 * round_number) % (2**31 - 1))
                if spec["model"] == "random":
                    positions = []
                    for pos in np.random.default_rng(round_seed).permutation(len(remaining)).tolist():
                        if callback is None or callback(positions + [pos]):
                            positions.append(pos)
                        if len(positions) == requested:
                            break
                    diagnostics = dict(model="random", truth_used=False)
                else:
                    from .models import CurveGP
                    from .acquisition import suggest
                    # The sole yield input to fitting is the already revealed subset.
                    train_x = all_x[selected_all].reshape(-1, 7)
                    train_y = truth[selected_all].reshape(-1).copy()
                    tube_ids = np.repeat([str(frame.iloc[i].recipe_id) for i in selected_all], len(TIMES)).tolist()
                    gp = CurveGP(kind=spec["model"], steps=spec["fit_steps"], seed=round_seed).fit(train_x, train_y, tube_ids=tube_ids)
                    _stop_requested(output, started, spec["max_seconds_per_run"])
                    positions, acq_diag = suggest(gp, all_x[remaining], requested, X_baseline=all_x[selected_all].reshape(-1, 7), seed=round_seed, mc_samples=spec["mc_samples"], policy=spec["policy"], allowed_callback=callback)
                    diagnostics = dict(model=gp.diagnostics, acquisition=acq_diag)
                chosen = [remaining[int(pos)] for pos in positions]
                diagnostics.update(requested_batch_size=spec["batch_size"], capacity_limited_request=requested, actual_batch_size=len(chosen))
                if not chosen:
                    raise ValueError("No feasible unobserved tube was selected")
            if len(chosen) != len(set(chosen)) or set(chosen) & set(selected_all):
                raise ValueError("Selection must contain distinct, unobserved whole tubes")
            conditions = frame.iloc[chosen][["recipe_id", *FACTORS]].to_dict("records")
            if spec["domain"] == "device":
                scheduled = feasible_schedule(frame.iloc[chosen], dict(spec["settings"], device_mode=True))
                diagnostics["schedule"] = scheduled.to_dict("records")
            record["events"].append(dict(kind="propose", round=round_number, indices=chosen, observed_indices=list(selected_all), conditions=conditions, diagnostics=diagnostics))
            _atomic_json(path, record)
            _stop_requested(output, started, spec["max_seconds_per_run"])
            selected_all.extend(chosen)
            record["events"].append(dict(kind="reveal", round=round_number, indices=chosen, observed_indices=list(selected_all), conditions=conditions, yields=truth[chosen].tolist(), diagnostics={"whole_curves": True}))
            metric = curve_metrics(truth[selected_all], truth)
            metric.update(round=round_number, tubes=len(selected_all), observations=len(selected_all) * len(TIMES))
            # Fixed-table goal lines, explicitly confined to evaluator output.
            metric["goal_yield_by_time"] = np.max(truth, axis=0).tolist()
            metric["best_yield_by_time"] = np.max(truth[selected_all], axis=0).tolist()
            metric["best_yield"] = float(np.max(truth[selected_all]))
            metric["goal_yield"] = float(np.max(truth))
            gap = metric["goal_yield"] - metric["best_yield"]
            metric.update(gap_percentage_points=gap, within_1pp=gap <= 1, within_2pp=gap <= 2, within_5pp=gap <= 5)
            record["metrics"].append(metric)
            _atomic_json(path, record)
        record["status"] = "completed"
    except (KeyboardInterrupt, InterruptedError) as exc:
        record.update(status="cancelled", error=str(exc), traceback=traceback.format_exc())
    except Exception as exc:
        record.update(status="failed", error=str(exc), traceback=traceback.format_exc())
    record["elapsed_seconds"] = time.monotonic() - started
    _atomic_json(path, record)
    return record


def execute_plan(conditions, data, config, output, *, execute=False, resume=False):
    """Default is a read-only plan. Running requires the literal execute=True.

    Resume skips completed compatible records. Incomplete records are preserved
    under attempts/ and restarted from their seed, never silently overwritten.
    One process runs the plan; a filesystem lock prevents concurrent writers.
    """
    summary = plan_summary(conditions, data, config)
    if execute is not True:
        return summary
    frame, truth = load_inputs(conditions, data)
    c = validate_config(config)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = _make_manifest(frame, truth, c)
    manifest_path = output / "manifest.json"
    lock = output / "RUNNING.lock"
    try:
        descriptor = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as exc:
        raise ValueError("RUNNING.lock exists. Do not launch a second writer. After confirming the previous process has exited, archive/remove this stale lock manually.") from exc
    os.write(descriptor, f"pid={os.getpid()}\n".encode())
    os.close(descriptor)
    try:
        if manifest_path.exists():
            if not resume:
                raise ValueError("Output already has a manifest; use --resume or choose a new directory")
            previous = json.loads(manifest_path.read_text(encoding="utf-8"))
            if previous.get("identity_sha256") != manifest["identity_sha256"]:
                raise ValueError("Resume refused: source, config, input data, or runtime environment changed")
        else:
            if resume:
                raise ValueError("Cannot resume an output directory without manifest.json")
            other_files = [p for p in output.iterdir() if p.name != "RUNNING.lock"]
            if other_files:
                raise ValueError("New output directory must be empty")
            _atomic_json(manifest_path, manifest)
            root, sources = _source_files()
            for source in sources:
                target = output / "source" / source.relative_to(root)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
            frame.to_csv(output / "conditions.csv", index=False)
            from .space import TIMES
            pd.DataFrame([dict(recipe_id=str(frame.iloc[i].recipe_id), nominal_time=float(t), yield_percent=float(truth[i, j])) for i in range(len(frame)) for j, t in enumerate(TIMES)]).to_csv(output / "measured_trajectories.csv", index=False)
            _atomic_json(output / "config.json", c)
        statuses = []
        for item in build_plan(c):
            if (output / "STOP").exists():
                statuses.append(dict(run_id=item["run_id"], status="not_started_stop_requested"))
                break
            path = output / (item["run_id"] + ".json")
            if path.exists():
                old = json.loads(path.read_text(encoding="utf-8"))
                if old.get("manifest_sha256") != manifest["identity_sha256"]:
                    raise ValueError(f"Record does not match manifest: {path.name}")
                if old.get("status") == "completed":
                    statuses.append(dict(run_id=item["run_id"], status="completed", reused=True))
                    continue
                saved = output / "attempts" / (path.stem + "." + uuid.uuid4().hex + ".json")
                saved.parent.mkdir(exist_ok=True)
                shutil.copy2(path, saved)
            record = _run_one(frame, truth, item, path, output, manifest)
            statuses.append(dict(run_id=item["run_id"], status=record["status"], error=record.get("error")))
            _atomic_json(output / "status.json", dict(state="running", planned=len(build_plan(c)), records=statuses))
            if record["status"] in ("cancelled", "failed"):
                # Fail fast, preserve evidence, never auto-retry a broken model.
                break
        complete = len(statuses) == len(build_plan(c)) and all(r["status"] == "completed" for r in statuses)
        result = dict(state="completed" if complete else "stopped_incomplete", planned=len(build_plan(c)), records=statuses, manifest_sha256=manifest["identity_sha256"])
        _atomic_json(output / "status.json", result)
        return result
    finally:
        lock.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conditions", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--execute", action="store_true", help="Explicitly run; omitted means read-only validation and plan")
    parser.add_argument("--resume", action="store_true", help="Skip completed runs from an identical frozen experiment")
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    result = execute_plan(args.conditions, args.data, config, args.output, execute=args.execute, resume=args.resume)
    print(json.dumps(_jsonable(result), ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if result.get("state") in (None, "completed") else 2


if __name__ == "__main__":
    raise SystemExit(main())
