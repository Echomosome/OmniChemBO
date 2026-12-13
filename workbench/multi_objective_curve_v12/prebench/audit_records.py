"""Bounded read-only audit of finished synthetic prebenchmark evidence.

This verifier is not part of the frozen optimizer. It never imports torch,
fits a model, generates noise, simulates a world, or changes run evidence.
Only an explicitly requested NEW report file may be written.
Exit codes: 0 complete and valid; 1 integrity error; 2 incomplete/deadline.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import time

TIMES = [40.0, 60.0, 80.0, 100.0, 120.0]
FACTORS = ["electrode", "current_density", "tempol", "acn_fraction", "temperature", "tbaoac"]
ELECTRODES = ["Graphite", "Ni", "Sn", "Mg"]
LIMIT_BYTES = 128 * 1024 * 1024


def digest(value):
    """Same canonical JSON convention as curve_opt.runner._digest."""
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def checked_path(root, relative):
    result = (root / relative).resolve()
    if not result.is_relative_to(root.resolve()):
        raise ValueError(f"Path escapes audited directory: {relative}")
    return result


def read_json(path):
    if path.stat().st_size > LIMIT_BYTES:
        raise ValueError(f"File exceeds bounded audit size {LIMIT_BYTES}: {path.name}")
    raw = path.read_bytes()
    def reject_constant(value):
        raise ValueError(f"Non-finite JSON constant {value}")
    return json.loads(raw, parse_constant=reject_constant), raw


def close(actual, expected):
    if isinstance(expected, (list, tuple)):
        return isinstance(actual, (list, tuple)) and len(actual) == len(expected) and all(close(a, b) for a, b in zip(actual, expected))
    if isinstance(expected, dict):
        return isinstance(actual, dict) and all(k in actual and close(actual[k], v) for k, v in expected.items())
    if isinstance(expected, bool) or expected is None or isinstance(expected, str):
        return actual == expected
    return isinstance(actual, (int, float)) and not isinstance(actual, bool) and math.isfinite(actual) and math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-10)


def table_valid(table, rows=2160):
    return isinstance(table, list) and len(table) == rows and all(
        isinstance(row, list) and len(row) == 5 and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and 0 <= v <= 100
            for v in row) for row in table)


def table_summary(table):
    best = [max(row[j] for row in table) for j in range(5)]
    # Independent rectangle-union evaluator: integrate yield envelope along
    # descending deterministic time benefit, with zero as the reference.
    benefits = [(130 - t) / 100 for t in TIMES]
    envelope = 0.0
    hv = 0.0
    for j, y in enumerate(best):
        envelope = max(envelope, y / 100, 0.0)
        next_benefit = benefits[j + 1] if j + 1 < len(benefits) else 0.0
        hv += envelope * (benefits[j] - next_benefit)
    return best, max(best), hv


class Audit:
    def __init__(self, root, source_root, seconds):
        self.root, self.source_root = Path(root).resolve(), Path(source_root).resolve()
        self.started, self.seconds = time.monotonic(), seconds
        self.errors, self.warnings = [], []
        self.error_count = 0
        self.statuses, self.checks = Counter(), Counter()
        self.original_statuses = Counter()
        self.recoveries = []
        self.initials, self.noise_hashes = {}, {}
        self.model_diagnostics = defaultdict(lambda: {"fits": 0, "best_at_budget": 0, "selection_steps": 0,
            "all_zero_steps": 0, "zero_rounds_with_pre_round_hvr_zero": 0,
            "zero_rounds_with_pre_round_hvr_positive": 0, "last10_loss_improvement": []})
        self.missing, self.unfinished, self.unexpected = [], [], []
        self.visited = 0

    def deadline(self):
        if time.monotonic() - self.started > self.seconds:
            raise TimeoutError(f"Audit reached the single {self.seconds:g}s deadline; no retry.")

    def require(self, condition, scope, check, detail=""):
        self.checks[check] += 1
        if not condition:
            self.error_count += 1
            if len(self.errors) < 1000:
                self.errors.append({"scope": scope, "check": check, "detail": str(detail)})

    def file_hash(self, path):
        self.deadline()
        if path.stat().st_size > LIMIT_BYTES:
            raise ValueError(f"Oversized file: {path}")
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def device_check(self, event, selected_rows, settings, scope):
        schedule = event["diagnostics"].get("schedule", [])
        self.require(settings.get("equal_area_confirmed") is True, scope, "device_equal_area")
        self.require(len(schedule) == len(selected_rows), scope, "device_schedule_length")
        devices, slots = settings.get("devices", 3), settings.get("slots_per_device", 5)
        inventory = settings.get("inventory", {e: 3 for e in ELECTRODES})
        counts = Counter(row["electrode"] for row in selected_rows)
        self.require(all(n <= inventory.get(e, 0) for e, n in counts.items()), scope, "device_inventory")
        occupied, groups = set(), defaultdict(set)
        for row, expected in zip(schedule, selected_rows):
            self.require(all(row.get(k) == expected[k] for k in ["recipe_id", *FACTORS]), scope, "device_conditions")
            device, slot = row.get("device"), row.get("slot")
            self.require(isinstance(device, int) and 1 <= device <= devices and isinstance(slot, int) and 1 <= slot <= slots, scope, "device_slot_bounds")
            self.require((device, slot) not in occupied, scope, "device_slot_unique")
            occupied.add((device, slot))
            key = (row["current_density"], row["temperature"]) if settings.get("share_temperature", True) else (row["current_density"],)
            groups[device].add(key)
        self.require(all(len(values) == 1 for values in groups.values()), scope, "device_shared_settings")

    def audit_run(self, record, job, world, manifest_hash):
        rid, spec = job["run_id"], job["spec"]
        self.require(record.get("run_id") == rid, rid, "run_id")
        self.require(record.get("manifest_sha256") == manifest_hash, rid, "record_manifest")
        self.require(record.get("world_id") == job["world_id"], rid, "record_world_id")
        self.require(all(record.get("config", {}).get(k) == v for k, v in spec.items()), rid, "record_spec")
        self.require(record.get("seed") == spec["seed"], rid, "record_seed")
        status = record.get("status", "missing_status")
        done = status in {"completed", "completed_recovered"}
        self.statuses[status] += 1
        if not done:
            self.unfinished.append({"run_id": rid, "status": status, "error": record.get("error")})
        # Workers interrupted before validation need not contain complete tables.
        if not all(k in record for k in ("conditions", "truth", "observations_table")):
            self.require(not done, rid, "completed_has_tables")
            return
        conditions, truth, observations = record["conditions"], record["truth"], record["observations_table"]
        self.require(record.get("times") == TIMES, rid, "record_times")
        self.require(table_valid(truth) and table_valid(observations), rid, "finite_whole_tables")
        if not table_valid(truth) or not table_valid(observations):
            return
        self.require(conditions == world["conditions"] and truth == world["truth"], rid, "record_world_tables")
        self.require(record.get("world_sha256") == digest(world), rid, "canonical_world_hash")
        noise_hash = digest(observations)
        self.require(record.get("observation_table_sha256") == noise_hash, rid, "stored_observation_hash")
        pairing = (job["world_id"], spec["seed"], spec["noise"])
        self.require(noise_hash == self.noise_hashes.setdefault(pairing, noise_hash), rid, "paired_observations")
        start = record.get("initial_indices", [])
        if start:
            key = (job["world_id"], spec["seed"], spec["initialization"], spec["initial_n"])
            self.require(start == self.initials.setdefault(key, start), rid, "paired_initialization")
            self.require(len(start) == spec["initial_n"] and len(set(start)) == len(start), rid, "initial_tube_count")
            if spec["initialization"].startswith("coverage_") or spec["initialization"] == "planned_week1":
                self.require({conditions[i]["electrode"] for i in start} == set(ELECTRODES), rid, "initial_electrode_coverage")
        metrics = record.get("metrics", [])
        metric_by_round = {m["round"]: m for m in metrics}
        self.require(len(metric_by_round) == len(metrics), rid, "unique_metric_rounds")
        if done:
            self.require(len(metrics) == spec["rounds"], rid, "completed_round_count")
            self.require([m["round"] for m in metrics] == list(range(1, spec["rounds"] + 1)), rid, "metric_round_order")
        goal_times, goal_best, goal_hv = table_summary(truth)
        first_round = {str(t): None for t in (1, 2, 5)}
        first_tubes = first_round.copy()
        seen, pending, round_no = [], None, 0
        for event in record.get("events", []):
            self.deadline()
            kind, chosen = event.get("kind"), event.get("indices", [])
            self.require(isinstance(chosen, list) and all(isinstance(i, int) and not isinstance(i, bool) and 0 <= i < 2160 for i in chosen), rid, "event_index_bounds")
            if not isinstance(chosen, list) or not all(isinstance(i, int) and 0 <= i < 2160 for i in chosen):
                return
            selected_rows = [conditions[i] for i in chosen]
            expected_rows = [{k: row[k] for k in ["recipe_id", *FACTORS]} for row in selected_rows]
            self.require(event.get("conditions") == expected_rows, rid, "event_conditions")
            if kind == "propose":
                round_no += 1
                self.require(pending is None and event.get("round") == round_no, rid, "proposal_order")
                self.require(event.get("observed_indices") == seen, rid, "proposal_prior_selected")
                self.require(chosen and len(chosen) == len(set(chosen)) and not (set(chosen) & set(seen)), rid, "distinct_unobserved_tubes")
                if round_no == 1:
                    self.require(chosen == start, rid, "first_proposal_matches_initial")
                diag = event.get("diagnostics", {})
                if round_no > 1:
                    remaining = 2160 - len(seen)
                    self.require(diag.get("candidate_pool_size") == remaining, rid, "complete_candidate_pool")
                    self.require(diag.get("actual_batch_size") == len(chosen), rid, "actual_batch_count")
                    if spec["domain"] == "free":
                        self.require(len(chosen) == min(spec["batch_size"], remaining), rid, "free_full_batch")
                    if spec["model"] != "random":
                        model, acq = diag.get("model", {}), diag.get("acquisition", {})
                        self.require(model.get("observations") == len(seen) * 5 and model.get("unique_tubes") == len(seen), rid, "fit_prior_only_count")
                        self.require(model.get("fit_steps_requested") == spec["fit_steps"], rid, "fit_budget")
                        self.require(acq.get("candidate_pool_size") == remaining and acq.get("candidate_subsampling") is False, rid, "acquisition_full_pool")
                        self.require(acq.get("selected_tubes") == len(chosen), rid, "acquisition_tubes")
                        remaining_indices = [i for i in range(2160) if i not in set(seen)]
                        positions = acq.get("selected_positions", [])
                        self.require(all(isinstance(i, int) and 0 <= i < remaining for i in positions), rid, "acquisition_position_bounds")
                        if all(isinstance(i, int) and 0 <= i < remaining for i in positions):
                            self.require([remaining_indices[i] for i in positions] == chosen, rid, "acquisition_position_mapping")
                        steps = acq.get("steps", [])
                        self.require(len(steps) == len(chosen), rid, "greedy_step_count")
                        self.require(acq.get("scored_candidates") == sum(s["eligible_candidates"] for s in steps), rid, "scored_candidate_count")
                        if spec["domain"] == "free":
                            self.require(all(s["eligible_candidates"] == remaining - j for j, s in enumerate(steps)), rid, "free_no_post_initial_group_filter")
                        all_zero = sum(s.get("all_mc_zero_count") == s["eligible_candidates"] for s in steps)
                        if spec["policy"] == "curve_nehvi":
                            zero_candidates = sum(s["all_mc_zero_count"] for s in steps)
                            self.require(acq.get("all_mc_zero_count") == zero_candidates and close(acq.get("all_mc_zero_fraction"), zero_candidates / max(1, acq["scored_candidates"])), rid, "zero_candidate_diagnostic")
                        if round_no in metric_by_round:
                            self.require(metric_by_round[round_no].get("all_zero_steps") == all_zero, rid, "zero_step_diagnostic")
                        summary = self.model_diagnostics[spec["model"]]
                        summary["fits"] += 1
                        summary["best_at_budget"] += model.get("best_step") == spec["fit_steps"]
                        summary["selection_steps"] += len(steps)
                        summary["all_zero_steps"] += all_zero
                        history = model.get("loss_history", [])
                        if len(history) >= 11:
                            summary["last10_loss_improvement"].append(history[-11] - history[-1])
                        if all_zero and round_no - 1 in metric_by_round:
                            before_hvr = metric_by_round[round_no - 1]["hvr"]
                            summary["zero_rounds_with_pre_round_hvr_zero" if abs(before_hvr) < 1e-10 else "zero_rounds_with_pre_round_hvr_positive"] += 1
                if spec["domain"] == "device":
                    self.device_check(event, selected_rows, spec["settings"], rid)
                pending = chosen
            elif kind == "reveal":
                self.require(pending == chosen and event.get("round") == round_no, rid, "reveal_matches_proposal")
                self.require(event.get("yields") == [observations[i] for i in chosen], rid, "reveal_uses_noisy_observations")
                self.require(event.get("latent_yields") == [truth[i] for i in chosen], rid, "latent_reveal_evaluator_only")
                seen.extend(chosen)
                self.require(event.get("observed_indices") == seen, rid, "reveal_selected_alignment")
                pending = None
                if round_no not in metric_by_round:
                    self.require(not done, rid, "completed_reveal_has_metric")
                    continue
                metric = metric_by_round[round_no]
                best_times, best, hv = table_summary([truth[i] for i in seen])
                observed_times, observed_best, _ = table_summary([observations[i] for i in seen])
                gap, hvr = goal_best - best, (goal_hv - hv) / goal_hv if goal_hv > 0 else None
                for tolerance in (1, 2, 5):
                    if gap <= tolerance and first_round[str(tolerance)] is None:
                        first_round[str(tolerance)], first_tubes[str(tolerance)] = round_no, len(seen)
                expected = dict(n_tubes=len(seen), tubes=len(seen), observations=len(seen) * 5, new_tubes=len(chosen),
                    hv=hv, hypervolume=hv, best_yield=best, best_by_time=best_times,
                    goal_hypervolume=goal_hv, goal_best_yield=goal_best, goal_by_time=goal_times,
                    hypervolume_regret=goal_hv - hv, normalized_hv_regret=hvr, hvr=hvr, yield_gap=gap,
                    goal_yield_by_time=goal_times, best_yield_by_time=best_times, goal_yield=goal_best,
                    gap_percentage_points=gap, observed_best_yield=observed_best,
                    observed_best_yield_by_time=observed_times, threshold_first_round=first_round.copy(),
                    threshold_first_tubes=first_tubes.copy(), within_1pp=gap <= 1, within_2pp=gap <= 2, within_5pp=gap <= 5)
                self.require(close(metric, expected), rid, "independent_latent_metric_replay", f"round={round_no}")
                tolerance_details = {}
                for tolerance in (1, 2, 5):
                    target = goal_best - tolerance
                    hits = [j for j, y in enumerate(best_times) if y >= target]
                    tolerance_details[str(tolerance)] = dict(target_yield=target, reached=bool(hits), earliest_time_min=TIMES[hits[0]] if hits else None)
                self.require(close(metric.get("goal_tolerances_pp"), tolerance_details), rid, "goal_threshold_metric_replay")
            else:
                self.require(False, rid, "known_event_kind", kind)
        self.require(len(seen) == len(set(seen)), rid, "overall_selected_unique")
        if done:
            self.require(pending is None and round_no == spec["rounds"], rid, "completed_event_chain")
            self.require(record.get("selected_indices") == seen, rid, "final_selected_alignment")

    def run(self):
        plan = None
        timed_out = False
        try:
            plan, _ = read_json(self.root / "frozen_plan.json")
            canonical = {k: v for k, v in plan.items() if k != "manifest_sha256"}
            self.require(digest(canonical) == plan.get("manifest_sha256"), "manifest", "canonical_manifest_hash")
            jobs = plan["runs"]
            if not isinstance(jobs, list) or len(jobs) > 10000:
                raise ValueError("Audit permits at most10000 planned records")
            ids = [j["run_id"] for j in jobs]
            self.require(len(ids) == len(set(ids)), "manifest", "unique_planned_ids")
            replay_cases = {}
            for job in jobs:
                # The same optimizer trajectory at four and seven rounds must
                # be stored once and reused by prefix, not counted twice.
                case = digest({"world_id": job["world_id"], "spec": {k: v for k, v in job["spec"].items() if k != "rounds"}})
                self.require(case not in replay_cases, job["run_id"], "single_record_per_reused_trajectory", replay_cases.get(case, ""))
                replay_cases[case] = job["run_id"]
                for comparison in job.get("comparisons", []):
                    required_rounds = plan["comparison_rounds"].get(comparison)
                    self.require(required_rounds is not None and job["spec"]["rounds"] >= required_rounds, job["run_id"], "comparison_prefix_available", comparison)
            for relative, expected in plan["scientific_source_sha256"].items():
                path = checked_path(self.source_root, relative)
                self.require(path.exists() and self.file_hash(path) == expected, relative, "frozen_source_hash")
            worlds = {}
            for wid in plan["world_ids"]:
                self.deadline()
                path = checked_path(self.root / "worlds", wid + ".json")
                world, raw = read_json(path)
                self.require(hashlib.sha256(raw).hexdigest() == plan["worlds_sha256"][wid], wid, "world_file_hash")
                self.require(world.get("world_id") == wid and world.get("schema") == "synthetic-curve-world-v1", wid, "world_identity")
                self.require(world.get("times") == TIMES and table_valid(world.get("truth")), wid, "world_table")
                self.require(len(world.get("conditions", [])) == 2160 and len({row["recipe_id"] for row in world["conditions"]}) == 2160, wid, "world_conditions_unique")
                worlds[wid] = world
            present = {p.stem for p in (self.root / "runs").glob("*.json")}
            self.unexpected = sorted(present - set(ids))
            self.require(not self.unexpected, "records", "no_unplanned_records", self.unexpected)
            recovery_files = {p.stem for p in (self.root / "recovered_runs").glob("*.json")}
            self.require(not (recovery_files - set(ids)), "records", "no_unplanned_recovery_records", sorted(recovery_files - set(ids)))
            for job in jobs:
                self.deadline()
                path = checked_path(self.root / "runs", job["run_id"] + ".json")
                if not path.exists():
                    self.missing.append(job["run_id"])
                    self.statuses["missing"] += 1
                    self.original_statuses["missing"] += 1
                    continue
                try:
                    record, _ = read_json(path)
                    self.original_statuses[record.get("status", "missing_status")] += 1
                    self.require(record.get("status") != "completed_recovered", job["run_id"], "recovery_must_be_separate_sidecar")
                    if job["run_id"] in recovery_files:
                        from prebench.recover_record import validate_recovery_sidecar
                        sidecar_path = checked_path(self.root / "recovered_runs", job["run_id"] + ".json")
                        sidecar, _ = read_json(sidecar_path)
                        recovery = validate_recovery_sidecar(sidecar, self.root)
                        self.recoveries.append(dict(recovery, sidecar_path=str(sidecar_path.relative_to(self.root))))
                        record = sidecar
                    self.audit_run(record, job, worlds[job["world_id"]], plan["manifest_sha256"])
                except TimeoutError:
                    raise
                except Exception as exc:
                    self.require(False, job["run_id"], "record_read_or_validation_exception", f"{type(exc).__name__}: {exc}")
                self.visited += 1
        except TimeoutError as exc:
            timed_out = True
            self.warnings.append(str(exc))
        except Exception as exc:
            self.require(False, "audit", "manifest_or_world_exception", f"{type(exc).__name__}: {exc}")
        diagnostics = {}
        for model, values in self.model_diagnostics.items():
            entry = {k: v for k, v in values.items() if k != "last10_loss_improvement"}
            entry["best_at_budget_fraction"] = values["best_at_budget"] / max(1, values["fits"])
            entry["all_zero_step_fraction"] = values["all_zero_steps"] / max(1, values["selection_steps"])
            entry["median_last10_loss_improvement"] = statistics.median(values["last10_loss_improvement"]) if values["last10_loss_improvement"] else None
            diagnostics[model] = entry
        n = len(plan["runs"]) if plan else None
        complete = n is not None and self.statuses["completed"] + self.statuses["completed_recovered"] == n and not self.missing and not self.unfinished and not timed_out
        exit_code = 1 if self.error_count else 0 if complete else 2
        return {
            "schema": "prebenchmark-readonly-audit-v1", "created_utc": datetime.now(timezone.utc).isoformat(),
            "result": "pass" if exit_code == 0 else "integrity_errors" if exit_code == 1 else "incomplete",
            "exit_code": exit_code, "campaign_root": str(self.root), "source_root": str(self.source_root),
            "manifest_sha256": plan.get("manifest_sha256") if plan else None,
            "planned_records": n, "visited_records": self.visited, "status_counts": dict(self.statuses),
            "original_status_counts": dict(self.original_statuses), "resolved_status_counts": dict(self.statuses),
            "verified_recovery_count": len(self.recoveries), "verified_recoveries": self.recoveries,
            "complete_campaign": complete, "error_count": self.error_count, "errors": self.errors,
            "errors_truncated": self.error_count > len(self.errors), "missing_records": self.missing,
            "unfinished_records": self.unfinished, "unexpected_records": self.unexpected,
            "check_counts": dict(self.checks), "warnings": self.warnings,
            "paired_initial_groups": len(self.initials), "paired_noise_groups": len(self.noise_hashes),
            "records_reused_across_comparisons": sum(len(j.get("comparisons", [])) > 1 for j in plan["runs"]) if plan else None,
            "model_diagnostics": diagnostics,
            "diagnostic_scope": "All audited events; models have different planned comparison coverage. Diagnostics are not a fair performance ranking. HVR before a round is not HVR before each greedy selection step.",
            "execution": {"elapsed_seconds": time.monotonic() - self.started, "maximum_seconds": self.seconds,
                "deadline_exceeded": timed_out, "benchmark_runs": 0, "model_fits": 0,
                "noise_regeneration": False, "simulation": False, "evidence_modified": False},
            "limitations": ["Stored-record audit verifies declared inputs and recorded selection chronology; source inspection is still required for semantic oracle isolation.",
                "Noise tables are checked by stored canonical hashes and cross-method pairing, not regenerated.",
                "Only source files explicitly listed in the frozen manifest are checked; this verifier is a later-added audit tool."]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--source-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, help="NEW JSON report path; existing files are never overwritten")
    parser.add_argument("--max-seconds", type=float, default=180.0)
    args = parser.parse_args(argv)
    if not math.isfinite(args.max_seconds) or not 1 <= args.max_seconds <= 1800:
        parser.error("--max-seconds must lie in [1,1800]")
    if args.output and args.output.exists():
        parser.error("Output already exists; choose a new audit report path")
    if args.output:
        output = args.output.resolve()
        evidence_dirs = [args.root.resolve() / name for name in ("runs", "worlds", "logs", "specs")]
        if any(output.is_relative_to(folder) for folder in evidence_dirs):
            parser.error("Write the report outside the evidence subdirectories")
    report = Audit(args.root, args.source_root, args.max_seconds).run()
    serialized = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(serialized + "\n")
        print(json.dumps({k: report[k] for k in ["result", "exit_code", "planned_records", "visited_records", "status_counts", "error_count"]}, ensure_ascii=False))
        print(str(args.output.resolve()))
    else:
        print(serialized)
    return report["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
