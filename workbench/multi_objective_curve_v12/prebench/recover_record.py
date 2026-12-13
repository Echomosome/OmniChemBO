"""Recover one registered interrupted-write record from exact serialized fields.

No fitting, simulation, noise generation, metric recomputation, or overwriting.
Creation is refused while the campaign is running. Original files are preserved.
The public validate_recovery_sidecar helper is read-only and import-safe.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys

RECORD_ID = "induction_regime_w27182__ordinary__curve_nehvi__coverage_maximin__q5__r7__free__s6100"
MANIFEST = "c6a1510002817c113c670015a177db438a2492198fa2163b974bd25ef36c6a6a"
TMP_NAME = RECORD_ID + ".json.df77fb33ab234a1b900434300cb26a9b.tmp"
SOURCE_FILES = {
    "raw_json": {"path": "runs/" + RECORD_ID + ".json", "sha256": "9cd9fec51bc8b82ee9073b8e294655e058d179f9799a2b70a1597b215c08bcf5"},
    "truncated_tmp": {"path": "runs/" + TMP_NAME, "sha256": "5c50a0fb930316770398d9e42a933193e7266c60a98083cea97782d3d982624c"},
    "stdout_log": {"path": "logs/" + RECORD_ID + ".log", "sha256": "f1332f3ead122bea41a9a0511fb391fa7e7547962c54ce255e67d41b2bfa7710"},
}
COPY_NAMES = {"raw_json": "original_run.json", "truncated_tmp": "interrupted_write.bin", "stdout_log": "original_stdout.log"}
LIMIT_BYTES = 4 * 1024 * 1024


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _no_duplicates(pairs):
    out = {}
    for key, value in pairs:
        _require(key not in out, f"Duplicate JSON key: {key}")
        out[key] = value
    return out


def _no_nonfinite(value):
    raise ValueError(f"Non-finite JSON constant: {value}")


def _decoder():
    return json.JSONDecoder(object_pairs_hook=_no_duplicates, parse_constant=_no_nonfinite)


def _canonical(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def _path(root, relative):
    path = (root / relative).resolve()
    _require(path.is_relative_to(root.resolve()), f"Path escapes campaign: {relative}")
    return path


def _read_bytes(path):
    _require(path.stat().st_size <= LIMIT_BYTES, f"File exceeds registered recovery size limit: {path}")
    return path.read_bytes()


def decode_complete_prefix(raw):
    """Decode only complete top-level values; never repair partial JSON tokens."""
    text = raw.decode("utf-8", errors="strict")
    decoder, out, ranges = _decoder(), {}, {}
    position = 0
    def skip(pos):
        while pos < len(text) and text[pos].isspace():
            pos += 1
        return pos
    position = skip(position)
    _require(position < len(text) and text[position] == "{", "Top-level object required")
    position += 1
    while True:
        position = skip(position)
        _require(position < len(text), "Truncation before a complete top-level key")
        _require(text[position] != "}", "Registered temporary file must be incomplete")
        key, position = decoder.raw_decode(text, position)
        _require(isinstance(key, str) and key not in out, "Unique string top-level key required")
        position = skip(position)
        _require(position < len(text) and text[position] == ":", "Missing key/value separator")
        start = skip(position + 1)
        try:
            value, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError as exc:
            return out, {"truncated_key": key, "value_start_character": start,
                "failure_character": exc.pos, "complete_value_character_ranges": ranges}
        out[key], ranges[key] = value, [start, end]
        position = skip(end)
        _require(position < len(text) and text[position] == ",", "Registered prefix must stop inside an unfinished value")
        position += 1


def _load_registered_case(campaign_root):
    root = Path(campaign_root).resolve()
    data = {}
    for name, expected in SOURCE_FILES.items():
        raw = _read_bytes(_path(root, expected["path"]))
        _require(hashlib.sha256(raw).hexdigest() == expected["sha256"], f"Pinned source hash mismatch: {name}")
        data[name] = raw
    original = _decoder().decode(data["raw_json"].decode("utf-8"))
    prefix, prefix_info = decode_complete_prefix(data["truncated_tmp"])
    _require(prefix_info["truncated_key"] == "observations_table", "Unexpected temporary-file truncation field")
    for key in ("run_id", "manifest_sha256", "config", "seed", "world_id", "family", "world_seed", "initial_indices", "conditions", "truth", "started_utc", "runtime"):
        _require(key in prefix and prefix[key] == original.get(key), f"Prefix/original mismatch: {key}")
    _require(original["run_id"] == RECORD_ID and original["manifest_sha256"] == MANIFEST, "Unregistered run/manifest")
    _require(original["status"] == "running" and original["phase"] == "proposed" and original["current_round"] == 7, "Unexpected original state")
    _require(prefix["status"] == "running" and prefix["phase"] == "revealed", "Unexpected serialized prefix state")
    _require(len(original["events"]) == 13 and len(original["metrics"]) == 6, "Unexpected original event/metric lengths")
    _require(len(prefix["events"]) == 14 and len(prefix["metrics"]) == 7, "Complete original round-seven fields not present")
    _require(prefix["events"][:-1] == original["events"] and prefix["metrics"][:-1] == original["metrics"], "Previously persisted history was changed")
    reveal, proposal, metric = prefix["events"][-1], prefix["events"][-2], prefix["metrics"][-1]
    _require(reveal["kind"] == "reveal" and proposal["kind"] == "propose" and reveal["round"] == proposal["round"] == metric["round"] == 7, "Invalid final serialized event chain")
    _require(reveal["indices"] == proposal["indices"] == [1086, 1302, 1203, 9, 1081], "Unexpected final optimizer decisions")
    _require(reveal["observed_indices"] == original["selected_indices"] + reveal["indices"], "Final selected-index history mismatch")
    _require(len(reveal["observed_indices"]) == len(set(reveal["observed_indices"])) == 42, "Final distinct tube count mismatch")
    _require(reveal["yields"] == [original["observations_table"][i] for i in reveal["indices"]], "Serialized reveal differs from stored noisy table")
    _require(reveal["latent_yields"] == [original["truth"][i] for i in reveal["indices"]], "Serialized latent reveal differs from stored truth")
    _require(metric["n_tubes"] == 42 and metric["observations"] == 210, "Serialized final metric has unexpected sample counts")
    summaries = []
    for line in data["stdout_log"].decode("utf-8").splitlines():
        try:
            value = _decoder().decode(line)
        except (ValueError, json.JSONDecodeError):
            continue
        if isinstance(value, dict) and value.get("run_id") == RECORD_ID:
            summaries.append(value)
    _require(len(summaries) == 1, "Expected exactly one matching stdout completion summary")
    summary = summaries[0]
    _require(summary.get("status") == "completed" and summary.get("rounds_completed") == 7 and summary.get("error") is None, "Stdout does not confirm successful seven-round completion")
    _require(isinstance(summary.get("elapsed_seconds"), (int, float)) and math.isfinite(summary["elapsed_seconds"]) and summary["elapsed_seconds"] >= metric["elapsed_seconds"], "Invalid log-derived total duration")
    plan = _decoder().decode(_read_bytes(root / "frozen_plan.json").decode("utf-8"))
    _require(plan.get("manifest_sha256") == MANIFEST and _canonical({k: v for k, v in plan.items() if k != "manifest_sha256"}) == MANIFEST, "Frozen plan hash mismatch")
    jobs = [j for j in plan["runs"] if j["run_id"] == RECORD_ID]
    _require(len(jobs) == 1 and all(original["config"].get(k) == v for k, v in jobs[0]["spec"].items()), "Registered run spec differs from frozen plan")
    return original, prefix, prefix_info, summary, data


def _expected_evidence_copies():
    return {name: {"path": f"recovery_evidence/{RECORD_ID}/{COPY_NAMES[name]}", "sha256": value["sha256"]}
        for name, value in SOURCE_FILES.items()}


def validate_recovery_sidecar(sidecar, campaign_root):
    """Verify the single registered exact-prefix sidecar against all source bytes.

    Raises ValueError on any mismatch. Does not write or run any scientific code.
    Report/audit loaders must not accept arbitrary completed_recovered records.
    """
    root = Path(campaign_root).resolve()
    _require(sidecar.get("run_id") == RECORD_ID and sidecar.get("status") == "completed_recovered", "Unregistered recovery sidecar")
    metadata = sidecar.get("recovery", {})
    _require(metadata.get("schema") == "exact-prefix-recovery-v1" and metadata.get("original_run_id") == RECORD_ID, "Unrecognized recovery metadata")
    _require(metadata.get("sources") == SOURCE_FILES and metadata.get("evidence_copies") == _expected_evidence_copies(), "Recovery source registry changed")
    _require(metadata.get("no_model_rerun") is True and metadata.get("scientific_values_recomputed") is False, "Recovery semantics changed")
    original, prefix, prefix_info, summary, _ = _load_registered_case(root)
    for name, entry in metadata["evidence_copies"].items():
        copied = _read_bytes(_path(root, entry["path"]))
        _require(hashlib.sha256(copied).hexdigest() == entry["sha256"], f"Preserved evidence-copy hash mismatch: {name}")
    _require(metadata.get("original_status") == original["status"] and metadata.get("original_phase") == original["phase"], "Original status provenance changed")
    _require(metadata.get("prefix_status") == prefix["status"] and metadata.get("prefix_phase") == prefix["phase"], "Prefix status provenance changed")
    _require(metadata.get("prefix_decode") == prefix_info, "Prefix field offsets/provenance changed")
    for key, value in original.items():
        if key not in {"status", "phase", "events", "metrics", "selected_indices", "elapsed_seconds", "finished_utc", "peak_rss_mb"}:
            _require(sidecar.get(key) == value, f"Unaffected original field changed: {key}")
    _require(sidecar.get("events") == prefix["events"] and sidecar.get("metrics") == prefix["metrics"], "Recovered serialized scientific fields were changed")
    _require(sidecar.get("selected_indices") == prefix["events"][-1]["observed_indices"], "Recovered selected-index summary mismatch")
    _require(sidecar.get("current_round") == 7 and sidecar.get("phase") == "completed_recovered", "Recovered completion state mismatch")
    _require(sidecar.get("elapsed_seconds") == summary["elapsed_seconds"] and sidecar.get("elapsed_seconds_source") == "stdout_completed_summary", "Log-derived duration mismatch")
    _require(sidecar.get("finished_utc") is None and sidecar.get("peak_rss_mb") is None, "Unknown terminal metadata must remain null")
    return {"original_run_id": RECORD_ID, "original_status": original["status"],
        "original_phase": original["phase"], "resolved_status": "completed_recovered",
        "source_hashes": {k: v["sha256"] for k, v in SOURCE_FILES.items()},
        "original_events": 13, "original_metrics": 6, "recovered_events": 14, "recovered_metrics": 7,
        "scientific_values_recomputed": False, "no_model_rerun": True}


def recover(campaign_root):
    root = Path(campaign_root).resolve()
    status = _decoder().decode(_read_bytes(root / "campaign_status.json").decode("utf-8"))
    _require(status.get("state") in {"completed", "finished_with_failures_or_stops"}, "Campaign must have ended before recovery creation")
    original, prefix, prefix_info, summary, data = _load_registered_case(root)
    copies = _expected_evidence_copies()
    output = root / "recovered_runs" / (RECORD_ID + ".json")
    targets = [output] + [_path(root, entry["path"]) for entry in copies.values()]
    _require(all(not p.exists() for p in targets), "Recovery outputs already exist; refusing to overwrite or retry automatically")
    recovered = deepcopy(original)
    for key, value in prefix.items():
        if key not in {"status", "phase"}:
            recovered[key] = deepcopy(value)
    recovered.update(status="completed_recovered", phase="completed_recovered",
        selected_indices=deepcopy(prefix["events"][-1]["observed_indices"]), current_round=7,
        elapsed_seconds=summary["elapsed_seconds"], elapsed_seconds_source="stdout_completed_summary",
        finished_utc=None, peak_rss_mb=None)
    recovered["recovery"] = {
        "schema": "exact-prefix-recovery-v1", "created_utc": datetime.now(timezone.utc).isoformat(),
        "original_run_id": RECORD_ID, "original_status": original["status"], "original_phase": original["phase"],
        "prefix_status": prefix["status"], "prefix_phase": prefix["phase"],
        "sources": deepcopy(SOURCE_FILES), "evidence_copies": copies, "prefix_decode": prefix_info,
        "recovered_fields": ["events", "metrics"],
        "recovered_fields_source": "Complete original serialized top-level values from interrupted write; no metric recalculation",
        "derived_fields": {"selected_indices": "last complete serialized reveal.observed_indices", "current_round": "last serialized event round",
            "status": "explicit recovered label supported by stdout completion and complete serialized events/metrics",
            "elapsed_seconds": "original stdout completed summary"},
        "unknown_fields": ["finished_utc", "peak_rss_mb"],
        "preserved_round_timing": "All serialized per-round durations and peak RSS values retained unchanged; terminal peak RSS unknown",
        "no_model_rerun": True, "scientific_values_recomputed": False, "noise_regenerated": False,
        "root_cause": "Unresolved inconsistency between completion stdout and persisted atomic-write files; no hardware attribution",
    }
    # All validation above precedes creation. Each destination is exclusive;
    # any I/O error exits without retry or replacing original evidence.
    for name, entry in copies.items():
        path = _path(root, entry["path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(data[name]); stream.flush(); os.fsync(stream.fileno())
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(recovered, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n"); stream.flush(); os.fsync(stream.fileno())
    return {"output": str(output), "status": "completed_recovered", "events": 14, "metrics": 7,
        "no_model_rerun": True, "scientific_values_recomputed": False, "original_files_modified": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        result = recover(args.root)
    except Exception as exc:
        print(json.dumps({"status": "recovery_refused_or_failed", "error": f"{type(exc).__name__}: {exc}",
            "automatic_retry": False}, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
