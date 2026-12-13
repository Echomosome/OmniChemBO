"""Runner contract checks only: never launch optimization or a simulation."""
import copy
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from curve_opt import runner


class RunnerContractTests(unittest.TestCase):
    def test_one_factor_at_a_time(self):
        with self.assertRaisesRegex(ValueError, "cannot also vary"):
            runner.validate_config({"mode": "models", "batch_sizes": [5, 10]})
        with self.assertRaisesRegex(ValueError, "Repeated seeds"):
            runner.validate_config({"seeds": [10, 10]})

    def test_budget_round_one_is_initialization(self):
        plans = runner.build_plan({"mode": "throughput", "seeds": [12, 13]})
        self.assertEqual(len(plans), 6)
        self.assertTrue(all(p["config"]["initial_n"] == 12 for p in plans))
        self.assertTrue(all(p["config"]["rounds"] == 7 for p in plans))
        self.assertEqual({p["config"]["initial_n"] + 6 * p["config"]["batch_size"] for p in plans}, {42, 72, 102})

    def test_models_use_same_initializer_seed_and_count(self):
        plans = runner.build_plan({"seeds": [6100]})
        start_keys = {(p["seed"], p["config"]["initialization"], p["config"]["initial_n"]) for p in plans}
        self.assertEqual(len(start_keys), 1)
        self.assertEqual({p["config"]["model"] for p in plans}, {"random", "ordinary", "signed", "role_mix"})

    def test_config_normalization_is_idempotent(self):
        for mode in ["models", "initialization", "throughput"]:
            c = runner.validate_config({"mode": mode})
            self.assertEqual(c, runner.validate_config(c))

    def test_no_execute_is_read_only_and_never_calls_worker(self):
        with TemporaryDirectory() as temp:
            target = Path(temp) / "must_not_be_created"
            with patch.object(runner, "plan_summary", return_value={"status": "NOT_RUN"}), patch.object(runner, "_run_one") as worker:
                result = runner.execute_plan(None, None, {}, target)
                self.assertEqual(result["status"], "NOT_RUN")
                worker.assert_not_called()
                self.assertFalse(target.exists())

    def test_device_requires_actual_authorization_of_area_assumption(self):
        with self.assertRaisesRegex(ValueError, "equal_area_confirmed"):
            runner.validate_config({"domain": "device", "initialization": "planned_week1"})
        with self.assertRaisesRegex(ValueError, "initial_recipe_ids"):
            runner.validate_config({"domain": "device", "settings": {"equal_area_confirmed": True}})

    def test_stable_source_identity(self):
        first = runner.source_fingerprint()
        self.assertEqual(first, runner.source_fingerprint())
        self.assertIn("curve_opt/runner.py", first["files"])
        self.assertEqual(len(first["sha256"]), 64)

    def test_json_rejects_nan_and_preserves_previous_record(self):
        with TemporaryDirectory() as temp:
            p = Path(temp) / "record.json"
            runner._atomic_json(p, {"ok": 3})
            with self.assertRaises(ValueError):
                runner._atomic_json(p, {"bad": float("nan")})
            self.assertEqual(json.loads(p.read_text()), {"ok": 3})
            self.assertEqual(len(list(Path(temp).glob("*.tmp"))), 0)

    def test_loader_requires_complete_measured_grid(self):
        from curve_opt.space import make_space, TIMES
        conditions = make_space().iloc[:2].copy()
        table = pd.DataFrame([dict(recipe_id=r, nominal_time=t, yield_percent=50.0) for r in conditions.recipe_id for t in TIMES])
        frame, values = runner.load_inputs(conditions, table)
        self.assertEqual(values.shape, (2, 5))
        np.testing.assert_array_equal(values, np.full((2, 5), 50.0))
        for bad in [table.iloc[:-1], pd.concat([table, table.iloc[:1]], ignore_index=True)]:
            with self.assertRaises(ValueError):
                runner.load_inputs(conditions, bad)
        shifted = table.copy()
        shifted["actual_time"] = shifted.nominal_time + 1
        with self.assertRaisesRegex(ValueError, "interpolation"):
            runner.load_inputs(conditions, shifted)


if __name__ == "__main__":
    unittest.main()
