"""Bounded deterministic unit fixtures only; no benchmark or simulation runs."""
import unittest
from collections import Counter

import numpy as np

from curve_opt.space import (ELECTRODES, encode, feasible_schedule, initial_indices,
                             make_space, maximum_tubes, planned_week1_indices, validate_space)
from curve_opt.metrics import curve_metrics, hypervolume, pareto_points


class SpaceMetricsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.space = make_space()

    def test_space_shape_and_encoding(self):
        self.assertEqual(len(self.space), 2160)
        self.assertEqual(len(self.space.recipe_id.unique()), 2160)
        x = encode(self.space)
        self.assertEqual(x.shape, (2160, 5, 7))
        self.assertEqual(x.dtype, np.float64)
        np.testing.assert_allclose(x[0, :, 5], [0, .25, .5, .75, 1])
        self.assertEqual(set(x[:, 0, 6]), {0., 1., 2., 3.})
        self.assertTrue(np.all((x[:, :, :6] >= 0) & (x[:, :, :6] <= 1)))

    def test_validation_is_not_mutating(self):
        frame = self.space.iloc[:3].copy()
        result = validate_space(frame)
        result.loc[0, "tempol"] = 99
        self.assertNotEqual(frame.iloc[0].tempol, 99)
        for factor, invalid in [("tempol", np.nan), ("temperature", 70), ("electrode", "Pb")]:
            bad = frame.copy()
            bad.loc[bad.index[0], factor] = invalid
            with self.assertRaises(ValueError):
                validate_space(bad)
        with self.assertRaises(ValueError):
            encode(frame, [39])

    def test_initial_designs_coverage_and_reproducibility(self):
        for method in ["coverage_random", "coverage_maximin", "coverage_kmeans"]:
            a = initial_indices(self.space, 10, seed=22, method=method)
            b = initial_indices(self.space, 10, seed=22, method=method)
            self.assertEqual(a, b)
            self.assertEqual(len(set(a)), 10)
            counts = Counter(self.space.iloc[a].electrode)
            self.assertEqual(set(counts), set(ELECTRODES))
            self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)
        with self.assertRaises(ValueError):
            initial_indices(self.space, 3, method="coverage_random")
        self.assertEqual(initial_indices(self.space, 0), [])
        # Free sampling need not satisfy category quotas, but must be unique.
        self.assertEqual(len(set(initial_indices(self.space, 10, method="free_random"))), 10)

    def test_week_one_exact_schedule_and_inventory(self):
        indices = planned_week1_indices(self.space)
        batch = self.space.iloc[indices]
        settings = {"device_mode": True, "equal_area_confirmed": True}
        self.assertEqual(maximum_tubes(settings), 12)
        schedule = feasible_schedule(batch, settings)
        self.assertEqual(len(schedule), 12)
        self.assertEqual(set(schedule.device), {1, 2, 3})
        self.assertEqual(set(Counter(schedule.electrode).values()), {3})
        for _, group in schedule.groupby("device"):
            self.assertEqual(len(group), 4)
            self.assertEqual(group.current_density.nunique(), 1)
            self.assertEqual(group.temperature.nunique(), 1)
        with self.assertRaisesRegex(ValueError, "equal_area"):
            feasible_schedule(batch, {"device_mode": True})
        with self.assertRaisesRegex(ValueError, "inventory"):
            feasible_schedule(batch, {**settings, "inventory": {e: 2 for e in ELECTRODES}})
        with self.assertRaisesRegex(ValueError, "devices"):
            feasible_schedule(batch, {**settings, "devices": 2})
        self.assertEqual(maximum_tubes({"device_mode": False, "batch_size": 15}), 15)
        self.assertTrue((feasible_schedule(batch, {"device_mode": False}).device == 0).all())

    def test_grouping_constraint_is_not_just_tube_count(self):
        sample = self.space.query("electrode == 'Graphite' and tempol == 10 and acn_fraction == 20 and tbaoac == 1").iloc[:4]
        with self.assertRaisesRegex(ValueError, "devices"):
            feasible_schedule(sample, {"equal_area_confirmed": True, "inventory": {"Graphite": 4}})
        schedule = feasible_schedule(sample, {"equal_area_confirmed": True, "inventory": {"Graphite": 4}, "share_temperature": False})
        self.assertEqual(schedule.device.nunique(), 1)

    def test_hv_union_and_pareto(self):
        self.assertAlmostEqual(hypervolume([[50, 50, 50, 50, 50]]), .45)
        self.assertAlmostEqual(hypervolume([[100, 0, 0, 0, 0]]), .9)
        self.assertAlmostEqual(hypervolume([[0, 0, 0, 0, 100]]), .1)
        self.assertAlmostEqual(hypervolume([[-5, -4, -3, -2, -1]]), 0)
        self.assertAlmostEqual(hypervolume([[120] * 5]), 1.08)
        np.testing.assert_array_equal(pareto_points([50, 50, 70, 60], [40, 60, 80, 100]), [[40, 50], [80, 70]])
        self.assertEqual(pareto_points([], []).shape, (0, 2))
        metrics = curve_metrics([[50] * 5], [[50] * 5, [100] * 5])
        self.assertAlmostEqual(metrics["hvr"], .5)
        self.assertEqual(metrics["yield_gap"], 50)
        self.assertEqual(curve_metrics([])["best_yield"], None)


if __name__ == "__main__":
    unittest.main()
