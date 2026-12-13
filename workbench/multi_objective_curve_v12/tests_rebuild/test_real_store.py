"""Bounded transaction/I/O fixtures; no benchmark or synthetic-world runs."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from curve_opt import real, store
from curve_opt.space import ELECTRODES, TIMES, feasible_schedule, make_space, planned_week1_indices


def pending_fixture():
    project = real.new_project('Fixture', settings={'device_mode': False, 'batch_size': 4,
                               'initial_n': 4, 'initial_method': 'coverage_random'}, seed=7)
    return real.propose_project(project)


def complete_feedback(project):
    frame = real.feedback_template(project)
    # Fixed test observations, not a generated kinetic world or model comparison.
    frame['yield_percent'] = np.tile([10., 20., 30., 40., 50.], len(project['pending']))
    return frame


class RealTransactions(unittest.TestCase):
    def test_creation_does_not_propose_and_area_confirmation_is_required(self):
        project = real.new_project('Area confirmation')
        before = deepcopy(project)
        self.assertEqual(project['pending'], [])
        self.assertEqual(project['revision'], 0)
        with self.assertRaisesRegex(ValueError, 'immersed areas'):
            real.propose_project(project)
        self.assertEqual(before, project)

    def test_default_planned_batch_inventory_and_shared_settings(self):
        initial = real.new_project('Planned', {'equal_area_confirmed': True})
        proposed = real.propose_project(initial)
        self.assertEqual(initial['pending'], [])
        self.assertEqual(proposed['revision'], 1)
        pending = pd.DataFrame(proposed['pending'])
        self.assertEqual(len(pending), 12)
        self.assertEqual(pending.electrode.value_counts().to_dict(), {e: 3 for e in ELECTRODES})
        self.assertEqual(set(pending.current_density), {11., 14., 17.})
        self.assertTrue(all(group.current_density.nunique() == 1 for _, group in pending.groupby('device')))
        self.assertTrue(all(group.temperature.nunique() == 1 for _, group in pending.groupby('device')))
        self.assertEqual(proposed['last_diagnostics']['capacity'], 12)
        with self.assertRaisesRegex(ValueError, 'pending batch'):
            real.propose_project(proposed)

    def test_free_pool_initialization_and_blank_template(self):
        project = pending_fixture()
        pending = pd.DataFrame(project['pending'])
        self.assertEqual(set(pending.electrode), set(ELECTRODES))
        self.assertTrue((pending.device == 0).all())
        frame = real.feedback_template(project)
        self.assertEqual(len(frame), 20)
        self.assertTrue(frame.yield_percent.isna().all())
        with self.assertRaisesRegex(ValueError, 'finite'):
            real.observe_project(project, frame)

    def test_complete_feedback_is_immutable_and_retains_actual_times(self):
        project = pending_fixture()
        before = deepcopy(project)
        frame = complete_feedback(project)
        frame.loc[frame.nominal_time == 60, 'actual_time'] = 61
        frame['yield_se'] = 0.8
        measured = real.observe_project(project, frame)
        self.assertEqual(project, before)
        self.assertEqual(measured['revision'], 2)
        self.assertEqual(measured['pending'], [])
        self.assertEqual(len(measured['observations']), 20)
        self.assertTrue(all(r['actual_time'] == 61 for r in measured['observations'] if r['nominal_time'] == 60))
        self.assertTrue(all(r['yield_se'] == 0.8 for r in measured['observations']))
        self.assertEqual(measured['batches'][0]['status'], 'completed')

    def test_invalid_or_partial_feedback_never_mutates_project(self):
        project = pending_fixture()
        before = deepcopy(project)
        full = complete_feedback(project)
        cases = [full.iloc[:-1].copy(), pd.concat([full, full.iloc[[0]]], ignore_index=True)]
        for column, value in [('yield_percent', np.nan), ('yield_percent', np.inf), ('yield_percent', 101),
                              ('nominal_time', 70), ('actual_time', 39), ('recipe_id', 'unknown'),
                              ('tube_id', 'unknown'), ('yield_se', -1)]:
            frame = full.copy()
            frame.loc[0, column] = value
            cases.append(frame)
        decreasing = full.copy()
        decreasing.loc[1, 'actual_time'] = 40
        cases.append(decreasing)
        for frame in cases:
            with self.subTest(case=frame.iloc[0].to_dict()):
                with self.assertRaises(ValueError):
                    real.observe_project(project, frame)
                self.assertEqual(project, before)

    def test_history_accepts_independent_replicates_and_fills_only_actual_time(self):
        project = real.new_project('History')
        recipe = project['conditions'][0]['recipe_id']
        frame = pd.DataFrame([{'tube_id': tube, 'recipe_id': recipe, 'nominal_time': t, 'yield_percent': 42}
                              for tube in ['repeat-a', 'repeat-b'] for t in TIMES])
        measured = real.import_history(project, frame)
        self.assertEqual(len(measured['observations']), 10)
        self.assertEqual({r['recipe_id'] for r in measured['observations']}, {recipe})
        self.assertTrue(all(r['actual_time'] == r['nominal_time'] for r in measured['observations']))
        with self.assertRaisesRegex(ValueError, 'already exist'):
            real.import_history(measured, frame)
        with self.assertRaisesRegex(ValueError, 'pending batch'):
            real.import_history(pending_fixture(), frame)

    def test_full_condition_columns_cannot_disagree_with_recipe(self):
        project = pending_fixture()
        frame = complete_feedback(project)
        frame['current_density'] = 999
        with self.assertRaisesRegex(ValueError, 'disagrees'):
            real.observe_project(project, frame)

    def test_pending_device_assignment_tampering_is_rejected(self):
        project = real.propose_project(real.new_project('Devices', {'equal_area_confirmed': True}))
        project['pending'][1]['device'] = project['pending'][0]['device']
        project['pending'][1]['slot'] = project['pending'][0]['slot']
        with self.assertRaisesRegex(ValueError, 'same device slot'):
            real.validate_project(project)

    def test_tube_cannot_be_split_across_batches_in_export(self):
        project = pending_fixture()
        measured = real.observe_project(project, complete_feedback(project))
        tube = measured['observations'][0]['tube_id']
        original_id = measured['observations'][0]['batch_id']
        measured['observations'][0]['batch_id'] = 'fake-batch'
        measured['batches'].append({'batch_id': 'fake-batch', 'status': 'completed', 'tube_ids': [tube]})
        self.assertTrue(any(r['tube_id'] == tube and r['batch_id'] == original_id for r in measured['observations']))
        with self.assertRaisesRegex(ValueError, 'exactly one batch'):
            real.validate_project(measured)

    def test_fast_feasibility_predicate_matches_exact_scheduler(self):
        conditions = make_space()
        settings = deepcopy(real.DEFAULT_SETTINGS)
        settings['equal_area_confirmed'] = True
        check = real._feasibility_callback(conditions, settings)
        planned = planned_week1_indices(conditions)
        fixtures = [planned[:4], planned, list(range(4)), list(range(15)), [0, 1, 540, 1080], [0, 0]]
        for indices in fixtures:
            try:
                feasible_schedule(conditions.iloc[indices], settings)
                expected = len(set(indices)) == len(indices)
            except ValueError:
                expected = False
            self.assertEqual(check(indices), expected)
        self.assertEqual(check(planned[::-1]), True)

    def test_settings_limits_are_checked_before_proposal(self):
        for settings in [{'mc_samples': 1}, {'fit_steps': 2001}, {'inventory': {'Graphite': -1}}, {'bogus': 2}]:
            with self.assertRaises(ValueError):
                real.new_project('Invalid settings', settings)

    def test_settings_changes_are_between_batches_and_preserve_history(self):
        project = real.new_project('Settings')
        changed = real.update_settings(project, {'equal_area_confirmed': True, 'inventory': {'Ni': 4}})
        self.assertEqual(project['revision'], 0)
        self.assertFalse(project['settings']['equal_area_confirmed'])
        self.assertEqual(changed['revision'], 1)
        self.assertEqual(changed['settings']['inventory']['Ni'], 4)
        self.assertEqual(changed['settings_history'][0]['before'], project['settings'])
        self.assertEqual(changed['settings_history'][0]['after'], changed['settings'])
        with self.assertRaisesRegex(ValueError, 'pending batch'):
            real.update_settings(pending_fixture(), {'model': 'signed'})


class StoreTransactions(unittest.TestCase):
    def test_revision_check_backup_and_all_revision_snapshots(self):
        with tempfile.TemporaryDirectory() as directory:
            project = real.new_project('Saved', {'device_mode': False, 'initial_method': 'coverage_random',
                                                'batch_size': 4, 'initial_n': 4})
            path = store.save_project(project, directory)
            self.assertEqual(store.load_project(path), project)
            proposed = real.propose_project(project)
            store.save_project(proposed, directory, expected_revision=0)
            self.assertEqual(store.load_project(path)['revision'], 1)
            self.assertEqual(store.load_project(path.with_name(path.stem + '.backup.json'))['revision'], 0)
            history = Path(directory) / 'history' / project['project_id']
            self.assertEqual(len(list(history.glob('revision_*.json'))), 2)
            with self.assertRaises(store.RevisionConflict):
                store.save_project(proposed, directory, expected_revision=0)
            self.assertEqual(store.load_project(path), proposed)
            self.assertEqual(len(store.list_projects(directory)), 1)
            restored_path = store.restore_project(proposed, directory)
            restored = store.load_project(restored_path)
            self.assertNotEqual(restored['project_id'], proposed['project_id'])
            self.assertEqual(restored['revision'], 0)
            self.assertEqual(restored['pending'], proposed['pending'])

    def test_windows_replace_failure_has_bounded_retries_and_preserves_old_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'state.json'
            store.atomic_json(path, {'old': True})
            error = PermissionError('sharing violation')
            error.winerror = 5
            with patch.object(store.os, 'replace', side_effect=error) as replacement, patch.object(store.time, 'sleep'):
                with self.assertRaises(PermissionError):
                    store.atomic_json(path, {'new': True}, attempts=3)
                self.assertEqual(replacement.call_count, 3)
            self.assertEqual(json.loads(path.read_text()), {'old': True})
            self.assertEqual(list(Path(directory).glob('*.tmp')), [])

    def test_windows_transient_replace_error_recovers_once(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'state.json'
            original_replace = store.os.replace
            calls = []
            def transient(source, target):
                calls.append(1)
                if len(calls) == 1:
                    error = PermissionError('sharing violation')
                    error.winerror = 32
                    raise error
                return original_replace(source, target)
            with patch.object(store.os, 'replace', side_effect=transient), patch.object(store.time, 'sleep'):
                store.atomic_json(path, {'ok': True})
            self.assertEqual(len(calls), 2)
            self.assertEqual(json.loads(path.read_text()), {'ok': True})

    def test_unrelated_permission_error_is_not_retried(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(store.os, 'replace', side_effect=PermissionError('ordinary denial')) as replacement:
                with self.assertRaises(PermissionError):
                    store.atomic_json(Path(directory) / 'state.json', {})
                self.assertEqual(replacement.call_count, 1)

    def test_lock_has_bounded_attempts_and_does_not_delete_other_writers_lock(self):
        with tempfile.TemporaryDirectory() as directory:
            project = real.new_project('Locked')
            lock = Path(directory) / (project['project_id'] + '.json.lock')
            lock.write_text('other writer')
            with patch.object(store.time, 'sleep'):
                with self.assertRaises(store.ProjectLocked):
                    store.save_project(project, directory)
            self.assertTrue(lock.exists())
            self.assertFalse((Path(directory) / (project['project_id'] + '.json')).exists())

    def test_corrupt_project_is_reported_not_hidden(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'bad.json'
            path.write_text('{broken')
            projects = store.list_projects(directory)
            self.assertEqual(len(projects), 1)
            self.assertTrue(projects[0]['error'])

    def test_nonfinite_json_never_replaces_previous_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'state.json'
            store.atomic_json(path, {'ok': 1})
            with self.assertRaises(ValueError):
                store.atomic_json(path, {'bad': float('nan')})
            self.assertEqual(json.loads(path.read_text()), {'ok': 1})
            self.assertEqual(list(Path(directory).glob('*.tmp')), [])


if __name__ == '__main__':
    unittest.main()
