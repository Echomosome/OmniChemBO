"""Bounded read-only v8 evidence audit; no fit, simulation or noise generation.

Reuses the v7 stdlib-only independent rectangle-union metric checker. Adds
controlled-arm coverage, preserved-baseline bytes, smoother diagnostics,
source-level information-boundary checks, and immutable persistence proofs.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import time

from prebench.audit_records import Audit, TIMES, ELECTRODES, checked_path, close, digest, read_json, table_valid

FAMILIES = {'fast_plateau', 'slow_high_yield', 'transient_degradation', 'induction_regime'}
FORBIDDEN_OLD_WORLD_SEEDS = {27182, 31415}


class V8Audit(Audit):
    def __init__(self, root, source_root, seconds, other_plan=None):
        super().__init__(root, source_root, seconds)
        self.other_plan = Path(other_plan) if other_plan else None
        self.proofs = Counter()
        self.variant_records = Counter()
        self.design = {}

    def source_checks(self, plan):
        for relative, expected in plan['scientific_source_sha256'].items():
            p = checked_path(self.source_root, relative)
            self.require(p.is_file() and self.file_hash(p) == expected, relative, 'frozen_source_hash')
        baseline_path = self.source_root / 'provenance/v7_baseline_sources.json'
        baseline, _ = read_json(baseline_path)
        self.require(bool(baseline.get('sha256')), 'baseline', 'baseline_hash_registry_nonempty')
        self.require(baseline.get('sha256') == plan.get('original_v7_source_sha256'), 'baseline', 'baseline_registry_matches_frozen_plan')
        self.require(self.file_hash(self.source_root / 'docs/V8_FROZEN_DESIGN.md') == plan.get('protocol_sha256'), 'source', 'frozen_protocol_hash')
        reference_root = checked_path(self.source_root, baseline['reference_root'])
        for relative, expected in baseline['sha256'].items():
            original = checked_path(reference_root, relative)
            active = checked_path(self.source_root, relative)
            self.require(self.file_hash(original) == expected, relative, 'retained_v7_reference_hash')
            self.require(self.file_hash(active) == expected, relative, 'active_v7_baseline_unmodified')
            self.require(original.read_bytes() == active.read_bytes(), relative, 'v7_baseline_byte_identity')
        # This is a deliberately narrow source contract, not a formal taint proof.
        runner = ast.parse((self.source_root / 'v8bench/runner.py').read_text(encoding='utf-8'))
        target_assignments = [n for n in ast.walk(runner) if isinstance(n, ast.Assign) and
                              any(isinstance(t, ast.Name) and t.id == 'train_y' for t in n.targets)]
        self.require(len(target_assignments) == 1, 'source', 'single_training_target_assignment')
        if len(target_assignments) == 1:
            self.require(ast.unparse(target_assignments[0].value) == 'observed_table[selected].reshape(-1).copy()',
                         'source', 'training_targets_selected_noisy_only')
        calls = [n for n in ast.walk(runner) if isinstance(n, ast.Call)]
        fits = [n for n in calls if isinstance(n.func, ast.Attribute) and n.func.attr == 'fit']
        suggests = [n for n in calls if isinstance(n.func, ast.Name) and n.func.id == 'suggest']
        self.require(len(fits) == 1 and len(suggests) == 1, 'source', 'single_optimizer_call_boundary')
        if len(fits) == 1:
            self.require(len(fits[0].args) == 2 and ast.unparse(fits[0].args[0]) == 'all_x[selected].reshape(-1, 7)' and
                         ast.unparse(fits[0].args[1]) == 'train_y', 'source', 'fit_inputs_selected_only')
        if len(suggests) == 1:
            names = {n.id for n in ast.walk(suggests[0]) if isinstance(n, ast.Name)}
            self.require(not (names & {'truth', 'observed_table', 'world', 'record'}), 'source', 'suggest_receives_no_oracle_tables')
            self.require(len(suggests[0].args) >= 2 and ast.unparse(suggests[0].args[1]) == 'all_x[remaining]',
                         'source', 'suggest_receives_remaining_conditions')
        imports = {(n.module, a.name) for n in ast.walk(runner) if isinstance(n, ast.ImportFrom) for a in n.names}
        self.require(('curve_opt.models', 'CurveGP') in imports and
                     ('curve_opt.acquisition', 'suggest') in imports and
                     ('v8opt.acquisition', 'suggest') in imports, 'source', 'baseline_and_smooth_dispatch_imports')

    def design_checks(self, plan):
        jobs = plan['runs']
        metadata = plan['world_metadata']
        worlds, variants, seeds = set(plan['world_ids']), set(plan['variants']), set(plan['seeds'])
        self.require(worlds == set(metadata), 'design', 'world_metadata_complete')
        splits = {metadata[w]['split'] for w in worlds}
        self.require(len(splits) == 1, 'design', 'one_split_per_campaign')
        family_counts = Counter(metadata[w]['family'] for w in worlds)
        self.require(set(family_counts) == FAMILIES, 'design', 'four_fixed_families')
        world_seeds = [metadata[w]['world_seed'] for w in worlds]
        self.require(len(set(world_seeds)) == len(world_seeds), 'design', 'world_seeds_distinct_across_families')
        self.require(not (set(world_seeds) & FORBIDDEN_OLD_WORLD_SEEDS), 'design', 'world_seeds_exclude_v7')
        # Development is 4 x 1 x 7; held-out is 8 x 3 x 7. Names of the split
        # are recorded, while these exact matrix dimensions define the check.
        development = len(worlds) == 4 and len(seeds) == 1
        heldout = len(worlds) == 8 and len(seeds) == 3
        self.require(development or heldout, 'design', 'planned_matrix_dimensions')
        self.require(len(variants) == 7, 'design', 'seven_frozen_arms')
        self.require(plan.get('primary') == {'metric': 'hvr', 'round': 4, 'candidate': 'ordinary_smooth240', 'baseline': 'ordinary_legacy60'}, 'design', 'prespecified_primary_contrast')
        self.require(set(family_counts.values()) == {1 if development else 2}, 'design', 'balanced_family_worlds')
        expected = {(w, s, v) for w in worlds for s in seeds for v in variants}
        observed = [(j['world_id'], j['spec']['seed'], j['spec']['variant']) for j in jobs]
        self.require(len(observed) == len(set(observed)) and set(observed) == expected, 'design', 'complete_world_seed_arm_grid')
        for j in jobs:
            spec = j['spec']
            self.require(all(spec.get(k) == v for k, v in plan['variants'][spec['variant']].items() if k != 'seed'),
                         j['run_id'], 'spec_matches_frozen_arm')
            self.require(all(spec.get(k) == v for k, v in {'initial_n': 12, 'batch_size': 10, 'rounds': 4,
                         'mc_samples': 128, 'domain': 'free', 'initialization': 'coverage_maximin', 'noise': 'moderate'}.items()),
                         j['run_id'], 'common_experimental_budget')
            self.require(spec.get('tau_pp') == .5 and spec.get('fit_steps') in {60, 240}, j['run_id'], 'frozen_tau_and_fit_budget')
        ordinary = {(v['policy'], v['fit_steps']) for v in plan['variants'].values() if v['model'] == 'ordinary' and v['policy'] != 'endpoint'}
        self.require(ordinary == {('curve_nehvi', 60), ('curve_nehvi', 240), ('curve_log_softplus', 60), ('curve_log_softplus', 240)},
                     'design', 'ordinary_two_by_two_ablation')
        if self.other_plan:
            other, _ = read_json(self.other_plan)
            self.require(digest({k: v for k, v in other.items() if k != 'manifest_sha256'}) == other.get('manifest_sha256'),
                         'other_plan', 'other_plan_manifest_hash')
            other_seeds = {m['world_seed'] for m in other['world_metadata'].values()}
            self.require(not (set(world_seeds) & other_seeds), 'design', 'development_heldout_world_disjoint')
            self.require(not (worlds & set(other['world_ids'])), 'design', 'development_heldout_world_ids_disjoint')
            strip_seeds = lambda entries: {name: {k: v for k, v in spec.items() if k != 'seed'} for name, spec in entries.items()}
            self.require(strip_seeds(plan['variants']) == strip_seeds(other['variants']), 'design', 'same_arms_across_splits')
        else:
            self.warnings.append('No --other-plan supplied; cross-file development/heldout disjointness was not checked.')
        self.design = {'split': sorted(splits), 'families': dict(family_counts), 'worlds': len(worlds),
                       'replicates_per_world': len(seeds), 'variants': len(variants), 'expected_runs': len(expected),
                       'statistical_unit': 'world mean after averaging paired replicate differences',
                       'fixed_family_weighting': 'each of four families one quarter; approximate small-sample world t interval'}

    def persistence_checks(self, record, raw, run_path):
        rid = record['run_id']
        checkpoints = record.get('round_checkpoints', [])
        metrics = record.get('metrics', [])
        self.require(len(checkpoints) == len(metrics), rid, 'one_proof_per_complete_round')
        previous = None
        for j, item in enumerate(checkpoints, 1):
            self.deadline()
            path = checked_path(run_path.parent, item['path'])
            proof, proof_raw = read_json(path)
            sha = hashlib.sha256(proof_raw).hexdigest()
            self.require(item.get('round') == j and sha == item.get('sha256'), rid, 'round_proof_file_hash')
            self.require(proof.get('schema') == 'curve-v8-round-proof-v1' and proof.get('phase') == 'revealed', rid, 'round_proof_schema')
            self.require(proof.get('previous_checkpoint_sha256') == previous, rid, 'round_proof_hash_chain')
            for k in ('run_id', 'config', 'seed', 'world_id', 'manifest_sha256', 'world_sha256', 'observation_table_sha256', 'initial_indices'):
                self.require(proof.get(k) == record.get(k), rid, 'round_proof_metadata', k)
            self.require(proof.get('current_round') == j and proof.get('metrics') == metrics[:j] and
                         proof.get('events') == record['events'][:2*j], rid, 'round_proof_prefix_identity')
            self.require(proof.get('selected_indices') == record['events'][2*j-1]['observed_indices'], rid, 'round_proof_selected_identity')
            previous = sha
            self.proofs['round'] += 1
        self.require(record.get('last_checkpoint_sha256') == previous, rid, 'final_round_proof_identity')
        terminal_path = run_path.with_name(run_path.stem + '.terminal.json')
        if record.get('status') != 'running':
            terminal, _ = read_json(terminal_path)
            self.require(terminal.get('schema') == 'curve-v8-terminal-proof-v1', rid, 'terminal_proof_schema')
            self.require(terminal.get('record_file') == run_path.name and terminal.get('record_bytes') == len(raw) and
                         terminal.get('record_sha256') == hashlib.sha256(raw).hexdigest(), rid, 'terminal_raw_byte_proof')
            for k in ('run_id', 'config', 'world_id', 'manifest_sha256', 'status', 'phase', 'finished_utc',
                      'elapsed_seconds', 'selected_indices', 'last_checkpoint_sha256', 'error'):
                self.require(terminal.get(k) == record.get(k), rid, 'terminal_metadata_identity', k)
            self.require(terminal.get('rounds_completed') == len(metrics) and terminal.get('events_count') == len(record['events']) and
                         terminal.get('final_metric') == (metrics[-1] if metrics else None), rid, 'terminal_final_metric_identity')
            self.proofs['terminal'] += 1

    def audit_run(self, record, job, world, manifest_hash):
        super().audit_run(record, job, world, manifest_hash)
        rid, spec = job['run_id'], job['spec']
        self.variant_records[spec['variant']] += 1
        self.require(record.get('runner_version') == 'v8-controlled-ablation', rid, 'v8_runner_identity')
        initial = record.get('initial_indices', [])
        if initial:
            self.require(Counter(record['conditions'][i]['electrode'] for i in initial) == Counter({e: 3 for e in ELECTRODES}),
                         rid, 'initial_three_per_electrode')
        for event in record.get('events', []):
            if event['kind'] != 'propose' or event['round'] == 1:
                continue
            diag = event['diagnostics']['acquisition']
            self.require(diag.get('policy') == spec['policy'] and diag.get('mc_samples') == spec['mc_samples'], rid, 'acquisition_policy_and_samples')
            model = event['diagnostics']['model']
            history = model.get('loss_history', [])
            self.require(len(history) == spec['fit_steps'] + 1 and all(math.isfinite(x) for x in history), rid, 'fit_history_includes_step_zero_and_budget')
            best = model.get('best_step')
            self.require(isinstance(best, int) and 0 <= best <= spec['fit_steps'] and close(history[best], min(history)), rid, 'best_fit_iterate_retained')
            if spec['policy'] == 'curve_log_softplus':
                self.require(diag.get('tau_pp') == spec['tau_pp'] and close(diag.get('tau_normalized'), spec['tau_pp']/100) and
                             close(diag.get('pointwise_hv_smoothing_error_bound'), .9*spec['tau_pp']/100*math.log(2)), rid, 'smoothing_temperature_and_bias_bound')
                nzero = sum(s['all_mc_zero_count'] for s in diag['steps'])
                self.require(diag.get('all_mc_zero_count') == nzero and diag.get('raw_hard_mc_zero_count') == nzero and
                             close(diag.get('all_mc_zero_fraction'), nzero/max(1, diag['scored_candidates'])) and
                             close(diag.get('raw_hard_mc_zero_fraction'), diag.get('all_mc_zero_fraction')), rid, 'raw_hard_zero_aggregation')
                for step in diag['steps']:
                    self.require(step.get('raw_hard_mc_zero_count') == step['all_mc_zero_count'] and
                                 step.get('raw_hard_all_candidates_zero') == (step['all_mc_zero_count'] == step['eligible_candidates']), rid, 'hard_zero_separate_from_smooth_score')
                    self.require(math.isfinite(step['log_acquisition']) and math.isfinite(step['min_log_acquisition']) and
                                 close(step['log_score_spread'], step['log_acquisition']-step['min_log_acquisition']) and
                                 step['log_score_spread'] >= 0 and 1 <= step['exact_max_score_ties'] <= step['max_score_ties'] <= step['eligible_candidates'],
                                 rid, 'finite_smooth_score_diagnostics')
        # Independently check apparent-winner evaluation in addition to latent
        # discovered-set metrics checked by the inherited rectangle evaluator.
        truth, observed = record.get('truth'), record.get('observations_table')
        if truth and observed:
            for metric, reveal in zip(record.get('metrics', []), [e for e in record.get('events', []) if e['kind'] == 'reveal']):
                indices = reveal['observed_indices']
                _, _, i, t = max(((observed[i][t], -p*5-t, i, t) for p, i in enumerate(indices) for t in range(5)), key=lambda x: (x[0], x[1]))
                expected = {'observed_argmax_recipe_id': record['conditions'][i]['recipe_id'], 'observed_argmax_time_min': TIMES[t],
                            'observed_argmax_latent_yield': truth[i][t], 'identified_yield_gap': max(max(row) for row in truth)-truth[i][t]}
                self.require(close(metric, expected), rid, 'independent_observed_argmax_evaluation')

    def run(self):
        plan, timed_out = None, False
        try:
            plan, _ = read_json(self.root / 'frozen_plan.json')
            self.require(digest({k: v for k, v in plan.items() if k != 'manifest_sha256'}) == plan.get('manifest_sha256'), 'manifest', 'canonical_manifest_hash')
            jobs = plan['runs']
            if not isinstance(jobs, list) or len(jobs) > 10000:
                raise ValueError('At most 10000 planned records are permitted')
            ids = [j['run_id'] for j in jobs]
            self.require(len(ids) == len(set(ids)), 'manifest', 'unique_planned_ids')
            self.source_checks(plan)
            self.design_checks(plan)
            worlds = {}
            for wid in plan['world_ids']:
                self.deadline()
                world, raw = read_json(checked_path(self.root/'worlds', wid+'.json'))
                self.require(hashlib.sha256(raw).hexdigest() == plan['worlds_sha256'][wid], wid, 'world_file_hash')
                self.require(world.get('world_id') == wid and world.get('schema') == 'synthetic-curve-world-v1', wid, 'world_identity')
                metadata = plan['world_metadata'][wid]
                self.require(world.get('family') == metadata['family'] and world.get('world_seed') == metadata['world_seed'], wid, 'world_parameter_identity')
                self.require(world.get('times') == TIMES and table_valid(world.get('truth')), wid, 'world_table')
                self.require(len(world.get('conditions', [])) == 2160 and len({r['recipe_id'] for r in world['conditions']}) == 2160, wid, 'world_conditions_unique')
                self.require(world.get('provenance', {}).get('measured_chemistry') is False, wid, 'explicit_synthetic_provenance')
                worlds[wid] = world
            present = {p.stem for p in (self.root/'runs').glob('*.json') if not p.name.endswith('.terminal.json')}
            self.unexpected = sorted(present-set(ids))
            self.require(not self.unexpected, 'records', 'no_unplanned_records', self.unexpected)
            for job in jobs:
                self.deadline()
                path = checked_path(self.root/'runs', job['run_id']+'.json')
                if not path.exists():
                    self.missing.append(job['run_id'])
                    self.statuses['missing'] += 1
                    continue
                try:
                    record, raw = read_json(path)
                    self.require(record.get('status') != 'completed_recovered', job['run_id'], 'no_undeclared_recovery')
                    self.audit_run(record, job, worlds[job['world_id']], plan['manifest_sha256'])
                    self.persistence_checks(record, raw, path)
                except TimeoutError:
                    raise
                except Exception as exc:
                    self.require(False, job['run_id'], 'record_read_or_validation_exception', f'{type(exc).__name__}: {exc}')
                self.visited += 1
        except TimeoutError as exc:
            timed_out = True
            self.warnings.append(str(exc))
        except Exception as exc:
            self.require(False, 'audit', 'manifest_or_source_exception', f'{type(exc).__name__}: {exc}')
        n = len(plan['runs']) if plan else None
        complete = n is not None and self.statuses['completed'] == n and not self.missing and not self.unfinished and not timed_out
        code = 1 if self.error_count else 0 if complete else 2
        return {'schema': 'v8-readonly-audit-v1', 'created_utc': datetime.now(timezone.utc).isoformat(),
                'result': 'pass' if code == 0 else 'integrity_errors' if code == 1 else 'incomplete', 'exit_code': code,
                'manifest_sha256': plan.get('manifest_sha256') if plan else None, 'planned_records': n, 'visited_records': self.visited,
                'status_counts': dict(self.statuses), 'variant_record_counts': dict(self.variant_records), 'proof_counts': dict(self.proofs),
                'complete_campaign': complete, 'error_count': self.error_count, 'errors': self.errors, 'errors_truncated': self.error_count > len(self.errors),
                'missing_records': self.missing, 'unfinished_records': self.unfinished, 'unexpected_records': self.unexpected,
                'check_counts': dict(self.checks), 'warnings': self.warnings, 'design': self.design,
                'paired_initial_groups': len(self.initials), 'paired_noise_groups': len(self.noise_hashes),
                'execution': {'elapsed_seconds': time.monotonic()-self.started, 'maximum_seconds': self.seconds, 'deadline_exceeded': timed_out,
                              'benchmark_runs': 0, 'model_fits': 0, 'noise_regeneration': False, 'simulation': False, 'evidence_modified': False},
                'limitations': ['Source inspection checks specific call boundaries, not a formal whole-program oracle-isolation proof.',
                                'Noise values are hashed and paired, not regenerated.', 'Stored metrics are checked independently of model predictions.',
                                'This audit is not a Windows platform test or a generalization guarantee.']}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--source-root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--other-plan', type=Path, help='Frozen plan from the other split; verifies disjoint worlds')
    parser.add_argument('--output', type=Path, required=True, help='New report path outside raw evidence directories')
    parser.add_argument('--max-seconds', type=float, default=180)
    args = parser.parse_args(argv)
    if not math.isfinite(args.max_seconds) or not 1 <= args.max_seconds <= 1800:
        parser.error('--max-seconds must be in [1,1800]')
    if args.output.exists():
        parser.error('Refusing to overwrite an existing audit report')
    if any(args.output.resolve().is_relative_to(args.root.resolve()/d) for d in ('runs', 'worlds', 'logs', 'specs')):
        parser.error('Audit report must be outside raw evidence directories')
    report = V8Audit(args.root, args.source_root, args.max_seconds, args.other_plan).run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({k: report[k] for k in ('result', 'exit_code', 'planned_records', 'visited_records', 'status_counts', 'error_count')}, ensure_ascii=False))
    return report['exit_code']


if __name__ == '__main__':
    raise SystemExit(main())
