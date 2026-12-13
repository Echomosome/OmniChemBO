# Rebuilt v7 integration contract (2026-10-04)
No benchmark matrices, simulations, or comparisons may be RUN in this reconstruction. Unit fixtures are allowed. Original v7 source/168 records missing. Do not fabricate results. Preserve v6 separately.

## space.py (numpy/pandas)
TIMES = np.array([40.,60.,80.,100.,120.]); ELECTRODES=['Graphite','Ni','Sn','Mg']; FACTORS=['electrode','current_density','tempol','acn_fraction','temperature','tbaoac']; NUMERIC=FACTORS[1:].
make_space()->DataFrame recipe_id and FACTORS, 2160 rows. validate_space(frame)->DataFrame.
encode(frame, times=TIMES)->np.ndarray (n,len(times),7); 5 normalized numeric, normalized time (t-40)/80, electrode integer index.
initial_indices(frame,n,seed=0,method='coverage_maximin')->list[int] positional indices. All initial methods only use conditions; coverage methods cover electrode and then balanced; free methods no quotas.
planned_week1_indices(frame)->list[int] 12.
feasible_schedule(frame, settings)->DataFrame with device,slot, or raise ValueError. settings device_mode(bool),equal_area_confirmed(bool),devices(3),slots_per_device(5),share_temperature(True),inventory(dict each electrode3).
maximum_tubes(settings)->int.

## models.py / acquisition.py
CurveGP(kind='ordinary',steps=60,seed=0).fit(X,y,tube_ids=None)->self; .model = fitted BoTorch GP, .diagnostics dict. X=(obs,7), y=(obs,), uses all time points. kinds ordinary,signed,role_mix,role_add,role_product.
suggest(gp,candidate_X,q,X_baseline,seed=0,mc_samples=128,policy='curve_nehvi',allowed_callback=None,chunk_size=32)->(list[int], diagnostics). candidate_X=(remaining,5,7), X_baseline=(observed recipes*5,7) at nominal grid; allowed_callback(selected_positions_plus_new)->bool. Policy endpoint genuine qLogNEI at120; pareto genuine qLogNEHVI with time objective; curve_nehvi custom exact-grid MC noisy EHVI (NOT qLogNEHVI). Whole tubes only; no truth arg; no candidate sub-pool. Fits CPU double.

## metrics.py
pareto_points(yields, times)->np.ndarray columns time,yield; hypervolume(curves)->float curves shape(n,5), fixed normalized objective yield/100,(130-t)/100 reference0. No clip upper yield, negative bounded at0 for HV.
curve_metrics(observed_curves,truth_curves=None)->dict JSON scalars; truth only evaluator.

## real.py
DEFAULT_SETTINGS dict. new_project(name,settings=None,seed=0,frame=None)->dict schema='curve-project-v7-rebuilt',revision0,conditions(list records),settings,pending(list records),observations(list records),batches(list),project_id uuidhex.
propose_project(project)->new dict (deep copy), revision+1; creates pending tubes recipe_id,tube_id,batch_id,device,slot,all FACTORS. First batch planned_week1 or initialization; next fit observed data and suggest. q=min(batch_size,capacity,remaining) explicit diagnostics. No action on import.
feedback_template(project)->DataFrame tube_id,recipe_id,nominal_time,actual_time,yield_percent,yield_se; 5 rows/tube.
observe_project(project,frame)->new dict revision+1; full pending batch required, no partial missing/zero fill; finite yields0..100; nominal grid exact, actual time optional40..120; keep tube IDs for repeats.
import_history(project,frame)->new dict revision+1; historical frame tube_id,recipe_id,nominal_time,yield_percent, optionalactual_time,yield_se; only complete curves, replicates permitted differenttubeIDs.
validate_project(project)->None.
curve_opt/store.py revision checked atomic JSON with bounded Windows retry, backups, project listing. No eval/pickle imported config.

## benchmark protocol runner (root owner)
User-supplied COMPLETE measured trajectory CSV recipe_id,nominal_time,yield_percent; one row/grid time/recipe. Never infer trajectories from static Nature endpoint files. benchmark input parsed to conditions frame + truthcurves; optimizer sees only selected rows. Paired starts, no forced allocation after first batch. initial counts budget round1; default4rounds, throughput up to7. Record stage propose/reveal, complete conditions, acquisition/modeldiagnostics, goal yield each time, HV, failtraceback. Frozen source/config/hash. NO BENCHMARK RUN NOW.
Record schema 'curve-run-v7-rebuilt',status,config,seed,conditions,truth,events(list),metrics(list),error. Each event kind propose/reveal,round(int1based),indices(list positions),observed_indices(cumulative after reveal),diagnostics. truth plotting opt-in; best/goal evaluator permitted comparison. Runner API documented separately.

## UI (UI agent)
Standalone workbench_v7.py imports curve_opt/dashboard.py main(); Streamlit teal#238478 /gray#243b50. Pages overview, real SMBO, benchmark configure (runner explicit opt-in only), replay/import results. Reuse v6 as separate untouched companion, no need import v6. Actual full-condition tables and masked recipe*time heatmap, curves, yield-goal/Pareto when reference available. No fabricated plotted benchmark. UI adapt to this contract, tell root issues.
