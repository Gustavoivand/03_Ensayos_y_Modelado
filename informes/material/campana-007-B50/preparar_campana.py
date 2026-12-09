"""Fija semillas y caja HV antes de observar la nueva campaña."""
from pathlib import Path
import json, sys, os, hashlib
import numpy as np
OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]/'03_Ensayos_y_Modelado'
sys.path.insert(0, str(ROOT))
os.environ['MPLCONFIGDIR'] = str(OUT/'matplotlib')
from src.experiments import BenchmarkRunner, compute_problem_fingerprint

cfg = json.loads((ROOT/'config/ensayo_03_deriva007_B50_s20261101.json').read_text(encoding='utf-8'))
runner = BenchmarkRunner(cfg,ROOT)
# Masa separable: extremos exactos de cada subcatálogo, sin analizar OpenSees.
options = runner.mass_evaluator._var_option_mass_kg
xmin = np.array([np.argmin(v) for v in options])
xmax = np.array([np.argmax(v) for v in options])
mmin = runner.mass_evaluator.evaluate_fast_ton(xmin)
mmax = runner.mass_evaluator.evaluate_fast_ton(xmax)
seeds = [int(v) for v in np.random.SeedSequence(20261102).generate_state(10)]
assert len(set(seeds))==10 and 20261101 not in seeds
cfg['experiment_name']='campana_007_B50_10semillas'
cfg['random_seed']=seeds[0]
cfg['replicate_seeds']=seeds
cfg['reference_bounds']={'f1_min':mmin,'f1_max':mmax,'f2_min':-2.,'f2_max':-1.}
cfg['seed_selection']={'method':'numpy.SeedSequence.generate_state','entropy':20261102,
    'n':10,'selection_uses_X_or_Y':False,'excluded_calibration_seed':20261101}
path=ROOT/'config/campana_007_B50_10semillas.json'
if path.exists(): raise FileExistsError(path)
path.write_text(json.dumps(cfg,indent=2,ensure_ascii=False),encoding='utf-8')
protocol={'config_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
    'fingerprints':compute_problem_fingerprint(cfg,ROOT),'seeds':seeds,
    'fixed_reference_bounds':cfg['reference_bounds'],'normalized_reference':[1.1,1.1],
    'mu_bounds_rationale':'[1,2] fixed before campaign; conservative reporting box informed by prior calibration, not a proven physical bound; no clipping of outliers.',
    'primary_comparison':'paired final HV geometric minus random at B=50',
    'secondary':['paired HV geometric minus direct NSGA-II','AUC_HV','validity','instrumented time'],
    'uncertainty':'95% percentile bootstrap CI of paired mean and median (20000 resamples); exact paired sign-flip test of mean under symmetric null, exploratory.',
    'calibration_seed_excluded_from_inference':20261101,
    'budget_includes_failed_queries':True,'n_initial_shared':10,
    'no_parameter_changes_or_seed_replacement_after_results':True}
(OUT/'protocolo_previo.json').write_text(json.dumps(protocol,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps(protocol,indent=2,ensure_ascii=False))
