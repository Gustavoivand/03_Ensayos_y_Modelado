from pathlib import Path
import sys, os, json
from collections import Counter
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]/'03_Ensayos_y_Modelado'
sys.path.insert(0, str(ROOT))
os.environ['MPLCONFIGDIR'] = str(OUT/'matplotlib')
from src.experiments import BenchmarkRunner, compute_problem_fingerprint
from src.optimization import hypervolume_2d
from src.optimization.pareto import normalize_objectives

cfg = json.loads((ROOT/'config/ensayo_03_deriva007_B50_s20261101.json').read_text(encoding='utf-8'))
run = ROOT/'data/results'/cfg['experiment_name']
s = json.loads((run/'experiment_summary.json').read_text(encoding='utf-8'))
result = {'methods':{},'checks':{},'step_refinement':[],'reference_sensitivity':{}}
methods = s['methods']
records = [r for m in methods.values() for r in m['records']]
initial = [[r['x_vector'] for r in m['records'][:10]] for m in methods.values()]
assert initial[0] == initial[1] == initial[2]
assert all(len(m['records'])==50 and len({tuple(r['x_vector']) for r in m['records']})==50 for m in methods.values())
assert s['provenance']['problem_fingerprint_sha256']==compute_problem_fingerprint(cfg,ROOT)['problem_fingerprint_sha256']
a,b = np.array(s['common_norm_a']),np.array(s['common_norm_b'])
for name,m in methods.items():
    good = [r for r in m['records'] if r['is_valid']]
    for r in good:
        assert r['meets_normative_shear'] and r['shear_capacity_ratio_min']>=1
        assert r['max_story_drift_x']<=.0070001 and r['max_story_drift_y']<=.0070001
        assert abs(r['ductility_mu']-min(r['ductility_mu_x'],r['ductility_mu_y']))<1e-12
    yn,_,_ = normalize_objectives(np.array(m['pareto_Y_raw']),bounds=(a,b))
    assert abs(hypervolume_2d(yn,np.full(2,1.1))-m['hv_final_norm'])<1e-12
    result['methods'][name] = {k:m[k] for k in ('hv_final_norm','auc_hv_norm','igd_plus_norm','n_valid_evals','n_failed_evals','total_wall_sec')}
    result['methods'][name].update({'statuses':dict(Counter(r['status'] for r in m['records'])),
        'mass_min_valid':min(r['mass_ton'] for r in good),'mu_max_valid':max(r['ductility_mu'] for r in good),
        'hv_at_30_common_scale':m['hv_history_norm'][29],'pareto_size':len(m['pareto_Y_raw'])})
    for ref in (1.05,1.1,1.2,1.5,2):
        result['reference_sensitivity'].setdefault(str(ref),{})[name]=hypervolume_2d(yn,np.full(2,ref))

with np.load(run/'capacity_curves.npz',allow_pickle=False) as archive:
    manifest = json.loads(str(archive['__manifest_json__']))
    for key in manifest:
        for axis in ('x','y'):
            theta=archive[f'{key}__story_drift_{axis}']
            assert np.isfinite(theta).all() and theta.max()<=.0070001
result['checks']={'common_initial':True,'unique_per_method':True,
    'unique_across_methods':len({tuple(r['x_vector']) for r in records}),
    'stored_evaluations':len(manifest),'fingerprint_matches':True,'valid_constraints_verified':True}

fine_cfg=json.loads(json.dumps(cfg))
fine_cfg['pushover']['num_steps_m']=320
runner=BenchmarkRunner(fine_cfg,ROOT)
for name,m in methods.items():
    r=max((r for r in m['records'] if r['is_valid']),key=lambda r:r['ductility_mu'])
    fine=runner.push_runner.evaluate(r['x_vector'])
    result['step_refinement'].append({'method':name,'x':r['x_vector'],'mu_160':r['ductility_mu'],
        'mu_320':fine.ductility_mu,'relative_change':abs(fine.ductility_mu/r['ductility_mu']-1),
        'valid_320':fine.is_valid,'status_320':fine.status})
diag=methods['Active_Pareto_Geometry']['active_diagnostics']
result['active_branches']=dict(Counter(d['branch_selected'] for d in diag))
(OUT/'verificacion.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result,ensure_ascii=False,indent=2))
