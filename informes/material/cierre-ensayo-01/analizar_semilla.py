"""Audita la corrida fijada y comprueba refinamiento de paso sin nuevas búsquedas."""
from pathlib import Path
import sys, os, json, hashlib
from collections import Counter
import numpy as np
OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]/'03_Ensayos_y_Modelado'
sys.path.insert(0, str(ROOT))
os.environ['MPLCONFIGDIR'] = str(OUT/'matplotlib')
from src.experiments import BenchmarkRunner, compute_problem_fingerprint
from src.optimization import hypervolume_2d
from src.optimization.pareto import normalize_objectives

cfg = json.loads((ROOT/'config/ensayo_02_deriva03_s20261101.json').read_text(encoding='utf-8'))
run = ROOT/'data/results'/cfg['experiment_name']
s = json.loads((run/'experiment_summary.json').read_text(encoding='utf-8'))
methods = s['methods']
records = [r for m in methods.values() for r in m['records']]
a,b = np.array(s['common_norm_a']),np.array(s['common_norm_b'])
result = {'methods':{}, 'reference_sensitivity':{}, 'step_refinement':[]}
init = [[r['x_vector'] for r in m['records'][:10]] for m in methods.values()]
assert init[0] == init[1] == init[2]
assert all(len({tuple(r['x_vector']) for r in m['records']})==30 for m in methods.values())
assert len({tuple(r['x_vector']) for r in records}) == 70
assert s['provenance']['problem_fingerprint_sha256'] == compute_problem_fingerprint(cfg,ROOT)['problem_fingerprint_sha256']
for name,m in methods.items():
    rr = m['records']
    for r in rr:
        assert r['is_valid'] and r['meets_normative_shear'] is True
        assert r['shear_capacity_ratio_min'] >= 1
        assert r['max_story_drift_x'] <= .0300001 and r['max_story_drift_y'] <= .0300001
        assert abs(r['ductility_mu']-min(r['ductility_mu_x'],r['ductility_mu_y'])) < 1e-12
    y = np.array(m['pareto_Y_raw'])
    yn,_,_ = normalize_objectives(y,bounds=(a,b))
    assert abs(hypervolume_2d(yn,np.array([1.1,1.1]))-m['hv_final_norm']) < 1e-12
    result['methods'][name] = {k:m[k] for k in ['hv_final_norm','auc_hv_norm','igd_plus_norm','n_valid_evals','total_wall_sec','total_opensees_sec']}
    result['methods'][name].update({'pareto_size':len(y),'mass_min':min(r['mass_ton'] for r in rr),
        'mu_max':max(r['ductility_mu'] for r in rr),'min_shear_ratio':min(r['shear_capacity_ratio_min'] for r in rr),
        'termination':dict(Counter(r['termination_cause'] for r in rr)),
        'sources':dict(Counter(r['source_tag'] for r in rr))})
    for ref in (1.05,1.1,1.2,1.5,2.0):
        result['reference_sensitivity'].setdefault(str(ref),{})[name] = hypervolume_2d(yn,np.full(2,ref))

with np.load(run/'capacity_curves.npz',allow_pickle=False) as curves:
    manifest = json.loads(str(curves['__manifest_json__']))
    assert len(manifest) == 70
    for key,meta in manifest.items():
        for axis in ('x','y'):
            th = curves[f'{key}__story_drift_{axis}']
            d = curves[f'{key}__disp_{axis}_m']
            assert len(th) == len(d) and th.shape[1] == 3
            assert np.isfinite(th).all() and th.max() <= .0300001
result['integrity'] = {'unique_designs':70,'directional_curves':140,'common_initial_sample':True,
    'fingerprint_matches':True,'all_valid_shear_and_local_drift':True}

# Tres diseños ya existentes: máximo mu de cada método; 320 vs 160 incrementos.
fine_cfg = json.loads(json.dumps(cfg))
fine_cfg['pushover']['num_steps_m'] = 320
runner = BenchmarkRunner(fine_cfg,ROOT)
for name,m in methods.items():
    best = max(m['records'], key=lambda r:r['ductility_mu'])
    fine = runner.push_runner.evaluate(best['x_vector'])
    assert fine.is_valid
    rel = abs(fine.ductility_mu/best['ductility_mu']-1)
    result['step_refinement'].append({'method':name,'x':best['x_vector'],'mu_160':best['ductility_mu'],
        'mu_320':fine.ductility_mu,'relative_change':rel,'valid_320':fine.is_valid})

diags = methods['Active_Pareto_Geometry']['active_diagnostics']
active = [d for d in diags if d['acquisition_mode']=='active_geometry']
result['surrogate'] = {'active_queries':len(active),'branches':dict(Counter(d['branch_selected'] for d in active)),
    'prospective_mae_mu':float(np.mean([abs(d['predicted_f2_neg_mu']-d['true_f2_neg_mu']) for d in active]))}
old = json.loads((OUT.parents[0]/'evaluacion-ensayo-01/huellas-antes.json').read_text(encoding='utf-8-sig'))
hist = [v for v in old if 'data\\results\\ensayo_01_portico_3pisos_var\\' in v['Path']]
result['historical_unchanged'] = all(hashlib.sha256(Path(v['Path']).read_bytes()).hexdigest().upper()==v['SHA256'] for v in hist)
assert result['historical_unchanged']
(OUT/'analisis_semilla.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps(result,indent=2,ensure_ascii=False))
