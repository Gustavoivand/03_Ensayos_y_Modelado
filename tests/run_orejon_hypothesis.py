"""Prueba exploratoria A–D con n0=5 y B=10 por método, sin selección de semillas.

Preparar primero: python tests/run_orejon_hypothesis.py --prepare
Ejecutar: python tests/run_orejon_hypothesis.py --buildings A B C D
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time
from dataclasses import asdict
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.experiments.runner import BenchmarkRunner, compute_code_fingerprint
from src.experiments.orejon_problem import OrejonProblem

DEFAULT='config/orejon_hipotesis_n5_B10_s20261031.json'


def prepare(target):
    if target.exists(): raise FileExistsError(f'Ya existe {target}')
    profile=json.loads((ROOT/'config/orejon_reconstruccion.json').read_text(encoding='utf-8'))
    source=ROOT/profile['reference_geometry']
    buildings=json.loads(source.read_text(encoding='utf-8'))['buildings']
    campaign=dict(purpose='Exploratory behavior and cost, not statistical confirmation or normative validation',
        seed_selection='20261031 fixed before any nonlinear campaign response; no response-based selection',
        sequential_execution=True,profile=profile,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),cases={})
    for key,b in buildings.items():
        problem=OrejonProblem(key,b,profile)
        lo,hi=problem.catalog.bounds_int
        campaign['cases'][key]=dict(
            experiment_name=f'orejon_{key}_n5_B10_s20261031',
            problem_source_path=profile['reference_geometry'],
            problem=dict(kind='orejon_independent',building=key,profile=profile),
            grouping_mode='14_discrete_dimensions',pushover=profile['pushover'],
            budget=dict(n_initial=5,max_evaluations=10,periodic_random_interval=0),
            random_seed=20261031,
            surrogate=dict(train_fraction=.7,n_estimators=60,max_depth=10,min_samples_split=2,min_samples_leaf=1),
            nsga2_surrogate=dict(pop_size=60,n_generations=35,crossover_prob=.9,mutation_prob=.2),
            geometry=dict(convexity_tol=.001,inverse_candidates_extra=300,policy='conditional_geometry'),
            reference_bounds=dict(f1_min=problem.mass_evaluator.evaluate_fast_ton(lo),
                f1_max=problem.mass_evaluator.evaluate_fast_ton(hi),f2_min=-30.,f2_max=-1.))
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(campaign,indent=2,ensure_ascii=False),encoding='utf-8')
    print(f'Protocolo fijado: {target}',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default=DEFAULT)
    p.add_argument('--prepare',action='store_true')
    p.add_argument('--buildings',nargs='+',choices=list('ABCD'),default=list('ABCD'))
    p.add_argument('--output',default='orejon_hipotesis_n5_B10_s20261031',help='Subcarpeta nueva en data/results')
    p.add_argument('--resume',action='store_true',help='Sólo omite edificios completos; no mezcla corridas parciales.')
    args=p.parse_args()
    target=ROOT/args.config
    if args.prepare:
        prepare(target)
        return
    campaign=json.loads(target.read_text(encoding='utf-8'))
    source=ROOT/campaign['profile']['reference_geometry']
    if hashlib.sha256(source.read_bytes()).hexdigest()!=campaign['source_sha256']:
        raise ValueError('Cambió la geometría después de fijar el protocolo.')
    buildings=json.loads(source.read_text(encoding='utf-8'))['buildings']
    folder=ROOT/'data/results'/args.output
    manifest_path=folder/'campaign_progress.json'
    if folder.exists() and not args.resume:
        raise FileExistsError('La salida existe; usar otra o --resume para edificios completos.')
    folder.mkdir(parents=True,exist_ok=True)
    code_sha=compute_code_fingerprint(ROOT)
    cfg_sha=hashlib.sha256(target.read_bytes()).hexdigest()
    progress=dict(config_sha256=cfg_sha,code_sha256=code_sha,started_epoch=time.time(),buildings={})
    if manifest_path.exists():
        progress=json.loads(manifest_path.read_text(encoding='utf-8'))
        if progress['config_sha256']!=cfg_sha or progress['code_sha256']!=code_sha:
            raise ValueError('No se puede reanudar con código o protocolo distintos.')
    for key in args.buildings:
        if args.resume and progress['buildings'].get(key,{}).get('state')=='complete': continue
        case_folder=folder/key
        if case_folder.exists():
            raise FileExistsError(f'Hay datos parciales en {case_folder}; conservarlos y usar otra salida.')
        cfg=campaign['cases'][key]
        problem=OrejonProblem(key,buildings[key],campaign['profile'],case_folder/'journal')
        progress['buildings'][key]=dict(state='running',started_epoch=time.time())
        manifest_path.write_text(json.dumps(progress,indent=2),encoding='utf-8')
        runner=BenchmarkRunner(cfg,ROOT,problem=problem)
        summary=runner.run(output_subdir=f'{args.output}/{key}')
        methods=summary.methods
        # Integridad del presupuesto y de la inicialización compartida.
        initials=[tuple(tuple(r.x_vector) for r in m.records[:5]) for m in methods.values()]
        assert all(v==initials[0] for v in initials)
        assert all(len(m.records)==10 for m in methods.values())
        assert len(runner._curves_store)==20
        for method in methods.values():
            for record in method.records:
                if record.is_valid:
                    assert abs(record.ductility_mu-(record.ductility_mu_x+record.ductility_mu_y)/2)<1e-10
        progress['buildings'][key]=dict(state='complete',finished_epoch=time.time(),
            process_wall_sec=summary.provenance['process_wall_sec'],
            methods={name:dict(hv=method.hv_final_norm,valid=method.n_valid_evals,
                ops_sec=method.total_opensees_sec,overhead_sec=method.total_wall_sec-method.total_opensees_sec)
                for name,method in methods.items()})
        manifest_path.write_text(json.dumps(progress,indent=2),encoding='utf-8')
        print(f'EDIFICIO {key} COMPLETO',flush=True)


if __name__=='__main__': main()
