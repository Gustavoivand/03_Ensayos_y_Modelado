"""Ejecuta casos publicados con decisiones propias explícitas, sin optimización.

python tests/run_orejon_reconstruction.py --buildings A --profiles base fibers2 steps2 --output data/results/orejon_sensibilidad_01
"""
from dataclasses import asdict
from pathlib import Path
import argparse
import csv
import hashlib
import json
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.importer.orejon_models import build_orejon_model
from src.importer.section_catalog import SectionCatalog
from src.evaluator.pushover_runner import PushoverConfig, PushoverRunner
from src.experiments.runner import compute_code_fingerprint, collect_environment_versions


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='config/orejon_reconstruccion.json')
    p.add_argument('--buildings',nargs='+',default=['A','B','C','D'],choices=list('ABCD'))
    p.add_argument('--case',default='OP',help='OP u OM_01, OM_02, ... de las tablas')
    p.add_argument('--profiles',nargs='+',default=['adopted'])
    p.add_argument('--output',required=True,help='Directorio NUEVO relativo a 03 o absoluto')
    args=p.parse_args()
    cfg_path=Path(args.config)
    if not cfg_path.is_absolute(): cfg_path=ROOT/cfg_path
    cfg=json.loads(cfg_path.read_text(encoding='utf-8'))
    geom_path=ROOT/cfg['reference_geometry']
    reference=json.loads(geom_path.read_text(encoding='utf-8'))
    with (ROOT/cfg['reference_cases']).open(encoding='utf-8') as f:
        cases={(r['building'],r['case']):r for r in csv.DictReader(f)}
    profiles=cfg['sensitivity']['profiles']
    if any(name not in profiles for name in args.profiles):
        p.error('Perfil desconocido; revisar sensitivity.profiles en la configuración.')
    out=Path(args.output)
    if not out.is_absolute(): out=ROOT/out
    if out.exists(): p.error('La salida ya existe; elegir un directorio nuevo.')
    out.mkdir(parents=True)
    evidence=dict(config=cfg,config_sha256=hashlib.sha256(cfg_path.read_bytes()).hexdigest(),
        geometry_sha256=hashlib.sha256(geom_path.read_bytes()).hexdigest(),
        code_sha256=compute_code_fingerprint(ROOT),environment=collect_environment_versions(),
        interpretation='Independent models with assumed reinforcement. Not an exact reproduction or a normative design.',cases=[])
    for key in args.buildings:
        row=cases[(key,args.case)]
        building=reference['buildings'][key]
        vector=json.loads(row['vector'])
        for name in args.profiles:
            model=build_orejon_model(building,vector,cfg)
            catalog=SectionCatalog(model)
            push_cfg={**cfg['pushover'],**profiles[name],
                      'keep_recorder_files':True,'recorder_output_dir':str(out/'recorders')}
            start=time.perf_counter()
            result=PushoverRunner(model,catalog,PushoverConfig(**push_cfg)).evaluate(catalog.get_initial_vector(),eval_id=f'{key}_{args.case}_{name}')
            curve_path=out/f'{key}_{args.case}_{name}_curves.npz'
            np.savez_compressed(curve_path,dx=result.states_disp_x_m,vx=result.states_base_shear_x_kn,
                dy=result.states_disp_y_m,vy=result.states_base_shear_y_kn,
                drift_x=result.states_story_drift_x,drift_y=result.states_story_drift_y)
            record=dict(building=key,case=args.case,profile=name,vector_m=vector,pushover_config=push_cfg,
                valid=result.is_valid,status=result.status,
                mu_mean=result.ductility_mu,mu_x=result.ductility_mu_x,mu_y=result.ductility_mu_y,
                published_mu=float(row['published_mu_not_replicated']),
                published_weight_tonf=float(row['published_tonf']),
                simulated_seismic_mass_t=result.mass_ton,elapsed_sec=time.perf_counter()-start,
                governing_diagnostic_direction=result.governing_direction,
                diagnostic_bilinear=asdict(result.bilinear),directions=result.direction_diagnostics,
                v_max_x_kn=result.v_max_x_kn,v_max_y_kn=result.v_max_y_kn,
                nonlinear_evaluation_sec=result.elapsed_sec,curve_file=curve_path.name,
                all_axes_reached_strength_drop=all(d['limit_state_reached'] for d in result.direction_diagnostics.values()),
                normative_validated=False,
                demand_drift_check='not_performed',reinforcement_design='assumed_ratios_not_designed')
            evidence['cases'].append(record)
            (out/'results.json').write_text(json.dumps(evidence,indent=2,ensure_ascii=False),encoding='utf-8')
            print(json.dumps({k:record[k] for k in ('building','profile','valid','mu_mean','mu_x','mu_y','status','elapsed_sec')}),flush=True)


if __name__=='__main__': main()
