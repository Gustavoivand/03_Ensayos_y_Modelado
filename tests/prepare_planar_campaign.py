"""Genera geometrías, pools y campaña 2D sin ejecutar simulaciones."""
from pathlib import Path
import copy
import hashlib
import json
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.experiments.planar_problem import PlanarProblem
from tests.run_orejon_vm import validate_config


def prepare():
    folder=ROOT/'config/planar_20261102'
    if folder.exists(): raise FileExistsError('No sobrescribir la campaña preparada.')
    folder.mkdir(parents=True)
    buildings={}
    for key,spans,hs in [('A',[4.],[3.,3.]),('B',[4.,4.],[3.,3.]),
                          ('C',[4.,4.,4.],[3.,3.]),('D',[5.,3.],[3.5,2.8])]:
        buildings[key]=dict(spans_m=spans,heights_m=hs,tributary_width_m=3.,
            column_sections_m=[[s,s] for s in [.25,.30,.35,.40,.45]],
            beam_sections_m=[[.25,h] for h in [.30,.35,.40,.45,.50]])
    source=folder/'frames.json'
    source.write_text(json.dumps(dict(buildings=buildings),indent=2)+'\n',encoding='utf-8',newline='\n')
    config=json.loads((ROOT/'config/selectores_20261102/B50.json').read_text(encoding='utf-8'))
    profile=dict(kind='planar2d',reference_geometry=source.relative_to(ROOT).as_posix(),
        density_kg_m3=2400.,floor_mass_kg_m2=500.,fc_pa=24e6,fy_pa=420e6,
        cover_m=.04,column_steel_ratio=.02,beam_steel_ratio=.012,
        pushover=dict(direction='X',capacity_idealization='bilinear_endpoint',ultimate_drop_ratio=.85,
            n_integration_pts=5,fiber_mesh_scale=1,pdelta=True,demand_reference='weight',
            enforce_min_base_shear=False,normative_amplifier=1.,target_drift_ratio=.12,
            num_steps_m=240,story_drift_limit_x=.03,accept_capped_ductility=False,
            keep_recorder_files=False))
    config.update(campaign_name='planar_20261102_B50',profile_name='PLANAR_B50',profile=profile,
        geometry_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        seed_selection=dict(entropy=[20261102,2,50],generator='numpy.SeedSequence.generate_state',uses_responses=False),
        purpose='Benchmark RC 2D: minimizar masa total tributaria y maximizar ductilidad hasta estado limite operativo',
        reference_bounds={})
    poolfolder=ROOT/'data/seeds/planar_20261102'; poolfolder.mkdir(parents=True,exist_ok=False)
    seeds=[int(s) for s in np.random.SeedSequence([20261102,2,50]).generate_state(10)]
    config['replicates']=[]
    for i,seed in enumerate(seeds,1):
        problem=PlanarProblem('A',buildings['A'],profile)
        path=poolfolder/f'seed_{i:02d}_{seed}.json'
        path.write_text(json.dumps(dict(seed=seed,indices=problem.catalog.sample_random(200,np.random.default_rng(seed)).tolist()),indent=2)+'\n',encoding='utf-8',newline='\n')
        config['replicates'].append(dict(index=i,seed=seed,path=path.relative_to(ROOT).as_posix(),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    for key,b in buildings.items():
        problem=PlanarProblem(key,b,profile); lo,hi=problem.catalog.bounds_int
        config['reference_bounds'][key]=dict(f1_min=problem.mass_evaluator.evaluate_fast_ton(lo),
            f1_max=problem.mass_evaluator.evaluate_fast_ton(hi),f2_min=-30.,f2_max=-1.)
    validate_config(config)
    for name in ['B50','smoke']:
        cfg=copy.deepcopy(config)
        if name=='smoke':
            cfg.update(campaign_name='planar_20261102_smoke',profile_name='PLANAR_SMOKE',
                budget=dict(n_initial=8,max_evaluations=12,periodic_random_interval=0),
                initial_pool_prefix=8,milestones=[8,12])
        (folder/f'{name}.json').write_text(json.dumps(cfg,indent=2,ensure_ascii=False)+'\n',encoding='utf-8',newline='\n')
    print(folder)


if __name__=='__main__': prepare()
