"""Genera diez semillas, pools iniciales y perfiles de presupuesto para la VM."""
from pathlib import Path
import copy
import hashlib
import json
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.experiments.orejon_problem import OrejonProblem


def prepare(folder=None):
    target=Path(folder) if folder else ROOT/'config/orejon_vm_20261101'
    if target.exists(): raise FileExistsError(f'Conservar lo existente; elegir otra carpeta: {target}')
    profile=json.loads((ROOT/'config/orejon_reconstruccion.json').read_text(encoding='utf-8'))
    source=ROOT/profile['reference_geometry']
    buildings=json.loads(source.read_text(encoding='utf-8'))['buildings']
    # Entropía documentada; sin seleccionar ni filtrar respuestas estructurales.
    entropy=[20261101,514200]
    seeds=[int(v) for v in np.random.SeedSequence(entropy).generate_state(10)]
    assert len(set(seeds))==10 and 20261031 not in seeds
    target.mkdir(parents=True)
    pool_folder=ROOT/'data/seeds/orejon_vm_20261101'
    if folder is not None: pool_folder=target/'pools'
    pool_folder.mkdir(parents=True,exist_ok=False)
    first=OrejonProblem('A',buildings['A'],profile)
    pools=[]
    for i,seed in enumerate(seeds,1):
        values=first.catalog.sample_random(200,np.random.default_rng(seed))
        pool_path=pool_folder/f'seed_{i:02d}_{seed}.json'
        pool_path.write_text(json.dumps(dict(seed=seed,indices=values.tolist(),
            shape=[200,14],sampling='uniform_without_replacement_in_index_space',
            selection_uses_structural_responses=False),indent=2),encoding='utf-8')
        pools.append(dict(index=i,seed=seed,path=pool_path.relative_to(ROOT).as_posix() if pool_path.is_relative_to(ROOT) else str(pool_path),
                          sha256=hashlib.sha256(pool_path.read_bytes()).hexdigest()))
    plans=[('B50',20,50,[50],60,35),('B100',20,100,[50,100],60,35),
           ('B200',20,200,[50,100,200],60,35),
           ('P200_G20',200,4200,[400,1000,2000,4000,4200],200,20)]
    for name,n0,budget,milestones,pop,generations in plans:
        config=dict(campaign_name='orejon_vm_20261101_'+name,profile_name=name,
            purpose='Paired replications; independent structural reconstruction, not normative validation',
            seed_selection=dict(entropy=entropy,generator='numpy.SeedSequence.generate_state',uses_responses=False),
            replicates=pools,initial_pool_prefix=n0,profile=copy.deepcopy(profile),
            geometry_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            budget=dict(n_initial=n0,max_evaluations=budget,periodic_random_interval=0),milestones=milestones,
            surrogate=dict(train_fraction=.7,n_estimators=60,max_depth=10,min_samples_split=2,min_samples_leaf=1),
            nsga2_surrogate=dict(pop_size=pop,n_generations=generations,crossover_prob=.9,mutation_prob=.2),
            geometry=dict(convexity_tol=.001,inverse_candidates_extra=300,policy='conditional_geometry'),
            reference_bounds={})
        config['profile']['pushover']['keep_recorder_files']=True
        for key,building in buildings.items():
            problem=OrejonProblem(key,building,profile)
            lo,hi=problem.catalog.bounds_int
            config['reference_bounds'][key]=dict(f1_min=problem.mass_evaluator.evaluate_fast_ton(lo),
                f1_max=problem.mass_evaluator.evaluate_fast_ton(hi),f2_min=-30.,f2_max=-1.)
        (target/f'{name}.json').write_text(json.dumps(config,indent=2,ensure_ascii=False),encoding='utf-8')
    (target/'seed_manifest.json').write_text(json.dumps(dict(entropy=entropy,seeds=seeds,replicates=pools,
        pilot_seed_excluded=20261031,uses_structural_responses=False),indent=2),encoding='utf-8')
    print(json.dumps(dict(configurations=str(target),seeds=seeds,profiles=[p[0] for p in plans]),indent=2))
    return target


if __name__=='__main__': prepare()
