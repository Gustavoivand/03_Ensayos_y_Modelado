"""Prepara la ablación de cuatro selectores sin ejecutar simulaciones."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.experiments.orejon_problem import OrejonProblem
from tests.run_orejon_vm import validate_config


def prepare():
    target = ROOT / 'config/selectores_20261102'
    if target.exists():
        raise FileExistsError('Conservar la configuración preparada; no regenerar semillas.')
    config = json.loads((ROOT / 'config/orejon_vm_20261101/B50.json').read_text(encoding='utf-8'))
    config.update(
        campaign_name='selectores_20261102_B50', profile_name='SELECTORES_B50',
        purpose='Ablacion de adquisicion: mismo RF, NSGA-II, evaluador y presupuesto; cuatro selectores',
        active_policies=['conditional_geometry', 'gap_only', 'knee_only', 'random_front'],
        milestones=[20, 30, 40, 50],
        seed_selection=dict(entropy=[20261102, 4, 50], generator='numpy.SeedSequence.generate_state', uses_responses=False),
    )
    source = ROOT / config['profile']['reference_geometry']
    config['geometry_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
    buildings = json.loads(source.read_text(encoding='utf-8'))['buildings']
    problem = OrejonProblem('A', buildings['A'], config['profile'])
    seeds = [int(s) for s in np.random.SeedSequence(config['seed_selection']['entropy']).generate_state(10)]
    if len(set(seeds)) != 10:
        raise ValueError('Semillas duplicadas.')
    pool_folder = ROOT / 'data/seeds/selectores_20261102'
    if pool_folder.exists():
        raise FileExistsError('Ya existen pools de esta campaña.')
    target.mkdir(parents=True)
    pool_folder.mkdir(parents=True)
    config['replicates'] = []
    for index, seed in enumerate(seeds, 1):
        path = pool_folder / f'seed_{index:02d}_{seed}.json'
        pool = problem.catalog.sample_random(200, np.random.default_rng(seed))
        path.write_text(json.dumps(dict(seed=seed, indices=pool.tolist(), shape=[200, 14],
            sampling='uniform_without_replacement_in_index_space',
            selection_uses_structural_responses=False), indent=2) + '\n', encoding='utf-8', newline='\n')
        config['replicates'].append(dict(index=index, seed=seed, path=path.relative_to(ROOT).as_posix(),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    validate_config(config)
    (target / 'B50.json').write_text(json.dumps(config, indent=2, ensure_ascii=False) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps(dict(config=str(target / 'B50.json'), seeds=seeds,
        physical_calls_per_seed_building=140, calls_for_10_seeds_one_building=1400), indent=2))
    return target / 'B50.json'


if __name__ == '__main__':
    prepare()
