"""Sensibilidad exploratoria del diseño central; no certifica convergencia global."""
from pathlib import Path
import argparse
import json
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.experiments.planar_problem import PlanarProblem
from src.evaluator.pushover_runner import PushoverConfig
from src.experiments.checkpointing import atomic_json, sha256


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,help='Archivo JSON nuevo; no se sobrescribe.')
    args=parser.parse_args(); path=Path(args.output)
    if path.exists(): raise FileExistsError(path)
    source=ROOT/'config/planar_20261102/B50.json'
    cfg=json.loads(source.read_text(encoding='utf-8')); profile=cfg['profile']
    buildings=json.loads((ROOT/profile['reference_geometry']).read_text(encoding='utf-8'))['buildings']
    result={}
    for key,b in buildings.items():
        problem=PlanarProblem(key,b,profile); cases={}
        for label,steps,points,mesh in [('base',240,5,1),('pasos_x2',480,5,1),
              ('lobatto_7',240,7,1),('lobatto_9',240,9,1),('lobatto_10',240,10,1),('fibras_x2',240,5,2)]:
            push=PushoverConfig(**profile['pushover'])
            push.num_steps_m=steps;push.n_integration_pts=points;push.fiber_mesh_scale=mesh
            r=problem.make_runner(push).evaluate([2]*problem.catalog.dimension)
            cases[label]=dict(valid=r.is_valid,mu=r.ductility_mu,mass_t=r.mass_ton,
                seconds=r.elapsed_sec,termination=r.termination_cause,censored=r.has_censored_axis,
                gravity_error=r.direction_diagnostics['X']['gravity_equilibrium_rel_error'])
        result[key]=cases
    atomic_json(path,dict(config_sha256=sha256(source),design_indices=[2]*4,results=result))
    print(path)


if __name__=='__main__': main()
