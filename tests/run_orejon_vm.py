"""Campaña multisemilla para VM, con checkpoints por evaluación y por método.

python tests/run_orejon_vm.py --config config/orejon_vm_20261101/B200.json --resume
"""
from pathlib import Path
import argparse
from contextlib import contextmanager
import copy
import json
import os
import subprocess
import sys
import time
import uuid
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.experiments.checkpointing import (CheckpointStore, PersistentOrejonProblem, PersistentPlanarProblem,
    PersistentBenchmarkRunner, atomic_json, sha256, input_text_matches_sha256, execution_identity)
from src.experiments.runner import compute_multiseed_common_reference_stats, collect_environment_versions, compute_code_fingerprint
from src.optimization.metrics import hypervolume_2d
from tests.run_multiseed_vm import validate_completed_seed_dir


@contextmanager
def exclusive_job(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    stream=path.open('a+b')
    try:
        if path.stat().st_size==0: stream.write(b'0');stream.flush()
        stream.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield
    finally:
        stream.close() # El SO libera también el bloqueo si el proceso termina abruptamente.


def problem_type(config):
    return PersistentPlanarProblem if config['profile'].get('kind')=='planar2d' else PersistentOrejonProblem


def validate_config(config):
    if 'active_policies' in config:
        policies=config['active_policies']
        if (len(policies)!=4 or set(policies)!={'gap_only','knee_only','random_front','conditional_geometry'}
                or config['budget'].get('periodic_random_interval')!=0):
            raise ValueError('La ablación exige cuatro selectores distintos y exploración periódica desactivada.')
    n0=config['budget']['n_initial'];budget=config['budget']['max_evaluations']
    if not 2<=n0<budget: raise ValueError('Se exige 2 <= n_initial < max_evaluations.')
    if any(not n0<=n<=budget for n in config['milestones']): raise ValueError('Corte fuera del presupuesto.')
    source=ROOT/config['profile']['reference_geometry']
    if not input_text_matches_sha256(source,config['geometry_sha256']):
        raise ValueError('Cambió el contenido de la geometría (se admiten finales LF/CRLF).')
    buildings=json.loads(source.read_text(encoding='utf-8'))['buildings']
    seen=set()
    for replicate in config['replicates']:
        seed=replicate['seed']
        if seed in seen: raise ValueError('Semilla repetida.')
        seen.add(seed)
        path=ROOT/replicate['path']
        if not input_text_matches_sha256(path,replicate['sha256']):
            raise ValueError('Cambió el contenido de un pool inicial (se admiten finales LF/CRLF).')
        pool=json.loads(path.read_text(encoding='utf-8'))
        if pool['seed']!=seed or len(pool['indices'])<n0: raise ValueError('Pool/semilla incompatible.')
        for key,b in buildings.items():
            problem=problem_type(config)(key,b,config['profile'],store=None)
            expected=problem.catalog.sample_random(n0,np.random.default_rng(seed))
            if not np.array_equal(expected,np.asarray(pool['indices'][:n0])):
                raise ValueError('Pool inicial incompatible con RNG/dominio.')
    return buildings


def case_config(config,key,replicate):
    result=dict(experiment_name=f"{config['campaign_name']}_{key}_s{replicate['seed']}",
        problem_source_path=config['profile']['reference_geometry'],
        problem=dict(kind=config['profile'].get('kind','orejon_independent'),building=key,profile=config['profile']),
        grouping_mode='planar_sections_per_floor' if config['profile'].get('kind')=='planar2d' else '14_discrete_dimensions',pushover=copy.deepcopy(config['profile']['pushover']),
        budget=config['budget'],random_seed=replicate['seed'],surrogate=config['surrogate'],
        nsga2_surrogate=config['nsga2_surrogate'],geometry=config['geometry'],reference_bounds=config['reference_bounds'][key])
    if 'active_policies' in config: result['active_policies']=config['active_policies']
    return result


def milestones(summary,levels):
    output={}
    a=np.array(summary.common_norm_a);b=np.array(summary.common_norm_b)
    for level in levels:
        methods={}
        for name,data in summary.methods.items():
            records=data.records[:level]
            ys=np.array([[r.f1_mass_ton,r.f2_neg_ductility] for r in records if r.is_valid])
            hv=hypervolume_2d((ys-a)/(b-a),np.array([1.1,1.1])) if ys.size else 0.
            methods[name]=dict(evaluations=len(records),valid=sum(r.is_valid for r in records),
                censored_valid=sum(r.is_valid and r.has_censored_axis for r in records),hv=hv,hv_fraction_box=hv/1.21,
                valid_outside_fixed_box=[r.eval_index for r in records if r.is_valid and
                    (r.f1_mass_ton<a[0]-1e-8 or r.f1_mass_ton>b[0]+1e-8 or r.f2_neg_ductility<a[1] or r.f2_neg_ductility>b[1])])
        output[str(level)]=methods
    return output


def worker(config,key,replicate,folder,resume):
    buildings=validate_config(config)
    cfg=case_config(config,key,replicate)
    identity=execution_identity(cfg,ROOT,replicate['sha256'],config['geometry_sha256'])
    identity['launcher_sha256']=sha256(Path(__file__))
    with exclusive_job(folder.with_suffix('.lock')):
        store=CheckpointStore(folder,identity,resume)
        marker=folder/'RUN_COMPLETE.json'
        vm_marker=folder/'VM_COMPLETE.json'
        if vm_marker.exists():
            from src.experiments.runner import compute_problem_fingerprint
            ok,reason=validate_completed_seed_dir(folder,replicate['seed'],compute_problem_fingerprint(cfg,ROOT)['problem_fingerprint_sha256'])
            if not ok: raise ValueError(f'Corrida completa incompatible: {reason}')
            committed=json.loads(vm_marker.read_text(encoding='utf-8'))
            if sha256(folder/'OUTPUT_HASHES.json')!=committed['output_hashes_sha256']:
                raise ValueError('Manifiesto final alterado.')
            hashes=json.loads((folder/'OUTPUT_HASHES.json').read_text(encoding='utf-8'))
            if any(sha256(folder/name)!=value for name,value in hashes.items()):
                raise ValueError('Artefacto final alterado.')
            print('SKIP: semilla completa y verificada',flush=True)
            return
        session=folder/'sessions'/(str(time.time_ns())+'_'+uuid.uuid4().hex[:8]+'.json')
        start=time.perf_counter()
        atomic_json(session,dict(state='running',started_epoch=time.time()))
        try:
            pool=json.loads((ROOT/replicate['path']).read_text(encoding='utf-8'))['indices']
            problem=problem_type(config)(key,buildings[key],config['profile'],store=store)
            runner=PersistentBenchmarkRunner(cfg,ROOT,problem=problem,store=store,initial_pool=pool)
            result=runner.run(output_subdir=str(folder.relative_to(ROOT/'data/results')),allow_overwrite=True)
            if any(len(m.records)!=config['budget']['max_evaluations'] for m in result.methods.values()):
                raise RuntimeError('Presupuesto incompleto.')
            initial=[r.x_vector for r in next(iter(result.methods.values())).records[:runner.n_initial]]
            if any([r.x_vector for r in m.records[:runner.n_initial]]!=initial for m in result.methods.values()):
                raise RuntimeError('Inicialización no compartida.')
            atomic_json(folder/'milestones.json',milestones(result,config['milestones']))
            atomic_json(folder/'EXECUTION.json',dict(cache_hits=store.hits,new_evaluations=store.computed,
                session_wall_sec=time.perf_counter()-start,
                logical_physical_simulation_sec=sum(r.elapsed_sec for _,r in runner._curves_store.values()),
                timing_policy='First committed simulation and algorithm-step timings; replay work is session wall time.',
                source_identity=identity))
            # El marcador genérico se sustituye al final, incorporando los artefactos VM.
            complete=json.loads(marker.read_text(encoding='utf-8'))
            complete['artifacts']+=['milestones.json','EXECUTION.json']
            atomic_json(marker,complete)
            complete['artifacts'].append('RUN_COMPLETE.json')
            atomic_json(folder/'OUTPUT_HASHES.json',{name:sha256(folder/name) for name in complete['artifacts']})
            atomic_json(vm_marker,dict(completed=True,output_hashes_sha256=sha256(folder/'OUTPUT_HASHES.json')))
            atomic_json(session,dict(state='complete',finished_epoch=time.time(),wall_sec=time.perf_counter()-start,
                cache_hits=store.hits,new_evaluations=store.computed))
        except BaseException as exc:
            atomic_json(session,dict(state='interrupted',finished_epoch=time.time(),wall_sec=time.perf_counter()-start,
                error=type(exc).__name__+': '+str(exc),cache_hits=store.hits,new_evaluations=store.computed))
            raise


def aggregate(config,folder):
    combined={}
    for key in 'ABCD':
        summaries=[]
        for replicate in config['replicates']:
            run=folder/key/f"seed_{replicate['index']:02d}_{replicate['seed']}"
            if not (run/'VM_COMPLETE.json').exists(): continue
            committed=json.loads((run/'VM_COMPLETE.json').read_text(encoding='utf-8'))
            if sha256(run/'OUTPUT_HASHES.json')!=committed['output_hashes_sha256']:
                raise ValueError('Manifiesto final alterado.')
            hashes=json.loads((run/'OUTPUT_HASHES.json').read_text(encoding='utf-8'))
            if any(sha256(run/name)!=value for name,value in hashes.items()): raise ValueError('Resultado final alterado.')
            summaries.append(json.loads((run/'experiment_summary.json').read_text(encoding='utf-8')))
        if summaries:
            bounds=config['reference_bounds'][key]
            if any(r['is_valid'] for s in summaries for m in s['methods'].values() for r in m['records']):
                stats=compute_multiseed_common_reference_stats(summaries,
                    fixed_bounds=(np.array([bounds['f1_min'],bounds['f2_min']]),np.array([bounds['f1_max'],bounds['f2_max']])))
            else: stats=dict(state='no_valid_fronts',completed=len(summaries))
            combined[key]=stats
    atomic_json(folder/'aggregate_common_reference.json',combined)
    return combined


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True)
    p.add_argument('--buildings',nargs='+',choices=list('ABCD'),default=list('ABCD'))
    p.add_argument('--num-seeds',type=int,default=10,help='Usa el prefijo indicado del listado; no selecciona por resultados.')
    p.add_argument('--output-tag',default='vm')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--check-only',action='store_true',help='Verifica pools, dominios y entorno; no simula.')
    p.add_argument('--summarize-only',action='store_true',help='Reconstruye el agregado de las semillas completas; no simula.')
    p.add_argument('--worker',nargs=2,metavar=('BUILDING','INDEX'),help=argparse.SUPPRESS)
    args=p.parse_args()
    cfg_path=Path(args.config)
    if not cfg_path.is_absolute(): cfg_path=ROOT/cfg_path
    config=json.loads(cfg_path.read_text(encoding='utf-8'))
    validate_config(config)
    if not 1<=args.num_seeds<=len(config['replicates']): p.error('Número de semillas fuera del listado.')
    if not args.output_tag.replace('-','').replace('_','').isalnum(): p.error('output-tag sólo admite letras, números, - y _.')
    root=ROOT/'data/results'/f"{config['campaign_name']}_{args.output_tag}"
    if args.check_only:
        n0=config['budget']['n_initial'];budget=config['budget']['max_evaluations']
        count=len(config.get('active_policies',[])) or 3
        calls=n0+count*(budget-n0)
        print(json.dumps(dict(state='ready',profile=config['profile_name'],n_initial=n0,budget=budget,
            seeds=args.num_seeds,buildings=args.buildings,physical_calls_per_seed_building=calls,
            estimated_serial_hours_at_25_seconds_per_call=calls*len(args.buildings)*args.num_seeds*25/3600,
            environment=collect_environment_versions()),indent=2))
        return
    if args.worker:
        key,index=args.worker
        replicate=next(r for r in config['replicates'] if r['index']==int(index))
        worker(config,key,replicate,root/key/f"seed_{replicate['index']:02d}_{replicate['seed']}",args.resume)
        return
    if args.summarize_only:
        identity_path=root/'CAMPAIGN_IDENTITY.json'
        if not identity_path.exists() or json.loads(identity_path.read_text(encoding='utf-8'))['config_sha256']!=sha256(cfg_path):
            raise ValueError('No existe una campaña con esta configuración.')
        aggregate(config,root)
        print(f'Agregado actualizado: {root/"aggregate_common_reference.json"}')
        return
    batch_identity=dict(config_sha256=sha256(cfg_path),code_sha256=compute_code_fingerprint(ROOT),
        launcher_sha256=sha256(Path(__file__)),environment=collect_environment_versions())
    identity_path=root/'CAMPAIGN_IDENTITY.json'
    if root.exists():
        if not args.resume: raise FileExistsError('La campaña existe; usar --resume u otro output-tag.')
        if not identity_path.exists() or json.loads(identity_path.read_text(encoding='utf-8'))!=batch_identity:
            raise ValueError('Campaña incompatible con código, configuración o entorno.')
    else:
        root.mkdir(parents=True)
        atomic_json(identity_path,batch_identity)
    for key in args.buildings:
        for replicate in config['replicates'][:args.num_seeds]:
            log=root/'logs'/f"{key}_{replicate['index']:02d}_{replicate['seed']}.log"
            log.parent.mkdir(parents=True,exist_ok=True)
            command=[sys.executable,'-B','-u',str(Path(__file__).resolve()),'--config',str(cfg_path),
                '--output-tag',args.output_tag,'--num-seeds',str(args.num_seeds),'--worker',key,str(replicate['index'])]
            if args.resume: command.append('--resume')
            print(f"[{key}, semilla {replicate['index']}/{args.num_seeds}] {replicate['seed']} -> {log}",flush=True)
            with log.open('a',encoding='utf-8') as stream:
                outcome=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,env={**os.environ,'PYTHONIOENCODING':'utf-8'})
            if outcome.returncode:
                raise RuntimeError(f'La corrida se detuvo; conservar datos y usar --resume. Ver {log}')
            aggregate(config,root)
    print(f'Campaña completa. Resumen: {root/"aggregate_common_reference.json"}',flush=True)


if __name__=='__main__': main()
