"""CLI: prepare, verify, oracle, run, analyze. Ejecutar desde la raíz del ensayo."""
from pathlib import Path
import argparse
import copy
import itertools
import json
import multiprocessing as mp
import platform
import sys
import math
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from src.experiments.geometry_ablation import (POLICIES,atomic,read,digest,rng,worker)
from src.optimization.metrics import hypervolume_2d
from src.optimization.pareto import non_dominated_indices

DEFAULT='config/geometria_20261103/B50.json'

def code_hash():
    paths=sorted((ROOT/'src').rglob('*.py'))+[Path(__file__).resolve(), ROOT/'tests/analyze_geometry_ablation.py']
    return digest({p.relative_to(ROOT).as_posix():p.read_text(encoding='utf-8').replace('\r\n','\n') for p in paths})

def catalog(cfg,key):
    b=cfg['buildings'][key]
    options=[len(b[role]) for _ in b['heights_m'] for role in ['column_sections_m','beam_sections_m']]
    return np.array(list(itertools.product(*(range(n) for n in options))),dtype=int)

def prepare(path):
    if path.exists(): raise FileExistsError(path)
    if (ROOT/DEFAULT).exists():
        atomic(path,read(ROOT/DEFAULT)); print(path); return
    old=read(ROOT/'config/planar_20261102/B50.json')
    frames=read(ROOT/old['profile']['reference_geometry'])['buildings']
    profile=copy.deepcopy(old['profile']); profile.pop('reference_geometry',None)
    seeds=[int(s) for s in np.random.SeedSequence([20261103,250,30]).generate_state(30)]
    cfg=dict(schema=1,name='geometria_20261103',buildings=frames,profile=profile,seeds=seeds,
             seed_entropy=[20261103,250,30],n_initial=20,budget=50,policies=POLICIES,
             verification_tolerance=.05,reference=[1.1,1.1],
             initial={k:{str(s):rng(s,0,10).choice(len(catalog({'buildings':frames},k)),20,replace=False).tolist()
                         for s in seeds} for k in frames})
    atomic(path,cfg); print(path)

def identity(cfg):
    import importlib.metadata
    return dict(config=digest(cfg),code=code_hash(),python=platform.python_version(),
                numpy=np.__version__,openseespy=importlib.metadata.version('openseespy'))

def bind(folder,ident):
    p=folder/'identity.json'
    if p.exists() and read(p)!=ident: raise ValueError('Cambió código/configuración/entorno; usar otra salida.')
    if not p.exists(): atomic(p,ident)

def evaluate(cfg,key,x,changes=None):
    from src.experiments.planar_problem import PlanarProblem
    from src.evaluator.pushover_runner import PushoverConfig
    profile=copy.deepcopy(cfg['profile'])
    changes=dict(changes or {})
    gradient_points=changes.pop('gradient_points',None)
    if gradient_points is not None:
        profile['gradient_regularization']['integration_points']=gradient_points
    push=copy.deepcopy(profile['pushover']); push.update(changes)
    p=PlanarProblem(key,cfg['buildings'][key],profile)
    r=p.make_runner(PushoverConfig(**push)).evaluate(x)
    return dict(valid=bool(r.is_valid),mu=float(r.ductility_mu),mass=float(r.mass_ton),
        vmax=float(np.max(r.states_base_shear_kn)),seconds=float(r.elapsed_sec),
        termination=r.termination_cause,censored=bool(r.has_censored_axis),
        gravity_error=float(r.direction_diagnostics['X']['gravity_equilibrium_rel_error']))

def evaluate_cached(task):
    cfg,key,x,changes,path=task
    if not path.exists():
        atomic(path,evaluate(cfg,key,x,changes))
    return str(path)


def verify(cfg,out,ident):
    cases=dict(base={},repeat={},steps2={'num_steps_m':480},steps4={'num_steps_m':960},
        fibers2={'fiber_mesh_scale':2},fibers4={'fiber_mesh_scale':4},
        lobatto7={'n_integration_pts':7},lobatto9={'n_integration_pts':9})
    if cfg['profile'].get('gradient_regularization'):
        base_points=cfg['profile']['gradient_regularization']['integration_points']
        mesh=cfg['profile']['pushover']['fiber_mesh_scale']
        cases['fibers2']={'fiber_mesh_scale':mesh*2}
        cases['fibers4']={'fiber_mesh_scale':mesh*4}
        cases['lobatto7']={'gradient_points':base_points+20}
        cases['lobatto9']={'gradient_points':base_points+40}
    tasks=[]
    for key in cfg['buildings']:
        X=catalog(cfg,key); anchors=[0,len(X)-1,len(X)//2]
        ids=anchors+rng(20261103,0,20).choice([i for i in range(len(X)) if i not in anchors],7,replace=False).tolist()
        for i in ids:
            for label,changes in cases.items():
                path=out/'verification'/key/f'{i}_{label}.json'
                if not path.exists(): tasks.append((cfg,key,X[i],changes,path))
    if tasks:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn')) as pool:
            futures=[pool.submit(evaluate_cached,task) for task in tasks]
            for future in as_completed(futures):
                print('verified response',future.result(),flush=True)
    checks=[]
    for key in cfg['buildings']:
        X=catalog(cfg,key); anchors=[0,len(X)-1,len(X)//2]
        ids=anchors+rng(20261103,0,20).choice([i for i in range(len(X)) if i not in anchors],7,replace=False).tolist()
        for i in ids:
            result={}
            for label,changes in cases.items():
                path=out/'verification'/key/f'{i}_{label}.json'
                if not path.exists(): atomic(path,evaluate(cfg,key,X[i],changes))
                result[label]=read(path)
                print('verify',key,i,label,result[label]['valid'],flush=True)
            good=all(r['valid'] and not r['censored'] and r['gravity_error']<=1e-6 for r in result.values())
            comparisons=[]
            for a,b in [('base','repeat'),('steps2','steps4'),('fibers2','fibers4'),('lobatto7','lobatto9'),
                        ('base','steps4'),('base','fibers4'),('base','lobatto9')]:
                errors={v:abs(result[a][v]-result[b][v])/max(abs(result[b][v]),1e-12) for v in ['mu','vmax']}
                tol=1e-8 if b=='repeat' else cfg['verification_tolerance']
                ok=result[a]['termination']==result[b]['termination'] and max(errors.values())<=tol
                good=good and ok
                comparisons.append(dict(a=a,b=b,errors=errors,passed=bool(ok)))
            checks.append(dict(frame=key,design_id=i,passed=bool(good),comparisons=comparisons))
    atomic(out/'verification.json',dict(identity=ident,passed=all(c['passed'] for c in checks),checks=checks,
        resolution_cases=cases,spatial_label_note='lobatto7/9 represent gradient refinements when configured'))
    passed=all(c['passed'] for c in checks)
    print('Verificación:',passed)
    if not passed: raise SystemExit(2)

def require_gate(out,ident):
    gate=read(out/'verification.json')
    if gate['identity']!=ident or not gate['passed']:
        raise ValueError('Verificación numérica no superada; campaña bloqueada. Revisar verification.json.')

def oracle(cfg,out,ident):
    require_gate(out,ident)
    for key in cfg['buildings']:
        responses=[]
        for i,x in enumerate(catalog(cfg,key)):
            p=out/'oracle'/key/f'{i}.json'
            if not p.exists(): atomic(p,evaluate(cfg,key,x))
            responses.append(read(p))
            print('oracle',key,i+1,len(catalog(cfg,key)),flush=True)
        atomic(out/'oracle'/f'{key}.json',dict(identity=ident,responses=responses))

def load_oracle(out,key,ident):
    table=read(out/'oracle'/f'{key}.json')
    if table['identity']!=ident: raise ValueError('Oráculo incompatible')
    return table

def run(cfg,out,ident,frames,seed_count,policies):
    require_gate(out,ident)
    context=mp.get_context('spawn')
    for key in frames:
        table=load_oracle(out,key,ident); responses=table['responses']; X=catalog(cfg,key)
        if len(responses)!=len(X): raise ValueError('Oráculo incompleto')
        mass=np.array([r['mass'] for r in responses])
        for seed in cfg['seeds'][:seed_count]:
            for policy in policies:
                path=out/'runs'/key/str(seed)/(policy+'.json')
                job=dict(**ident,oracle=digest(table),frame=key,seed=seed,policy=policy)
                if path.exists():
                    state=read(path)
                    if state['identity']!=job: raise ValueError('Checkpoint incompatible')
                    for row in state['rows']:
                        if row['response']!=responses[row['design_id']]: raise ValueError('Respuesta alterada')
                    if len(state['rows'])==cfg['budget']: continue
                parent,child=context.Pipe()
                proc=context.Process(target=worker,args=(child,X,mass,cfg['initial'][key][str(seed)],
                    policy,seed,cfg['budget'],path,job))
                state=read(path) if path.exists() else {'rows':[]}
                seen={r['design_id'] for r in state['rows']}; count=len(seen)
                proc.start(); child.close()
                try:
                    while True:
                        if not parent.poll(1):
                            if not proc.is_alive(): raise RuntimeError('Selector terminado sin respuesta')
                            continue
                        kind,value=parent.recv()
                        if kind=='done': break
                        if kind=='error': raise RuntimeError(value)
                        if kind!='query' or not isinstance(value,int) or not 0<=value<len(X) or value in seen or count>=cfg['budget']:
                            raise ValueError('Consulta ilegal')
                        seen.add(value); count+=1; parent.send(responses[value])
                finally:
                    parent.close()
                    if proc.is_alive(): proc.join(timeout=2)
                    if proc.is_alive(): proc.terminate()
                    proc.join()
                print('complete',key,seed,policy,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['prepare','verify','oracle','run','analyze'])
    p.add_argument('--config',default=DEFAULT)
    p.add_argument('--output',default='data/results/geometria_20261103')
    p.add_argument('--frames',nargs='+',default=list('ABCD'))
    p.add_argument('--seed-count',type=int,default=30)
    p.add_argument('--policies',nargs='+',choices=list(POLICIES),default=list(POLICIES))
    a=p.parse_args(); path=ROOT/a.config
    if a.command=='prepare': return prepare(path)
    cfg=read(path)
    if cfg['policies']!=POLICIES or cfg['budget']!=50 or cfg['n_initial']!=20: raise ValueError('Protocolo B50 incompatible')
    if not 1<=a.seed_count<=len(cfg['seeds']) or not set(a.frames)<=set(cfg['buildings']): raise ValueError('Selección inválida')
    out=ROOT/a.output; ident=identity(cfg); bind(out,ident)
    if a.command=='verify': verify(cfg,out,ident)
    elif a.command=='oracle': oracle(cfg,out,ident)
    elif a.command=='run': run(cfg,out,ident,a.frames,a.seed_count,a.policies)
    else:
        from tests.analyze_geometry_ablation import analyze
        analyze(cfg,out,ident)

if __name__=='__main__': main()
