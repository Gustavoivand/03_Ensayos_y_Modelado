"""Análisis posterior: jamás importado por el proceso selector."""
import csv
import math
from pathlib import Path
import numpy as np
from src.experiments.geometry_ablation import read, atomic, digest, POLICIES
from src.optimization.metrics import hypervolume_2d
from src.optimization.pareto import non_dominated_indices

def csv_write(path, rows):
    if not rows: return
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def sign_p(d):
    wins=int(np.sum(d>1e-12)); losses=int(np.sum(d < -1e-12)); n=wins+losses
    return min(1.,2*sum(math.comb(n,k) for k in range(min(wins,losses)+1))/2**n) if n else 1.

def holm(p):
    order=np.argsort(p); result=np.empty(len(p)); previous=0.
    for rank,i in enumerate(order):
        previous=max(previous,min(1.,float(p[i])*(len(p)-rank))); result[i]=previous
    return result

def analyze(cfg,out,ident):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder=out/'analysis'; folder.mkdir(exist_ok=True)
    summaries=[]; steps=[]; comparisons=[]; counts={}; plotdata={}
    for key in cfg['buildings']:
        table=read(out/'oracle'/f'{key}.json')
        if table['identity']!=ident: raise ValueError('Referencia incompatible')
        truth=table['responses']; V=np.array([[r['mass'],-r['mu']] for r in truth if r['valid']])
        if not len(V): raise ValueError('Referencia sin respuestas admisibles')
        lower=V.min(axis=0); span=V.max(axis=0)-lower; span[span<=1e-12]=1.
        norm=lambda Y:(np.asarray(Y)-lower)/span
        ref=np.array(cfg['reference']); hvref=hypervolume_2d(norm(V),ref)
        if hvref<=0: raise ValueError('HV de referencia nulo')
        atomic(folder/f'reference_{key}.json',dict(lower=lower.tolist(),span=span.tolist(),
            hv_reference=hvref,front=V[non_dominated_indices(V)].tolist(),oracle_sha256=digest(table)))
        framecurves={p:[] for p in POLICIES}; final={p:{} for p in POLICIES}
        fig,axs=plt.subplots(1,2,figsize=(12,4.5))
        front=V[non_dominated_indices(V)]; axs[1].plot(front[:,0],-front[:,1],'k.-',label='Referencia exhaustiva')
        for policy in POLICIES:
            fronts=[]
            for seed in cfg['seeds']:
                path=out/'runs'/key/str(seed)/(policy+'.json')
                if not path.exists(): continue
                state=read(path); rows=state['rows']
                expected=dict(**ident,oracle=digest(table),frame=key,seed=seed,policy=policy)
                if state['identity']!=expected: raise ValueError('Trayectoria incompatible')
                if len(rows)!=cfg['budget']: continue  # No inferencia con trayectorias truncadas.
                if len({r['design_id'] for r in rows})!=cfg['budget']: raise ValueError('Repeticiones')
                archive=[]; curve=[]; previous=0.; errors=[]; overhead=0.; physical=0.; fallback=0
                for row in rows:
                    r=row['response']
                    if r!=truth[row['design_id']]: raise ValueError('Respuesta alterada')
                    true=np.array([r['mass'],-r['mu']]); error=distance=targetdistance=signed=None
                    if r['valid']:
                        archive.append(true)
                        if row['prediction'] is not None:
                            error=float(np.linalg.norm((true-np.array(row['prediction']))/span))
                            signed=float(r['mu']+row['prediction'][1]); errors.append(error)
                            pred=np.array(row['predictions'])[row['front']]
                            distance=float(np.linalg.norm((pred-true)/span,axis=1).min())
                            targetdistance=float(np.linalg.norm((true-np.array(row['target']))/span))
                    hv=hypervolume_2d(norm(archive),ref) if archive else 0.
                    overhead+=sum(row.get(k,0.) for k in ['fit_seconds','prediction_seconds','selection_seconds'])
                    physical+=r['seconds']; fallback+=bool(row.get('fallback'))
                    steps.append(dict(frame=key,seed=seed,policy=policy,step=row['step'],design_id=row['design_id'],
                        requested=row['requested'],effective=row['effective'],fallback=row.get('fallback'),valid=r['valid'],
                        termination=r['termination'],censored=r['censored'],mass=r['mass'],mu=r['mu'],
                        predicted_mu=-row['prediction'][1] if row['prediction'] else None,
                        signed_mu_error=signed,prediction_distance=error,previous_front_distance=distance,
                        geometric_target_distance=targetdistance,hv=hv,hv_coverage=hv/hvref,delta_hv=hv-previous))
                    previous=hv; curve.append(hv/hvref)
                final[policy][seed]=curve[-1]; framecurves[policy].append(curve)
                summaries.append(dict(frame=key,seed=seed,policy=policy,hv=previous,hv_coverage=curve[-1],
                    valid=len(archive),fallbacks=fallback,mean_prediction_distance=float(np.mean(errors)) if errors else None,
                    algorithm_seconds=overhead,queried_fe_seconds_sum=physical))
                fronts.extend(archive)
            counts[key+'_'+policy]=len(framecurves[policy])
            if framecurves[policy]:
                curves=np.array(framecurves[policy]); x=np.arange(1,cfg['budget']+1)
                line=axs[0].plot(x,curves.mean(axis=0),label=policy)[0]
                lo,hi=np.quantile(curves,[.25,.75],axis=0)
                axs[0].fill_between(x,lo,hi,color=line.get_color(),alpha=.12)
                F=np.array(fronts); F=F[non_dominated_indices(F)]
                axs[1].scatter(F[:,0],-F[:,1],s=14,label=policy)
        axs[0].set(xlabel='Consultas reales',ylabel='HV / HV de referencia',title=f'Pórtico {key}: media e intervalo intercuartil')
        axs[1].set(xlabel='Masa total [t]',ylabel='Ductilidad',title='Unión de soluciones observadas por política')
        for ax in axs: ax.legend(fontsize=7); ax.grid(alpha=.2)
        fig.tight_layout(); fig.savefig(folder/f'evolution_pareto_{key}.png',dpi=180); plt.close(fig)
        plotdata[key]=framecurves
        for policy in list(POLICIES)[1:]:
            shared=sorted(set(final['mix_A'])&set(final[policy]))
            if not shared: continue
            d=np.array([final[policy][s]-final['mix_A'][s] for s in shared])
            boot=np.random.default_rng(20261103).choice(d,size=(10000,len(d)),replace=True).mean(axis=1)
            comparisons.append(dict(frame=key,policy=policy,n=len(d),mean_difference=float(d.mean()),
                median_difference=float(np.median(d)),ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975)),
                wins=int(sum(d>1e-12)),ties=int(sum(abs(d)<=1e-12)),losses=int(sum(d < -1e-12)),p_sign=sign_p(d)))
    complete=all(n==30 for n in counts.values()) and len(comparisons)==28
    adjusted=holm([c['p_sign'] for c in comparisons]) if complete else [None]*len(comparisons)
    for c,p in zip(comparisons,adjusted): c['p_holm']=float(p) if p is not None else None
    csv_write(folder/'runs.csv',summaries); csv_write(folder/'steps.csv',steps); csv_write(folder/'paired_comparisons.csv',comparisons)
    # Error prospectivo por rama efectiva, datos no válidos siempre separados.
    fig,axs=plt.subplots(1,2,figsize=(11,4))
    labels=['knee','gap','random_front','conditional_chord']; vals=[]; names=[]
    for label in labels:
        e=[r['prediction_distance'] for r in steps if r['effective']==label and r['prediction_distance'] is not None]
        if e: vals.append(e); names.append(label)
    if vals: axs[0].boxplot(vals,tick_labels=names,showfliers=False)
    axs[0].set(ylabel='Error normalizado prospectivo',title='Descripción por rama efectiva (sin inferencia causal)')
    for policy in POLICIES:
        sub=[r for r in steps if r['policy']==policy and r['step']>cfg['n_initial']]
        if sub: axs[1].bar(policy,sum(bool(r['fallback']) for r in sub)/len(sub))
    axs[1].tick_params(axis='x',rotation=45); axs[1].set(ylabel='Fracción de reemplazos',ylim=(0,1))
    fig.tight_layout(); fig.savefig(folder/'prediction_errors_fallbacks.png',dpi=180); plt.close(fig)
    atomic(folder/'status.json',dict(identity=ident,complete=complete,completed_runs=len(summaries),expected_runs=960,
        counts=counts,inference='28 comparaciones Holm' if complete else 'Parcial: sin ajuste ni conclusión confirmatoria'))
    print('Análisis:',folder,'completo:',complete)
