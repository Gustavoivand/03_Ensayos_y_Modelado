"""Valida las diez réplicas y calcula inferencia pareada con referencia congelada."""
from pathlib import Path
import sys, os, json, csv, hashlib, itertools, math
from collections import Counter
import numpy as np
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]/'03_Ensayos_y_Modelado'
sys.path.insert(0,str(ROOT))
os.environ['MPLCONFIGDIR']=str(OUT/'matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.experiments import compute_problem_fingerprint, compute_multiseed_common_reference_stats
from src.optimization import hypervolume_2d
from src.optimization.pareto import normalize_objectives
from tests.run_multiseed_vm import validate_completed_seed_dir

def exact_signflip(d):
    d=np.asarray(d,dtype=float)
    signs=np.array(list(itertools.product((-1.,1.),repeat=len(d))))
    return float(np.mean(np.abs(signs@d/len(d)) >= abs(d.mean())-1e-14))

def paired_stats(d, entropy):
    d=np.asarray(d,dtype=float)
    rng=np.random.default_rng(entropy)
    samples=d[rng.integers(0,len(d),size=(20000,len(d)))]
    wins=int(np.sum(d>1e-12)); losses=int(np.sum(d< -1e-12)); n=wins+losses
    sign_p=min(1.,2*sum(math.comb(n,k) for k in range(min(wins,losses)+1))/2**n) if n else 1.
    return {'values':d.tolist(),'mean':float(d.mean()),'median':float(np.median(d)),
        'sample_std':float(d.std(ddof=1)),
        'mean_bootstrap95':np.quantile(samples.mean(axis=1),[.025,.975]).tolist(),
        'median_bootstrap95':np.quantile(np.median(samples,axis=1),[.025,.975]).tolist(),
        'wins':wins,'ties':len(d)-n,'losses':losses,
        'exact_two_sided_signflip_p':exact_signflip(d),'exact_two_sided_sign_test_p':sign_p}

def area_by_vertical_strips(y,r):
    """Unión de rectángulos independiente del filtro Pareto del evaluador."""
    y=np.asarray(y,dtype=float)
    if y.size==0: return 0.
    y=y[np.all(y<=r,axis=1)]
    if not len(y): return 0.
    xs=np.unique(np.r_[y[:,0],r[0]])
    return float(sum((right-left)*(r[1]-np.min(y[y[:,0]<=left,1])) for left,right in zip(xs[:-1],xs[1:])))

assert exact_signflip(np.ones(10))==2/1024
assert exact_signflip(np.zeros(10))==1
assert abs(area_by_vertical_strips(np.array([[.2,.8],[.8,.2]]),np.array([1.1,1.1]))-.45)<1e-12

cfg_path=ROOT/'config/campana_007_B50_10semillas.json'
cfg=json.loads(cfg_path.read_text(encoding='utf-8'))
protocol=json.loads((OUT/'protocolo_previo.json').read_text(encoding='utf-8'))
assert hashlib.sha256(cfg_path.read_bytes()).hexdigest()==protocol['config_sha256']
fp=compute_problem_fingerprint(cfg,ROOT)
assert fp==protocol['fingerprints']
folder=ROOT/'data/results'/f"{cfg['experiment_name']}_multiseed"
raw=[]; outside=[]; manifests=0; statuses={}; rows=[]
methods=['Active_Pareto_Geometry','Pure_Random_Search','Direct_NSGA2']
a=np.array([cfg['reference_bounds']['f1_min'],cfg['reference_bounds']['f2_min']])
b=np.array([cfg['reference_bounds']['f1_max'],cfg['reference_bounds']['f2_max']])
for i,seed in enumerate(cfg['replicate_seeds'],1):
    path=folder/f'seed_{i:02d}_{seed}'
    ok,reason=validate_completed_seed_dir(path,seed,fp['problem_fingerprint_sha256'])
    assert ok,(seed,reason)
    s=json.loads((path/'experiment_summary.json').read_text(encoding='utf-8'))
    assert s['provenance']['problem_fingerprint_sha256']==fp['problem_fingerprint_sha256']
    assert s['config']['random_seed']==seed
    initial=[[r['x_vector'] for r in s['methods'][m]['records'][:10]] for m in methods]
    assert initial[0]==initial[1]==initial[2]
    for m in methods:
        rr=s['methods'][m]['records']
        assert len(rr)==50 and len({tuple(r['x_vector']) for r in rr})==50
        statuses.setdefault(m,Counter()).update(r['status'] for r in rr)
        for rec in rr:
            if rec['is_valid']:
                assert rec['meets_normative_shear'] and rec['shear_capacity_ratio_min']>=1
                assert abs(rec['ductility_mu']-min(rec['ductility_mu_x'],rec['ductility_mu_y']))<1e-12
                assert rec['max_story_drift_x']<=.0070001 and rec['max_story_drift_y']<=.0070001
                y=np.array([rec['f1_mass_ton'],rec['f2_neg_ductility']])
                if np.any(y<a-1e-10) or np.any(y>b+1e-10): outside.append({'seed':seed,'method':m,'y':y.tolist()})
    with np.load(path/'capacity_curves.npz',allow_pickle=False) as archive:
        manifest=json.loads(str(archive['__manifest_json__']))
        assert len(manifest)==130
        manifests+=len(manifest)
        for key in manifest:
            for axis in ('x','y'):
                theta=archive[f'{key}__story_drift_{axis}']
                if theta.size: assert np.isfinite(theta).all() and theta.max()<=.0070001
    raw.append(s)

common=compute_multiseed_common_reference_stats(raw,fixed_bounds=(a,b))
report={'protocol':protocol,'checks':{'seeds':len(raw),'records':150*len(raw),
    'actual_candidate_invocations':manifests,'directional_attempts':2*manifests,
    'initial_samples_paired':True,'no_within_method_duplicates':True,'fingerprints_match':True,
    'validity_verified':True,'out_of_fixed_box':outside},'methods':{},'paired':{},'reference_sensitivity':{},'per_seed':[]}
histories={m:[] for m in methods}
for i,s in enumerate(raw):
    seed=cfg['replicate_seeds'][i]
    entry={'seed':seed,'methods':{}}
    for m in methods:
        rr=s['methods'][m]['records']; points=[]; hv=[]
        for r in rr:
            if r['is_valid']: points.append([r['f1_mass_ton'],r['f2_neg_ductility']])
            yn=(np.array(points)-a)/(b-a) if points else np.zeros((0,2))
            hv.append(area_by_vertical_strips(yn,np.full(2,1.1)))
        got=common['per_seed_runs'][i]['methods'][m]
        assert abs(hv[-1]-got['hv_global_norm'])<1e-12
        histories[m].append(hv)
        data={'hv':hv[-1],'hv_box_fraction':hv[-1]/1.21,'auc':float(np.mean(hv)),
            'valid':sum(r['is_valid'] for r in rr),'seconds':s['methods'][m]['total_wall_sec'],
            'igd_plus_empirical':got['igd_plus_empirical_global_norm']}
        entry['methods'][m]=data
        rows.append({'seed':seed,'method':m,**data})
    report['per_seed'].append(entry)

for m in methods:
    vals=[r['methods'][m] for r in report['per_seed']]
    h=np.array([r['hv'] for r in vals])
    report['methods'][m]={'mean_hv':float(h.mean()),'median_hv':float(np.median(h)),
        'sample_sd_hv':float(h.std(ddof=1)),'mean_hv_box_fraction':float(h.mean()/1.21),
        'mean_auc':float(np.mean([r['auc'] for r in vals])),
        'mean_valid':float(np.mean([r['valid'] for r in vals])),
        'mean_seconds':float(np.mean([r['seconds'] for r in vals])),
        'statuses':dict(statuses[m])}
report['active_branches']=dict(Counter(d['branch_selected'] for s in raw for d in s['methods'][methods[0]]['active_diagnostics']))
active=np.array(histories[methods[0]])[:,-1]
for j,ctrl in enumerate(methods[1:]):
    other=np.array(histories[ctrl])[:,-1]
    report['paired'][ctrl]=paired_stats(active-other,20261103+j)
    report['paired'][ctrl]['relative_difference_of_means_pct']=float(100*(active.mean()/other.mean()-1))

for ref in (1.05,1.1,1.2,1.5,2.):
    per={m:[] for m in methods}
    for s in raw:
        for m in methods:
            ys=np.array([[r['f1_mass_ton'],r['f2_neg_ductility']] for r in s['methods'][m]['records'] if r['is_valid']])
            per[m].append(area_by_vertical_strips((ys-a)/(b-a),np.full(2,ref)) if len(ys) else 0.)
    report['reference_sensitivity'][str(ref)]={ctrl:{'mean_difference':float(np.mean(np.array(per[methods[0]])-per[ctrl])),
        'wins':int(np.sum(np.array(per[methods[0]])>np.array(per[ctrl])+1e-12))} for ctrl in methods[1:]}

(OUT/'comparacion_pareada.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
with (OUT/'comparacion_por_semilla.csv').open('w',newline='',encoding='utf-8') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

labels=['Geometría + RF','Aleatorio','NSGA-II directo']
colors=['#087e63','#d95d39','#315dba']
fig,ax=plt.subplots(2,2,figsize=(13,9),dpi=170)
rng=np.random.default_rng(20261104);resample=rng.integers(0,10,size=(20000,10))
for m,label,col in zip(methods,labels,colors):
    h=np.array(histories[m])/1.21
    lo,hi=np.quantile(h[resample].mean(axis=1),[.025,.975],axis=0)
    ax[0,0].plot(np.arange(1,51),h.mean(axis=0),label=label,color=col)
    ax[0,0].fill_between(np.arange(1,51),lo,hi,color=col,alpha=.12)
ax[0,0].set(title='HV común: media e IC bootstrap puntual 95 %',xlabel='Consultas por método',ylabel='HV / 1,21')
ax[0,0].legend(fontsize=8)
x=np.arange(1,11)
for m,label,col in zip(methods,labels,colors):
    ax[0,1].plot(x,np.array(histories[m])[:,-1]/1.21,'o-',label=label,color=col)
ax[0,1].set(title='Calidad final por réplica',xlabel='Índice de semilla',ylabel='HV / 1,21',xticks=x)
for j,(ctrl,col) in enumerate(zip(methods[1:],colors[1:])):
    ax[1,0].bar(x+(j-.5)*.35,np.array(report['paired'][ctrl]['values'])/1.21,width=.35,color=col,label=f'Geométrico − {labels[j+1]}')
ax[1,0].axhline(0,color='black',lw=1)
ax[1,0].set(title='Diferencias pareadas: positivo favorece al geométrico',xlabel='Índice de semilla',ylabel='Δ(HV / 1,21)',xticks=x)
ax[1,0].legend(fontsize=8)
ax[1,1].bar(labels,[report['methods'][m]['mean_seconds'] for m in methods],color=colors)
ax[1,1].set(title='Coste instrumentado medio por método',ylabel='Segundos')
for axes in ax.flat: axes.grid(alpha=.2)
fig.suptitle('Diez semillas nuevas · deriva 0,007 · B=50 · referencia fijada antes de la campaña')
fig.tight_layout()
fig.savefig(OUT/'comparacion_10_semillas.png')
g=report['methods'][methods[0]]
p=report['paired'][methods[1]]
q=report['paired'][methods[2]]
if p['mean_bootstrap95'][0]>0:
    verdict='La campaña aporta evidencia preliminar favorable a una mejora de HV frente al aleatorio bajo esta configuración.'
elif p['mean_bootstrap95'][1]<0:
    verdict='La campaña aporta evidencia preliminar desfavorable frente al aleatorio bajo esta configuración.'
else:
    verdict='La incertidumbre de la diferencia media no permite concluir una ventaja estable frente al aleatorio.'
lines=['# Campaña de diez semillas: deriva 0,007 y B=50','',
    '## Resultado y alcance','',verdict,'',
    f"El geométrico gana {p['wins']}/10 veces al aleatorio y {q['wins']}/10 a NSGA-II. La diferencia relativa entre medias de HV es {p['relative_difference_of_means_pct']:.2f} % y {q['relative_difference_of_means_pct']:.2f} %, respectivamente. Esta es la comparación principal en una referencia común; no el promedio de los HV con escala propia de cada corrida.",'',
    'La conclusión se limita al modelo piloto 3D de tres pisos, su catálogo de secciones y este criterio de ductilidad. No demuestra superioridad universal, validación reglamentaria ni equivalencia a ensayos físicos. La configuración se eligió después de explorar un piloto; la campaña debe interpretarse como evidencia preliminar con semillas nuevas.','',
    '## Diseño fijado antes de observar las réplicas','',
    '- Diez semillas nuevas generadas con `numpy.SeedSequence(20261102).generate_state(10)`, sin seleccionar cobertura X ni resultados Y. Se excluye de la inferencia la semilla de calibración 20261101.',
    '- Por semilla: mismos diez vectores iniciales para los tres métodos, 50 consultas por método incluidas las no válidas, deriva entre pisos 0,007 en X/Y y demanda basal 0,15P(x). Se mantuvieron 160 incrementos, RF 70/30, política geométrica condicional y exploración periódica desactivada. NSGA-II directo dispone de cuatro generaciones adicionales con población diez.',
    '- Evaluador y parámetros sin cambios durante la campaña. Se conservan resultados incrementales, curvas, matrices de deriva, procedencia y marcas finales por semilla.',
    '- Masa: límites exactos del catálogo 158,7274–197,701 t. Ductilidad: caja de reporte 1–2, fijada de manera conservadora antes de las nuevas respuestas; no es un límite físico demostrado. Objetivos de minimización (M,−μ), referencia normalizada (1,1;1,1).',
    '- El criterio principal es la diferencia pareada de HV final contra el aleatorio. AUC, factibilidad, tiempo y comparación con NSGA-II son complementarios. No se reemplazaron semillas ni se ajustaron parámetros después de observar resultados.','',
    '## Comparación agregada','',
    'Se presenta HV/1,21 para expresar la cobertura de la caja fijada entre cero y uno cuando los puntos permanecen dentro de sus límites. No es el porcentaje de Pareto verdadero recuperado. La desviación estándar usa n−1.','',
    '| Método | HV/1,21 medio | DE | Mediana | HV medio por consulta /1,21 | Válidas medias /50 | Tiempo instrumentado medio |',
    '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
for m,label in zip(methods,labels):
    v=report['methods'][m]
    lines.append(f"| {label} | {v['mean_hv_box_fraction']:.6f} | {v['sample_sd_hv']/1.21:.6f} | {v['median_hv']/1.21:.6f} | {v['mean_auc']/1.21:.6f} | {v['mean_valid']:.1f} | {v['mean_seconds']:.2f} s |")
lines+=['','Los tiempos son sumas instrumentadas, atribuyendo a cada método su inicialización compartida; no incluyen toda la exportación ni el análisis posterior. Calidad por consulta y velocidad temporal son criterios diferentes.','',
    '## Diferencias pareadas e incertidumbre','',
    'Las diferencias positivas favorecen al geométrico. Los intervalos bootstrap percentiles del 95 % usan 20 000 remuestreos de los diez pares completos. Son aproximaciones exploratorias con una muestra pequeña; no intervalos simultáneos ni garantías de cobertura exacta.','',
    '| Control | Δ medio (HV/1,21) | IC bootstrap 95 % de la media | Δ mediano | IC de la mediana | Victorias–empates–derrotas | p bilateral por cambio de signo | p prueba de signos |',
    '| --- | ---: | --- | ---: | --- | --- | ---: | ---: |']
for ctrl,label in zip(methods[1:],labels[1:]):
    d=report['paired'][ctrl];lo,hi=np.array(d['mean_bootstrap95'])/1.21;ml,mh=np.array(d['median_bootstrap95'])/1.21
    lines.append(f"| {label} | {d['mean']/1.21:.6f} | [{lo:.6f}, {hi:.6f}] | {d['median']/1.21:.6f} | [{ml:.6f}, {mh:.6f}] | {d['wins']}–{d['ties']}–{d['losses']} | {d['exact_two_sided_signflip_p']:.6f} | {d['exact_two_sided_sign_test_p']:.6f} |")
lines+=['','La prueba exacta por cambio de signo enumera las 2^10 asignaciones dentro de los pares; requiere la simetría/intercambiabilidad correspondiente bajo la hipótesis nula. La prueba de signos contrasta probabilidad de victoria 0,5 y descarta empates. Las pruebas son exploratorias; el contraste contra el aleatorio fue el principal y el de NSGA-II es secundario. No equivalen a una probabilidad de que la hipótesis sea verdadera. [Referencia del procedimiento de permutación pareada](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html).','',
    '## Resultado por semilla','',
    '| Índice | Semilla | Geométrico HV/1,21 | Aleatorio | NSGA-II | Δ frente al aleatorio | Δ frente a NSGA-II |',
    '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
for i,row in enumerate(report['per_seed'],1):
    aa,bb,cc=[row['methods'][m]['hv_box_fraction'] for m in methods]
    lines.append(f"| {i} | {row['seed']} | {aa:.6f} | {bb:.6f} | {cc:.6f} | {aa-bb:.6f} | {aa-cc:.6f} |")
lines+=['','## Sensibilidad de la referencia','',
    'Se conservaron los límites de normalización y se probaron cinco referencias diagonales. Estas comprobaciones son secundarias; no se usaron para elegir el indicador principal.','',
    '| Referencia normalizada | Δ HV medio frente al aleatorio | Victorias | Δ HV medio frente a NSGA-II | Victorias |',
    '| --- | ---: | ---: | ---: | ---: |']
for ref,rr in report['reference_sensitivity'].items():
    d,e=rr[methods[1]],rr[methods[2]]
    lines.append(f"| ({ref}; {ref}) | {d['mean_difference']:.6f} | {d['wins']}/10 | {e['mean_difference']:.6f} | {e['wins']}/10 |")
lines+=['','## Validez y límites de interpretación','',
    f"Se comprobaron {report['checks']['records']} registros, {manifests} invocaciones de candidato contando las inicializaciones una sola vez por semilla y {2*manifests} intentos direccionales. No hay duplicados dentro de cada método y réplica; un vector puede coincidir entre métodos o reaparecer en otra semilla. Se verificaron muestras iniciales comunes, huellas y las restricciones de todos los registros válidos. El HV se recalculó además mediante una unión de rectángulos independiente del filtro Pareto usado por el evaluador.",
    f"Valores válidos fuera de la caja fijada: **{len(outside)}**. No se recortaron valores para mantener puntuaciones en [0,1]. Si se extendiera la campaña, cualquier salida de esa caja debe registrarse; no se debe ajustar la referencia retrospectivamente en silencio.",'',
    'Estados acumulados por método:','']
for m,label in zip(methods,labels): lines.append(f"- {label}: "+'; '.join(f'{k}: {v}' for k,v in statuses[m].items())+'.')
lines+=['','Ramas activas registradas: '+json.dumps(report['active_branches'],ensure_ascii=False)+'.','',
    'Un mejor HV no significa necesariamente menor tiempo, mayor tasa de factibilidad ni mayor ductilidad máxima. El límite local se evalúa en nodos maestros; no sustituye el análisis del máximo de deriva en todos los puntos de planta bajo torsión ni verificaciones locales de diseño. Quedan pendientes validación constitutiva, otros edificios/alturas y ablaciones para atribuir el resultado al gap, a la rodilla o a otros componentes.','',
    '## Figura','',
    f"![Comparación pareada de diez semillas]({(OUT/'comparacion_10_semillas.png').as_posix()})",'',
    'Las bandas de la trayectoria son IC bootstrap puntuales de la media, no una banda simultánea de toda la curva.','',
    '## Evidencia y reproducción','',
    f"- [Configuración y semillas]({cfg_path.as_posix()}).",
    f"- [Protocolo registrado antes de la campaña]({(OUT/'protocolo_previo.json').as_posix()}).",
    f"- [Estadísticos y comprobaciones completos]({(OUT/'comparacion_pareada.json').as_posix()}).",
    f"- [Tabla CSV por semilla]({(OUT/'comparacion_por_semilla.csv').as_posix()}).",
    f"- [Agregado de referencia común]({(folder/'multiseed_aggregate.json').as_posix()}).",
    f"- [Análisis reproducible]({Path(__file__).as_posix()}).",'',
    'Desde la raíz TESIS:','',
    '```powershell',
    '& .\\03_Ensayos_y_Modelado\\.venv\\Scripts\\python.exe -B .\\03_Ensayos_y_Modelado\\tests\\run_multiseed_vm.py --config config/campana_007_B50_10semillas.json --num-seeds 10 --resume',
    '& .\\03_Ensayos_y_Modelado\\.venv\\Scripts\\python.exe -B .\\docs-local\\campana-007-B50\\analizar_campana.py',
    '```','',
    'Los resúmenes individuales mantienen también su HV con escala interna para diagnóstico. Los números usados en este informe se reconstruyen desde objetivos crudos con la caja fija del protocolo. Los cambios de código y configuración permanecen sin commit.']
target=ROOT.parent/'04_Analisis_y_Discusion/Campana_007_B50_10_Semillas.md'
target.write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(json.dumps({k:v for k,v in report.items() if k in ('checks','methods','paired','reference_sensitivity')},indent=2,ensure_ascii=False))
