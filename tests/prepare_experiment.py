"""Prepara ensayos autónomos de pórticos RC rectangulares a partir de un .e2k."""
from __future__ import annotations
import argparse
import json
import re
import shlex
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.importer import parse_e2k_file, SectionCatalog
from src.importer.e2k_parser import FORCE_TO_NEWTON, LENGTH_TO_METER
from src.experiments import BenchmarkRunner


def resolve_input(value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def inspect_model(path: Path, grouping: str) -> tuple[dict, SectionCatalog]:
    """Chequeo de contrato básico; no certifica equivalencia completa con ETABS."""
    model = parse_e2k_file(path)
    catalog = SectionCatalog(model, grouping)
    errors = []
    if model.force_unit_raw not in FORCE_TO_NEWTON or model.length_unit_raw not in LENGTH_TO_METER:
        errors.append('Unidades no reconocidas: el importador no debe aplicar una conversión por defecto.')
    if not model.frames or not model.nodes or len(model.stories_bottom_up) < 2:
        errors.append('Faltan elementos, nodos o niveles.')
    if catalog.dimension == 0:
        errors.append('No hay grupos variables: asigna secciones VAR-C_ / VAR-V_ a los elementos que optimizarás.')
    for sec in model.sections.values():
        if sec.shape.lower() not in ('concrete rectangular', 'rectangular'):
            errors.append(f'Sección {sec.name}: forma no rectangular ({sec.shape}).')
        mat = model.materials.get(sec.material_name)
        if mat is None or mat.mat_type.lower() != 'concrete':
            errors.append(f'Sección {sec.name}: requiere material de concreto.')
        if not np.isfinite([sec.depth_m, sec.width_m, sec.cover_m]).all() or min(sec.depth_m, sec.width_m) <= 2*sec.cover_m:
            errors.append(f'Sección {sec.name}: dimensiones/recubrimiento inconsistentes.')
    for story in model.stories_bottom_up[1:]:
        nodes = [n for n in model.nodes.values() if n.story_name == story.name]
        diaphragms = {n.diaphragm for n in nodes}
        if None in diaphragms or len(diaphragms) != 1:
            errors.append(f'{story.name}: se requiere un diafragma por piso, asignado a todos sus nodos, para medir deriva local.')
        elif any(d in model.diaphragms and not model.diaphragms[d].is_rigid for d in diaphragms):
            errors.append(f'{story.name}: el diafragma debe ser rígido en este flujo.')
    # Detectar tipos que el parser podría omitir sin construir elementos.
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip() or line.lstrip().startswith('$'):
            continue
        tokens = shlex.split(line)
        if tokens and tokens[0].upper() == 'AREA' and len(tokens) > 2 and tokens[2].upper() != 'FLOOR':
            errors.append('Hay áreas distintas de FLOOR; este flujo construye pórticos, no muros/cascarones.')
        if tokens and tokens[0].upper() == 'LINE' and len(tokens) > 2 and tokens[2].upper() not in ('COLUMN', 'BEAM'):
            errors.append('Hay líneas distintas de COLUMN/BEAM.')
    if errors:
        raise ValueError('\n'.join(sorted(set(errors))))
    return {'model':str(path),'stories':len(model.stories_bottom_up)-1,
        'nodes':len(model.nodes),'frames':len(model.frames),'variables':catalog.dimension,
        'designs':catalog.universe_size,'column_options':len(catalog.var_c_names),
        'beam_options':len(catalog.var_v_names)}, catalog


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--e2k', required=True, help='Archivo .e2k absoluto o relativo a 03_Ensayos_y_Modelado.')
    p.add_argument('--name', required=True, help='Nombre nuevo de experimento y archivo de configuración.')
    p.add_argument('--cs-x', required=True, type=float, help='Coeficiente basal X elegido por el investigador: Vreq/P.')
    p.add_argument('--cs-y', required=True, type=float, help='Coeficiente basal Y elegido por el investigador: Vreq/P.')
    p.add_argument('--drift-limit', type=float, default=.007)
    p.add_argument('--budget', type=int, default=50)
    p.add_argument('--n-initial', type=int, default=10)
    p.add_argument('--steps', type=int, default=160)
    p.add_argument('--ductility-aggregation',choices=['mean','minimum'],default='mean')
    p.add_argument('--capacity-idealization',choices=['bilinear_endpoint','elastoplastic'],default='bilinear_endpoint')
    p.add_argument('--ultimate-drop-ratio',type=float,default=.85)
    p.add_argument('--num-seeds', type=int, default=10, help='Entre 1 y 10.')
    p.add_argument('--seed-base', type=int, default=20261102)
    p.add_argument('--grouping', choices=['section','story_section','frame'], default='section')
    p.add_argument('--mu-min', type=float, default=1.)
    p.add_argument('--mu-max', type=float, default=2.)
    p.add_argument('--output-config', help='Opcional: ruta absoluta o relativa a 03_Ensayos_y_Modelado.')
    p.add_argument('--check-only', action='store_true', help='Inspecciona sin crear configuración ni analizar.')
    p.add_argument('--evaluate-seed', action='store_true', help='Evalúa x0 en X/Y con estos parámetros antes de guardar.')
    args = p.parse_args()
    try:
        if not re.fullmatch(r'[A-Za-z0-9_-]+', args.name):
            raise ValueError('--name admite letras, números, guion y guion bajo.')
        if not (10 <= args.n_initial < args.budget):
            raise ValueError('Se exige 10 <= n-initial < budget.')
        if not 1 <= args.num_seeds <= 10 or args.steps < 40 or args.seed_base < 0:
            raise ValueError('Se exige num-seeds entre 1 y 10, steps >= 40 y seed-base >= 0.')
        values = [args.cs_x,args.cs_y,args.drift_limit,args.mu_min,args.mu_max,args.ultimate_drop_ratio]
        if not np.isfinite(values).all() or min(args.cs_x,args.cs_y,args.drift_limit,args.mu_min) <= 0 or args.mu_max <= args.mu_min:
            raise ValueError('Coeficientes y límite deben ser finitos y positivos; mu-max > mu-min > 0.')
        if not 0. < args.ultimate_drop_ratio < 1.:
            raise ValueError('ultimate-drop-ratio debe estar entre 0 y 1.')
        path = resolve_input(args.e2k)
        info, catalog = inspect_model(path,args.grouping)
        if args.budget > catalog.universe_size:
            raise ValueError(f'El presupuesto supera el universo de {catalog.universe_size} diseños.')
        print(json.dumps(info,indent=2,ensure_ascii=False))
        print('Revisar: armado explícito, cargas gravitacionales y fuente de masa. La inspección no acredita equivalencia completa con ETABS.')
        if args.check_only:
            return
        target = resolve_input(args.output_config) if args.output_config else ROOT/'config'/f'{args.name}.json'
        if target.exists():
            raise FileExistsError(f'Ya existe {target}; utiliza otro nombre para conservar la configuración previa.')
        cfg = json.loads((ROOT/'config/ensayo_03_deriva007_B50_s20261101.json').read_text(encoding='utf-8'))
        cfg['experiment_name'] = args.name
        cfg['e2k_path'] = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)
        cfg['grouping_mode'] = args.grouping
        seeds = [int(v) for v in np.random.SeedSequence(args.seed_base).generate_state(args.num_seeds)]
        cfg['random_seed'],cfg['replicate_seeds'] = seeds[0],seeds
        cfg['budget'].update(n_initial=args.n_initial,max_evaluations=args.budget)
        cfg['pushover'].update(amplifier_x=args.cs_x,amplifier_y=args.cs_y,
            story_drift_limit_x=args.drift_limit,story_drift_limit_y=args.drift_limit,num_steps_m=args.steps)
        cfg['pushover'].update(ductility_aggregation=args.ductility_aggregation,
            capacity_idealization=args.capacity_idealization,ultimate_drop_ratio=args.ultimate_drop_ratio)
        runner = BenchmarkRunner(cfg,ROOT)
        options = runner.mass_evaluator._var_option_mass_kg
        xmin = np.array([np.argmin(v) for v in options])
        xmax = np.array([np.argmax(v) for v in options])
        lo,hi = runner.mass_evaluator.evaluate_fast_ton(xmin),runner.mass_evaluator.evaluate_fast_ton(xmax)
        if hi <= lo:
            raise ValueError('La masa no cambia con las variables: revisar catálogo/fuente de masa antes de comparar objetivos.')
        cfg['reference_bounds'] = {'f1_min':lo,'f1_max':hi,'f2_min':-args.mu_max,'f2_max':-args.mu_min}
        cfg['seed_selection'] = {'method':'numpy.SeedSequence.generate_state','entropy':args.seed_base,'selection_uses_X_or_Y':False}
        if args.evaluate_seed:
            r = runner.push_runner.evaluate(catalog.get_initial_vector())
            print(json.dumps({'seed_model_valid':r.is_valid,'status':r.status,'mass_ton':r.mass_ton,
                'mu':r.ductility_mu,'capacity_demand_ratio':r.shear_capacity_ratio_min,
                'direction_diagnostics':r.direction_diagnostics},indent=2,ensure_ascii=False))
            if not r.is_valid:
                raise ValueError('El diseño inicial no es válido con estos parámetros; no se guardó configuración. Revisa el diagnóstico antes de una campaña.')
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_text(json.dumps(cfg,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
        print(f'Configuración creada: {target}')
        print('Caja HV fijada:',cfg['reference_bounds'])
        print(f'Una réplica: python tests/run_first_trial.py --config "{target}"')
        print(f'Campaña: python tests/run_multiseed_vm.py --config "{target}" --num-seeds {args.num_seeds} --resume')
    except (ValueError,KeyError,FileNotFoundError,FileExistsError) as exc:
        p.exit(2,f'No se preparó el experimento: {exc}\n')


if __name__ == '__main__':
    main()
