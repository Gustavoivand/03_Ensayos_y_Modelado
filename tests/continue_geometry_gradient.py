"""Ejecuta el grupo inicial y permite continuar la campaña verificada en segundo plano."""
from pathlib import Path
import argparse
import copy
import os
import multiprocessing as mp
import shutil
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tests.run_geometry_ablation import read, identity, bind, require_gate, run, atomic, catalog, evaluate_cached
from tests.analyze_geometry_ablation import analyze


def build_oracles(config, output, ident):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    for frame in config['buildings']:
        designs = catalog(config, frame)
        tasks = []
        for index, design in enumerate(designs):
            path = output / 'oracle' / frame / f'{index}.json'
            if not path.exists():
                tasks.append((config, frame, design, {}, path))
        with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context('spawn')) as pool:
            futures = [pool.submit(evaluate_cached, task) for task in tasks]
            for completed, future in enumerate(as_completed(futures), 1):
                future.result()
                print('oracle', frame, len(designs)-len(tasks)+completed, '/', len(designs), flush=True)
        responses = [read(output / 'oracle' / frame / f'{i}.json') for i in range(len(designs))]
        atomic(output / 'oracle' / f'{frame}.json', dict(identity=ident, responses=responses))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['pilot', 'rest'], required=True)
    parser.add_argument('--config', default='config/geometria_20261103/gradient_v2.json')
    parser.add_argument('--output', default='data/results/geometria_gradient_v2_run')
    args = parser.parse_args()
    config = read(ROOT / args.config)
    output = ROOT / args.output
    ident = identity(config)
    bind(output, ident)
    require_gate(output, ident)
    # Bloqueo del sistema operativo, liberado también si termina el proceso.
    lock = (output / 'campaign.lock').open('a+b')
    lock.seek(0)
    if os.name == 'nt':
        import msvcrt
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def status(phase, error=None):
        atomic(output / 'execution_status.json', dict(
            pid=os.getpid(), stage=args.stage, phase=phase, error=error,
            updated_utc=datetime.now(timezone.utc).isoformat(), identity=ident))
        print(phase, flush=True)

    try:
        if args.stage == 'pilot':
            view = copy.deepcopy(config)
            view['buildings'] = {'A': config['buildings']['A']}
            status('oracle_A')
            build_oracles(view, output, ident)
            status('first_3_seeds_A')
            run(config, output, ident, ['A'], 3, list(config['policies']))
            status('analyzing_first_group')
            analyze(view, output, ident)
            shutil.copytree(output / 'analysis', output / 'analysis_first_group', dirs_exist_ok=True)
            status('pilot_complete')
        else:
            status('remaining_oracles')
            build_oracles(config, output, ident)
            status('remaining_seeds')
            run(config, output, ident, list(config['buildings']), 30, list(config['policies']))
            status('analyzing_all')
            analyze(config, output, ident)
            status('complete')
    except BaseException as exc:
        status('failed', repr(exc))
        raise
    finally:
        lock.close()


if __name__ == '__main__':
    main()
