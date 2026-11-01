"""Script ejecutable para correr la Primera Prueba Experimental de la Tesis.

Uso por defecto (lee config/default_experiment.json y exige subcarpeta nueva o --overwrite):
    python tests/run_first_trial.py --output-subdir ensayo_02_verificado

Uso personalizando parámetros desde línea de comandos:
    python tests/run_first_trial.py --n-initial 10 --budget 30 --amp-x 0.15 --amp-y 0.15 --direction BOTH --output-subdir ensayo_02
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.experiments import BenchmarkRunner


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ejecuta la comparación de los 3 métodos de optimización biobjetivo en OpenSeesPy."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(ROOT_DIR / "config" / "default_experiment.json"),
        help="Ruta al archivo JSON de configuración del experimento.",
    )
    parser.add_argument("--e2k", type=str, default=None, help="Ruta opcional a otro archivo .e2k.")
    parser.add_argument("--n-initial", type=int, default=None, help="Muestra inicial común (>= 10).")
    parser.add_argument("--budget", type=int, default=None, help="Presupuesto total de evaluaciones B.")
    parser.add_argument(
        "--direction",
        type=str,
        default=None,
        choices=["X", "Y", "BOTH"],
        help="Dirección Pushover (X, Y o BOTH).",
    )
    parser.add_argument(
        "--amplifier",
        type=float,
        default=None,
        help="Amplificador normativo único (modo legacy/unidireccional).",
    )
    parser.add_argument(
        "--amp-x",
        type=float,
        default=None,
        help="Amplificador normativo para la dirección X.",
    )
    parser.add_argument(
        "--amp-y",
        type=float,
        default=None,
        help="Amplificador normativo para la dirección Y.",
    )
    parser.add_argument(
        "--periodic-random",
        type=int,
        default=None,
        help="Intervalo de punto aleatorio periódico (0 desactiva la exploración periódica).",
    )
    parser.add_argument(
        "--policy",
        type=str,
        default=None,
        choices=["conditional_geometry", "knee_only", "convex_gap_only"],
        help="Política geométrica de adquisición (permite ablaciones H11).",
    )
    parser.add_argument(
        "--grouping",
        type=str,
        default=None,
        choices=["section", "story_section", "frame"],
    )
    parser.add_argument("--seed", type=int, default=None, help="Semilla pseudoaleatoria.")
    parser.add_argument(
        "--output-subdir",
        type=str,
        default=None,
        help="Subcarpeta dentro de data/results/ para conservar corridas previas intactas.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Permitir explícitamente sobrescribir una carpeta de resultados existente.",
    )

    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))

    if args.e2k is not None:
        cfg["e2k_path"] = args.e2k
    if args.n_initial is not None:
        cfg["budget"]["n_initial"] = args.n_initial
    if args.budget is not None:
        cfg["budget"]["max_evaluations"] = args.budget
    if args.direction is not None:
        cfg["pushover"]["direction"] = args.direction
    if args.amplifier is not None:
        cfg["pushover"]["normative_amplifier"] = args.amplifier
    if args.amp_x is not None:
        cfg["pushover"]["amplifier_x"] = args.amp_x
        cfg["pushover"].setdefault("demand_reference", "weight")
    if args.amp_y is not None:
        cfg["pushover"]["amplifier_y"] = args.amp_y
        cfg["pushover"].setdefault("demand_reference", "weight")
    if args.periodic_random is not None:
        cfg["budget"]["periodic_random_interval"] = args.periodic_random
    if args.policy is not None:
        cfg.setdefault("geometry", {})["policy"] = args.policy
    if args.grouping is not None:
        cfg["grouping_mode"] = args.grouping
    if args.seed is not None:
        cfg["random_seed"] = args.seed

    runner = BenchmarkRunner(cfg, base_dir=ROOT_DIR)
    summary = runner.run(
        output_subdir=args.output_subdir,
        allow_overwrite=args.overwrite,
    )

    print("\n" + "=" * 82)
    print("RESUMEN COMPARATIVO FINAL (SOLUCIONES REALMENTE VERIFICADAS EN OPENSEESPY)")
    print("=" * 82)
    header = (
        f"{'Método':<26} | {'Válidas':>7} | {' |PF|':>5} | {'HV_norm':>8} | "
        f"{'AUC_HV':>8} | {'IGD+_emp':>8} | {'T_OpenSees':>10} | {'T_Instr':>9}"
    )
    print(header)
    print("-" * len(header))
    for m_name, m_data in summary.methods.items():
        igd_str = f"{m_data.igd_plus_norm:>8.4f}" if m_data.igd_plus_norm is not None else f"{'N/A':>8}"
        print(
            f"{m_name:<26} | {m_data.n_valid_evals:>7d} | {len(m_data.pareto_Y_raw):>5d} | "
            f"{m_data.hv_final_norm:>8.4f} | {m_data.auc_hv_norm:>8.4f} | "
            f"{igd_str} | {m_data.total_opensees_sec:>9.2f}s | "
            f"{m_data.total_wall_sec:>8.2f}s"
        )
    print("=" * 82)
    print(f"Resultados, curvas (.npz) y gráficas guardados en: {summary.output_dir}")


if __name__ == "__main__":
    main()
