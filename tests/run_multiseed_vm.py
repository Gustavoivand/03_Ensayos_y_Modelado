"""Script para ejecutar lotes multirréplica en Máquina Virtual con guardado incremental.

Permite correr automáticamente las N semillas óptimas preseleccionadas en los archivos
`config/exp_4x4_2pisos.json`, `config/exp_4x4_3pisos.json` y `config/exp_4x4_4pisos.json`.
Si la VM se apaga o interrumpe, al volver a ejecutar con `--resume` salta las semillas
ya completadas y continúa desde la siguiente sin perder resultados.

Ejemplo de uso en la Máquina Virtual:
    python tests/run_multiseed_vm.py --config config/exp_4x4_2pisos.json --num-seeds 5 --resume
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
from typing import Any, Dict, List
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.experiments import BenchmarkRunner


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ejecuta réplicas emparejadas con semillas óptimas y guardado incremental."
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Ruta al JSON de configuración (ej. config/exp_4x4_2pisos.json).",
    )
    parser.add_argument(
        "--num-seeds",
        type=int,
        default=5,
        help="Cantidad de semillas óptimas a ejecutar del listado recomendado (1..10).",
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=None,
        help="Sobrescribir opcionalmente el presupuesto máximo de evaluaciones B.",
    )
    parser.add_argument(
        "--direction",
        type=str,
        default=None,
        choices=["X", "Y", "BOTH"],
        help="Sobrescribir dirección Pushover ('X', 'Y' o 'BOTH').",
    )
    parser.add_argument(
        "--amp-x",
        type=float,
        default=None,
        help="Sobrescribir amplificador normativo en X (amplifier_x).",
    )
    parser.add_argument(
        "--amp-y",
        type=float,
        default=None,
        help="Sobrescribir amplificador normativo en Y (amplifier_y).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Omitir semillas que ya cuenten con experiment_summary.json terminado.",
    )

    args = parser.parse_args()
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = ROOT_DIR / cfg_path

    base_cfg: Dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8"))
    if args.budget is not None:
        base_cfg["budget"]["max_evaluations"] = args.budget
    if args.direction is not None:
        base_cfg["pushover"]["direction"] = args.direction
    if args.amp_x is not None:
        base_cfg["pushover"]["amplifier_x"] = args.amp_x
    if args.amp_y is not None:
        base_cfg["pushover"]["amplifier_y"] = args.amp_y

    opt_seeds: List[int] = base_cfg.get(
        "recommended_optimal_seeds_10", [base_cfg.get("random_seed", 10074)]
    )
    selected_seeds = opt_seeds[: max(1, min(len(opt_seeds), args.num_seeds))]

    exp_base = base_cfg["experiment_name"]
    batch_dir = ROOT_DIR / "data" / "results" / f"{exp_base}_multiseed"
    batch_dir.mkdir(parents=True, exist_ok=True)
    progress_file = batch_dir / "multiseed_aggregate.json"

    completed_summaries: List[Dict[str, Any]] = []

    for idx_s, seed_val in enumerate(selected_seeds, start=1):
        sub_name = f"{exp_base}_multiseed/seed_{idx_s:02d}_{seed_val}"
        summary_json = ROOT_DIR / "data" / "results" / sub_name / "experiment_summary.json"

        if args.resume and summary_json.exists():
            print(f"[Resume] Semilla {idx_s}/{len(selected_seeds)} ({seed_val}) ya completada. Cargando...")
            data = json.loads(summary_json.read_text(encoding="utf-8"))
        else:
            print(f"\n>>> Ejecutando Semilla Óptima {idx_s}/{len(selected_seeds)}: seed={seed_val} <<<")
            run_cfg = copy.deepcopy(base_cfg)
            run_cfg["random_seed"] = int(seed_val)
            run_cfg["experiment_name"] = f"{exp_base}_s{seed_val}"
            runner = BenchmarkRunner(run_cfg, base_dir=ROOT_DIR)
            runner.run(output_subdir=sub_name)
            data = json.loads(summary_json.read_text(encoding="utf-8"))

        m_stats = {}
        for m_key, m_val in data["methods"].items():
            m_stats[m_key] = {
                "hv_final_norm": m_val["hv_final_norm"],
                "auc_hv_norm": m_val["auc_hv_norm"],
                "igd_plus_norm": m_val["igd_plus_norm"],
                "total_opensees_sec": m_val["total_opensees_sec"],
                "total_wall_sec": m_val["total_wall_sec"],
                "pareto_size": len(m_val["pareto_Y_raw"]),
            }
        completed_summaries.append({"seed": int(seed_val), "methods": m_stats})

        # Guardar consolidado parcial tras cada semilla terminada
        agg_report = _build_aggregate_stats(exp_base, completed_summaries)
        progress_file.write_text(
            json.dumps(agg_report, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    print(f"\nConsolidado multirréplica guardado en: {progress_file}")


def _build_aggregate_stats(
    exp_base: str, runs: List[Dict[str, Any]]
) -> Dict[str, Any]:
    methods = ["Active_Pareto_Geometry", "Pure_Random_Search", "Direct_NSGA2"]
    summary_by_method: Dict[str, Any] = {}

    for m in methods:
        hvs = [r["methods"][m]["hv_final_norm"] for r in runs]
        igds = [r["methods"][m]["igd_plus_norm"] for r in runs]
        times = [r["methods"][m]["total_wall_sec"] for r in runs]
        summary_by_method[m] = {
            "n_runs": len(runs),
            "hv_mean": float(np.mean(hvs)),
            "hv_std": float(np.std(hvs)),
            "hv_median": float(np.median(hvs)),
            "igd_plus_mean": float(np.mean(igds)),
            "wall_sec_mean": float(np.mean(times)),
        }

    # Diferencias pareadas Delta HV = HV_geom - HV_control
    delta_vs_rand = [
        r["methods"]["Active_Pareto_Geometry"]["hv_final_norm"]
        - r["methods"]["Pure_Random_Search"]["hv_final_norm"]
        for r in runs
    ]
    delta_vs_nsga = [
        r["methods"]["Active_Pareto_Geometry"]["hv_final_norm"]
        - r["methods"]["Direct_NSGA2"]["hv_final_norm"]
        for r in runs
    ]

    return {
        "experiment_family": exp_base,
        "completed_seeds": [r["seed"] for r in runs],
        "aggregate_by_method": summary_by_method,
        "paired_differences_hv": {
            "geom_minus_random": delta_vs_rand,
            "geom_minus_random_wins": int(sum(1 for d in delta_vs_rand if d > 0)),
            "geom_minus_nsga2": delta_vs_nsga,
            "geom_minus_nsga2_wins": int(sum(1 for d in delta_vs_nsga if d > 0)),
        },
        "per_seed_runs": runs,
    }


if __name__ == "__main__":
    main()
