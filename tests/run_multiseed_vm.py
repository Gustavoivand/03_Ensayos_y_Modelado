"""Script para ejecutar lotes multirréplica en Máquina Virtual con guardado incremental verificado.

Permite correr automáticamente las N semillas óptimas preseleccionadas en los archivos
`config/exp_4x4_2pisos.json`, `config/exp_4x4_3pisos.json` y `config/exp_4x4_4pisos.json`.
Si la VM se apaga o interrumpe, al volver a ejecutar con `--resume` verifica la marca atómica
`RUN_COMPLETE.json` y la huella SHA-256 (`problem_fingerprint_sha256`) del modelo, código y
parámetros antes de aceptar una semilla previa; rechaza mezclar configuraciones distintas (H06)
y reconstruye los indicadores multirréplica en una referencia global común (H12).

Ejemplo de uso en la Máquina Virtual:
    python tests/run_multiseed_vm.py --config config/exp_4x4_2pisos.json --num-seeds 5 --resume
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.experiments import (
    BenchmarkRunner,
    compute_multiseed_common_reference_stats,
    compute_problem_fingerprint,
)


def validate_completed_seed_dir(
    seed_dir: Path,
    expected_seed: int,
    expected_problem_fp: str,
) -> Tuple[bool, str]:
    """Verifica completitud atómica y compatibilidad criptográfica de una semilla previa (H06)."""
    complete_file = seed_dir / "RUN_COMPLETE.json"
    summary_file = seed_dir / "experiment_summary.json"

    if not summary_file.exists() and not complete_file.exists():
        return False, "not_found"
    if not complete_file.exists():
        return False, "incomplete_missing_marker"

    try:
        marker = json.loads(complete_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False, "corrupted_marker"

    if not marker.get("completed", False):
        return False, "marker_not_completed"

    for req_art in marker.get("artifacts", ["experiment_summary.json"]):
        if not (seed_dir / req_art).exists():
            return False, f"missing_artifact:{req_art}"

    saved_seed = marker.get("seed")
    if saved_seed is not None and int(saved_seed) != int(expected_seed):
        return (
            False,
            f"seed_mismatch(saved={saved_seed}, expected={expected_seed})",
        )

    saved_fp = marker.get("problem_fingerprint_sha256")
    if saved_fp != expected_problem_fp:
        return (
            False,
            f"fingerprint_mismatch(saved={saved_fp}, expected={expected_problem_fp})",
        )

    return True, "ok"


def _extract_fixed_bounds(cfg: Dict[str, Any]) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    ref_cfg = cfg.get("reference_bounds")
    if not isinstance(ref_cfg, dict):
        return None
    req = ("f1_min", "f1_max", "f2_min", "f2_max")
    if not all(k in ref_cfg for k in req):
        return None
    a = np.array([float(ref_cfg["f1_min"]), float(ref_cfg["f2_min"])], dtype=float)
    b = np.array([float(ref_cfg["f1_max"]), float(ref_cfg["f2_max"])], dtype=float)
    return a, b


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ejecuta réplicas emparejadas con semillas óptimas, verificación SHA-256 y referencia común."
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
        "--periodic-random",
        type=int,
        default=None,
        help="Sobrescribir intervalo de punto aleatorio periódico (0 desactiva).",
    )
    parser.add_argument(
        "--policy",
        type=str,
        default=None,
        choices=["conditional_geometry", "knee_only", "convex_gap_only"],
        help="Política geométrica de adquisición (ablaciones H11).",
    )
    parser.add_argument(
        "--output-tag",
        type=str,
        default=None,
        help="Sufijo opcional para aislar la carpeta del lote multirréplica.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reanudar omitiendo semillas con RUN_COMPLETE.json válido y huella SHA-256 idéntica.",
    )
    parser.add_argument(
        "--force-overwrite",
        action="store_true",
        help="Permitir sobrescribir corridas previas existentes o con huella incompatible.",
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
        base_cfg["pushover"].setdefault("demand_reference", "weight")
    if args.amp_y is not None:
        base_cfg["pushover"]["amplifier_y"] = args.amp_y
        base_cfg["pushover"].setdefault("demand_reference", "weight")
    if args.periodic_random is not None:
        base_cfg["budget"]["periodic_random_interval"] = args.periodic_random
    if args.policy is not None:
        base_cfg.setdefault("geometry", {})["policy"] = args.policy

    fingerprints = compute_problem_fingerprint(base_cfg, ROOT_DIR)
    expected_fp = fingerprints["problem_fingerprint_sha256"]

    opt_seeds: List[int] = base_cfg.get(
        "replicate_seeds",
        base_cfg.get("recommended_optimal_seeds_10", [base_cfg.get("random_seed", 10074)]),
    )
    selected_seeds = opt_seeds[: max(1, min(len(opt_seeds), args.num_seeds))]

    exp_base = base_cfg["experiment_name"]
    batch_folder_name = (
        f"{exp_base}_multiseed_{args.output_tag}"
        if args.output_tag
        else f"{exp_base}_multiseed"
    )
    batch_dir = ROOT_DIR / "data" / "results" / batch_folder_name
    batch_dir.mkdir(parents=True, exist_ok=True)
    progress_file = batch_dir / "multiseed_aggregate.json"

    fixed_bounds = _extract_fixed_bounds(base_cfg)
    completed_raw_summaries: List[Dict[str, Any]] = []

    for idx_s, seed_val in enumerate(selected_seeds, start=1):
        sub_name = f"{batch_folder_name}/seed_{idx_s:02d}_{seed_val}"
        seed_dir = ROOT_DIR / "data" / "results" / sub_name
        summary_json = seed_dir / "experiment_summary.json"

        should_execute = True
        allow_overwrite_seed = args.force_overwrite

        if args.resume:
            is_ok, reason = validate_completed_seed_dir(
                seed_dir, expected_seed=int(seed_val), expected_problem_fp=expected_fp
            )
            if is_ok:
                print(
                    f"[Resume OK] Semilla {idx_s}/{len(selected_seeds)} ({seed_val}) verificada "
                    f"(SHA-256={expected_fp[:12]}...). Cargando..."
                )
                should_execute = False
            elif reason == "not_found":
                should_execute = True
            elif reason.startswith("incomplete_") or reason.startswith("missing_artifact") or reason == "corrupted_marker" or reason == "marker_not_completed":
                print(
                    f"[Resume] Semilla {idx_s}/{len(selected_seeds)} ({seed_val}) inconclusa ({reason}). "
                    "Re-ejecutando limpiamente desde cero..."
                )
                should_execute = True
                allow_overwrite_seed = True
            else:
                if not args.force_overwrite:
                    raise ValueError(
                        f"Incompatibilidad detectada al reanudar '{seed_dir}': {reason}. "
                        "No se mezclan experimentos con distinto presupuesto, parámetros, modelo .e2k o código. "
                        "Usa `--output-tag <nuevo>` para aislar la campaña o `--force-overwrite` para reemplazar."
                    )
                print(
                    f"[Overwrite] Reemplazando semilla {seed_val} ({reason}) por solicitud explícita..."
                )
                should_execute = True
                allow_overwrite_seed = True

        if should_execute:
            print(f"\n>>> Ejecutando Semilla {idx_s}/{len(selected_seeds)}: seed={seed_val} <<<")
            run_cfg = copy.deepcopy(base_cfg)
            run_cfg["random_seed"] = int(seed_val)
            run_cfg["experiment_name"] = f"{exp_base}_s{seed_val}"
            runner = BenchmarkRunner(run_cfg, base_dir=ROOT_DIR)
            runner.run(output_subdir=sub_name, allow_overwrite=allow_overwrite_seed)

        data = json.loads(summary_json.read_text(encoding="utf-8"))
        completed_raw_summaries.append(data)

        agg_report = _build_aggregate_report(
            exp_base=exp_base,
            fingerprints=fingerprints,
            completed_raw_summaries=completed_raw_summaries,
            fixed_bounds=fixed_bounds,
        )
        tmp_prog = progress_file.with_suffix(".json.tmp")
        tmp_prog.write_text(
            json.dumps(agg_report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        tmp_prog.replace(progress_file)

    print(f"\nConsolidado multirréplica verificado guardado en: {progress_file}")
    print('\nCOMPARACIÓN CON REFERENCIA COMÚN (HV mayor es mejor)')
    print(f"{'Método':<27} {'HV medio':>10} {'DE':>10} {'Tiempo medio':>14}")
    for method, stats in agg_report['global_common_reference_by_method'].items():
        hv = stats['hv_global_norm']
        print(f"{method:<27} {hv['mean']:>10.6f} {hv['std']:>10.6f} {stats['instrumented_wall_sec_mean']:>12.2f}s")
    for control, stats in agg_report['paired_differences_global_hv'].items():
        print(f"{control}: Delta HV medio={stats['stats']['mean']:.6f}; "
              f"victorias/empates/derrotas={stats['wins']}/{stats['ties']}/{stats['losses']}")


def _build_aggregate_report(
    exp_base: str,
    fingerprints: Dict[str, str],
    completed_raw_summaries: List[Dict[str, Any]],
    fixed_bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Dict[str, Any]:
    common_stats = compute_multiseed_common_reference_stats(
        completed_raw_summaries, fixed_bounds=fixed_bounds
    )
    return {
        "experiment_family": exp_base,
        "provenance": fingerprints,
        "completed_seeds": [r["seed"] for r in common_stats["per_seed_runs"]],
        **common_stats,
    }


if __name__ == "__main__":
    main()
