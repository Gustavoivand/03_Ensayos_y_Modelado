"""Script de Pre-Evaluación Estructural del Modelo Semilla (.e2k sin iterar).

Ejecuta una única evaluación estática, modal y Pushover bidireccional (X e Y)
con `amplificador = 1.0` sobre el modelo inicial `.e2k`, entregando:
  - Peso sísmico total `P` (`tonf` y `kN`) y desglose por nivel.
  - Periodos fundamentales `T_x`, `T_y`, masas participativas y cortantes modales
    unitarias (`amplificador = 1`, análogo a `DEVX`/`DEVY` en ETABS).
  - Cortantes basales estáticas unitarias (`amplificador = 1` -> `V = P`).
  - Capacidad Pushover inicial (`V_y`, `V_max`, `Delta_y`, `Delta_u`, `mu_x`, `mu_y`).

Ejemplos de uso:
  1) Pre-evaluar desde un JSON de experimento:
       python tests/pre_evaluate.py --config config/exp_4x4_3pisos.json

  2) Pre-evaluar directamente cualquier archivo .e2k:
       python tests/pre_evaluate.py --e2k data/e2k/portico_3d_4x4_2pisos.e2k

  3) Calcular y guardar automáticamente `amplifier_x` y `amplifier_y` en el JSON
     a partir de las cortantes basales estáticas normativas (en tonf):
       python tests/pre_evaluate.py --config config/exp_4x4_3pisos.json --v-norma-x 54.52 --v-norma-y 54.52 --update-config
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, Optional

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.evaluator import ModelPreEvaluator, format_pre_evaluation_report
from src.importer import SectionCatalog, parse_e2k_file


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Pre-evalúa un modelo .e2k sin iterar (amplificador = 1 en X e Y) para "
            "obtener peso sísmico, periodos y cortantes basales, y calibrar amplifier_x / amplifier_y."
        )
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Ruta al archivo JSON de configuración (ej. config/exp_4x4_3pisos.json).",
    )
    parser.add_argument(
        "--e2k",
        type=str,
        default=None,
        help="Ruta directa a un archivo .e2k (alternativa o reemplazo a --config).",
    )
    parser.add_argument(
        "--k-exp",
        type=float,
        default=None,
        help="Exponente k de distribución en altura del patrón lateral (0.0 = proporcional a masa).",
    )
    parser.add_argument(
        "--out-json",
        type=str,
        default=None,
        help="Ruta opcional donde guardar el reporte detallado en JSON.",
    )
    parser.add_argument(
        "--v-norma-x",
        type=float,
        default=None,
        help="Cortante basal estática normativa calculada por el usuario para X [tonf].",
    )
    parser.add_argument(
        "--v-norma-y",
        type=float,
        default=None,
        help="Cortante basal estática normativa calculada por el usuario para Y [tonf].",
    )
    parser.add_argument(
        "--cs-x",
        type=float,
        default=None,
        help="Coeficiente sísmico basal adimensional en X (ej. Z*U*Cx*S/Rx = V_norma_X / P).",
    )
    parser.add_argument(
        "--cs-y",
        type=float,
        default=None,
        help="Coeficiente sísmico basal adimensional en Y (ej. Z*U*Cy*S/Ry = V_norma_Y / P).",
    )
    parser.add_argument(
        "--reference",
        type=str,
        default="weight",
        choices=["weight", "modal_1g"],
        help="Referencia unitaria para escalar amplificadores ('weight' por defecto o 'modal_1g').",
    )
    parser.add_argument(
        "--update-config",
        action="store_true",
        help="Actualiza directamente amplifier_x, amplifier_y y direction='BOTH' en --config.",
    )

    args = parser.parse_args()

    cfg_path: Optional[Path] = None
    cfg_data: Dict[str, Any] = {}

    if args.config is not None:
        cfg_path = Path(args.config)
        if not cfg_path.is_absolute():
            cfg_path = ROOT_DIR / cfg_path
        cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
    elif args.e2k is None:
        cfg_path = ROOT_DIR / "config" / "exp_4x4_2pisos.json"
        cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))

    if args.e2k is not None:
        e2k_raw = Path(args.e2k)
        e2k_path = e2k_raw if e2k_raw.is_absolute() else (ROOT_DIR / e2k_raw)
    else:
        e2k_rel = Path(cfg_data["e2k_path"])
        e2k_path = e2k_rel if e2k_rel.is_absolute() else (ROOT_DIR / e2k_rel)

    push_raw = cfg_data.get("pushover", {})
    grouping_mode = str(cfg_data.get("grouping_mode", "section"))
    k_exp = float(args.k_exp) if args.k_exp is not None else float(push_raw.get("height_exponent_k", 0.0))
    target_drift = float(push_raw.get("target_drift_ratio", 0.060))
    num_steps = int(push_raw.get("num_steps_m", 80))
    pdelta_flag = bool(push_raw.get("pdelta", True))

    model = parse_e2k_file(e2k_path)
    catalog = SectionCatalog(model, grouping_mode=grouping_mode)

    evaluator = ModelPreEvaluator(
        model=model,
        catalog=catalog,
        height_exponent_k=k_exp,
        target_drift_ratio=target_drift,
        num_steps_m=num_steps,
        pdelta=pdelta_flag,
    )
    summary = evaluator.evaluate_seed_model()
    print(format_pre_evaluation_report(summary))

    if args.out_json is not None:
        out_json_path = Path(args.out_json)
        if not out_json_path.is_absolute():
            out_json_path = ROOT_DIR / out_json_path
    else:
        out_json_path = ROOT_DIR / "data" / "results" / f"pre_evaluation_{e2k_path.stem}.json"

    saved_path = evaluator.save_json(summary, out_json_path)
    print(f"\n[JSON] Reporte detallado de pre-evaluacion guardado en: {saved_path}")

    # Cálculo opcional asistido de amplifier_x y amplifier_y si el usuario ingresó V_norma o Cs
    v_req_x_tonf: Optional[float] = None
    v_req_y_tonf: Optional[float] = None

    if args.v_norma_x is not None:
        v_req_x_tonf = float(args.v_norma_x)
    elif args.cs_x is not None:
        v_req_x_tonf = float(args.cs_x) * summary.seismic_weight_tonf

    if args.v_norma_y is not None:
        v_req_y_tonf = float(args.v_norma_y)
    elif args.cs_y is not None:
        v_req_y_tonf = float(args.cs_y) * summary.seismic_weight_tonf

    if v_req_x_tonf is not None or v_req_y_tonf is not None:
        if v_req_x_tonf is None:
            v_req_x_tonf = v_req_y_tonf
        if v_req_y_tonf is None:
            v_req_y_tonf = v_req_x_tonf
        assert v_req_x_tonf is not None and v_req_y_tonf is not None

        if args.reference == "modal_1g":
            denom_x = max(summary.direction_x.modal_unit_1g_shear_tonf, 1.0e-9)
            denom_y = max(summary.direction_y.modal_unit_1g_shear_tonf, 1.0e-9)
        else:
            denom_x = max(summary.seismic_weight_tonf, 1.0e-9)
            denom_y = max(summary.seismic_weight_tonf, 1.0e-9)

        amp_x = round(v_req_x_tonf / denom_x, 6)
        amp_y = round(v_req_y_tonf / denom_y, 6)

        print("\n" + "-" * 90)
        print("CALIBRACION CALCULADA DE AMPLIFICADORES NORMATIVOS:")
        print(f"  Referencia seleccionada : {args.reference}")
        print(
            f"  Direccion X -> V_norma_X = {v_req_x_tonf:.3f} tonf | amplifier_x = {amp_x:.6f} | "
            f"V_y_semilla = {summary.direction_x.v_y_tonf:.3f} tonf "
            f"(holgura V_y/V_norma = {summary.direction_x.v_y_tonf / max(v_req_x_tonf, 1e-9):.2f}x)"
        )
        print(
            f"  Direccion Y -> V_norma_Y = {v_req_y_tonf:.3f} tonf | amplifier_y = {amp_y:.6f} | "
            f"V_y_semilla = {summary.direction_y.v_y_tonf:.3f} tonf "
            f"(holgura V_y/V_norma = {summary.direction_y.v_y_tonf / max(v_req_y_tonf, 1e-9):.2f}x)"
        )

        snippet = {
            "direction": "BOTH",
            "amplifier_x": amp_x,
            "amplifier_y": amp_y,
            "demand_reference": args.reference,
            "enforce_min_base_shear": True,
            "shear_capacity_metric": "v_y",
        }
        print("\nBloque sugerido para \"pushover\" en tu archivo JSON:")
        print(json.dumps(snippet, indent=2))

        if args.update_config:
            if cfg_path is None:
                print("\n[Aviso] Para usar --update-config indica también --config <archivo.json>.")
            else:
                cfg_data.setdefault("pushover", {})
                cfg_data["pushover"]["direction"] = "BOTH"
                cfg_data["pushover"]["amplifier_x"] = amp_x
                cfg_data["pushover"]["amplifier_y"] = amp_y
                cfg_data["pushover"]["demand_reference"] = args.reference
                cfg_data["pushover"]["enforce_min_base_shear"] = True
                cfg_data["pushover"].setdefault("shear_capacity_metric", "v_y")
                cfg_path.write_text(
                    json.dumps(cfg_data, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                print(f"\n[OK] Archivo JSON actualizado automáticamente: {cfg_path}")


if __name__ == "__main__":
    main()
