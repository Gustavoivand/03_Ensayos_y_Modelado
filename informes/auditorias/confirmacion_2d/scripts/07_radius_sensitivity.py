"""Sensibilidad adicional rotulada aparte: barrido del radio fijo r_0 en {0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.50}
sobre una submuestra estratificada de Confirmación (15 semillas x 4 pórticos = 60 pares), tanto con el estado
encadenado del ejecutor como sin trinquete (memoria reiniciada).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np

TESIS_ROOT = Path(__file__).resolve().parents[3]
ENSAYOS = TESIS_ROOT / "03_Ensayos_y_Modelado"
sys.path.insert(0, str(ENSAYOS))

from src.optimization.metrics import hypervolume_2d
from tests.run_planar_oracle_suite import key, load_frame
from tests.run_window_ablation_2d import initial_designs, knee_regions, propose

AUDIT_DIR = TESIS_ROOT / "docs-local" / "auditoria-confirmacion-2d"
CONF_DIR = ENSAYOS / "data/results/confirm_fixed25_2d_20261125"
OUT_PATH = AUDIT_DIR / "sensibilidad_radio_fijo.json"


def main():
    conf_cfg = json.loads((ENSAYOS / "config/confirm_fixed25_2d.json").read_text(encoding="utf-8"))
    frames = conf_cfg["frames"]
    sub_seeds = [int(s) for s in conf_cfg["seeds"][:15]]
    frames_cache = {f: load_frame(conf_cfg, f) for f in frames}
    regions_cache = {f: knee_regions(conf_cfg, f)[0] for f in frames}

    radii = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.50]
    chvei_k01, chvei_ut01, chvei_hv = [], [], []
    for s in sub_seeds:
        for f in frames:
            d = json.loads((CONF_DIR / f / str(s) / "CHVEI_ard.json").read_text(encoding="utf-8"))
            chvei_k01.append(float(d["curves"]["knee_chord_0.1"][49]))
            chvei_ut01.append(float(d["curves"]["knee_utopia_0.1"][49]))
            chvei_hv.append(float(d["curves"]["hv"][49]))
    chvei_k01_a = np.array(chvei_k01)
    chvei_ut01_a = np.array(chvei_ut01)
    chvei_hv_a = np.array(chvei_hv)

    results = []
    for r0 in radii:
        cfg_r = json.loads(json.dumps(conf_cfg))
        cfg_r["arms"]["win_fixed_r"] = {
            "kind": "window",
            "budget": 50,
            "window": {
                "initial_fraction": r0,
                "max_fraction": max(0.5, r0),
                "expand": 1.0,
                "contract": 1.0,
                "min_radius_front_fraction": 0.0,
            },
        }
        k01_list, ut01_list, hv_list = [], [], []
        for s in sub_seeds:
            for f in frames:
                fdata = frames_cache[f]
                regs = regions_cache[f]
                init = initial_designs(s, f, len(fdata["X"]), 20)
                rows = [
                    {"step": idx + 1, "design_id": int(i), "mass": float(fdata["mass"][i]), "mu": float(fdata["mu"][i])}
                    for idx, i in enumerate(init)
                ]
                while len(rows) < 50:
                    # Sin trinquete (prev_anchors=None) para evaluar el radio fijo puro con piso puntual
                    pick, _ = propose(fdata, cfg_r, rows, "win_fixed_r", s, f, prev_anchors=None)
                    rows.append({"step": len(rows) + 1, "design_id": pick, "mass": float(fdata["mass"][pick]), "mu": float(fdata["mu"][pick])})
                Y_fin = np.array([(r["mass"], -r["mu"]) for r in rows])
                obs_keys = {key((r["mass"], -r["mu"])) for r in rows}
                k01_list.append(100.0 * len(regs["chord_0.1"] & obs_keys) / len(regs["chord_0.1"]))
                ut01_list.append(100.0 * len(regs["utopia_0.1"] & obs_keys) / len(regs["utopia_0.1"]))
                hv_list.append(100.0 * hypervolume_2d((Y_fin - fdata["lower"]) / fdata["span"], cfg_r["hv_reference"]) / fdata["hv_ref"])

        k01_a, ut01_a, hv_a = np.array(k01_list), np.array(ut01_list), np.array(hv_list)
        results.append({
            "r0": r0,
            "knee_chord_0.1_mean": float(k01_a.mean()),
            "diff_vs_chvei_chord_0.1": float((k01_a - chvei_k01_a).mean()),
            "knee_utopia_0.1_mean": float(ut01_a.mean()),
            "diff_vs_chvei_utopia_0.1": float((ut01_a - chvei_ut01_a).mean()),
            "hv_mean": float(hv_a.mean()),
            "diff_vs_chvei_hv": float((hv_a - chvei_hv_a).mean()),
        })

    out = {
        "subsample": {"n_seeds": len(sub_seeds), "n_pairs": len(sub_seeds) * len(frames)},
        "chvei_ard_baseline": {
            "knee_chord_0.1_mean": float(chvei_k01_a.mean()),
            "knee_utopia_0.1_mean": float(chvei_ut01_a.mean()),
            "hv_mean": float(chvei_hv_a.mean()),
        },
        "radius_sweep_memoryless": results,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    for r in results:
        print(f"r0={r['r0']:.2f} | chord0.1={r['knee_chord_0.1_mean']:.2f} ({r['diff_vs_chvei_chord_0.1']:+.2f}) | utopia0.1={r['knee_utopia_0.1_mean']:.2f} ({r['diff_vs_chvei_utopia_0.1']:+.2f}) | HV={r['hv_mean']:.2f} ({r['diff_vs_chvei_hv']:+.2f})")


if __name__ == "__main__":
    main()
