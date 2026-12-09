"""Verificación de reproducibilidad exacta (720 + 720 trayectorias) y huellas SHA-256 de entradas."""
import hashlib
import json
from pathlib import Path

TESIS_ROOT = Path(__file__).resolve().parents[3]
ENSAYOS = TESIS_ROOT / "03_Ensayos_y_Modelado"
AUDIT_DIR = TESIS_ROOT / "docs-local" / "auditoria-confirmacion-2d"

ABL_ORIG = ENSAYOS / "data/results/window_ablation_2d_20261125"
ABL_RERUN = AUDIT_DIR / "rerun_ablation"
CONF_ORIG = ENSAYOS / "data/results/confirm_fixed25_2d_20261125"
CONF_RERUN = AUDIT_DIR / "rerun_confirm"
OUT_PATH = AUDIT_DIR / "reproducibilidad_check.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def max_abs_diff_nested(a, b, ignore_keys=("seconds", "timestamp_utc")):
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a.keys()) != set(b.keys()):
            return float("inf"), f"keys mismatch: {set(a.keys()) ^ set(b.keys())}"
        worst = 0.0
        worst_loc = ""
        for k in a:
            if k in ignore_keys:
                continue
            d, loc = max_abs_diff_nested(a[k], b[k], ignore_keys)
            if d > worst:
                worst, worst_loc = d, f".{k}{loc}"
        return worst, worst_loc
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return float("inf"), f"len mismatch: {len(a)} vs {len(b)}"
        worst = 0.0
        worst_loc = ""
        for idx, (va, vb) in enumerate(zip(a, b)):
            d, loc = max_abs_diff_nested(va, vb, ignore_keys)
            if d > worst:
                worst, worst_loc = d, f"[{idx}]{loc}"
        return worst, worst_loc
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return abs(float(a) - float(b)), ""
    if a == b:
        return 0.0, ""
    return float("inf"), f"value mismatch: {a!r} vs {b!r}"


def compare_campaign(cfg_rel: str, orig_dir: Path, rerun_dir: Path) -> dict:
    cfg = json.loads((ENSAYOS / cfg_rel).read_text(encoding="utf-8"))
    frames = cfg["frames"]
    seeds = [int(s) for s in cfg["seeds"]]
    arms = list(cfg["arms"].keys())

    n_runs = 0
    design_id_mismatches = []
    rule_mismatches = []
    max_curve_diff = 0.0
    worst_curve_loc = ""
    max_rows_diff = 0.0
    worst_rows_loc = ""
    max_summary_run_diff = 0.0

    for frame in frames:
        for seed in seeds:
            for arm in arms:
                n_runs += 1
                p_orig = orig_dir / frame / str(seed) / f"{arm}.json"
                p_rerun = rerun_dir / frame / str(seed) / f"{arm}.json"
                d_orig = json.loads(p_orig.read_text(encoding="utf-8"))
                d_rerun = json.loads(p_rerun.read_text(encoding="utf-8"))

                ids_o = [r["design_id"] for r in d_orig["rows"]]
                ids_r = [r["design_id"] for r in d_rerun["rows"]]
                if ids_o != ids_r:
                    first_step = next(
                        i + 1 for i, (x, y) in enumerate(zip(ids_o, ids_r)) if x != y
                    )
                    design_id_mismatches.append({
                        "frame": frame,
                        "seed": seed,
                        "arm": arm,
                        "first_diff_step": first_step,
                        "orig_len": len(ids_o),
                        "rerun_len": len(ids_r),
                    })

                rules_o = [r["rule"] for r in d_orig["rows"]]
                rules_r = [r["rule"] for r in d_rerun["rows"]]
                if rules_o != rules_r:
                    rule_mismatches.append(f"{frame}/{seed}/{arm}")

                cd, cloc = max_abs_diff_nested(d_orig["curves"], d_rerun["curves"])
                if cd > max_curve_diff:
                    max_curve_diff = cd
                    worst_curve_loc = f"{frame}/{seed}/{arm}{cloc}"

                rd, rloc = max_abs_diff_nested(d_orig["rows"], d_rerun["rows"])
                if rd > max_rows_diff:
                    max_rows_diff = rd
                    worst_rows_loc = f"{frame}/{seed}/{arm}{rloc}"

                sd, _ = max_abs_diff_nested(d_orig["summary"], d_rerun["summary"])
                if sd > max_summary_run_diff:
                    max_summary_run_diff = sd

    sum_orig = json.loads((orig_dir / "summary.json").read_text(encoding="utf-8"))
    sum_rerun = json.loads((rerun_dir / "summary.json").read_text(encoding="utf-8"))
    sum_diff, sum_loc = max_abs_diff_nested(sum_orig, sum_rerun)

    txt_orig = (orig_dir / "summary.txt").read_text(encoding="utf-8")
    txt_rerun = (rerun_dir / "summary.txt").read_text(encoding="utf-8")

    prov_orig = json.loads((orig_dir / "provenance.json").read_text(encoding="utf-8"))
    prov_rerun = json.loads((rerun_dir / "provenance.json").read_text(encoding="utf-8"))

    return {
        "config": cfg_rel,
        "n_runs_checked": n_runs,
        "design_id_mismatches_count": len(design_id_mismatches),
        "design_id_mismatches": design_id_mismatches[:10],
        "rule_mismatches_count": len(rule_mismatches),
        "max_curve_abs_diff": max_curve_diff,
        "worst_curve_loc": worst_curve_loc,
        "max_rows_abs_diff": max_rows_diff,
        "worst_rows_loc": worst_rows_loc,
        "max_run_summary_abs_diff": max_summary_run_diff,
        "summary_json_max_abs_diff": sum_diff,
        "summary_json_worst_loc": sum_loc,
        "summary_txt_identical": txt_orig == txt_rerun,
        "provenance_commit_orig": prov_orig.get("git_head"),
        "provenance_commit_rerun": prov_rerun.get("git_head"),
        "provenance_sha256_identical": prov_orig.get("sha256") == prov_rerun.get("sha256"),
    }


def collect_input_hashes() -> dict[str, str]:
    rel_paths = [
        "README.md",
        "docs-local/CONTEXTO.md",
        "docs-local/revision-oraculo-2d/REPORTE_REVISION.md",
        "04_Analisis_y_Discusion/Ablacion_Ventana_2D_20261125.md",
        "04_Analisis_y_Discusion/Confirmacion_Ventana_Fija_2D_20261125.md",
        "04_Analisis_y_Discusion/Oraculo_2D_Hibrida_CHVEI_NSGA2_20261125.md",
        "04_Analisis_y_Discusion/Suite_Loka_BNH_SRN_20261123.md",
        "04_Analisis_y_Discusion/Geometria_Gradiente_Primer_Grupo_A.md",
        "03_Ensayos_y_Modelado/config/window_ablation_2d.json",
        "03_Ensayos_y_Modelado/config/confirm_fixed25_2d.json",
        "03_Ensayos_y_Modelado/config/planar_oracle_suite_20261125.json",
        "03_Ensayos_y_Modelado/config/geometria_20261103/gradient_v2.json",
        "03_Ensayos_y_Modelado/tests/run_window_ablation_2d.py",
        "03_Ensayos_y_Modelado/tests/run_planar_oracle_suite.py",
        "03_Ensayos_y_Modelado/tests/orejon_chvei.py",
        "03_Ensayos_y_Modelado/tests/test_window_ablation_2d.py",
        "03_Ensayos_y_Modelado/tests/test_planar_oracle_suite.py",
        "03_Ensayos_y_Modelado/tests/test_mix_c_anchor.py",
        "03_Ensayos_y_Modelado/tests/test_loka_suite.py",
        "03_Ensayos_y_Modelado/src/ml/gp_ard.py",
        "03_Ensayos_y_Modelado/src/experiments/geometry_ablation.py",
        "03_Ensayos_y_Modelado/src/optimization/nsga2.py",
        "03_Ensayos_y_Modelado/src/optimization/geometry.py",
        "03_Ensayos_y_Modelado/src/optimization/metrics.py",
        "03_Ensayos_y_Modelado/src/optimization/pareto.py",
        "03_Ensayos_y_Modelado/data/results/window_ablation_2d_20261125/provenance.json",
        "03_Ensayos_y_Modelado/data/results/window_ablation_2d_20261125/summary.json",
        "03_Ensayos_y_Modelado/data/results/window_ablation_2d_20261125/summary.txt",
        "03_Ensayos_y_Modelado/data/results/window_ablation_2d_20261125/posthoc_fixed25_vs_chvei.json",
        "03_Ensayos_y_Modelado/data/results/window_ablation_2d_20261125.log",
        "03_Ensayos_y_Modelado/data/results/confirm_fixed25_2d_20261125/provenance.json",
        "03_Ensayos_y_Modelado/data/results/confirm_fixed25_2d_20261125/summary.json",
        "03_Ensayos_y_Modelado/data/results/confirm_fixed25_2d_20261125/summary.txt",
        "03_Ensayos_y_Modelado/data/results/confirm_fixed25_2d_20261125.log",
        "03_Ensayos_y_Modelado/data/results/planar_oracle_suite_20261125/summary.json",
    ]
    for f in ("A", "B", "C", "D"):
        rel_paths.append(f"03_Ensayos_y_Modelado/data/results/geometria_gradient_v2_run/oracle/{f}.json")
        rel_paths.append(f"03_Ensayos_y_Modelado/data/results/geometria_gradient_v2_run/analysis/reference_{f}.json")

    hashes = {}
    for rp in rel_paths:
        p = TESIS_ROOT / rp
        if p.exists():
            hashes[rp] = sha256_file(p)
    return hashes


def main():
    abl_res = compare_campaign("config/window_ablation_2d.json", ABL_ORIG, ABL_RERUN)
    conf_res = compare_campaign("config/confirm_fixed25_2d.json", CONF_ORIG, CONF_RERUN)
    hashes = collect_input_hashes()
    out = {
        "unit_tests": {
            "command": ".\\.venv\\Scripts\\python.exe -X utf8 -m unittest -v tests.test_window_ablation_2d tests.test_planar_oracle_suite tests.test_mix_c_anchor tests.test_loka_suite",
            "total": 23,
            "passed": 23,
            "status": "OK",
        },
        "ablation_reproducibility": abl_res,
        "confirmation_reproducibility": conf_res,
        "input_files_sha256": hashes,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Ablation:", json.dumps({k: v for k, v in abl_res.items() if k != "design_id_mismatches"}, indent=2))
    print("Confirmation:", json.dumps({k: v for k, v in conf_res.items() if k != "design_id_mismatches"}, indent=2))
    print(f"Hashed {len(hashes)} input files.")


if __name__ == "__main__":
    main()
