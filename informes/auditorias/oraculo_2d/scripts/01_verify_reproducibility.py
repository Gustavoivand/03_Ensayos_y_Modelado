"""Verificación de reproducibilidad exacta (480 corridas) y hashes SHA-256 de insumos."""
import hashlib
import json
from pathlib import Path
import numpy as np

TESIS_ROOT = Path(__file__).resolve().parents[3]
ENSAYOS = TESIS_ROOT / "03_Ensayos_y_Modelado"
ORIG_DIR = ENSAYOS / "data/results/planar_oracle_suite_20261125"
RERUN_DIR = TESIS_ROOT / "docs-local/revision-oraculo-2d/rerun_suite"
OUT_PATH = TESIS_ROOT / "docs-local/revision-oraculo-2d/reproducibilidad_check.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def max_abs_diff_nested(a, b, ignore_keys=("seconds",)):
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


def main():
    cfg = json.loads((ENSAYOS / "config/planar_oracle_suite_20261125.json").read_text(encoding="utf-8"))
    src = json.loads((ENSAYOS / cfg["source_config"]).read_text(encoding="utf-8"))
    frames = cfg["frames"]
    seeds = [int(s) for s in src["seeds"]]
    methods = cfg["methods"]

    n_runs = 0
    design_id_mismatches = []
    rule_mismatches = []
    max_curve_diff = 0.0
    max_info_diff = 0.0
    worst_info_loc = ""

    for f in frames:
        for s in seeds:
            for m in methods:
                n_runs += 1
                p_orig = ORIG_DIR / f / str(s) / f"{m}.json"
                p_rerun = RERUN_DIR / f / str(s) / f"{m}.json"
                d_orig = json.loads(p_orig.read_text(encoding="utf-8"))
                d_rerun = json.loads(p_rerun.read_text(encoding="utf-8"))

                ids_orig = [r["design_id"] for r in d_orig["rows"]]
                ids_rerun = [r["design_id"] for r in d_rerun["rows"]]
                if ids_orig != ids_rerun:
                    design_id_mismatches.append(dict(frame=f, seed=s, method=m))

                rules_orig = [r["rule"] for r in d_orig["rows"]]
                rules_rerun = [r["rule"] for r in d_rerun["rows"]]
                if rules_orig != rules_rerun:
                    rule_mismatches.append(dict(frame=f, seed=s, method=m))

                cdiff, _ = max_abs_diff_nested(d_orig["curves"], d_rerun["curves"])
                max_curve_diff = max(max_curve_diff, cdiff)

                idiff, iloc = max_abs_diff_nested(d_orig["rows"], d_rerun["rows"])
                if idiff > max_info_diff:
                    max_info_diff = idiff
                    worst_info_loc = f"{f}/{s}/{m}{iloc}"

    sum_orig = json.loads((ORIG_DIR / "summary.json").read_text(encoding="utf-8"))
    sum_rerun = json.loads((RERUN_DIR / "summary.json").read_text(encoding="utf-8"))
    sum_diff, sum_loc = max_abs_diff_nested(sum_orig, sum_rerun)

    txt_orig = (ORIG_DIR / "summary.txt").read_text(encoding="utf-8")
    txt_rerun = (RERUN_DIR / "summary.txt").read_text(encoding="utf-8")

    # Compute SHA-256 of all input files
    inputs_rel = [
        "README.md",
        "docs-local/CONTEXTO.md",
        "04_Analisis_y_Discusion/Oraculo_2D_Hibrida_CHVEI_NSGA2_20261125.md",
        "04_Analisis_y_Discusion/Suite_Loka_BNH_SRN_20261123.md",
        "04_Analisis_y_Discusion/Geometria_Gradiente_Primer_Grupo_A.md",
        "01_Investigacion/Fichas_JSON/B24.json",
        "docs-local/extraccion-pdf/B24.paginas.json",
        "03_Ensayos_y_Modelado/config/planar_oracle_suite_20261125.json",
        "03_Ensayos_y_Modelado/config/geometria_20261103/gradient_v2.json",
        "03_Ensayos_y_Modelado/config/loka_suite_20261123.json",
        "03_Ensayos_y_Modelado/config/loka_suite_20261123_gp.json",
        "03_Ensayos_y_Modelado/config/loka_suite_20261123_knee.json",
        "03_Ensayos_y_Modelado/config/loka_suite_20261124_piso.json",
        "03_Ensayos_y_Modelado/tests/run_planar_oracle_suite.py",
        "03_Ensayos_y_Modelado/tests/orejon_chvei.py",
        "03_Ensayos_y_Modelado/tests/run_loka_suite.py",
        "03_Ensayos_y_Modelado/tests/test_planar_oracle_suite.py",
        "03_Ensayos_y_Modelado/tests/test_mix_c_anchor.py",
        "03_Ensayos_y_Modelado/tests/test_loka_suite.py",
        "03_Ensayos_y_Modelado/src/experiments/geometry_ablation.py",
        "03_Ensayos_y_Modelado/src/experiments/loka_benchmarks.py",
        "03_Ensayos_y_Modelado/src/optimization/nsga2.py",
        "03_Ensayos_y_Modelado/src/optimization/geometry.py",
        "03_Ensayos_y_Modelado/src/optimization/metrics.py",
        "03_Ensayos_y_Modelado/src/optimization/pareto.py",
        "03_Ensayos_y_Modelado/data/results/geometria_gradient_v2_run/oracle/A.json",
        "03_Ensayos_y_Modelado/data/results/geometria_gradient_v2_run/oracle/B.json",
        "03_Ensayos_y_Modelado/data/results/geometria_gradient_v2_run/oracle/C.json",
        "03_Ensayos_y_Modelado/data/results/geometria_gradient_v2_run/oracle/D.json",
        "03_Ensayos_y_Modelado/data/results/geometria_gradient_v2_run/analysis/reference_A.json",
        "03_Ensayos_y_Modelado/data/results/geometria_gradient_v2_run/analysis/reference_B.json",
        "03_Ensayos_y_Modelado/data/results/geometria_gradient_v2_run/analysis/reference_C.json",
        "03_Ensayos_y_Modelado/data/results/geometria_gradient_v2_run/analysis/reference_D.json",
        "03_Ensayos_y_Modelado/data/results/geometria_gradient_v2_run/analysis/runs.csv",
        "03_Ensayos_y_Modelado/data/results/geometria_gradient_v2_run/analysis/steps.csv",
        "03_Ensayos_y_Modelado/data/results/planar_oracle_suite_20261125/summary.json",
        "03_Ensayos_y_Modelado/data/results/planar_oracle_suite_20261125/summary.txt",
        "03_Ensayos_y_Modelado/data/results/planar_oracle_suite_20261125.log",
    ]
    hashes = {rel: sha256_file(TESIS_ROOT / rel) for rel in inputs_rel if (TESIS_ROOT / rel).exists()}

    res = dict(
        n_runs_checked=n_runs,
        design_id_mismatches_count=len(design_id_mismatches),
        design_id_mismatches=design_id_mismatches,
        rule_mismatches_count=len(rule_mismatches),
        max_curve_abs_diff=max_curve_diff,
        max_rows_abs_diff=max_info_diff,
        worst_rows_loc=worst_info_loc,
        summary_json_max_abs_diff=sum_diff,
        summary_json_worst_loc=sum_loc,
        summary_txt_identical=(txt_orig == txt_rerun),
        input_sha256=hashes,
    )
    OUT_PATH.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "input_sha256"}, indent=2, ensure_ascii=False))
    print(f"Hashed {len(hashes)} input files.")


if __name__ == "__main__":
    main()
