"""Consolida `verificacion.json` (todas las cifras recalculadas y huellas SHA-256) y genera la figura diagnóstica."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TESIS_ROOT = Path(__file__).resolve().parents[3]
ENSAYOS = TESIS_ROOT / "03_Ensayos_y_Modelado"
AUDIT_DIR = TESIS_ROOT / "docs-local" / "auditoria-confirmacion-2d"
FIG_DIR = AUDIT_DIR / "figuras"
OUT_VERIF = AUDIT_DIR / "verificacion.json"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def verify_omitted_provenance_deps() -> dict:
    """Comprueba en Git los archivos importados indirectamente que `provenance()` no incluyó en su lista de 7 hashes."""
    omitted = [
        "src/optimization/geometry.py",
        "src/optimization/metrics.py",
        "src/optimization/pareto.py",
        "config/geometria_20261103/gradient_v2.json",
    ]
    res = {}
    for rel in omitted:
        wt_bytes = (ENSAYOS / rel).read_bytes()
        wt_sha = sha256_bytes(wt_bytes)
        wt_lf_sha = sha256_bytes(wt_bytes.replace(b"\r\n", b"\n"))
        commits_check = {}
        for cid in ("0f8cfe0", "9242005"):
            proc = subprocess.run(
                ["git", "show", f"{cid}:{rel}"],
                cwd=str(ENSAYOS),
                capture_output=True,
                check=False,
            )
            if proc.returncode == 0:
                blob_sha = sha256_bytes(proc.stdout)
                blob_crlf_sha = sha256_bytes(proc.stdout.replace(b"\n", b"\r\n"))
                commits_check[cid] = {
                    "tracked_in_commit": True,
                    "matches_working_tree": wt_sha in (blob_sha, blob_crlf_sha) or wt_lf_sha == blob_sha,
                    "blob_sha256": blob_sha,
                }
            else:
                commits_check[cid] = {"tracked_in_commit": False}
        res[rel] = {
            "working_tree_sha256": wt_sha,
            "commits": commits_check,
        }
    return res


def make_diagnostic_figure(recalc: dict, proto_val: dict) -> str:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig_path = FIG_DIR / "diagnostico_auditoria_2d.png"

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "figure.dpi": 160,
    })
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.8))
    axA, axB, axC, axD = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # --- Panel A: Secuencia del GP isotrópico al GP-ARD (Ablación y Confirmación) ---
    prev_suite = json.loads((ENSAYOS / "data/results/planar_oracle_suite_20261125/summary.json").read_text(encoding="utf-8"))
    abl_means = recalc["ablation_recalc"]["means_at_budget"]
    conf_means = recalc["confirmation_recalc"]["means_at_budget"]

    groups = ["Suite previa\n(GP isotrópico,\nn=30 acopladas)", "Ablación\n(GP-ARD,\nn=30 desacopladas)", "Confirmación\n(GP-ARD,\nn=60 nuevas)"]
    x = np.arange(len(groups))
    w = 0.24

    chvei_v = [
        prev_suite["pooled"]["table"]["CHVEI@50"]["knee_0.1"]["mean"],
        abl_means["CHVEI_ard@50"]["knee_chord_0.1"],
        conf_means["CHVEI_ard@50"]["knee_chord_0.1"],
    ]
    adapt_v = [
        prev_suite["pooled"]["table"]["anchor_CHVEI_f10@50"]["knee_0.1"]["mean"],
        abl_means["win_adapt@50"]["knee_chord_0.1"],
        np.nan,
    ]
    f25_v = [
        np.nan,
        abl_means["win_fixed25@50"]["knee_chord_0.1"],
        conf_means["win_fixed25@50"]["knee_chord_0.1"],
    ]
    nsga50_v = [
        prev_suite["pooled"]["table"]["NSGA2@50"]["knee_0.1"]["mean"],
        abl_means["NSGA2@50"]["knee_chord_0.1"],
        conf_means["NSGA2@50"]["knee_chord_0.1"],
    ]

    axA.bar(x - 1.5 * w, nsga50_v, width=w, label="NSGA-II @50", color="#9aa0a6")
    axA.bar(x - 0.5 * w, chvei_v, width=w, label="CHVEI @50", color="#1f77b4")
    axA.bar(x + 0.5 * w, adapt_v, width=w, label="Ventana adaptativa @50", color="#ff7f0e")
    axA.bar(x + 1.5 * w, f25_v, width=w, label="Ventana fija 0,25 @50", color="#2ca02c")
    for xi, vals, offs in [
        (x, nsga50_v, -1.5 * w),
        (x, chvei_v, -0.5 * w),
        (x, adapt_v, 0.5 * w),
        (x, f25_v, 1.5 * w),
    ]:
        for xp, vp in zip(xi, vals):
            if np.isfinite(vp):
                axA.text(xp + offs, vp + 0.7, f"{vp:.1f}", ha="center", va="bottom", fontsize=8)
    axA.set_xticks(x)
    axA.set_xticklabels(groups)
    axA.set_ylabel("Cobertura de rodilla cuerda ρ=0,1 (%)")
    axA.set_ylim(0, 39)
    axA.set_title("A. Coherencia entre campañas (GP isotrópico → GP-ARD)")
    axA.grid(axis="y", alpha=0.25)
    axA.legend(loc="upper left", fontsize=8, frameon=True)

    # --- Panel B: Auditoría del radio aplicado y trinquete en ventanas «fijas» ---
    win_insp = proto_val["protocol_and_window_ratchet"]["window_inspections"]
    arms_b = ["Confirmación\nwin_fixed25\n(7 200 pasos)", "Ablación\nwin_fixed25\n(3 600 pasos)", "Ablación\nwin_fixed10\n(3 600 pasos)"]
    keys_b = ["confirmation_win_fixed25", "ablation_win_fixed25", "ablation_win_fixed10"]
    nom_pct = [100.0 * win_insp[k]["exact_nominal_steps"] / win_insp[k]["total_post_init_steps"] for k in keys_b]
    flr_pct = [100.0 * win_insp[k]["active_floor_min_eligible_steps_above_nominal"] / win_insp[k]["total_post_init_steps"] for k in keys_b]
    rat_pct = [100.0 * win_insp[k]["ratcheted_steps_above_nominal_without_active_floor"] / win_insp[k]["total_post_init_steps"] for k in keys_b]
    non_pct = [100.0 * win_insp[k]["window_none_steps"] / win_insp[k]["total_post_init_steps"] for k in keys_b]

    xb = np.arange(len(arms_b))
    axB.bar(xb, nom_pct, width=0.52, label="Radio nominal exacto (r₀)", color="#2ca02c")
    axB.bar(xb, flr_pct, width=0.52, bottom=nom_pct, label="Piso activo (> r₀ por <3 elegibles)", color="#f2b701")
    b2 = np.array(nom_pct) + np.array(flr_pct)
    axB.bar(xb, rat_pct, width=0.52, bottom=b2, label="Trinquete (> r₀ sin piso activo)", color="#d62728")
    b3 = b2 + np.array(rat_pct)
    axB.bar(xb, non_pct, width=0.52, bottom=b3, label="Sin ventana (fallback global)", color="#7f7f7f")

    for i, k in enumerate(keys_b):
        wi = win_insp[k]
        axB.text(
            xb[i],
            min(96.0, nom_pct[i] * 0.5),
            f"Nominal: {nom_pct[i]:.1f}%\nPiso: {wi['active_floor_min_eligible_steps_above_nominal']}\nTrinquete: {wi['ratcheted_steps_above_nominal_without_active_floor']}",
            ha="center",
            va="center",
            fontsize=8,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
        )
    axB.set_xticks(xb)
    axB.set_xticklabels(arms_b)
    axB.set_ylabel("Porcentaje de pasos post-inicio (%)")
    axB.set_ylim(0, 106)
    axB.set_title("B. Verificación del radio fijo, piso de 3 elegibles y trinquete")
    axB.grid(axis="y", alpha=0.25)
    axB.legend(loc="lower right", fontsize=7.8, frameon=True)

    # --- Panel C: Definiciones alternativas no circulares de compromiso (Confirmación, 240 pares) ---
    c1_pre = recalc["confirmation_recalc"]["preregistered"]["C1"]
    sec_fc = recalc["confirmation_recalc"]["secondary"]["win_fixed25@50 - CHVEI_ard@50"]
    ext_fc = proto_val["validity_and_coherence"]["extra_noncircular_compromise_confirm_240pairs"]
    comp_items = [
        ("Cuerda ρ=0,1 (prerreg.)", c1_pre["mean"], c1_pre["ci95_block"]),
        ("Cuerda ρ=0,2", sec_fc["knee_chord_0.2"]["mean"], sec_fc["knee_chord_0.2"]["ci95_block"]),
        ("Utopía L₂ ρ=0,1 (no circ.)", sec_fc["knee_utopia_0.1"]["mean"], sec_fc["knee_utopia_0.1"]["ci95_block"]),
        ("Utopía L₂ ρ=0,2 (no circ.)", sec_fc["knee_utopia_0.2"]["mean"], sec_fc["knee_utopia_0.2"]["ci95_block"]),
        ("Tchebycheff L∞ ρ=0,1", ext_fc["tchebycheff_0.1"]["diff_mean"], ext_fc["tchebycheff_0.1"]["ci95_block"]),
        ("Nash (1−z₁)(1−z₂) ρ=0,1", ext_fc["nash_0.1"]["diff_mean"], ext_fc["nash_0.1"]["ci95_block"]),
        ("Ángulo reflejo ρ=0,1", ext_fc["reflex_angle_0.1"]["diff_mean"], ext_fc["reflex_angle_0.1"]["ci95_block"]),
    ]
    yc = np.arange(len(comp_items))[::-1]
    means_c = [it[1] for it in comp_items]
    err_lo = [it[1] - it[2][0] for it in comp_items]
    err_hi = [it[2][1] - it[1] for it in comp_items]
    axC.axvline(0.0, color="#444444", linestyle="--", linewidth=1.0)
    axC.errorbar(means_c, yc, xerr=[err_lo, err_hi], fmt="o", color="#1b6ca8", ecolor="#1b6ca8", elinewidth=1.8, capsize=4)
    for yp, mp, (_, _, ci) in zip(yc, means_c, comp_items):
        axC.text(ci[1] + 0.35, yp, f"{mp:+.2f} [{ci[0]:+.2f}; {ci[1]:+.2f}]", va="center", fontsize=8)
    axC.set_yticks(yc)
    axC.set_yticklabels([it[0] for it in comp_items])
    axC.set_xlabel("Diferencia win_fixed25 − CHVEI_ard (pp, IC95 por bloques)")
    axC.set_xlim(min(it[2][0] for it in comp_items) - 2.0, max(it[2][1] for it in comp_items) + 10.5)
    axC.set_title("C. Sensibilidad a definiciones de compromiso (Confirmación, n=60)")
    axC.grid(axis="x", alpha=0.25)

    # --- Panel D: Descomposición espacial del sacrificio de HV por bandas de masa ---
    hvd_conf = proto_val["validity_and_coherence"]["spatial_hv_decomposition"]["confirm_fixed25_minus_chvei"]["bands_pp"]
    hvd_abl = proto_val["validity_and_coherence"]["spatial_hv_decomposition"]["ablation_adapt_minus_chvei"]["bands_pp"]
    band_labels = ["Ligera\n[0,00; 0,25]", "Media-ligera\n[0,25; 0,50]", "Media-pesada\n[0,50; 0,75]", "Pesada/dúctil\n[0,75; 1,10]"]
    band_keys = ["light_0.00_0.25", "mid_light_0.25_0.50", "mid_heavy_0.50_0.75", "heavy_ductile_0.75_1.10"]
    xd = np.arange(len(band_labels))
    v_conf = [hvd_conf[k] for k in band_keys]
    v_abl = [hvd_abl[k] for k in band_keys]

    axD.axhline(0.0, color="#444444", linewidth=0.9)
    axD.bar(xd - 0.18, v_conf, width=0.34, label="Confirmación: win_fixed25 − CHVEI_ard (−1,78 pp)", color="#2ca02c")
    axD.bar(xd + 0.18, v_abl, width=0.34, label="Ablación: win_adapt − CHVEI_ard (−4,15 pp)", color="#ff7f0e")
    for xp, vc, va in zip(xd, v_conf, v_abl):
        axD.text(xp - 0.18, vc + (0.08 if vc >= 0 else -0.22), f"{vc:+.2f}", ha="center", fontsize=8)
        axD.text(xp + 0.18, va + (0.08 if va >= 0 else -0.22), f"{va:+.2f}", ha="center", fontsize=8)
    axD.set_xticks(xd)
    axD.set_xticklabels(band_labels)
    axD.set_ylabel("Contribución a Δ cobertura HV (pp)")
    axD.set_ylim(min(min(v_conf), min(v_abl)) - 0.55, max(max(v_conf), max(v_abl)) + 0.55)
    axD.set_title("D. Descomposición espacial del sacrificio de HV")
    axD.grid(axis="y", alpha=0.25)
    axD.legend(loc="lower left", fontsize=8, frameon=True)

    fig.tight_layout()
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)
    return str(fig_path.relative_to(TESIS_ROOT)).replace("\\", "/")


def main():
    git_cron = json.loads((AUDIT_DIR / "auditoria_git_cronologia.json").read_text(encoding="utf-8"))
    repro = json.loads((AUDIT_DIR / "reproducibilidad_check.json").read_text(encoding="utf-8"))
    recalc = json.loads((AUDIT_DIR / "recalculo_independiente.json").read_text(encoding="utf-8"))
    proto_val = json.loads((AUDIT_DIR / "auditoria_protocolo_validez_coherencia.json").read_text(encoding="utf-8"))
    rad_sens_path = AUDIT_DIR / "sensibilidad_radio_fijo.json"
    rad_sens = json.loads(rad_sens_path.read_text(encoding="utf-8")) if rad_sens_path.exists() else None

    omitted_deps = verify_omitted_provenance_deps()
    fig_rel = make_diagnostic_figure(recalc, proto_val)

    verif = {
        "audit_metadata": {
            "campaigns_audited": [
                "window_ablation_2d_20261125",
                "confirm_fixed25_2d_20261125",
            ],
            "repository_branch": "ablacion-ventana-2d",
            "commits_verified": ["0f8cfe001ac233a9478a652e0c73b7140c5ecdf4", "9242005c65379a6f239e5b8e3fb062334a1007cf"],
            "diagnostic_figure": fig_rel,
        },
        "input_files_sha256": repro["input_files_sha256"],
        "omitted_provenance_dependencies_check": omitted_deps,
        "preregistration_and_chronology": git_cron,
        "reproducibility": {
            "unit_tests": repro["unit_tests"],
            "ablation_720_runs": repro["ablation_reproducibility"],
            "confirmation_720_runs": repro["confirmation_reproducibility"],
        },
        "independent_recalculation": recalc,
        "protocol_fairness_validity_and_coherence": proto_val,
        "additional_radius_sensitivity": rad_sens,
    }
    OUT_VERIF.write_text(json.dumps(verif, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Wrote:", OUT_VERIF, f"({OUT_VERIF.stat().st_size} bytes)")
    print("Figure:", fig_rel)
    print("Omitted provenance deps check:", json.dumps(omitted_deps, indent=2))


if __name__ == "__main__":
    main()
