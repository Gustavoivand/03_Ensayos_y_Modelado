"""Construye `verificacion.json` consolidado, ejecuta sensibilidad de phi (0.00, 0.05, 0.10, 0.20)
y genera la figura diagnóstica de la revisión en `docs-local/revision-oraculo-2d/figuras/`.
"""
import json
from pathlib import Path
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TESIS_ROOT = Path(__file__).resolve().parents[3]
ENSAYOS = TESIS_ROOT / "03_Ensayos_y_Modelado"
REV_DIR = TESIS_ROOT / "docs-local/revision-oraculo-2d"
FIG_DIR = REV_DIR / "figuras"
SUITE_DIR = ENSAYOS / "data/results/planar_oracle_suite_20261125"

import sys
sys.path.insert(0, str(ENSAYOS))

from src.optimization.metrics import hypervolume_2d
from tests.run_planar_oracle_suite import load_frame, propose_surrogate, key as obj_key


def run_phi_sensitivity(cfg):
    frames = cfg["frames"]
    frame_data = {f: load_frame(cfg, f) for f in frames}
    seeds = frame_data["A"]["seeds"]
    phis = [0.0, 0.05, 0.10, 0.20]

    chvei_50 = {mt: [] for mt in ("knee_0.1", "knee_0.2", "hv", "interior")}
    for f in frames:
        for s in seeds:
            dc = json.loads((SUITE_DIR / f / str(s) / "CHVEI.json").read_text("utf-8"))
            for mt in chvei_50:
                chvei_50[mt].append(dc["curves"][mt][49])

    gen_b = np.random.default_rng(20261125)
    out = {}
    for phi in phis:
        m_name = "anchor_CHVEI" if phi == 0.0 else f"anchor_CHVEI_f{int(round(phi * 100)):02d}"
        vals = {mt: [] for mt in ("knee_0.1", "knee_0.2", "hv", "interior")}
        if phi == 0.10:
            for f in frames:
                for s in seeds:
                    dh = json.loads((SUITE_DIR / f / str(s) / "anchor_CHVEI_f10.json").read_text("utf-8"))
                    for mt in vals:
                        vals[mt].append(dh["curves"][mt][49])
        else:
            for f in frames:
                data = frame_data[f]
                front_set = set(data["front_keys"])
                interior_set = front_set - data["extremes"]
                for s in seeds:
                    rows = [
                        dict(step=idx + 1, design_id=int(i), mass=float(data["mass"][i]),
                             mu=float(data["mu"][i]), rule="initial", info=None)
                        for idx, i in enumerate(data["initial"][s][:20])
                    ]
                    prev = None
                    while len(rows) < 50:
                        pick, info = propose_surrogate(data, cfg, rows, m_name, s, prev)
                        if info.get("anchors") is not None:
                            prev = info["anchors"]
                        rows.append(dict(step=len(rows) + 1, design_id=int(pick),
                                         mass=float(data["mass"][pick]), mu=float(data["mu"][pick]),
                                         rule=info.get("rule"), info=info))
                    sub_ids = [r["design_id"] for r in rows]
                    Y_sub = np.column_stack([data["mass"][sub_ids], -data["mu"][sub_ids]])
                    obs_k = {obj_key((data["mass"][i], -data["mu"][i])) for i in sub_ids}
                    vals["hv"].append(
                        100.0 * hypervolume_2d((Y_sub - data["lower"]) / data["span"], cfg["hv_reference"]) / data["hv_ref"]
                    )
                    vals["knee_0.1"].append(100.0 * len(data["regions"][0.1] & obs_k) / len(data["regions"][0.1]))
                    vals["knee_0.2"].append(100.0 * len(data["regions"][0.2] & obs_k) / len(data["regions"][0.2]))
                    vals["interior"].append(len(interior_set & obs_k))

        entry = {}
        for mt in ("knee_0.1", "knee_0.2", "hv", "interior"):
            arr = np.array(vals[mt], dtype=float)
            d = arr - np.array(chvei_50[mt], dtype=float)
            bm = gen_b.choice(d, (10000, len(d))).mean(axis=1)
            entry[mt] = dict(
                mean=float(arr.mean()),
                diff_vs_chvei=float(d.mean()),
                ci95=[float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))],
                wins=int((d > 0).sum()),
                ties=int((d == 0).sum()),
                losses=int((d < 0).sum()),
            )
        out[f"phi_{phi:.2f}"] = entry
    return out


def build_reported_vs_recalculated(recalc, coh):
    """Construye una lista exhaustiva de todas las cifras del informe original frente a su recálculo."""
    t_pool = recalc["scopes"]["todos"]["table"]
    m_pool = recalc["scopes"]["todos"]["nsga2_evals_to_match_analysis"]
    rows = []

    def add(section, item, reported, exact_val, report_decimals, note=""):
        rounded_exact = round(float(exact_val), report_decimals) if exact_val is not None else None
        diff_vs_reported = (float(exact_val) - float(reported)) if (exact_val is not None and isinstance(reported, (int, float))) else None
        rounding_diff = (rounded_exact - float(reported)) if (rounded_exact is not None and isinstance(reported, (int, float))) else None
        rows.append(dict(
            section=section,
            item=item,
            reported=reported,
            recalculated_exact=exact_val,
            recalculated_rounded=rounded_exact,
            exact_minus_reported=diff_vs_reported,
            rounded_minus_reported=rounding_diff,
            note=note,
        ))

    # Tabla 1: Medias 120 pares
    t1_specs = [
        ("random@50", 10.4, 8.7, 87.65, 2.6),
        ("NSGA2@50", 10.1, 10.2, 85.88, 3.0),
        ("CHVEI@50", 12.5, 16.9, 92.82, 6.2),
        ("anchor_CHVEI_f10@50", 20.7, 21.9, 90.19, 6.1),
        ("NSGA2@125", 37.5, 35.9, 93.16, 9.9),
    ]
    for label, rk1, rk2, rhv, rint in t1_specs:
        add("Tabla 1 (Medias)", f"{label} knee_0.1 (%)", rk1, t_pool[label]["knee_0.1"]["mean"], 1)
        add("Tabla 1 (Medias)", f"{label} knee_0.2 (%)", rk2, t_pool[label]["knee_0.2"]["mean"], 1)
        add("Tabla 1 (Medias)", f"{label} hv (%)", rhv, t_pool[label]["hv"]["mean"], 2)
        add("Tabla 1 (Medias)", f"{label} interior (#)", rint, t_pool[label]["interior"]["mean"], 1)

    # Tabla 2: Diferencias pareadas
    t2_specs = [
        ("CHVEI@50", "knee_0.1", 8.2, 3.8, 12.7, "45/59/16", 1),
        ("CHVEI@50", "knee_0.2", 5.0, 1.7, 8.2, "50/47/23", 1),
        ("CHVEI@50", "hv", -2.6, -3.2, -2.1, "26/0/94", 1),
        ("CHVEI@50", "interior", -0.1, -0.5, 0.4, "48/19/53", 1),
        ("NSGA2@50", "knee_0.1", 10.6, 6.2, 15.0, "46/59/15", 1),
        ("NSGA2@50", "knee_0.2", 11.7, 8.4, 15.1, "66/37/17", 1),
        ("NSGA2@50", "hv", 4.3, 3.6, 5.1, "104/0/16", 1),
        ("NSGA2@50", "interior", 3.1, 2.6, 3.7, "99/9/12", 1),
        ("NSGA2@125", "knee_0.1", -16.8, -22.3, -11.3, "16/33/71", 1),
        ("NSGA2@125", "knee_0.2", -14.0, -18.2, -9.6, "22/14/84", 1),
        ("NSGA2@125", "hv", -3.0, -3.7, -2.3, "26/0/94", 1),
        ("NSGA2@125", "interior", -3.7, -4.4, -3.1, "11/12/97", 1),
    ]
    for comp, mt, rmean, rlo, rhi, rgep, dec in t2_specs:
        pf = t_pool[comp][mt]["paired_focus_minus"]
        gep_calc = f"{pf['wins']}/{pf['ties']}/{pf['losses']}"
        add("Tabla 2 (Pareadas)", f"vs {comp} {mt} media", rmean, pf["mean"], dec, f"G/E/P calc={gep_calc} vs rep={rgep}")
        add("Tabla 2 (Pareadas)", f"vs {comp} {mt} IC95_inf", rlo, pf["ci95_exact_seed"][0], dec)
        add("Tabla 2 (Pareadas)", f"vs {comp} {mt} IC95_sup", rhi, pf["ci95_exact_seed"][1], dec)

    # Tabla 3: Por pórtico
    t3_specs = [
        ("A", 5.0, 17.5, 12.5, 5.8, 19.2, -2.3),
        ("B", 22.5, 25.8, 3.3, -8.3, 13.4, -1.8),
        ("C", 13.3, 26.0, 12.7, 4.7, 20.7, -3.1),
        ("D", 9.2, 13.3, 4.2, -3.3, 13.3, -3.3),
    ]
    for f, rch, rhyb, rdif, rlo, rhi, rdhv in t3_specs:
        tf = recalc["scopes"][f]["table"]
        pf_k = tf["CHVEI@50"]["knee_0.1"]["paired_focus_minus"]
        pf_hv = tf["CHVEI@50"]["hv"]["paired_focus_minus"]
        add("Tabla 3 (Por pórtico)", f"Pórtico {f} CHVEI knee_0.1", rch, tf["CHVEI@50"]["knee_0.1"]["mean"], 1)
        add("Tabla 3 (Por pórtico)", f"Pórtico {f} Híbrida knee_0.1", rhyb, tf["anchor_CHVEI_f10@50"]["knee_0.1"]["mean"], 1)
        add("Tabla 3 (Por pórtico)", f"Pórtico {f} Dif knee_0.1", rdif, pf_k["mean"], 1)
        add("Tabla 3 (Por pórtico)", f"Pórtico {f} IC95_inf knee_0.1", rlo, pf_k["ci95_exact_seed"][0], 1)
        add("Tabla 3 (Por pórtico)", f"Pórtico {f} IC95_sup knee_0.1", rhi, pf_k["ci95_exact_seed"][1], 1)
        add("Tabla 3 (Por pórtico)", f"Pórtico {f} Delta HV (pp)", rdhv, pf_hv["mean"], 1)

    # Tabla 4: Evaluaciones NSGA-II para igualar
    t4_specs = [
        ("knee_0.1", 39, 55, 67.0),
        ("knee_0.2", 60, 82, 70.5),
        ("hv", 94, 120, 77.5),
        ("interior", 106, 117, 75.5),
    ]
    for mt, r_reach, r_tot, r_med in t4_specs:
        mv = m_pool[mt]
        add("Tabla 4 (Igualación NSGA-II)", f"{mt} alcanzados", r_reach, mv["v2_author_posthoc_reported"]["reached"], 0)
        add("Tabla 4 (Igualación NSGA-II)", f"{mt} pares informativos", r_tot, mv["v2_author_posthoc_reported"]["informative_pairs"], 0)
        add(
            "Tabla 4 (Igualación NSGA-II)",
            f"{mt} mediana código original (sólo alcanzados)",
            r_med,
            mv["v2_author_posthoc_reported"]["median_reached_only"],
            1,
            f"SESGADA por censura a la derecha; mediana condicional exacta incluyendo >125 = {mv['v3_conditional_censored_survival']['exact']}, cruce de curva media = {mv['v5_mean_curve_crossing']['first_integer_eval']}",
        )

    # Cifras de verificación y ablación previa en texto
    add("Texto (Verificación B=20)", "HV@20 semilla 1 (A, 2588673155)", 80.31, recalc["hv_at_20_first5_seeds_A"]["2588673155"], 2)
    add("Texto (Verificación B=20)", "HV@20 semilla 2 (A, 374482018)", 84.62, recalc["hv_at_20_first5_seeds_A"]["374482018"], 2)
    add("Texto (Ablación previa)", "HV mix_A (RF) @50", 89.32, coh["prior_ablation_paired_comparison"]["mix_A"]["hv_mean"], 2)
    add("Texto (Ablación previa)", "HV mix_C (RF) @50", 87.71, coh["prior_ablation_paired_comparison"]["mix_C"]["hv_mean"], 2)

    return rows


def generate_diagnostic_figure(recalc, val_mech):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))

    # Panel A: Descomposición aditiva de HV por zona de masa
    ax = axes[0]
    zones = ["Ligera\n[0; 0,25]", "Central\n[0,25; 0,75]", "Pesada / alta μ\n[0,75; 1,10]"]
    diffs_z = val_mech["mechanism_and_hv_loss"]["hv_spatial_decomposition_pct_of_ref"]["hybrid_minus_CHVEI_pp"]
    colors = ["#4c78a8", "#54a24b", "#e45756"]
    bars = ax.bar(zones, diffs_z, color=colors, edgecolor="black", width=0.55)
    ax.axhline(0, color="black", lw=0.9)
    for b, v in zip(bars, diffs_z):
        ax.text(b.get_x() + b.get_width() / 2, v - 0.16 if v < 0 else v + 0.05, f"{v:+.2f} pp",
                ha="center", va="top" if v < 0 else "bottom", fontsize=9, fontweight="bold")
    ax.set_ylim(-2.85, 0.45)
    ax.set_ylabel("Δ Cobertura HV: Híbrida − CHVEI (pp)")
    ax.set_title("(a) Descomposición espacial del costo de −2,62 pp en HV", fontsize=10)
    ax.grid(axis="y", alpha=0.3)

    # Panel B: Sensibilidad a la definición de rodilla (rho = 0,1)
    ax = axes[1]
    defs_order = [
        ("chord_bulge_original", "Cuerda\n(original)"),
        ("utopia_l2", "Utopía L2\n(compromiso)"),
        ("tchebycheff_linf", "Tchebycheff\nL∞"),
        ("nash_product", "Producto\nde Nash"),
        ("branke_emu_interior", "Branke EMU\n(lineal)"),
    ]
    means_k, lo_k, hi_k = [], [], []
    labels_k = []
    for key_d, lbl in defs_order:
        r = val_mech["circularity_alternative_knees"]["sensitivity"][key_d]["rho_0.1"]["hyb_minus_chvei"]
        means_k.append(r["mean"])
        lo_k.append(r["mean"] - r["ci95"][0])
        hi_k.append(r["ci95"][1] - r["mean"])
        labels_k.append(lbl)
    x_pos = np.arange(len(defs_order))
    ax.errorbar(x_pos, means_k, yerr=[lo_k, hi_k], fmt="o", color="#1f77b4", ecolor="#1f77b4",
                elinewidth=1.8, capsize=5, markersize=7)
    ax.axhline(0, color="black", ls="--", lw=0.9)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels_k, fontsize=8.5)
    ax.set_ylabel("Δ Cobertura rodilla ρ=0,1: Híbrida − CHVEI (pp)")
    ax.set_title("(b) Sensibilidad a definición de rodilla verdadera", fontsize=10)
    ax.set_ylim(-1, 16.5)
    ax.grid(alpha=0.3)

    # Panel C: Evaluaciones de NSGA-II para igualar (sesgo por censura vs correcciones)
    ax = axes[2]
    mts = ["knee_0.1", "knee_0.2", "hv", "interior"]
    mt_labels = ["Rodilla\nρ=0,1", "Rodilla\nρ=0,2", "Cobertura\nHV", "Puntos\ninteriores"]
    rep_vals = [recalc["scopes"]["todos"]["nsga2_evals_to_match_analysis"][m]["v2_author_posthoc_reported"]["median_reached_only"] for m in mts]
    cond_cens_vals = [recalc["scopes"]["todos"]["nsga2_evals_to_match_analysis"][m]["v3_conditional_censored_survival"]["exact"] for m in mts]
    curve_vals = [recalc["scopes"]["todos"]["nsga2_evals_to_match_analysis"][m]["v5_mean_curve_crossing"]["first_integer_eval"] for m in mts]

    xp = np.arange(len(mts))
    w = 0.25
    ax.bar(xp - w, rep_vals, width=w, label="Reportada (sólo alcanzados ≤125)", color="#f58518", edgecolor="black")
    ax.bar(xp, cond_cens_vals, width=w, label="Mediana condicional exacta (con >125)", color="#4c78a8", edgecolor="black")
    ax.bar(xp + w, curve_vals, width=w, label="Cruce de curva media (120 pares)", color="#54a24b", edgecolor="black")
    ax.axhline(50, color="black", ls=":", lw=1.0, label="Presupuesto B=50")
    ax.set_xticks(xp)
    ax.set_xticklabels(mt_labels, fontsize=8.5)
    ax.set_ylabel("Evaluaciones de NSGA-II")
    ax.set_ylim(0, 105)
    ax.set_title("(c) Evaluaciones de NSGA-II para igualar B=50", fontsize=10)
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out_fig = FIG_DIR / "diagnostico_revision.png"
    fig.savefig(out_fig, dpi=160)
    plt.close(fig)
    return str(out_fig.relative_to(TESIS_ROOT)).replace("\\", "/")


def main():
    cfg = json.loads((ENSAYOS / "config/planar_oracle_suite_20261125.json").read_text("utf-8"))
    repro = json.loads((REV_DIR / "reproducibilidad_check.json").read_text("utf-8"))
    recalc = json.loads((REV_DIR / "recalculo_independiente.json").read_text("utf-8"))
    audit = json.loads((REV_DIR / "auditoria_protocolo_equidad.json").read_text("utf-8"))
    val_mech = json.loads((REV_DIR / "validez_mecanismo_coherencia.json").read_text("utf-8"))

    print("1. Running phi sensitivity (0.00, 0.05, 0.10, 0.20)...")
    phi_sens = run_phi_sensitivity(cfg)
    for k, v in phi_sens.items():
        print(f"  {k}: knee0.1={v['knee_0.1']['mean']:.2f} (diff {v['knee_0.1']['diff_vs_chvei']:+.2f}), "
              f"knee0.2={v['knee_0.2']['mean']:.2f} (diff {v['knee_0.2']['diff_vs_chvei']:+.2f}), "
              f"HV={v['hv']['mean']:.2f} (diff {v['hv']['diff_vs_chvei']:+.2f})")

    print("2. Building reported_vs_recalculated table...")
    rep_vs_rec = build_reported_vs_recalculated(recalc, val_mech["coherence_prior_evidence"])
    rounding_mismatches = [r for r in rep_vs_rec if r["rounded_minus_reported"] is not None and abs(r["rounded_minus_reported"]) > 1e-9]
    print(f"Total checked figures: {len(rep_vs_rec)}, rounding mismatches: {len(rounding_mismatches)}")
    for rm in rounding_mismatches:
        print("  Rounding note:", rm)

    # Extraer medianas condicionales censuradas por pórtico para NSGA-II
    nsga2_by_frame_censored = {
        f: {
            mt: dict(
                reported_reached=recalc["scopes"][f]["nsga2_evals_to_match_analysis"][mt]["v2_author_posthoc_reported"]["reached"],
                informative_pairs=recalc["scopes"][f]["nsga2_evals_to_match_analysis"][mt]["v2_author_posthoc_reported"]["informative_pairs"],
                reported_median_uncensored=recalc["scopes"][f]["nsga2_evals_to_match_analysis"][mt]["v2_author_posthoc_reported"]["median_reached_only"],
                conditional_survival_median=recalc["scopes"][f]["nsga2_evals_to_match_analysis"][mt]["v3_conditional_censored_survival"],
                unconditional_from_20=recalc["scopes"][f]["nsga2_evals_to_match_analysis"][mt]["v4_unconditional_from_20_censored"],
                mean_curve_crossing=recalc["scopes"][f]["nsga2_evals_to_match_analysis"][mt]["v5_mean_curve_crossing"],
            )
            for mt in ("knee_0.1", "knee_0.2", "hv", "interior")
        }
        for f in ("todos", "A", "B", "C", "D")
    }
    print("NSGA-II by frame survival medians (knee_0.1 & hv):")
    for f in ("todos", "A", "B", "C", "D"):
        print(f"  {f}: knee_0.1 rep={nsga2_by_frame_censored[f]['knee_0.1']['reported_median_uncensored']} vs surv={nsga2_by_frame_censored[f]['knee_0.1']['conditional_survival_median']['status']} ({nsga2_by_frame_censored[f]['knee_0.1']['conditional_survival_median']['exact']}), "
              f"hv rep={nsga2_by_frame_censored[f]['hv']['reported_median_uncensored']} vs surv={nsga2_by_frame_censored[f]['hv']['conditional_survival_median']['status']} ({nsga2_by_frame_censored[f]['hv']['conditional_survival_median']['exact']})")

    print("3. Generating diagnostic figure...")
    fig_rel = generate_diagnostic_figure(recalc, val_mech)
    print("Saved figure:", fig_rel)

    verificacion = dict(
        campaign_reviewed="planar_oracle_suite_20261125",
        review_date="2026-11-25",
        unit_tests=dict(
            command=".venv/Scripts/python.exe -X utf8 -m unittest -v tests.test_planar_oracle_suite tests.test_mix_c_anchor tests.test_loka_suite",
            tests_run=16,
            passed=16,
            failed=0,
        ),
        reproducibility={k: v for k, v in repro.items() if k != "input_sha256"},
        reported_vs_recalculated=rep_vs_rec,
        oracle_and_true_front_verification=recalc["oracle_and_reference_checks"],
        recalculated_pooled_and_by_frame=recalc["scopes"],
        nsga2_evals_to_match_corrected_summary=nsga2_by_frame_censored,
        protocol_and_competitor_audit=audit,
        validity_mechanism_and_coherence=val_mech,
        phi_floor_sensitivity_2d=phi_sens,
        diagnostic_figure=fig_rel,
        input_files_sha256=repro["input_sha256"],
    )
    out_verif = REV_DIR / "verificacion.json"
    out_verif.write_text(json.dumps(verificacion, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_verif} ({out_verif.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
