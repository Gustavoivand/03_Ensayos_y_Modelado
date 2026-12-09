"""Recálculo 100% independiente de métricas, frentes verdaderos, rodillas, IC95 y evaluaciones de igualación.

No importa ningún módulo de `src` ni de `tests`. Usa exclusivamente la biblioteca estándar y NumPy.
"""
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np

TESIS_ROOT = Path(__file__).resolve().parents[3]
ENSAYOS = TESIS_ROOT / "03_Ensayos_y_Modelado"
SUITE_DIR = ENSAYOS / "data/results/planar_oracle_suite_20261125"
OUT_PATH = TESIS_ROOT / "docs-local/revision-oraculo-2d/recalculo_independiente.json"


def pareto_nondominated_mask_2d(pts: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    """Máscara booleana exacta O(N^2) de puntos no dominados en minimización 2D (sin duplicados)."""
    n = pts.shape[0]
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        for j in range(n):
            if i == j:
                continue
            # j domina estrictamente a i
            if (pts[j, 0] <= pts[i, 0] + tol and pts[j, 1] <= pts[i, 1] + tol) and (
                pts[j, 0] < pts[i, 0] - tol or pts[j, 1] < pts[i, 1] - tol
            ):
                keep[i] = False
                break
            # empate exacto: conservar el primer índice
            if abs(pts[j, 0] - pts[i, 0]) <= tol and abs(pts[j, 1] - pts[i, 1]) <= tol and j < i:
                keep[i] = False
                break
    return keep


def hv_2d_independent(pts: np.ndarray, ref: tuple[float, float]) -> float:
    """Hipervolumen 2D exacto independiente para minimización."""
    if len(pts) == 0:
        return 0.0
    r0, r1 = float(ref[0]), float(ref[1])
    dom = pts[(pts[:, 0] <= r0) & (pts[:, 1] <= r1)]
    if len(dom) == 0:
        return 0.0
    nd = dom[pareto_nondominated_mask_2d(dom)]
    nd = nd[np.argsort(nd[:, 0])]
    area = 0.0
    prev_y = r1
    for x, y in nd:
        if y < prev_y:
            area += (r0 - float(x)) * (prev_y - float(y))
            prev_y = float(y)
    return float(area)


def knee_chord_independent(zf: np.ndarray) -> int:
    """Índice de la rodilla en frente ordenado por f1 creciente y normalizado en [0,1]^2."""
    q = len(zf)
    if q <= 2:
        return 0
    a, b = zf[0], zf[-1]
    chord = b - a
    norm_c = float(np.linalg.norm(chord))
    # Normal unitaria apuntando hacia el origen ideal (0, 0)
    normal = np.array([chord[1], -chord[0]], dtype=float) / norm_c
    if float(np.dot(normal, -a)) < 0:
        normal = -normal
    bulges = [float(np.dot(zf[i] - a, normal)) for i in range(1, q - 1)]
    if max(bulges) > 1e-9:
        return 1 + int(np.argmax(bulges))
    # Fallback distancia perpendicular al segmento
    dists = []
    for i in range(1, q - 1):
        t = float(np.clip(np.dot(zf[i] - a, chord) / (norm_c ** 2), 0.0, 1.0))
        dists.append(float(np.linalg.norm(zf[i] - (a + t * chord))))
    return 1 + int(np.argmax(dists))


def censored_median(values_with_none: list[int | None]) -> dict:
    """Mediana exacta de supervivencia (tratando None como > 125, es decir +inf)."""
    n = len(values_with_none)
    if n == 0:
        return dict(exact=None, lower_bound=None, censored=True, status="empty")
    vals = [float(v) if v is not None else float("inf") for v in values_with_none]
    vals.sort()
    if n % 2 == 1:
        m = vals[n // 2]
        if np.isfinite(m):
            return dict(exact=float(m), lower_bound=float(m), censored=False, status="exact")
        return dict(exact=None, lower_bound=125.0, censored=True, status=">125")
    else:
        lo, hi = vals[n // 2 - 1], vals[n // 2]
        if np.isfinite(lo) and np.isfinite(hi):
            return dict(exact=0.5 * (lo + hi), lower_bound=0.5 * (lo + hi), censored=False, status="exact")
        elif np.isfinite(lo) and not np.isfinite(hi):
            # El valor central cae entre `lo` (<=125) y `>=126`
            return dict(exact=None, lower_bound=0.5 * (lo + 126.0), censored=True, status=f">={0.5*(lo+126.0):.1f}")
        else:
            return dict(exact=None, lower_bound=125.0, censored=True, status=">125")


def obj_key(m: float, neg_mu: float) -> tuple[float, float]:
    return (round(float(m), 10), round(float(neg_mu), 10))


def main():
    cfg = json.loads((ENSAYOS / "config/planar_oracle_suite_20261125.json").read_text(encoding="utf-8"))
    src = json.loads((ENSAYOS / cfg["source_config"]).read_text(encoding="utf-8"))
    frames = cfg["frames"]
    seeds = [int(s) for s in src["seeds"]]
    methods = cfg["methods"]
    hv_ref_pt = tuple(cfg["hv_reference"])

    oracle_checks = {}
    frame_truth = {}

    for f in frames:
        f_cfg = src["buildings"][f]
        opts = [len(f_cfg[role]) for _ in f_cfg["heights_m"] for role in ("column_sections_m", "beam_sections_m")]
        cat = np.array(list(itertools.product(*(range(n) for n in opts))), dtype=int)

        oracle_path = ENSAYOS / cfg["oracle_dir"] / f"{f}.json"
        oracle_raw = json.loads(oracle_path.read_text(encoding="utf-8"))
        responses = oracle_raw["responses"]
        assert len(responses) == 625 == len(cat)
        assert all(r["valid"] for r in responses)

        masses = np.array([float(r["mass"]) for r in responses])
        mus = np.array([float(r["mu"]) for r in responses])
        Y_all = np.column_stack([masses, -mus])

        # Verificar unicidad de objetivos en catálogo y en frente
        all_keys = [obj_key(m, nm) for m, nm in Y_all]
        n_unique_obj_catalog = len(set(all_keys))

        lower = Y_all.min(axis=0)
        span = Y_all.max(axis=0) - lower
        nd_mask = pareto_nondominated_mask_2d(Y_all)
        nd_ids = np.flatnonzero(nd_mask)
        F = Y_all[nd_ids]
        order = np.argsort(F[:, 0])
        F = F[order]
        nd_ids = nd_ids[order]

        # Comprobar si algún diseño fuera de nd_ids comparte obj_key con F
        front_key_set = {obj_key(pt[0], pt[1]) for pt in F}
        ids_matching_front_keys = [i for i, k in enumerate(all_keys) if k in front_key_set]

        hv_ref_calc = hv_2d_independent((F - lower) / span, hv_ref_pt)
        Zf = (F - F.min(axis=0)) / (F.max(axis=0) - F.min(axis=0))
        k_idx = knee_chord_independent(Zf)
        dists = np.linalg.norm(Zf - Zf[k_idx], axis=1)
        reg_01_idx = np.flatnonzero(dists <= 0.1)
        reg_02_idx = np.flatnonzero(dists <= 0.2)

        ref_file = json.loads((ENSAYOS / cfg["reference_dir"] / f"reference_{f}.json").read_text(encoding="utf-8"))
        F_ref = np.asarray(ref_file["front"], dtype=float)
        F_ref = F_ref[np.argsort(F_ref[:, 0])]

        oracle_file_sha = hashlib.sha256(oracle_path.read_bytes()).hexdigest()
        oracle_canon_sha = hashlib.sha256(
            json.dumps(oracle_raw, sort_keys=True, allow_nan=False).encode("utf-8")
        ).hexdigest()

        oracle_checks[f] = dict(
            n_catalog=len(responses),
            n_unique_obj_catalog=n_unique_obj_catalog,
            n_front=len(F),
            n_interior=len(F) - 2,
            front_mass_span_normalized=float((F[-1, 0] - F[0, 0]) / span[0]),
            catalog_mass_range=[float(masses.min()), float(masses.max())],
            catalog_mu_range=[float(mus.min()), float(mus.max())],
            lower_max_diff=float(np.max(np.abs(lower - np.asarray(ref_file["lower"])))),
            span_max_diff=float(np.max(np.abs(span - np.asarray(ref_file["span"])))),
            hv_ref_calc=hv_ref_calc,
            hv_ref_saved=float(ref_file["hv_reference"]),
            hv_ref_abs_diff=abs(hv_ref_calc - float(ref_file["hv_reference"])),
            front_max_diff=float(np.max(np.abs(F - F_ref))),
            n_designs_matching_front_keys=len(ids_matching_front_keys),
            duplicate_designs_on_front=len(ids_matching_front_keys) - len(F),
            knee_index=int(k_idx),
            knee_raw=[float(F[k_idx, 0]), float(F[k_idx, 1])],
            knee_norm=[float(Zf[k_idx, 0]), float(Zf[k_idx, 1])],
            n_region_01=int(len(reg_01_idx)),
            n_region_02=int(len(reg_02_idx)),
            region_01_indices=reg_01_idx.tolist(),
            region_02_indices=reg_02_idx.tolist(),
            oracle_sha256_in_ref=ref_file["oracle_sha256"],
            oracle_file_sha256=oracle_file_sha,
            oracle_canonical_json_sha256=oracle_canon_sha,
            sha_matches_canonical=(ref_file["oracle_sha256"] == oracle_canon_sha),
        )

        frame_truth[f] = dict(
            masses=masses,
            mus=mus,
            lower=lower,
            span=span,
            hv_ref=hv_ref_calc,
            front_keys=front_key_set,
            extremes={obj_key(F[0, 0], F[0, 1]), obj_key(F[-1, 0], F[-1, 1])},
            reg_01={obj_key(F[i, 0], F[i, 1]) for i in reg_01_idx},
            reg_02={obj_key(F[i, 0], F[i, 1]) for i in reg_02_idx},
            knee_raw=[float(F[k_idx, 0]), float(F[k_idx, 1])],
        )

    # Recalcular las 480 trayectorias desde los design_id y el oráculo
    recalc_curves = {}
    max_diffs_by_metric = dict(hv=0.0, knee_01=0.0, knee_02=0.0, interior=0.0)
    b20_consistency_errors = 0

    for f in frames:
        tr = frame_truth[f]
        interior_set = tr["front_keys"] - tr["extremes"]
        for s in seeds:
            b20_ref = None
            for m in methods:
                p = SUITE_DIR / f / str(s) / f"{m}.json"
                saved = json.loads(p.read_text(encoding="utf-8"))
                ids = [int(r["design_id"]) for r in saved["rows"]]
                assert len(ids) == len(set(ids)), f"Duplicate design_id in {f}/{s}/{m}"
                assert len(ids) == cfg["budget"][m], f"Wrong budget in {f}/{s}/{m}"
                assert ids[:20] == src["initial"][f][str(s)][:20], f"Wrong initial designs in {f}/{s}/{m}"

                hv_c, k01_c, k02_c, int_c = [], [], [], []
                obs_keys = set()
                pts_list = []
                for did in ids:
                    mass_val = float(tr["masses"][did])
                    mu_val = float(tr["mus"][did])
                    pts_list.append((mass_val, -mu_val))
                    obs_keys.add(obj_key(mass_val, -mu_val))
                    Y_norm = (np.array(pts_list, dtype=float) - tr["lower"]) / tr["span"]
                    hv_val = 100.0 * hv_2d_independent(Y_norm, hv_ref_pt) / tr["hv_ref"]
                    hv_c.append(hv_val)
                    k01_c.append(100.0 * len(tr["reg_01"] & obs_keys) / len(tr["reg_01"]))
                    k02_c.append(100.0 * len(tr["reg_02"] & obs_keys) / len(tr["reg_02"]))
                    int_c.append(len(interior_set & obs_keys))

                max_diffs_by_metric["hv"] = max(
                    max_diffs_by_metric["hv"], float(np.max(np.abs(np.array(hv_c) - np.array(saved["curves"]["hv"]))))
                )
                max_diffs_by_metric["knee_01"] = max(
                    max_diffs_by_metric["knee_01"],
                    float(np.max(np.abs(np.array(k01_c) - np.array(saved["curves"]["knee_0.1"])))),
                )
                max_diffs_by_metric["knee_02"] = max(
                    max_diffs_by_metric["knee_02"],
                    float(np.max(np.abs(np.array(k02_c) - np.array(saved["curves"]["knee_0.2"])))),
                )
                max_diffs_by_metric["interior"] = max(
                    max_diffs_by_metric["interior"],
                    float(np.max(np.abs(np.array(int_c) - np.array(saved["curves"]["interior"])))),
                )

                cur = {"hv": hv_c, "knee_0.1": k01_c, "knee_0.2": k02_c, "interior": int_c}
                recalc_curves[(f, s, m)] = cur
                snap20 = (round(hv_c[19], 12), round(k01_c[19], 12), round(k02_c[19], 12), int_c[19])
                if b20_ref is None:
                    b20_ref = snap20
                elif snap20 != b20_ref:
                    b20_consistency_errors += 1

    # Reproducir tabla de B=20, B=50, B=125 y comparar con summary.json
    saved_summary = json.loads((SUITE_DIR / "summary.json").read_text(encoding="utf-8"))
    metrics = ["knee_0.1", "knee_0.2", "hv", "interior"]
    pairs = [(f, s) for f in frames for s in seeds]
    variants = [(m, 20) for m in methods] + [(m, 50) for m in methods] + [("NSGA2", 125)]

    gen_exact = np.random.default_rng(20261125)
    gen_indep = np.random.default_rng(987654321)

    def boot_ci(diff, g, reps=10000):
        arr = np.asarray(diff, dtype=float)
        m = g.choice(arr, (reps, len(arr))).mean(axis=1)
        return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]

    # Primero replicar el orden exacto de llamadas al generador en analyze() para comprobar tolerancia 0
    variants_analyze_order = [(m, 50) for m in methods] + [("NSGA2", 125)]
    summary_comparison_max_diff = 0.0
    recalc_tables = {}

    for scope, scope_pairs in [("todos", pairs)] + [(f, [p for p in pairs if p[0] == f]) for f in frames]:
        saved_scope = saved_summary["pooled"] if scope == "todos" else saved_summary["by_frame"][scope]
        tbl = {}
        # Medias en B=20 (comunes a los 4 métodos)
        b20_means = {
            mt: float(np.mean([recalc_curves[(f, s, "CHVEI")][mt][19] for f, s in scope_pairs]))
            for mt in metrics
        }
        for m, b in variants_analyze_order:
            label = f"{m}@{b}"
            row = {}
            for mt in metrics:
                vals = np.array([recalc_curves[(f, s, m)][mt][b - 1] for f, s in scope_pairs], dtype=float)
                mean_v = float(vals.mean())
                sd_v = float(vals.std(ddof=1))
                saved_mean = saved_scope["table"][label][mt]["mean"]
                summary_comparison_max_diff = max(summary_comparison_max_diff, abs(mean_v - saved_mean))
                entry = dict(mean=mean_v, sd=sd_v, median=float(np.median(vals)))
                if not (m == "anchor_CHVEI_f10" and b == 50):
                    focus_vals = np.array(
                        [recalc_curves[(f, s, "anchor_CHVEI_f10")][mt][49] for f, s in scope_pairs], dtype=float
                    )
                    d = focus_vals - vals
                    ci_exact = boot_ci(d, gen_exact, reps=10000)
                    ci_indep_50k = boot_ci(d, gen_indep, reps=50000)
                    p_saved = saved_scope["table"][label][mt]["paired_focus_minus"]
                    summary_comparison_max_diff = max(
                        summary_comparison_max_diff,
                        abs(float(d.mean()) - p_saved["mean"]),
                        abs(ci_exact[0] - p_saved["ci95"][0]),
                        abs(ci_exact[1] - p_saved["ci95"][1]),
                        abs(int((d > 0).sum()) - p_saved["wins"]),
                        abs(int((d == 0).sum()) - p_saved["ties"]),
                        abs(int((d < 0).sum()) - p_saved["losses"]),
                    )
                    entry["paired_focus_minus"] = dict(
                        mean=float(d.mean()),
                        sd=float(d.std(ddof=1)),
                        median=float(np.median(d)),
                        ci95_exact_seed=ci_exact,
                        ci95_indep_50k=ci_indep_50k,
                        wins=int((d > 0).sum()),
                        ties=int((d == 0).sum()),
                        losses=int((d < 0).sum()),
                    )
                row[mt] = entry
            tbl[label] = row

        # Evaluaciones para igualar NSGA-II bajo 5 variantes de definición
        match_variants = {}
        for mt in metrics:
            # 1) Original pre-corrección (desde t=1, los 120 pares, mediana sólo sobre alcanzados)
            orig_need = []
            # 2) Corrección actual del autor (condicionado a target > val(20), desde t=20, mediana sólo alcanzados)
            cond_need = []
            # 3) Incondicional desde t=20 (los 120 pares; si target <= val(20), ya iguala en eval 20)
            uncond_from_20 = []
            # 4) Pares donde anchor_CHVEI_f10@50 > NSGA2@50 (los casos donde NSGA2@50 estaba por debajo)
            strict_behind_50 = []

            n_zero_gain = 0
            for f, s in scope_pairs:
                target = recalc_curves[(f, s, "anchor_CHVEI_f10")][mt][49]
                init_val = recalc_curves[(f, s, "anchor_CHVEI_f10")][mt][19]
                nsga_c = recalc_curves[(f, s, "NSGA2")][mt]

                orig_t = next((t + 1 for t in range(0, len(nsga_c)) if nsga_c[t] >= target - 1e-12), None)
                orig_need.append(orig_t)

                uncond_t = next((t + 1 for t in range(19, len(nsga_c)) if nsga_c[t] >= target - 1e-12), None)
                uncond_from_20.append(uncond_t)

                if target <= init_val + 1e-12:
                    n_zero_gain += 1
                else:
                    cond_need.append(uncond_t)

                if target > nsga_c[49] + 1e-12:
                    strict_behind_50.append(uncond_t)

            orig_reached = [x for x in orig_need if x is not None]
            cond_reached = [x for x in cond_need if x is not None]
            uncond_reached = [x for x in uncond_from_20 if x is not None]

            # 5) Presupuesto B donde la curva media de NSGA-II iguala la media de anchor_CHVEI_f10@50
            focus_mean_50 = tbl["anchor_CHVEI_f10@50"][mt]["mean"]
            nsga_mean_curve = np.mean(
                np.array([recalc_curves[(f, s, "NSGA2")][mt] for f, s in scope_pairs], dtype=float), axis=0
            )
            mean_curve_match_b = next(
                (t + 1 for t in range(19, len(nsga_mean_curve)) if nsga_mean_curve[t] >= focus_mean_50 - 1e-12),
                None,
            )
            # Interpolación lineal fraccionaria en la curva media
            mean_curve_interp_b = None
            if mean_curve_match_b is not None and mean_curve_match_b > 20:
                y0 = float(nsga_mean_curve[mean_curve_match_b - 2])
                y1 = float(nsga_mean_curve[mean_curve_match_b - 1])
                if y1 > y0:
                    mean_curve_interp_b = float((mean_curve_match_b - 1) + (focus_mean_50 - y0) / (y1 - y0))

            m_saved = saved_scope["nsga2_evals_to_match"][mt]
            summary_comparison_max_diff = max(
                summary_comparison_max_diff,
                abs(len(cond_need) - m_saved["informative_pairs"]),
                abs(len(cond_reached) - m_saved["reached"]),
                abs((float(np.median(cond_reached)) if cond_reached else 0.0) - (m_saved["median_evals"] or 0.0)),
            )

            match_variants[mt] = dict(
                n_pairs_total=len(scope_pairs),
                n_zero_post_initial_gain=n_zero_gain,
                v1_original_prefix_log=dict(
                    reached=len(orig_reached),
                    total=len(orig_need),
                    median_reached_only=float(np.median(orig_reached)) if orig_reached else None,
                ),
                v2_author_posthoc_reported=dict(
                    informative_pairs=len(cond_need),
                    reached=len(cond_reached),
                    unreached_gt125=len(cond_need) - len(cond_reached),
                    median_reached_only=float(np.median(cond_reached)) if cond_reached else None,
                ),
                v3_conditional_censored_survival=censored_median(cond_need),
                v4_unconditional_from_20_censored=dict(
                    reached=len(uncond_reached),
                    total=len(uncond_from_20),
                    **censored_median(uncond_from_20),
                ),
                v5_mean_curve_crossing=dict(
                    first_integer_eval=mean_curve_match_b,
                    linear_interpolated_eval=mean_curve_interp_b,
                ),
            )

        recalc_tables[scope] = dict(
            b20_shared_means=b20_means,
            table=tbl,
            nsga2_evals_to_match_analysis=match_variants,
        )

    # Verificar las dos cifras puntuales a B=20 citadas en el informe ("80,31 % y 84,62 %")
    hv_at_20_first_seeds_A = {
        str(s): float(recalc_curves[("A", s, "CHVEI")]["hv"][19]) for s in seeds[:5]
    }
    hv_at_20_by_frame_seed0 = {
        f: float(recalc_curves[(f, seeds[0], "CHVEI")]["hv"][19]) for f in frames
    }

    res = dict(
        oracle_and_reference_checks=oracle_checks,
        trajectory_curve_max_abs_diffs=max_diffs_by_metric,
        b20_cross_method_inconsistencies=b20_consistency_errors,
        summary_json_max_abs_diff=summary_comparison_max_diff,
        hv_at_20_first5_seeds_A=hv_at_20_first_seeds_A,
        hv_at_20_seed0_by_frame=hv_at_20_by_frame_seed0,
        scopes=recalc_tables,
    )
    OUT_PATH.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Max trajectory curve diffs:", max_diffs_by_metric)
    print("Max summary.json diff:", summary_comparison_max_diff)
    print("B=20 cross-method errors:", b20_consistency_errors)
    print("HV@20 first 5 seeds in A:", hv_at_20_first_seeds_A)
    print("HV@20 seed 0 across frames:", hv_at_20_by_frame_seed0)
    print("\n--- Oracle & True Knee Regions ---")
    for f, oc in oracle_checks.items():
        print(f"Frame {f}: n_front={oc['n_front']}, n_int={oc['n_interior']}, "
              f"reg0.1={oc['n_region_01']}, reg0.2={oc['n_region_02']}, "
              f"front_mass_span={oc['front_mass_span_normalized']:.4f}, "
              f"hv_ref_diff={oc['hv_ref_abs_diff']:.2e}, dup_on_front={oc['duplicate_designs_on_front']}")
    print("\n--- Pooled NSGA-II Evals to Match Analysis ---")
    for mt, mv in recalc_tables["todos"]["nsga2_evals_to_match_analysis"].items():
        print(f"{mt}: author_reported={mv['v2_author_posthoc_reported']} | "
              f"cond_censored={mv['v3_conditional_censored_survival']} | "
              f"uncond_from20={mv['v4_unconditional_from_20_censored']} | "
              f"mean_curve={mv['v5_mean_curve_crossing']}")


if __name__ == "__main__":
    main()
