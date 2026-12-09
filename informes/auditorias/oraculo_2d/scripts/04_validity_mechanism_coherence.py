"""Análisis de validez de la métrica (circularidad, discreción/empates, agrupamiento),
mecanismo interno de `anchor_CHVEI_f10` y coherencia con la evidencia previa (ablación 2D y BNH/SRN).
"""
import csv
import json
import math
from pathlib import Path
import numpy as np

TESIS_ROOT = Path(__file__).resolve().parents[3]
ENSAYOS = TESIS_ROOT / "03_Ensayos_y_Modelado"

import sys
sys.path.insert(0, str(ENSAYOS))

from src.experiments.geometry_ablation import anchor_window_floor, front_indices, rng, select_mix_c_anchor
from src.optimization.geometry import lower_convex_hull_indices
from src.optimization.metrics import hypervolume_2d
from tests.orejon_chvei import chvei, gp_predict
from tests.run_planar_oracle_suite import load_frame, key as obj_key

SUITE_DIR = ENSAYOS / "data/results/planar_oracle_suite_20261125"
OUT_PATH = TESIS_ROOT / "docs-local/revision-oraculo-2d/validez_mecanismo_coherencia.json"


# ---------------------------------------------------------------------------
# Pruebas no paramétricas exactas y por permutación (sin SciPy)
# ---------------------------------------------------------------------------
def exact_binomial_sign_test_two_sided(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    # Suma exacta en escala log2 para evitar subdesbordamiento
    tail = 0.0
    for i in range(k + 1):
        tail += math.comb(n, i) * (0.5 ** n)
    return float(min(1.0, 2.0 * tail))


def wilcoxon_signed_rank(diffs: np.ndarray) -> dict:
    """Wilcoxon de rangos con signo (descartando ceros y variante de Pratt conservando ceros)."""
    d = np.asarray(diffs, dtype=float)
    nz = d[np.abs(d) > 1e-12]
    n = len(nz)
    if n == 0:
        return dict(n_nonzero=0, w_plus=0.0, w_minus=0.0, z_normal=0.0, p_normal_two_sided=1.0)
    abs_d = np.abs(nz)
    # Asignar rangos medios con empates
    order = np.argsort(abs_d)
    ranks = np.empty(n, dtype=float)
    tie_groups = []
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(abs_d[order[j]] - abs_d[order[i]]) <= 1e-12:
            j += 1
        avg_r = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg_r
        if j - i > 1:
            tie_groups.append(j - i)
        i = j
    w_plus = float(ranks[nz > 0].sum())
    w_minus = float(ranks[nz < 0].sum())
    mean_w = n * (n + 1) / 4.0
    tie_corr = sum(t ** 3 - t for t in tie_groups) / 48.0
    var_w = n * (n + 1) * (2 * n + 1) / 24.0 - tie_corr
    sd_w = math.sqrt(max(var_w, 1e-12))
    # Corrección de continuidad 0.5
    z = (abs(w_plus - mean_w) - 0.5) / sd_w
    p = float(math.erfc(max(z, 0.0) / math.sqrt(2.0)))
    return dict(n_nonzero=int(n), w_plus=w_plus, w_minus=w_minus, z_normal=float(z), p_normal_two_sided=p)


def sign_flip_permutation_p(diffs: np.ndarray, reps: int = 100000, seed: int = 20261125) -> float:
    """Prueba de permutación pareada por inversión de signos sobre la media."""
    d = np.asarray(diffs, dtype=float)
    obs = abs(float(d.mean()))
    if obs <= 1e-15:
        return 1.0
    g = np.random.default_rng(seed)
    signs = g.choice([-1.0, 1.0], size=(reps, len(d)))
    perm_means = np.abs((signs * d).mean(axis=1))
    return float((np.sum(perm_means >= obs - 1e-12) + 1) / (reps + 1))


def holm_bonferroni(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        val = min(1.0, p * (m - idx))
        running_max = max(running_max, val)
        adj[k] = float(running_max)
    return {k: adj[k] for k in pvals}


# ---------------------------------------------------------------------------
# 1. Definiciones alternativas de rodilla (Circularidad)
# ---------------------------------------------------------------------------
def branke_emu_weights(zf: np.ndarray) -> np.ndarray:
    """Utilidad marginal lineal esperada (Branke et al., 2004) exacta analítica para w en [0,1].

    Para cada punto del casco convexo inferior de zf, calcula la longitud del subintervalo
    de pesos w en [0, 1] donde ese punto minimiza w * z1 + (1 - w) * z2.
    """
    hull = lower_convex_hull_indices(zf)
    shares = np.zeros(len(zf), dtype=float)
    if len(hull) == 1:
        shares[hull[0]] = 1.0
        return shares
    # En un frente convexo ordenado con z1 creciente y z2 decreciente, las pendientes s_m = -(z2_{m+1}-z2_m)/(z1_{m+1}-z1_m) son decrecientes.
    # El punto hull[m] es óptimo cuando w/(1-w) está entre s_m y s_{m-1}, i.e. w en [s_m/(1+s_m), s_{m-1}/(1+s_{m-1})].
    w_Switch = [1.0]
    for m in range(len(hull) - 1):
        i0, i1 = hull[m], hull[m + 1]
        dz1 = float(zf[i1, 0] - zf[i0, 0])
        dz2 = float(zf[i0, 1] - zf[i1, 1])  # positivo porque z2 decrece
        slope = dz2 / max(dz1, 1e-15)
        w_Switch.append(slope / (1.0 + slope))
    w_Switch.append(0.0)
    for m, h_idx in enumerate(hull):
        hi_w = min(1.0, max(0.0, w_Switch[m]))
        lo_w = min(1.0, max(0.0, w_Switch[m + 1]))
        shares[h_idx] = max(0.0, hi_w - lo_w)
    return shares


def evaluate_alternative_knees(cfg):
    frames = cfg["frames"]
    frame_data = {f: load_frame(cfg, f) for f in frames}
    seeds = frame_data["A"]["seeds"]

    # Construir regiones bajo 5 definiciones de rodilla
    defs = ("chord_bulge_original", "utopia_l2", "tchebycheff_linf", "nash_product", "branke_emu_interior")
    frame_knees = {}
    regions_by_def = {dname: {0.1: {}, 0.2: {}} for dname in defs}

    for f in frames:
        ref = json.loads((ENSAYOS / cfg["reference_dir"] / f"reference_{f}.json").read_text("utf-8"))
        F = np.asarray(ref["front"], dtype=float)
        F = F[np.argsort(F[:, 0])]
        Zf = (F - F.min(axis=0)) / (F.max(axis=0) - F.min(axis=0))

        # 1. Original: cuerda
        a, b = Zf[0], Zf[-1]
        chord = b - a
        normal = np.array([chord[1], -chord[0]]) / np.linalg.norm(chord)
        if np.dot(normal, -a) < 0:
            normal = -normal
        k_chord = 1 + int(np.argmax([np.dot(Zf[i] - a, normal) for i in range(1, len(Zf) - 1)]))

        # 2. Utopia L2: min ||Zf||_2
        k_l2 = int(np.argmin(np.linalg.norm(Zf, axis=1)))

        # 3. Tchebycheff L_inf: min max(z1, z2)
        k_linf = int(np.argmin(np.max(Zf, axis=1)))

        # 4. Producto de Nash desde nadir (1,1): max (1-z1)*(1-z2)
        k_nash = int(np.argmax((1.0 - Zf[:, 0]) * (1.0 - Zf[:, 1])))

        # 5. Branke EMU sobre puntos interiores (excluyendo los 2 extremos triviales)
        emu = branke_emu_weights(Zf)
        emu_int = emu.copy()
        emu_int[0] = -1.0
        emu_int[-1] = -1.0
        k_emu = int(np.argmax(emu_int))

        idx_map = dict(
            chord_bulge_original=k_chord,
            utopia_l2=k_l2,
            tchebycheff_linf=k_linf,
            nash_product=k_nash,
            branke_emu_interior=k_emu,
        )
        frame_knees[f] = {}
        for dname, k_i in idx_map.items():
            dist = np.linalg.norm(Zf - Zf[k_i], axis=1)
            for rho in (0.1, 0.2):
                rset = {obj_key((F[j, 0], F[j, 1])) for j in np.flatnonzero(dist <= rho)}
                regions_by_def[dname][rho][f] = rset
            frame_knees[f][dname] = dict(
                index=int(k_i),
                raw=[float(F[k_i, 0]), float(F[k_i, 1])],
                norm=[float(Zf[k_i, 0]), float(Zf[k_i, 1])],
                dist_from_chord_knee=float(np.linalg.norm(Zf[k_i] - Zf[k_chord])),
                n_reg_01=len(regions_by_def[dname][0.1][f]),
                n_reg_02=len(regions_by_def[dname][0.2][f]),
                jaccard_reg01_vs_chord=float(
                    len(regions_by_def[dname][0.1][f] & regions_by_def["chord_bulge_original"][0.1][f])
                    / len(regions_by_def[dname][0.1][f] | regions_by_def["chord_bulge_original"][0.1][f])
                ),
            )

    # Evaluar las trayectorias guardadas a B=50 bajo cada definición
    gen_boot = np.random.default_rng(20261125)
    sensitivity_summary = {}
    for dname in defs:
        sensitivity_summary[dname] = {}
        for rho in (0.1, 0.2):
            m_vals = {m: [] for m in ("random", "CHVEI", "anchor_CHVEI_f10", "NSGA2")}
            by_f_diff = {f: [] for f in frames}
            for f in frames:
                rset = regions_by_def[dname][rho][f]
                for s in seeds:
                    for m in m_vals:
                        d = json.loads((SUITE_DIR / f / str(s) / f"{m}.json").read_text("utf-8"))
                        obs = {obj_key((r["mass"], -r["mu"])) for r in d["rows"][:50]}
                        m_vals[m].append(100.0 * len(rset & obs) / len(rset))
                    by_f_diff[f].append(m_vals["anchor_CHVEI_f10"][-1] - m_vals["CHVEI"][-1])

            diff_chvei = np.array(m_vals["anchor_CHVEI_f10"]) - np.array(m_vals["CHVEI"])
            diff_nsga = np.array(m_vals["anchor_CHVEI_f10"]) - np.array(m_vals["NSGA2"])
            bm_c = gen_boot.choice(diff_chvei, (10000, len(diff_chvei))).mean(axis=1)
            bm_n = gen_boot.choice(diff_nsga, (10000, len(diff_nsga))).mean(axis=1)
            w_c, t_c, l_c = int((diff_chvei > 0).sum()), int((diff_chvei == 0).sum()), int((diff_chvei < 0).sum())
            sensitivity_summary[dname][f"rho_{rho}"] = dict(
                means={m: float(np.mean(v)) for m, v in m_vals.items()},
                hyb_minus_chvei=dict(
                    mean=float(diff_chvei.mean()),
                    ci95=[float(np.percentile(bm_c, 2.5)), float(np.percentile(bm_c, 97.5))],
                    wins=w_c, ties=t_c, losses=l_c,
                    sign_test_p=exact_binomial_sign_test_two_sided(w_c, l_c),
                    wilcoxon_p=wilcoxon_signed_rank(diff_chvei)["p_normal_two_sided"],
                    by_frame_mean={f: float(np.mean(by_f_diff[f])) for f in frames},
                ),
                hyb_minus_nsga2_50=dict(
                    mean=float(diff_nsga.mean()),
                    ci95=[float(np.percentile(bm_n, 2.5)), float(np.percentile(bm_n, 97.5))],
                ),
            )
    return dict(frame_knees=frame_knees, sensitivity=sensitivity_summary)


# ---------------------------------------------------------------------------
# 2. Discreción, empates, agrupamiento (semilla / pórtico) y multiplicidad
# ---------------------------------------------------------------------------
def statistical_validity_analysis(cfg):
    frames = cfg["frames"]
    src = json.loads((ENSAYOS / cfg["source_config"]).read_text("utf-8"))
    seeds = [int(s) for s in src["seeds"]]
    metrics = ("knee_0.1", "knee_0.2", "hv", "interior")

    # Matriz (30 semillas, 4 pórticos) para cada método y métrica a B=50
    mat = {mt: {m: np.zeros((len(seeds), len(frames)), dtype=float) for m in cfg["methods"]} for mt in metrics}
    for j, f in enumerate(frames):
        for i, s in enumerate(seeds):
            for m in cfg["methods"]:
                d = json.loads((SUITE_DIR / f / str(s) / f"{m}.json").read_text("utf-8"))
                for mt in metrics:
                    mat[mt][m][i, j] = d["curves"][mt][49]

    gen = np.random.default_rng(20261125)
    out = {}

    for mt in metrics:
        D_chvei = mat[mt]["anchor_CHVEI_f10"] - mat[mt]["CHVEI"]  # (30, 4)
        flat_d = D_chvei.T.ravel()  # mismo orden (f, s) de 120 pares

        # 1. Bootstrap ingenuo de 120 pares
        b_iid = gen.choice(flat_d, (20000, len(flat_d))).mean(axis=1)
        # 2. Bootstrap estratificado por pórtico (30 con reemplazo dentro de cada pórtico)
        b_strat = np.mean([gen.choice(D_chvei[:, j], (20000, 30)).mean(axis=1) for j in range(4)], axis=0)
        # 3. Bootstrap por bloques de semilla (30 semillas con reemplazo, conservando los 4 pórticos juntos)
        seed_means = D_chvei.mean(axis=1)  # media de los 4 pórticos para cada semilla (n=30 bloques independientes)
        b_seed_block = gen.choice(seed_means, (20000, 30)).mean(axis=1)
        # 4. Inferencia tratando los 4 pórticos como clústeres aleatorios (df=3, t_0.975,3 = 3.182446)
        frame_means = D_chvei.mean(axis=0)
        se_frames = float(frame_means.std(ddof=1) / math.sqrt(4.0))
        t_crit_df3 = 3.182446305284263
        ci_random_frames_t = [float(frame_means.mean() - t_crit_df3 * se_frames),
                              float(frame_means.mean() + t_crit_df3 * se_frames)]
        lofo_means = {f"sin_{frames[j]}": float(np.delete(frame_means, j).mean()) for j in range(4)}

        # Correlación entre pórticos a través de las 30 semillas y de la diferencia D_chvei
        corr_hyb = np.corrcoef(mat[mt]["anchor_CHVEI_f10"], rowvar=False)
        corr_diff = np.corrcoef(D_chvei, rowvar=False)
        off_diag_hyb = float((corr_hyb.sum() - 4.0) / 12.0)
        off_diag_diff = float((corr_diff.sum() - 4.0) / 12.0)

        # Heterogeneidad entre los 4 pórticos (ANOVA de una vía + Q de Cochran / I^2)
        grand_mean = float(flat_d.mean())
        ss_between = float(30.0 * np.sum((frame_means - grand_mean) ** 2))
        ss_within = float(np.sum((D_chvei - frame_means[None, :]) ** 2))
        f_stat = (ss_between / 3.0) / max(ss_within / (120 - 4), 1e-12)
        frame_ses = np.array([D_chvei[:, j].std(ddof=1) / math.sqrt(30.0) for j in range(4)])
        weights_iv = 1.0 / np.maximum(frame_ses ** 2, 1e-12)
        weighted_mean = float(np.sum(weights_iv * frame_means) / np.sum(weights_iv))
        cochran_q = float(np.sum(weights_iv * (frame_means - weighted_mean) ** 2))
        higgins_i2_pct = float(max(0.0, (cochran_q - 3.0) / max(cochran_q, 1e-12)) * 100.0)

        # Pruebas no paramétricas y permutación
        w_pool = int((flat_d > 0).sum())
        t_pool = int((flat_d == 0).sum())
        l_pool = int((flat_d < 0).sum())
        wilc_pool = wilcoxon_signed_rank(flat_d)
        perm_pair_p = sign_flip_permutation_p(flat_d, reps=100000, seed=101)
        perm_seed_block_p = sign_flip_permutation_p(seed_means, reps=100000, seed=102)

        # Por pórtico + corrección Holm-Bonferroni de los 4 pórticos
        per_frame_p_perm = {}
        per_frame_p_sign = {}
        per_frame_p_wilc = {}
        per_frame_details = {}
        for j, f in enumerate(frames):
            df_j = D_chvei[:, j]
            wj, tj, lj = int((df_j > 0).sum()), int((df_j == 0).sum()), int((df_j < 0).sum())
            p_sg = exact_binomial_sign_test_two_sided(wj, lj)
            p_wl = wilcoxon_signed_rank(df_j)["p_normal_two_sided"]
            p_pm = sign_flip_permutation_p(df_j, reps=100000, seed=200 + j)
            per_frame_p_sign[f] = p_sg
            per_frame_p_wilc[f] = p_wl
            per_frame_p_perm[f] = p_pm
            per_frame_details[f] = dict(
                mean=float(df_j.mean()),
                se=float(frame_ses[j]),
                wins=wj, ties=tj, losses=lj,
                p_sign=p_sg,
                p_wilcoxon=p_wl,
                p_perm=p_pm,
            )
        holm_perm = holm_bonferroni(per_frame_p_perm)
        holm_wilc = holm_bonferroni(per_frame_p_wilc)
        for f in frames:
            per_frame_details[f]["p_perm_holm4"] = holm_perm[f]
            per_frame_details[f]["p_wilcoxon_holm4"] = holm_wilc[f]

        out[mt] = dict(
            mean_diff_vs_chvei=grand_mean,
            ci95_iid_120=[float(np.percentile(b_iid, 2.5)), float(np.percentile(b_iid, 97.5))],
            ci95_stratified_frame=[float(np.percentile(b_strat, 2.5)), float(np.percentile(b_strat, 97.5))],
            ci95_seed_cluster_30=[float(np.percentile(b_seed_block, 2.5)), float(np.percentile(b_seed_block, 97.5))],
            ci95_random_frame_t_df3=ci_random_frames_t,
            leave_one_frame_out_means=lofo_means,
            avg_cross_frame_corr_hybrid=off_diag_hyb,
            avg_cross_frame_corr_diff=off_diag_diff,
            heterogeneity=dict(
                frame_means={frames[j]: float(frame_means[j]) for j in range(4)},
                anova_F_3_116=float(f_stat),
                cochran_Q_df3=cochran_q,
                higgins_I2_pct=higgins_i2_pct,
            ),
            pooled_tests=dict(
                wins=w_pool, ties=t_pool, losses=l_pool,
                sign_test_p=exact_binomial_sign_test_two_sided(w_pool, l_pool),
                wilcoxon=wilc_pool,
                perm_120_pairs_p=perm_pair_p,
                perm_30_seed_blocks_p=perm_seed_block_p,
            ),
            per_frame=per_frame_details,
        )
    return out


# ---------------------------------------------------------------------------
# 3. Mecanismo interno de anchor_CHVEI_f10 y descomposición espacial de la pérdida de HV
# ---------------------------------------------------------------------------
def analyze_mechanism_and_hv_loss(cfg):
    frames = cfg["frames"]
    frame_data = {f: load_frame(cfg, f) for f in frames}
    seeds = frame_data["A"]["seeds"]

    req_counts = {}
    eff_counts = {}
    fallback_counts = {}
    active_rule_counts = {}
    base_rule_counts = {}
    modifier_counts = dict(saturated_r_max=0, floor_region=0, floor_min_eligible=0, none=0)
    choice_rule_counts = {}
    n_window_all = []
    n_eligible_front_all = []
    r_applied_all = []
    gp_lengths_hyb = {}
    gp_lengths_chvei = {}
    by_frame_mech = {}

    # Seguimiento de saltos del ancla causados por excavación del frente sobre `avail`
    anchor_queried_then_jumped = 0
    anchor_queried_count = 0
    total_expand_steps = 0

    for f in frames:
        m_lo, m_hi = frame_data[f]["mass"].min(), frame_data[f]["mass"].max()
        fw_list, r_list, exp_cnt, fl_reg_cnt, fl_min_cnt = [], [], 0, 0, 0
        for s in seeds:
            d = json.loads((SUITE_DIR / f / str(s) / "anchor_CHVEI_f10.json").read_text("utf-8"))
            dc = json.loads((SUITE_DIR / f / str(s) / "CHVEI.json").read_text("utf-8"))
            for r in dc["rows"][20:]:
                gl = str(r["info"]["gp_length"])
                gp_lengths_chvei[gl] = gp_lengths_chvei.get(gl, 0) + 1

            post = d["rows"][20:]
            for idx_p, r in enumerate(post):
                inf = r["info"]
                req = inf["requested"]
                eff = inf["effective"]
                fb = str(inf["fallback"])
                c_rule = r["rule"]
                gl = str(inf["gp_length"])
                gp_lengths_hyb[gl] = gp_lengths_hyb.get(gl, 0) + 1

                req_counts[req] = req_counts.get(req, 0) + 1
                eff_counts[eff] = eff_counts.get(eff, 0) + 1
                fallback_counts[fb] = fallback_counts.get(fb, 0) + 1
                choice_rule_counts[c_rule] = choice_rule_counts.get(c_rule, 0) + 1

                n_win = int(inf["n_window"])
                n_window_all.append(n_win)
                fw_list.append(n_win)

                aw = inf["active_window"]
                if aw is not None:
                    arule = aw["rule"]
                    active_rule_counts[arule] = active_rule_counts.get(arule, 0) + 1
                    parts = arule.split("+")
                    b_rule = parts[0]
                    base_rule_counts[b_rule] = base_rule_counts.get(b_rule, 0) + 1
                    if b_rule == "anchor_left_window_expand":
                        exp_cnt += 1
                        total_expand_steps += 1
                    mods = parts[1:]
                    if not mods:
                        modifier_counts["none"] += 1
                    for md in mods:
                        modifier_counts[md] = modifier_counts.get(md, 0) + 1
                        if md == "floor_region":
                            fl_reg_cnt += 1
                        elif md == "floor_min_eligible":
                            fl_min_cnt += 1
                    n_eligible_front_all.append(int(aw["n_eligible"]))
                    r_applied_all.append(float(aw["r_applied"]))
                    r_list.append(float(aw["r_applied"]))

                    # Comprobar si el diseño elegido tuvo exactamente la masa del centro del ancla activa
                    chosen_cheap = (r["mass"] - m_lo) / (m_hi - m_lo)
                    if abs(chosen_cheap - aw["center"]) <= 1e-12 and idx_p + 1 < len(post):
                        anchor_queried_count += 1
                        next_anch = post[idx_p + 1]["info"]["anchors"][eff]
                        if next_anch["available"] and next_anch["d"] is not None and next_anch["d"] > aw["r_applied"]:
                            anchor_queried_then_jumped += 1

        by_frame_mech[f] = dict(
            n_window_mean=float(np.mean(fw_list)),
            n_window_median=float(np.median(fw_list)),
            r_applied_mean=float(np.mean(r_list)),
            r_applied_median=float(np.median(r_list)),
            expand_steps=exp_cnt,
            floor_region_steps=fl_reg_cnt,
            floor_min_eligible_steps=fl_min_cnt,
        )

    nw = np.array(n_window_all, dtype=float)
    nel = np.array(n_eligible_front_all, dtype=float)
    rap = np.array(r_applied_all, dtype=float)

    # Descomposición aditiva exacta de HV en 3 franjas del eje de masa normalizada [0, 1.1]:
    # ligera [0, 0.25], compromiso central [0.25, 0.75], pesada/alta ductilidad [0.75, 1.1]
    def hv_strips_by_zone(Y_norm: np.ndarray, ref=(1.1, 1.1), cuts=(0.0, 0.25, 0.75, 1.1)):
        r0, r1 = ref
        valid = Y_norm[(Y_norm[:, 0] <= r0) & (Y_norm[:, 1] <= r1)]
        if len(valid) == 0:
            return [0.0] * (len(cuts) - 1)
        # No dominados
        order = np.lexsort((valid[:, 1], valid[:, 0]))
        pts = []
        best_y = np.inf
        for idx in order:
            x, y = float(valid[idx, 0]), float(valid[idx, 1])
            if y < best_y - 1e-12:
                if pts and abs(x - pts[-1][0]) <= 1e-12:
                    pts[-1] = (x, y)
                else:
                    pts.append((x, y))
                best_y = y
        # Función escalonada f2_dom(x) = min {y_j : x_j <= x}, o r1 si ninguno
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        all_breaks = sorted(set([cuts[0], cuts[-1], *cuts, *[x for x in xs if cuts[0] <= x <= cuts[-1]]]))
        zone_areas = [0.0] * (len(cuts) - 1)
        for a, b in zip(all_breaks[:-1], all_breaks[1:]):
            if b <= a:
                continue
            mid = 0.5 * (a + b)
            # Mejor y con x_j <= mid
            active_ys = [y for x, y in zip(xs, ys) if x <= mid]
            top_y = min(active_ys) if active_ys else r1
            height = max(0.0, r1 - top_y)
            area = (b - a) * height
            for z_idx in range(len(cuts) - 1):
                if a >= cuts[z_idx] - 1e-12 and b <= cuts[z_idx + 1] + 1e-12:
                    zone_areas[z_idx] += area
                    break
        return zone_areas

    zones_chvei = []
    zones_hyb = []
    extreme_hits = {
        "CHVEI": {"light_F0": 0, "heavy_Flast": 0},
        "anchor_CHVEI_f10": {"light_F0": 0, "heavy_Flast": 0},
    }
    for f in frames:
        fd = frame_data[f]
        ref_json = json.loads((ENSAYOS / cfg["reference_dir"] / f"reference_{f}.json").read_text("utf-8"))
        F_true = np.asarray(ref_json["front"], dtype=float)
        F_true = F_true[np.argsort(F_true[:, 0])]
        k_light = obj_key((F_true[0, 0], F_true[0, 1]))
        k_heavy = obj_key((F_true[-1, 0], F_true[-1, 1]))
        for s in seeds:
            for m, z_store in (("CHVEI", zones_chvei), ("anchor_CHVEI_f10", zones_hyb)):
                d = json.loads((SUITE_DIR / f / str(s) / f"{m}.json").read_text("utf-8"))
                Y = np.array([(r["mass"], -r["mu"]) for r in d["rows"][:50]], dtype=float)
                Yn = (Y - fd["lower"]) / fd["span"]
                areas = [100.0 * a / fd["hv_ref"] for a in hv_strips_by_zone(Yn)]
                z_store.append(areas)
                obs_k = {obj_key((r["mass"], -r["mu"])) for r in d["rows"][:50]}
                if k_light in obs_k:
                    extreme_hits[m]["light_F0"] += 1
                if k_heavy in obs_k:
                    extreme_hits[m]["heavy_Flast"] += 1

    zc = np.array(zones_chvei)
    zh = np.array(zones_hyb)
    zd = zh - zc

    # Sensibilidad diagnóstica: construir el frente estimado sobre TODO el catálogo (seen con -mu real + avail con media GP)
    # en vez de excavar `seen` del frente
    no_excav_metrics = {mt: [] for mt in ("knee_0.1", "knee_0.2", "hv", "interior")}
    no_excav_expands = 0
    for f in frames:
        data = frame_data[f]
        m_lo, m_hi = data["mass"].min(), data["mass"].max()
        Xn = data["X"] / data["X"].max(axis=0)
        cheap_all = (data["mass"] - m_lo) / (m_hi - m_lo)
        front_set = set(data["front_keys"])
        interior_set = front_set - data["extremes"]
        for s in seeds:
            rows = [dict(design_id=int(i), mass=float(data["mass"][i]), mu=float(data["mu"][i]))
                    for i in data["initial"][s][:20]]
            prev = None
            while len(rows) < 50:
                step = len(rows) + 1
                seen = {r["design_id"] for r in rows}
                avail = np.array([i for i in range(len(data["X"])) if i not in seen])
                chooser = rng(s, step, 12)
                ids = np.array([r["design_id"] for r in rows])
                target = -np.array([r["mu"] for r in rows])
                mean_av, sd_av, _ = gp_predict(Xn[ids], target, Xn[avail], cfg["gp_lengths"])
                cheap_av = cheap_all[avail]
                observed = np.column_stack([cheap_all[ids], target])
                score = chvei(cheap_av, mean_av, sd_av, observed, np.asarray(cfg["chvei_reference"]))
                # Frente completo sin excavar: observados exactos + no observados predichos
                y_full_2 = np.empty(len(data["X"]), dtype=float)
                y_full_2[ids] = target
                y_full_2[avail] = mean_av
                Y_full = np.column_stack([cheap_all, y_full_2])
                front_full = front_indices(Y_full)
                draw = float(rng(s, step, 14).random())
                _, sel = select_mix_c_anchor(
                    Y_full[front_full], draw, rng(s, step, 16), 0.0, 1.0,
                    prev_anchors=prev,
                    params=dict(cfg["mix_c_anchor"], min_radius_front_fraction=0.10),
                )
                prev = sel["anchors"]
                w = sel["active_window"]
                eligible = np.arange(len(avail))
                if w is not None:
                    if w["rule"].startswith("anchor_left_window_expand"):
                        no_excav_expands += 1
                    inside = np.flatnonzero(np.abs(cheap_av - w["center"]) <= w["r_applied"] + 1e-12)
                    if len(inside):
                        eligible = inside
                sub = score[eligible]
                if sub.max() <= 0:
                    sub = -mean_av[eligible]
                j = int(eligible[chooser.choice(np.flatnonzero(sub == sub.max()))])
                pick = int(avail[j])
                rows.append(dict(design_id=pick, mass=float(data["mass"][pick]), mu=float(data["mu"][pick])))
            sub_ids = [r["design_id"] for r in rows]
            Y_sub = np.column_stack([data["mass"][sub_ids], -data["mu"][sub_ids]])
            obs_k = {obj_key((data["mass"][i], -data["mu"][i])) for i in sub_ids}
            no_excav_metrics["hv"].append(
                100.0 * hypervolume_2d((Y_sub - data["lower"]) / data["span"], cfg["hv_reference"]) / data["hv_ref"]
            )
            no_excav_metrics["knee_0.1"].append(100.0 * len(data["regions"][0.1] & obs_k) / len(data["regions"][0.1]))
            no_excav_metrics["knee_0.2"].append(100.0 * len(data["regions"][0.2] & obs_k) / len(data["regions"][0.2]))
            no_excav_metrics["interior"].append(len(interior_set & obs_k))

    return dict(
        total_post_initial_steps=3600,
        requested_counts=req_counts,
        requested_pct={k: 100.0 * v / 3600.0 for k, v in req_counts.items()},
        effective_counts=eff_counts,
        effective_pct={k: 100.0 * v / 3600.0 for k, v in eff_counts.items()},
        fallback_counts=fallback_counts,
        active_window_rule_counts=active_rule_counts,
        base_rule_counts=base_rule_counts,
        modifier_counts=modifier_counts,
        choice_rule_counts=choice_rule_counts,
        n_window_distribution=dict(
            mean=float(nw.mean()),
            sd=float(nw.std(ddof=1)),
            min=int(nw.min()),
            p10=float(np.percentile(nw, 10)),
            p25=float(np.percentile(nw, 25)),
            median=float(np.median(nw)),
            p75=float(np.percentile(nw, 75)),
            p90=float(np.percentile(nw, 90)),
            max=int(nw.max()),
        ),
        n_eligible_on_front_distribution=dict(
            mean=float(nel.mean()),
            min=int(nel.min()),
            p25=float(np.percentile(nel, 25)),
            median=float(np.median(nel)),
            p75=float(np.percentile(nel, 75)),
            max=int(nel.max()),
        ),
        r_applied_distribution=dict(
            mean=float(rap.mean()),
            min=float(rap.min()),
            p25=float(np.percentile(rap, 25)),
            median=float(np.median(rap)),
            p75=float(np.percentile(rap, 75)),
            max=float(rap.max()),
        ),
        gp_length_counts=dict(hybrid=gp_lengths_hyb, CHVEI=gp_lengths_chvei),
        by_frame=by_frame_mech,
        front_excavation_diagnostics=dict(
            anchor_exact_mass_queried_steps=anchor_queried_count,
            anchor_jumped_outside_window_next_step=anchor_queried_then_jumped,
            baseline_expand_steps=total_expand_steps,
            unexcavated_full_front_expand_steps=no_excav_expands,
            unexcavated_full_front_means={k: float(np.mean(v)) for k, v in no_excav_metrics.items()},
        ),
        hv_spatial_decomposition_pct_of_ref=dict(
            zones=["light_[0,0.25]", "central_[0.25,0.75]", "heavy_[0.75,1.1]"],
            CHVEI_means=zc.mean(axis=0).tolist(),
            hybrid_means=zh.mean(axis=0).tolist(),
            hybrid_minus_CHVEI_pp=zd.mean(axis=0).tolist(),
            sum_check_diff_pp=float(zd.mean(axis=0).sum()),
            true_front_extreme_recovery_out_of_120=extreme_hits,
        ),
    )


# ---------------------------------------------------------------------------
# 4. Coherencia con ablación previa (960 corridas) y con BNH/SRN
# ---------------------------------------------------------------------------
def coherence_with_prior_campaigns(cfg):
    frames = cfg["frames"]
    frame_data = {f: load_frame(cfg, f) for f in frames}
    seeds = frame_data["A"]["seeds"]

    # 1. Leer runs.csv y steps.csv de geometria_gradient_v2_run
    prev_hv = {}
    with (ENSAYOS / "data/results/geometria_gradient_v2_run/analysis/runs.csv").open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            prev_hv.setdefault(row["policy"], {})[(row["frame"], int(row["seed"]))] = 100.0 * float(row["hv_coverage"])

    prev_designs = {}
    with (ENSAYOS / "data/results/geometria_gradient_v2_run/analysis/steps.csv").open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            pol = row["policy"]
            if pol in ("mix_A", "mix_C", "knee100", "gap100"):
                prev_designs.setdefault(pol, {}).setdefault((row["frame"], int(row["seed"])), []).append(
                    (int(row["step"]), int(row["design_id"]))
                )

    pairs = [(f, s) for f in frames for s in seeds]
    hyb_metrics = {mt: [] for mt in ("knee_0.1", "knee_0.2", "hv", "interior")}
    chvei_hv = []
    hv_at_20_suite = []
    for f, s in pairs:
        dh = json.loads((SUITE_DIR / f / str(s) / "anchor_CHVEI_f10.json").read_text("utf-8"))
        dc = json.loads((SUITE_DIR / f / str(s) / "CHVEI.json").read_text("utf-8"))
        for mt in hyb_metrics:
            hyb_metrics[mt].append(dh["curves"][mt][49])
        chvei_hv.append(dc["curves"]["hv"][49])
        hv_at_20_suite.append(dh["curves"]["hv"][19])

    gen = np.random.default_rng(20261125)
    ablation_cross = {}
    hv20_max_diff_vs_ablation = 0.0

    for pol, pol_map in prev_hv.items():
        v_hv = np.array([pol_map[p] for p in pairs], dtype=float)
        d_hyb = np.array(hyb_metrics["hv"]) - v_hv
        bm = gen.choice(d_hyb, (10000, len(d_hyb))).mean(axis=1)
        entry = dict(
            hv_mean=float(v_hv.mean()),
            hyb_minus_policy_hv=dict(
                mean=float(d_hyb.mean()),
                ci95=[float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))],
                wins=int((d_hyb > 0).sum()),
                ties=int((d_hyb == 0).sum()),
                losses=int((d_hyb < 0).sum()),
            ),
        )
        if pol in prev_designs:
            k01_l, k02_l, int_l = [], [], []
            for idx_p, (f, s) in enumerate(pairs):
                fd = frame_data[f]
                seq = sorted(prev_designs[pol][(f, s)])
                ids = [did for _, did in seq]
                if pol == "mix_A":
                    Y20 = np.column_stack([fd["mass"][ids[:20]], -fd["mu"][ids[:20]]])
                    hv20 = 100.0 * hypervolume_2d((Y20 - fd["lower"]) / fd["span"], cfg["hv_reference"]) / fd["hv_ref"]
                    hv20_max_diff_vs_ablation = max(hv20_max_diff_vs_ablation, abs(hv20 - hv_at_20_suite[idx_p]))
                obs_k = {obj_key((fd["mass"][i], -fd["mu"][i])) for i in ids}
                k01_l.append(100.0 * len(fd["regions"][0.1] & obs_k) / len(fd["regions"][0.1]))
                k02_l.append(100.0 * len(fd["regions"][0.2] & obs_k) / len(fd["regions"][0.2]))
                int_l.append(len((set(fd["front_keys"]) - fd["extremes"]) & obs_k))
            k01_a = np.array(k01_l, dtype=float)
            dk01 = np.array(hyb_metrics["knee_0.1"]) - k01_a
            bmk = gen.choice(dk01, (10000, len(dk01))).mean(axis=1)
            entry["knee_0.1_mean"] = float(k01_a.mean())
            entry["knee_0.2_mean"] = float(np.mean(k02_l))
            entry["interior_mean"] = float(np.mean(int_l))
            entry["hyb_minus_policy_knee_0.1"] = dict(
                mean=float(dk01.mean()),
                ci95=[float(np.percentile(bmk, 2.5)), float(np.percentile(bmk, 97.5))],
                wins=int((dk01 > 0).sum()),
                ties=int((dk01 == 0).sum()),
                losses=int((dk01 < 0).sum()),
            )
        ablation_cross[pol] = entry

    # 2. Explicación cuantitativa de la diferencia de costo en HV frente a BNH/SRN:
    # Recalcular HV de BNH y SRN (loka_suite_20261124_piso) tanto con la referencia lejana de Loka
    # ([150,100] y [800,200]) como normalizando el frente verdadero a [0,1]^2 con referencia apretada [1.1, 1.1]
    # y a presupuesto intermedio B=53 (30 pasos post-iniciales, igual que B=50 con n0=20 aquí)!
    from src.experiments.loka_benchmarks import get_problem, true_front_and_knee
    loka_dir = ENSAYOS / "data/results/loka_suite_20261124_piso"
    loka_cfg = json.loads((ENSAYOS / "config/loka_suite_20261124_piso.json").read_text("utf-8"))
    bnh_srn_comparison = {}
    for prob_name in ("BNH", "SRN"):
        prob = get_problem(prob_name)
        truth = true_front_and_knee(prob, per_axis=1000)
        lo, span = truth["lo"], truth["span"]
        ref_loka_in_front_units = ((prob.reference - lo) / span).tolist()
        hv_true_tight_11 = hypervolume_2d(truth["front"], np.array([1.1, 1.1]))
        hv_true_loka_norm = hypervolume_2d(truth["front"], (prob.reference - lo) / span)

        # Evaluar las 10 semillas de CHVEI_C y anchor_CHVEI_f10 en B=100 (77 post) y en B=53 (30 post)
        stats_p = {}
        for b_cut, tag_b in ((100, "at_B100_77post"), (53, "at_B53_30post")):
            c_loka, h_loka, c_tight, h_tight = [], [], [], []
            for s in loka_cfg["seeds"]:
                dc = json.loads((loka_dir / prob_name / str(s) / "CHVEI_C.json").read_text("utf-8"))
                dh = json.loads((loka_dir / prob_name / str(s) / "anchor_CHVEI_f10.json").read_text("utf-8"))
                pts_c = np.array([(r["f_cheap"], r["f_expensive"]) for r in dc["history"][:b_cut] if r["feasible"]])
                pts_h = np.array([(r["f_cheap"], r["f_expensive"]) for r in dh["history"][:b_cut] if r["feasible"]])
                c_loka.append(100.0 * hypervolume_2d((pts_c - lo) / span, (prob.reference - lo) / span) / hv_true_loka_norm)
                h_loka.append(100.0 * hypervolume_2d((pts_h - lo) / span, (prob.reference - lo) / span) / hv_true_loka_norm)
                c_tight.append(100.0 * hypervolume_2d((pts_c - lo) / span, np.array([1.1, 1.1])) / hv_true_tight_11)
                h_tight.append(100.0 * hypervolume_2d((pts_h - lo) / span, np.array([1.1, 1.1])) / hv_true_tight_11)
            stats_p[tag_b] = dict(
                loka_ref_CHVEI_pct=float(np.mean(c_loka)),
                loka_ref_f10_pct=float(np.mean(h_loka)),
                loka_ref_diff_pp=float(np.mean(h_loka) - np.mean(c_loka)),
                tight_11_ref_CHVEI_pct=float(np.mean(c_tight)),
                tight_11_ref_f10_pct=float(np.mean(h_tight)),
                tight_11_ref_diff_pp=float(np.mean(h_tight) - np.mean(c_tight)),
            )
        bnh_srn_comparison[prob_name] = dict(
            loka_reference_in_normalized_front_units=ref_loka_in_front_units,
            dead_background_hv_fraction_in_loka_ref=float(1.0 - hv_true_tight_11 / hv_true_loka_norm),
            comparisons=stats_p,
        )

    return dict(
        hv20_max_diff_vs_prior_ablation=hv20_max_diff_vs_ablation,
        prior_ablation_paired_comparison=ablation_cross,
        bnh_srn_hv_gap_decomposition=bnh_srn_comparison,
    )


def main():
    cfg = json.loads((ENSAYOS / "config/planar_oracle_suite_20261125.json").read_text(encoding="utf-8"))
    print("1. Evaluating alternative knee definitions (circularity)...")
    circ = evaluate_alternative_knees(cfg)
    for dname, res in circ["sensitivity"].items():
        r01 = res["rho_0.1"]["hyb_minus_chvei"]
        r02 = res["rho_0.2"]["hyb_minus_chvei"]
        print(f"  {dname:<24} rho=0.1: {r01['mean']:+.2f} {r01['ci95']} ({r01['wins']}/{r01['ties']}/{r01['losses']}) p_wilc={r01['wilcoxon_p']:.4g} | "
              f"rho=0.2: {r02['mean']:+.2f} {r02['ci95']}")

    print("2. Running statistical validity analysis (ties, clustering, heterogeneity, multiplicity)...")
    stat = statistical_validity_analysis(cfg)
    for mt, st in stat.items():
        print(f"  {mt}: iid={st['ci95_iid_120']}, seed_block={st['ci95_seed_cluster_30']}, "
              f"rand_frame_df3={st['ci95_random_frame_t_df3']}, I2={st['heterogeneity']['higgins_I2_pct']:.1f}%, "
              f"p_sign={st['pooled_tests']['sign_test_p']:.4g}, p_wilc={st['pooled_tests']['wilcoxon']['p_normal_two_sided']:.4g}, "
              f"p_seed_perm={st['pooled_tests']['perm_30_seed_blocks_p']:.4g}")

    print("3. Analyzing anchor_CHVEI_f10 mechanism and spatial HV decomposition...")
    mech = analyze_mechanism_and_hv_loss(cfg)
    print("  Requested:", mech["requested_counts"], "Effective:", mech["effective_counts"])
    print("  Base rules:", mech["base_rule_counts"], "Modifiers:", mech["modifier_counts"])
    print("  Choice rules:", mech["choice_rule_counts"])
    print("  n_window:", mech["n_window_distribution"])
    print("  n_eligible_front:", mech["n_eligible_on_front_distribution"])
    print("  HV zones diff (pp):", mech["hv_spatial_decomposition_pct_of_ref"]["hybrid_minus_CHVEI_pp"],
          "Extremes:", mech["hv_spatial_decomposition_pct_of_ref"]["true_front_extreme_recovery_out_of_120"])
    print("  Excavation diagnostics:", mech["front_excavation_diagnostics"])

    print("4. Checking coherence with prior 2D ablation and BNH/SRN...")
    coh = coherence_with_prior_campaigns(cfg)
    print("  HV@20 max diff vs prior ablation:", coh["hv20_max_diff_vs_prior_ablation"])
    for pol in ("mix_A", "mix_C", "knee100", "gap100"):
        e = coh["prior_ablation_paired_comparison"][pol]
        print(f"  {pol}: HV={e['hv_mean']:.2f} (hyb diff {e['hyb_minus_policy_hv']['mean']:+.2f} {e['hyb_minus_policy_hv']['ci95']}), "
              f"knee0.1={e['knee_0.1_mean']:.2f} (hyb diff {e['hyb_minus_policy_knee_0.1']['mean']:+.2f})")
    print("  BNH/SRN HV gap decomposition:", json.dumps(coh["bnh_srn_hv_gap_decomposition"], indent=2))

    full = dict(
        circularity_alternative_knees=circ,
        statistical_validity=stat,
        mechanism_and_hv_loss=mech,
        coherence_prior_evidence=coh,
    )
    OUT_PATH.write_text(json.dumps(full, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
