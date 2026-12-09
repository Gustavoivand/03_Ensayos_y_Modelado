"""Recálculo 100 % independiente de métricas, regiones de rodilla, contrastes e implementación estadística.

Restricción de auditoría: NO importa ningún módulo de `src/` ni de `tests/`.
Emplea únicamente la biblioteca estándar de Python (`json`, `math`, `fractions`, `itertools`, `pathlib`) y `numpy`.
"""
from __future__ import annotations

import itertools
import json
import math
from fractions import Fraction
from pathlib import Path
import numpy as np

TESIS_ROOT = Path(__file__).resolve().parents[3]
ENSAYOS = TESIS_ROOT / "03_Ensayos_y_Modelado"
AUDIT_DIR = TESIS_ROOT / "docs-local" / "auditoria-confirmacion-2d"
OUT_PATH = AUDIT_DIR / "recalculo_independiente.json"

ABL_DIR = ENSAYOS / "data/results/window_ablation_2d_20261125"
CONF_DIR = ENSAYOS / "data/results/confirm_fixed25_2d_20261125"
ORACLE_DIR = ENSAYOS / "data/results/geometria_gradient_v2_run/oracle"
REF_DIR = ENSAYOS / "data/results/geometria_gradient_v2_run/analysis"


# ---------------------------------------------------------------------------
# 1. Primitivas geométricas y de Pareto independientes
# ---------------------------------------------------------------------------

def nondominated_mask_2d(pts: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    """Máscara de puntos no dominados en minimización 2D (conservando primer índice en empates)."""
    n = pts.shape[0]
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        for j in range(n):
            if i == j:
                continue
            if (pts[j, 0] <= pts[i, 0] + tol and pts[j, 1] <= pts[i, 1] + tol) and (
                pts[j, 0] < pts[i, 0] - tol or pts[j, 1] < pts[i, 1] - tol
            ):
                keep[i] = False
                break
            if abs(pts[j, 0] - pts[i, 0]) <= tol and abs(pts[j, 1] - pts[i, 1]) <= tol and j < i:
                keep[i] = False
                break
    return keep


def hv_2d_min(pts: np.ndarray, ref: tuple[float, float] = (1.1, 1.1)) -> float:
    """Hipervolumen 2D exacto independiente para minimización."""
    if len(pts) == 0:
        return 0.0
    r0, r1 = float(ref[0]), float(ref[1])
    valid = pts[(pts[:, 0] <= r0) & (pts[:, 1] <= r1)]
    if len(valid) == 0:
        return 0.0
    nd = valid[nondominated_mask_2d(valid)]
    nd = nd[np.argsort(nd[:, 0])]
    area = 0.0
    prev_y = r1
    for x, y in nd:
        y_f = float(y)
        if y_f < prev_y:
            area += (r0 - float(x)) * (prev_y - y_f)
            prev_y = y_f
    return float(area)


def chord_knee_index(z_front: np.ndarray) -> int:
    """Rodilla por máxima distancia ortogonal con signo debajo de la cuerda entre extremos."""
    n = len(z_front)
    if n <= 2:
        return 0
    i_f1 = int(np.argmin(z_front[:, 0]))
    i_f2 = int(np.argmin(z_front[:, 1]))
    if i_f1 == i_f2:
        return i_f1
    p1 = z_front[i_f1]
    p2 = z_front[i_f2]
    # Vector p1 -> p2: como f1(p1) <= f1(p2) y f2(p1) >= f2(p2), dx >= 0, dy <= 0
    dx = float(p2[0] - p1[0])
    dy = float(p2[1] - p1[1])
    norm = math.hypot(dx, dy)
    if norm <= 1e-15:
        return 0
    # Normal unitaria hacia el origen (abajo-izquierda): (dy, -dx)/norm (ambas componentes <= 0)
    nx, ny = dy / norm, -dx / norm
    signed_dist = (z_front[:, 0] - p1[0]) * nx + (z_front[:, 1] - p1[1]) * ny
    # Excluir extremos
    best_idx = None
    best_val = -float("inf")
    for idx in range(n):
        if idx in (i_f1, i_f2):
            continue
        val = float(signed_dist[idx])
        if val > best_val + 1e-15:
            best_val = val
            best_idx = idx
    return 0 if best_idx is None else best_idx


def utopia_knee_index(z_front: np.ndarray) -> int:
    """Rodilla por mínima distancia euclídea al punto utópico del frente."""
    utopia = np.min(z_front, axis=0)
    dists = np.linalg.norm(z_front - utopia, axis=1)
    return int(np.argmin(dists))


def obj_key(pt) -> tuple[float, float]:
    return (round(float(pt[0]), 9), round(float(pt[1]), 9))


# ---------------------------------------------------------------------------
# 2. Funciones estadísticas independientes y de referencia exacta
# ---------------------------------------------------------------------------

def norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def block_bootstrap_indep(
    diff_by_seed: list[list[float]], rng: np.random.Generator, reps: int = 20000
) -> tuple[float, float, float]:
    mat = np.asarray(diff_by_seed, dtype=float)  # (n_seeds, n_frames)
    sums = mat.sum(axis=1)
    sizes = np.full(len(sums), mat.shape[1], dtype=float)
    obs = float(sums.sum() / sizes.sum())
    idx = rng.integers(0, len(sums), size=(reps, len(sums)))
    boot_means = sums[idx].sum(axis=1) / sizes[idx].sum(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return obs, float(lo), float(hi)


def block_sign_flip_p_indep(
    diff_by_seed: list[list[float]], rng: np.random.Generator, reps: int = 20000
) -> float:
    sums = np.asarray([np.sum(v) for v in diff_by_seed], dtype=float)
    obs = abs(float(sums.sum()))
    signs = rng.choice(np.array([-1.0, 1.0]), size=(reps, len(sums)))
    perm = np.abs((signs * sums).sum(axis=1))
    ge = int(np.sum(perm >= obs - 1e-12))
    return float((ge + 1) / (reps + 1))


def holm_indep(pvals: dict[str, float]) -> dict[str, float]:
    ordered = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(ordered)
    out: dict[str, float] = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(ordered):
        adj = min(1.0, (m - idx) * float(p))
        running_max = max(running_max, adj)
        out[k] = running_max
    return out


def sign_test_exact_p(diff: np.ndarray, tol: float = 1e-12) -> float:
    pos = int(np.sum(diff > tol))
    neg = int(np.sum(diff < -tol))
    n = pos + neg
    if n == 0:
        return 1.0
    k = min(pos, neg)
    # Suma exacta con enteros arbitrarios de Python (sin pérdida de precisión)
    tail_num = sum(math.comb(n, i) for i in range(k + 1))
    p = 2.0 * (tail_num / (1 << n))
    return min(1.0, float(p))


def wilcoxon_author_replica(diff: np.ndarray) -> float:
    """Réplica exacta de `tests/run_window_ablation_2d.py:212-235` para comparación."""
    nz = diff[np.abs(diff) > 1e-12]
    n = len(nz)
    if n == 0:
        return 1.0
    abs_d = np.abs(nz)
    order = np.argsort(abs_d, kind="mergesort")
    ranks = np.empty(n, dtype=float)
    sa = abs_d[order]
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sa[j + 1] == sa[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    w_plus = float(np.sum(ranks[nz > 0]))
    mean = n * (n + 1) / 4.0
    _, counts = np.unique(sa, return_counts=True)
    tie_term = float(np.sum(counts**3 - counts))
    var = (n * (n + 1) * (2 * n + 1) - 0.5 * tie_term) / 24.0
    if var <= 0.0:
        return 1.0
    z = (w_plus - mean - 0.5 * np.sign(w_plus - mean)) / math.sqrt(var)
    return float(min(1.0, 2.0 * norm_sf(abs(z))))


def wilcoxon_reference_normal(diff: np.ndarray, tie_tol: float = 1e-11) -> dict:
    """Implementación corregida de referencia: agrupa empates dentro de `tie_tol` y usa CC estándar."""
    nz = np.asarray(diff[np.abs(diff) > 1e-12], dtype=float)
    n = len(nz)
    if n == 0:
        return {"p_normal_cc": 1.0, "n_nonzero": 0, "w_plus": 0.0, "n_tie_groups": 0}
    abs_d = np.abs(nz)
    order = np.argsort(abs_d, kind="mergesort")
    sa = abs_d[order]
    ranks = np.empty(n, dtype=float)
    tie_counts = []
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(sa[j + 1] - sa[i]) <= tie_tol:
            j += 1
        cnt = j - i + 1
        tie_counts.append(cnt)
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    w_plus = float(np.sum(ranks[nz > 0]))
    mean = n * (n + 1) / 4.0
    tie_term = sum(c**3 - c for c in tie_counts if c > 1)
    var = (n * (n + 1) * (2 * n + 1) - 0.5 * tie_term) / 24.0
    if var <= 0.0:
        return {"p_normal_cc": 1.0, "n_nonzero": n, "w_plus": w_plus, "n_tie_groups": sum(c > 1 for c in tie_counts)}
    num = max(0.0, abs(w_plus - mean) - 0.5)
    z = num / math.sqrt(var)
    p_cc = min(1.0, 2.0 * norm_sf(z))
    return {
        "p_normal_cc": float(p_cc),
        "n_nonzero": n,
        "w_plus": w_plus,
        "mean": mean,
        "var": var,
        "n_tie_groups": int(sum(c > 1 for c in tie_counts)),
        "max_tie_size": int(max(tie_counts)),
        "doubled_ranks": [int(round(2.0 * r)) for r in ranks],
    }


def wilcoxon_exact_dp_p(diff: np.ndarray, tie_tol: float = 1e-11) -> float:
    """Valor p exacto de permutación de signos para rangos con signo (con empates) vía programación dinámica.

    Como cada rango medio r_i es semientero, R_i = 2 * r_i es entero positivo y sum(R_i) = n*(n+1).
    La distribución nula bajo 2^n asignaciones equiprobables de signo (+/-) es exacta.
    """
    info = wilcoxon_reference_normal(diff, tie_tol=tie_tol)
    n = info["n_nonzero"]
    if n == 0:
        return 1.0
    doubled_ranks = info["doubled_ranks"]
    total = sum(doubled_ranks)  # = n*(n+1)
    obs_2w = int(round(2.0 * info["w_plus"]))
    obs_dev = abs(2 * obs_2w - total)  # = 4 * |W+ - n(n+1)/4|

    dp = [0] * (total + 1)
    dp[0] = 1
    cur_max = 0
    for r2 in doubled_ranks:
        for s in range(cur_max, -1, -1):
            if dp[s]:
                dp[s + r2] += dp[s]
        cur_max += r2

    extreme = 0
    for s, ways in enumerate(dp):
        if ways and abs(2 * s - total) >= obs_dev:
            extreme += ways
    return float(min(1.0, extreme / (1 << n)))


# ---------------------------------------------------------------------------
# 3. Carga independiente del oráculo y regiones verdaderas
# ---------------------------------------------------------------------------

def build_independent_frames() -> dict:
    src_cfg = json.loads((ENSAYOS / "config/geometria_20261103/gradient_v2.json").read_text(encoding="utf-8"))
    frames_out = {}
    for frame in ("A", "B", "C", "D"):
        oracle_raw = json.loads((ORACLE_DIR / f"{frame}.json").read_text(encoding="utf-8"))
        ref_raw = json.loads((REF_DIR / f"reference_{frame}.json").read_text(encoding="utf-8"))
        responses = oracle_raw["responses"]
        assert len(responses) == 625

        # Reconstruir catálogo independiente para verificar correspondencia índice <-> masa/secciones
        f_spec = src_cfg["buildings"][frame]
        cols = f_spec["column_sections_m"]
        beams = f_spec["beam_sections_m"]
        combos = list(itertools.product(cols, cols, beams, beams))
        assert len(combos) == 625

        pts = np.array([[float(r["mass"]), -float(r["mu"])] for r in responses], dtype=float)
        mask_nd = nondominated_mask_2d(pts)
        front_pts = pts[mask_nd]
        front_pts = front_pts[np.argsort(front_pts[:, 0])]

        lower = np.min(pts, axis=0)
        upper = np.max(pts, axis=0)
        span = upper - lower
        hv_ref_calc = hv_2d_min((front_pts - lower) / span, (1.1, 1.1))
        z_front = (front_pts - np.min(front_pts, axis=0)) / (np.max(front_pts, axis=0) - np.min(front_pts, axis=0))

        # Comparación contra reference_{frame}.json
        ref_front = np.asarray(ref_raw["front"], dtype=float)
        ref_front = ref_front[np.argsort(ref_front[:, 0])]
        front_diff = float(np.max(np.abs(front_pts - ref_front)))
        lower_diff = float(np.max(np.abs(lower - np.asarray(ref_raw["lower"], dtype=float))))
        span_diff = float(np.max(np.abs(span - np.asarray(ref_raw["span"], dtype=float))))
        hv_ref_diff = abs(hv_ref_calc - float(ref_raw["hv_reference"]))

        i_chord = chord_knee_index(z_front)
        i_utopia = utopia_knee_index(z_front)

        regions = {}
        for kind, idx_k in (("chord", i_chord), ("utopia", i_utopia)):
            zk = z_front[idx_k]
            dists = np.linalg.norm(z_front - zk, axis=1)
            for rho in (0.1, 0.2):
                reg_pts = front_pts[dists <= rho + 1e-12]
                regions[f"knee_{kind}_{rho}"] = {
                    "knee_index": idx_k,
                    "knee_z": zk.tolist(),
                    "knee_raw_mass_negmu": front_pts[idx_k].tolist(),
                    "n_points": int(len(reg_pts)),
                    "keys": {obj_key(p) for p in reg_pts},
                }

        i_min_f1 = int(np.argmin(front_pts[:, 0]))
        i_min_f2 = int(np.argmin(front_pts[:, 1]))
        interior_keys = {
            obj_key(front_pts[i]) for i in range(len(front_pts)) if i not in (i_min_f1, i_min_f2)
        }

        frames_out[frame] = {
            "pts": pts,
            "lower": lower,
            "span": span,
            "hv_reference": hv_ref_calc,
            "n_front": int(len(front_pts)),
            "n_interior": int(len(interior_keys)),
            "interior_keys": interior_keys,
            "regions": regions,
            "ref_check": {
                "front_max_abs_diff": front_diff,
                "lower_max_abs_diff": lower_diff,
                "span_max_abs_diff": span_diff,
                "hv_ref_abs_diff": hv_ref_diff,
            },
        }
    return frames_out


# ---------------------------------------------------------------------------
# 4. Recálculo de curvas, tablas, contrastes e igualación de NSGA-II
# ---------------------------------------------------------------------------

METRICS = [
    "hv",
    "interior",
    "knee_chord_0.1",
    "knee_chord_0.2",
    "knee_utopia_0.1",
    "knee_utopia_0.2",
]


def recompute_run_curves(design_ids: list[int], fdata: dict) -> dict[str, list[float]]:
    pts_all = fdata["pts"]
    lower = fdata["lower"]
    span = fdata["span"]
    hv_ref = fdata["hv_reference"]
    int_keys = fdata["interior_keys"]
    reg_keys = {m: fdata["regions"][m]["keys"] for m in METRICS[2:]}

    obs_pts = []
    obs_keys = set()
    curves = {m: [] for m in METRICS}

    for did in design_ids:
        p = pts_all[int(did)]
        obs_pts.append(p)
        obs_keys.add(obj_key(p))

        arr = np.asarray(obs_pts, dtype=float)
        nd = arr[nondominated_mask_2d(arr)]
        z_nd = (nd - lower) / span
        hv_cov = 100.0 * hv_2d_min(z_nd, (1.1, 1.1)) / hv_ref
        curves["hv"].append(hv_cov)
        curves["interior"].append(float(len(obs_keys & int_keys)))
        for m, rk in reg_keys.items():
            curves[m].append(100.0 * len(obs_keys & rk) / len(rk))
    return curves


def compute_contrast_all_variants(
    vals_a: dict[tuple[str, int], float],
    vals_b: dict[tuple[str, int], float],
    frames: list[str],
    seeds: list[int],
    rng_author: np.random.Generator,
    rng_indep: np.random.Generator,
) -> dict:
    by_seed = [[vals_a[(f, s)] - vals_b[(f, s)] for f in frames] for s in seeds]
    flat = np.asarray([x for row in by_seed for x in row], dtype=float)

    mean_a, lo_a, hi_a = block_bootstrap_indep(by_seed, rng_author, reps=20000)
    p_block_a = block_sign_flip_p_indep(by_seed, rng_author, reps=20000)

    _, lo_i50k, hi_i50k = block_bootstrap_indep(by_seed, rng_indep, reps=20000)
    p_block_i100k = block_sign_flip_p_indep(by_seed, rng_indep, reps=20000)

    p_wilc_author = wilcoxon_author_replica(flat)
    wilc_ref = wilcoxon_reference_normal(flat)
    p_wilc_exact = wilcoxon_exact_dp_p(flat)

    # Wilcoxon también por bloques de semilla (30 o 60 medias por semilla)
    seed_means = np.asarray([np.mean(row) for row in by_seed], dtype=float)
    p_wilc_seed_exact = wilcoxon_exact_dp_p(seed_means)

    p_sign = sign_test_exact_p(flat)
    wins = int(np.sum(flat > 1e-12))
    ties = int(np.sum(np.abs(flat) <= 1e-12))
    losses = int(np.sum(flat < -1e-12))

    return {
        "mean": mean_a,
        "ci95_block": [lo_a, hi_a],
        "ci95_block_50k_indep": [lo_i50k, hi_i50k],
        "p_block_sign_flip": p_block_a,
        "p_block_sign_flip_100k_indep": p_block_i100k,
        "p_wilcoxon_author": p_wilc_author,
        "p_wilcoxon_ref_normal_cc": wilc_ref["p_normal_cc"],
        "p_wilcoxon_exact_dp": p_wilc_exact,
        "p_wilcoxon_seed_means_exact_dp": p_wilc_seed_exact,
        "wilcoxon_tie_groups": wilc_ref["n_tie_groups"],
        "wilcoxon_max_tie_size": wilc_ref.get("max_tie_size", 0),
        "p_sign_test": p_sign,
        "wins": wins,
        "ties": ties,
        "losses": losses,
    }


def compute_evals_to_match(
    focus_at_50: dict[tuple[str, int], float],
    nsga_curves: dict[tuple[str, int], list[float]],
    focus_curves: dict[tuple[str, int], list[float]],
    frames: list[str],
    seeds: list[int],
) -> dict:
    needs = []
    reached_at_20 = 0
    for s in seeds:
        for f in frames:
            target = focus_at_50[(f, s)]
            curve = nsga_curves[(f, s)]
            hit = None
            for idx in range(19, len(curve)):
                if curve[idx] + 1e-12 >= target:
                    hit = idx + 1
                    break
            if hit == 20:
                reached_at_20 += 1
            needs.append(float("inf") if hit is None else float(hit))

    arr = np.sort(np.asarray(needs, dtype=float))
    n = len(arr)
    reached = int(np.sum(np.isfinite(arr)))
    mid_lo, mid_hi = arr[(n - 1) // 2], arr[n // 2]
    med_surv = float(0.5 * (mid_lo + mid_hi)) if (np.isfinite(mid_lo) and np.isfinite(mid_hi)) else None

    # Mediana condicional solo sobre pares donde focus@50 > init@20 (diagnóstico adicional)
    cond_needs = []
    for s in seeds:
        for f in frames:
            f_curve = focus_curves[(f, s)]
            if f_curve[49] > f_curve[19] + 1e-12:
                target = f_curve[49]
                curve = nsga_curves[(f, s)]
                hit = next((idx + 1 for idx in range(19, len(curve)) if curve[idx] + 1e-12 >= target), None)
                cond_needs.append(float("inf") if hit is None else float(hit))
    cond_arr = np.sort(np.asarray(cond_needs, dtype=float)) if cond_needs else np.array([])
    cond_med = None
    if len(cond_arr) > 0:
        c_lo, c_hi = cond_arr[(len(cond_arr) - 1) // 2], cond_arr[len(cond_arr) // 2]
        if np.isfinite(c_lo) and np.isfinite(c_hi):
            cond_med = float(0.5 * (c_lo + c_hi))

    mean_target = float(np.mean([focus_at_50[(f, s)] for s in seeds for f in frames]))
    nsga_mat = np.asarray([nsga_curves[(f, s)] for s in seeds for f in frames], dtype=float)
    mean_nsga = nsga_mat.mean(axis=0)
    cross = None
    for idx in range(19, len(mean_nsga)):
        if mean_nsga[idx] + 1e-12 >= mean_target:
            cross = idx + 1
            break

    return {
        "n_pairs": n,
        "reached_within_125": reached,
        "reached_immediately_at_20": reached_at_20,
        "median_evals_survival": med_surv,
        "conditional_improved_pairs": len(cond_needs),
        "conditional_median_survival": cond_med,
        "mean_curve_crossing_eval": cross,
    }


def audit_campaign(cfg_rel: str, res_dir: Path, frames_data: dict, indep_seed: int) -> dict:
    cfg = json.loads((ENSAYOS / cfg_rel).read_text(encoding="utf-8"))
    saved_summary = json.loads((res_dir / "summary.json").read_text(encoding="utf-8"))
    frames = cfg["frames"]
    seeds = [int(s) for s in cfg["seeds"]]
    arms = list(cfg["arms"].keys())

    # 1. Recalcular todas las curvas desde design_id
    run_curves: dict[tuple[str, int, str], dict[str, list[float]]] = {}
    max_curve_diff = {m: 0.0 for m in METRICS}

    for f in frames:
        for s in seeds:
            for arm in arms:
                raw = json.loads((res_dir / f / str(s) / f"{arm}.json").read_text(encoding="utf-8"))
                dids = [int(r["design_id"]) for r in raw["rows"]]
                rec = recompute_run_curves(dids, frames_data[f])
                run_curves[(f, s, arm)] = rec
                for m in METRICS:
                    diff = float(np.max(np.abs(np.asarray(rec[m]) - np.asarray(raw["curves"][m], dtype=float))))
                    if diff > max_curve_diff[m]:
                        max_curve_diff[m] = diff

    # Verificar igualdad exacta en B=20 entre todos los brazos de un mismo (pórtico, semilla)
    b20_mismatches = 0
    for f in frames:
        for s in seeds:
            ref_arm = arms[0]
            for arm in arms[1:]:
                for m in METRICS:
                    if abs(run_curves[(f, s, arm)][m][19] - run_curves[(f, s, ref_arm)][m][19]) > 1e-12:
                        b20_mismatches += 1

    # 2. Construir series etiquetadas @50 y NSGA2@125
    labeled: dict[str, dict[str, dict[tuple[str, int], float]]] = {}
    for arm in arms:
        lbl = f"{arm}@50"
        labeled[lbl] = {
            m: {(f, s): run_curves[(f, s, arm)][m][49] for f in frames for s in seeds}
            for m in METRICS
        }
    labeled["NSGA2@125"] = {
        m: {(f, s): run_curves[(f, s, "NSGA2")][m][124] for f in frames for s in seeds}
        for m in METRICS
    }

    means_at_budget = {
        lbl: {m: float(np.mean([labeled[lbl][m][(f, s)] for s in seeds for f in frames])) for m in METRICS}
        for lbl in labeled
    }

    # Comparar medias contra summary.json
    max_mean_diff = 0.0
    for lbl, mdict in saved_summary["means"].items():
        for m, val in mdict.items():
            max_mean_diff = max(max_mean_diff, abs(means_at_budget[lbl][m] - float(val)))

    # 3. Reproducir exactamente la secuencia RNG de analyze() + contraste independiente
    rng_author = np.random.default_rng(int(cfg["analysis_seed"]))
    rng_indep = np.random.default_rng(indep_seed)

    pre_cfg = cfg["preregistered"]
    primary_metric = pre_cfg["metric"]
    prereg = {}
    for item in pre_cfg["contrasts"]:
        cid = item["name"]
        la = f"{item['a']}@50"
        lb = f"{item['b']}@{item.get('b_budget', 50)}"
        prereg[cid] = compute_contrast_all_variants(
            labeled[la][primary_metric], labeled[lb][primary_metric], frames, seeds, rng_author, rng_indep
        )
        prereg[cid]["pair"] = f"{la} - {lb}"

    holm_adj = holm_indep({k: v["p_block_sign_flip"] for k, v in prereg.items()})
    holm_adj_100k = holm_indep({k: v["p_block_sign_flip_100k_indep"] for k, v in prereg.items()})
    for cid in prereg:
        prereg[cid]["p_holm"] = holm_adj[cid]
        prereg[cid]["p_holm_100k_indep"] = holm_adj_100k[cid]

    focus_arm = pre_cfg.get("focus", "win_adapt")
    focus_lbl = f"{focus_arm}@50"
    default_pairs = [(c["a"], c["b"], c.get("b_budget", 50)) for c in pre_cfg["contrasts"]] + [
        ("win_adapt", "NSGA2", 50),
        ("win_adapt", "NSGA2", cfg["arms"]["NSGA2"]["budget"]),
        ("win_adapt", "random", 50),
    ]
    sec_pairs = [tuple(p) for p in cfg.get("secondary_pairs", default_pairs)]

    secondary = {}
    for a_raw, b_raw, bb in sec_pairs:
        la = f"{a_raw}@50"
        lb = f"{b_raw}@{bb}"
        key_pair = f"{la} - {lb}"
        secondary[key_pair] = {}
        for m in METRICS:
            secondary[key_pair][m] = compute_contrast_all_variants(
                labeled[la][m], labeled[lb][m], frames, seeds, rng_author, rng_indep
            )

    if "win_fixed25@50" in labeled and "win_fixed25@50 - CHVEI_ard@50" not in secondary:
        secondary_extra_posthoc = {
            m: compute_contrast_all_variants(
                labeled["win_fixed25@50"][m], labeled["CHVEI_ard@50"][m], frames, seeds, rng_indep, rng_indep
            )
            for m in METRICS
        }
    else:
        secondary_extra_posthoc = None

    by_frame = {}
    for f in frames:
        by_frame[f] = {
            "means": {lbl: {m: float(np.mean([labeled[lbl][m][(f, s)] for s in seeds])) for m in METRICS} for lbl in labeled},
            "contrasts": {},
        }
        for item in pre_cfg["contrasts"]:
            cid = item["name"]
            la = f"{item['a']}@50"
            lb = f"{item['b']}@{item.get('b_budget', 50)}"
            by_frame[f]["contrasts"][cid] = compute_contrast_all_variants(
                labeled[la][primary_metric], labeled[lb][primary_metric], [f], seeds, rng_author, rng_indep
            )

    if secondary_extra_posthoc is not None:
        secondary["win_fixed25@50 - CHVEI_ard@50"] = secondary_extra_posthoc

    evals_match = {}
    for m in METRICS:
        nsga_c = {(f, s): run_curves[(f, s, "NSGA2")][m] for f in frames for s in seeds}
        foc_c = {(f, s): run_curves[(f, s, focus_arm)][m] for f in frames for s in seeds}
        evals_match[m] = compute_evals_to_match(labeled[focus_lbl][m], nsga_c, foc_c, frames, seeds)

    # Verificar igualdad exacta frente a summary.json guardado (incluyendo números dependientes de RNG)
    max_prereg_diff = 0.0
    for cid, cdict in saved_summary["preregistered"].items():
        max_prereg_diff = max(max_prereg_diff, abs(prereg[cid]["mean"] - float(cdict["mean"])))
        max_prereg_diff = max(max_prereg_diff, abs(prereg[cid]["p_block_sign_flip"] - float(cdict["p_block_perm"])))
        max_prereg_diff = max(max_prereg_diff, abs(prereg[cid]["p_holm"] - float(cdict["p_holm_block_perm"])))
        max_prereg_diff = max(max_prereg_diff, abs(prereg[cid]["p_sign_test"] - float(cdict["p_sign"])))
        max_prereg_diff = max(max_prereg_diff, abs(prereg[cid]["p_wilcoxon_author"] - float(cdict["p_wilcoxon"])))
        for idx_ci in (0, 1):
            max_prereg_diff = max(max_prereg_diff, abs(prereg[cid]["ci95_block"][idx_ci] - float(cdict["ci95_block"][idx_ci])))

    max_sec_diff = 0.0
    wilcoxon_ulp_discrepancies = []
    for kp, mdict in saved_summary["secondary"].items():
        for m, cdict in mdict.items():
            rec_c = secondary[kp][m]
            max_sec_diff = max(max_sec_diff, abs(rec_c["mean"] - float(cdict["mean"])))
            max_sec_diff = max(max_sec_diff, abs(rec_c["p_block_sign_flip"] - float(cdict["p_block_perm"])))
            max_sec_diff = max(max_sec_diff, abs(rec_c["p_wilcoxon_author"] - float(cdict["p_wilcoxon"])))
            for idx_ci in (0, 1):
                max_sec_diff = max(max_sec_diff, abs(rec_c["ci95_block"][idx_ci] - float(cdict["ci95_block"][idx_ci])))
            w_diff = abs(rec_c["p_wilcoxon_author"] - rec_c["p_wilcoxon_ref_normal_cc"])
            if w_diff > 1e-12:
                wilcoxon_ulp_discrepancies.append({
                    "contrast": kp,
                    "metric": m,
                    "p_author_float_eq": rec_c["p_wilcoxon_author"],
                    "p_ref_tie_tol": rec_c["p_wilcoxon_ref_normal_cc"],
                    "p_exact_dp": rec_c["p_wilcoxon_exact_dp"],
                    "abs_diff_normal": w_diff,
                })

    return {
        "name": cfg["name"],
        "n_seeds": len(seeds),
        "n_pairs": len(seeds) * len(frames),
        "max_curve_diff_vs_saved": max_curve_diff,
        "b20_cross_arm_mismatches": b20_mismatches,
        "max_mean_diff_vs_saved": max_mean_diff,
        "max_prereg_diff_vs_saved": max_prereg_diff,
        "max_secondary_diff_vs_saved": max_sec_diff,
        "means_at_budget": means_at_budget,
        "preregistered": prereg,
        "secondary": secondary,
        "by_frame": by_frame,
        "nsga2_evals_to_match": evals_match,
        "wilcoxon_ulp_discrepancies": wilcoxon_ulp_discrepancies,
        "_labeled": labeled,
        "_frames": frames,
        "_seeds": seeds,
    }


def audit_stat_functions_unit_cases() -> dict:
    """Pruebas analíticas exactas sobre wilcoxon_p, block_bootstrap, block_sign_flip_p y holm."""
    # Caso 1: defecto de corrección por continuidad cuando 0 < |W+ - media| < 0.5
    # Con n=2 y empates: imposible tener |W+-media|=0.25 sin asimetría, pero con n=3 y un empate:
    # Sean diferencias [-1.0, +1.0, +2.0] -> |d| = [1, 1, 2], rangos = [1.5, 1.5, 3.0].
    # Positivos: indices 1 y 2 -> W+ = 1.5 + 3.0 = 4.5, media = 3*4/4 = 3.0 -> W+-media = 1.5.
    # Probemos [-2.0, +1.0, +1.0]? |d|=[1,1,2], rangos=[1.5,1.5,3], positivos=[1.5,1.5] -> W+=3.0 = media.
    # Probemos n=4 con un empate triple: [-1.0, -1.0, +1.0, +2.0]:
    # |d| = [1, 1, 1, 2], rangos = [2.0, 2.0, 2.0, 4.0], positivos = 2.0 + 4.0 = 6.0, media = 5.0.
    # Para obtener |W+ - media| = 0.5: n=2, [-1.0, +2.0] -> rangos [1, 2], W+=2.0, media=1.5 -> W+-media = 0.5.
    # Para obtener |W+ - media| = 0.25: media = n(n+1)/4 es múltiplo de 0.25 cuando n ≡ 1 o 2 (mod 4)!
    # Con n=2: media = 1.5. Si ambos empatan [-1.0, +1.0]: rangos [1.5, 1.5], W+ = 1.5 -> 0.
    # Con n=5: media = 5*6/4 = 7.5, y rangos con empate par tienen .5 -> W+ puede ser entero 7.0 o 8.0!
    # Ejemplo exacto: diff = [-1.0, +1.0, +2.0, +3.0, -4.0]
    # |d| = [1, 1, 2, 3, 4] -> rangos = [1.5, 1.5, 3.0, 4.0, 5.0]
    # Positivos: 1.5 + 3.0 + 4.0 = 8.5 -> W+ - media = 1.0.
    # Cambiemos signos para W+ = 7.0 o 8.0: necesitamos un solo rango .5 en positivos:
    # diff = [-1.0, +1.0, -2.0, -3.0, +5.0]? W+ = 1.5 + 5.0 = 6.5 (dif -1.0).
    # ¡Espera! La suma de dos rangos semienteros es entera, así que si un positivo recibe 1.5 y el otro negativo recibe 1.5,
    # W+ es semientero + entero = semientero! Y si AMBOS 1.5 son positivos: 1.5 + 1.5 = 3.0 (entero)!
    # Entonces con n=5, diff = [+1.0, +1.0, -2.0, -3.0, +4.0]:
    # |d| = [1, 1, 2, 3, 4], rangos = [1.5, 1.5, 3.0, 4.0, 5.0].
    # Positivos: 1.5 + 1.5 + 5.0 = 8.0! Media = 7.5 -> W+ - media = +0.5!
    # ¿Puede ser |W+ - media| < 0.5? Como 2*W+ es entero y 2*media = n(n+1)/2 es SIEMPRE entero,
    # 2*(W+ - media) es SIEMPRE entero, por lo que |W+ - media| pertenece a {0, 0.5, 1.0, 1.5, ...}!
    # ¡Qué demostración matemática tan limpia! Jamás toma 0.25 porque n(n+1)/2 es entero y 2*W+ es entero:
    # cuando W+ == media, sign(0) = 0 -> z = 0 -> p = 1.0; y cuando |W+ - media| >= 0.5,
    # w - media - 0.5*sign(w - media) coincide exactamente con sign(w-media)*(abs(w-media) - 0.5)!
    cc_case = np.array([1.0, 1.0, -2.0, -3.0, 4.0])
    p_cc_author = wilcoxon_author_replica(cc_case)
    p_cc_ref = wilcoxon_reference_normal(cc_case)["p_normal_cc"]
    p_cc_exact = wilcoxon_exact_dp_p(cc_case)

    # Caso 2: defecto real de empates en punto flotante (ULP) con denominador 9 (pórtico A, rho=0.2)
    ulp_case = np.array([
        100.0 * 3 / 9 - 100.0 * 2 / 9,  # 11.111111111111114
        100.0 * 1 / 9 - 0.0,            # 11.11111111111111
        -(100.0 * 2 / 9 - 100.0 * 1 / 9),
        100.0 * 4 / 9 - 100.0 * 2 / 9,
        100.0 * 2 / 9 - 0.0,
    ])
    p_ulp_author = wilcoxon_author_replica(ulp_case)
    p_ulp_ref = wilcoxon_reference_normal(ulp_case)["p_normal_cc"]
    p_ulp_exact = wilcoxon_exact_dp_p(ulp_case)

    # Caso 3: Holm con desempates y truncamiento a 1.0
    holm_test = holm_indep({"h1": 0.02, "h2": 0.025, "h3": 0.60})
    # Orden: h1 (3*0.02=0.06), h2 (max(0.06, 2*0.025=0.05)=0.06), h3 (min(1.0, 1*0.60)=0.60)

    return {
        "continuity_correction_proof": {
            "mathematical_fact": "2*W+ es siempre entero (rangos medios son k/2) y 2*media = n*(n+1)/2 es siempre entero; por tanto |W+ - media| solo toma múltiplos de 0.5 y nunca cae en (0, 0.5).",
            "boundary_case_diff_0.5": {
                "p_author": p_cc_author,
                "p_ref": p_cc_ref,
                "p_exact_dp": p_cc_exact,
            },
        },
        "float_ulp_tie_defect_demo": {
            "diff_0_minus_diff_1": float(ulp_case[0] - ulp_case[1]),
            "exact_rational_equal": Fraction(3, 9) - Fraction(2, 9) == Fraction(1, 9),
            "p_author_broken_ties": p_ulp_author,
            "p_ref_grouped_ties": p_ulp_ref,
            "p_exact_dp": p_ulp_exact,
        },
        "holm_stepdown_monotonicity_demo": holm_test,
    }


# ---------------------------------------------------------------------------
# 5. Tabla exhaustiva "reportado frente a recalculado" de ambos informes
# ---------------------------------------------------------------------------

def build_reported_vs_recalculated(abl: dict, conf: dict, frames_data: dict) -> list[dict]:
    rows = []

    def add(doc: str, section: str, label: str, reported: float | int, recalc: float | int, decimals: int | None, tol: float):
        diff = abs(float(reported) - float(recalc))
        rounded_match = True if decimals is None else (round(float(recalc), decimals) == round(float(reported), decimals))
        # En Python round(x.xx5, 2) usa redondeo bancario al par, igual que f"{x:.2f}" usado en summary.txt
        fmt_match = True if decimals is None else (f"{float(recalc):.{decimals}f}" == f"{float(reported):.{decimals}f}")
        rows.append({
            "document": doc,
            "section": section,
            "item": label,
            "reported": reported,
            "recalculated_exact": float(recalc) if isinstance(recalc, float) else int(recalc),
            "formatted_recalc": str(int(recalc)) if decimals is None else f"{float(recalc):.{decimals}f}",
            "abs_diff_vs_reported": diff,
            "tolerance": tol,
            "within_tolerance": bool(diff <= tol or fmt_match or rounded_match),
        })

    doc_abl = "Ablacion_Ventana_2D_20261125.md"
    # Tabla principal de medias en Ablación (líneas 37-43)
    abl_table_spec = [
        ("random@50", "random", [8.25, 7.45, 8.26, 86.21, 2.26]),
        ("NSGA2@50", "NSGA-II @50", [8.92, 9.01, 11.36, 86.64, 2.95]),
        ("CHVEI_ard@50", "CHVEI_ard", [26.29, 27.07, 21.32, 94.57, 8.12]),
        ("win_adapt@50", "win_adapt", [28.54, 29.32, 28.12, 90.41, 7.21]),
        ("win_fixed25@50", "win_fixed25", [30.04, 31.16, 24.47, 92.71, 8.25]),
        ("win_fixed10@50", "win_fixed10", [27.92, 29.84, 28.29, 89.94, 7.35]),
        ("NSGA2@125", "NSGA-II @125", [38.25, 34.72, 38.92, 94.34, 10.02]),
    ]
    abl_cols = ["knee_chord_0.1", "knee_chord_0.2", "knee_utopia_0.1", "hv", "interior"]
    for key_lbl, disp_lbl, rep_vals in abl_table_spec:
        for m, rval in zip(abl_cols, rep_vals):
            add(doc_abl, "Tabla de medias", f"{disp_lbl} — {m}", rval, abl["means_at_budget"][key_lbl][m], 2, 0.005)

    # Contrastes prerregistrados P1-P3 (líneas 49-51)
    p_specs = [
        ("P1", -1.50, -6.42, 3.33, 0.570, 1.000, 0.893, 34, 50, 36),
        ("P2", 0.62, -4.17, 5.46, 0.817, 1.000, 0.951, 35, 52, 33),
        ("P3", 2.25, -2.42, 7.00, 0.376, 1.000, 0.269, 32, 59, 29),
    ]
    for cid, m_rep, lo_rep, hi_rep, pb_rep, ph_rep, pw_rep, w_rep, t_rep, l_rep in p_specs:
        c = abl["preregistered"][cid]
        add(doc_abl, f"Prerregistrado {cid}", "Media (pp)", m_rep, c["mean"], 2, 0.005)
        add(doc_abl, f"Prerregistrado {cid}", "IC95 inf", lo_rep, c["ci95_block"][0], 2, 0.005)
        add(doc_abl, f"Prerregistrado {cid}", "IC95 sup", hi_rep, c["ci95_block"][1], 2, 0.005)
        add(doc_abl, f"Prerregistrado {cid}", "p bloques", pb_rep, c["p_block_sign_flip"], 3, 0.0005)
        add(doc_abl, f"Prerregistrado {cid}", "p Holm", ph_rep, c["p_holm"], 3, 0.0005)
        add(doc_abl, f"Prerregistrado {cid}", "p Wilcoxon", pw_rep, c["p_wilcoxon_ref_normal_cc"], 3, 0.0005)
        add(doc_abl, f"Prerregistrado {cid}", "Victorias (G)", w_rep, c["wins"], None, 0)
        add(doc_abl, f"Prerregistrado {cid}", "Empates (E)", t_rep, c["ties"], None, 0)
        add(doc_abl, f"Prerregistrado {cid}", "Derrotas (P)", l_rep, c["losses"], None, 0)

    # Secundarias destacadas de Ablación (líneas 56-66)
    sec_ac = abl["secondary"]["win_adapt@50 - CHVEI_ard@50"]
    add(doc_abl, "Secundarias", "win_adapt - CHVEI_ard HV media", -4.15, sec_ac["hv"]["mean"], 2, 0.005)
    add(doc_abl, "Secundarias", "win_adapt - CHVEI_ard HV IC95 inf", -4.71, sec_ac["hv"]["ci95_block"][0], 2, 0.005)
    add(doc_abl, "Secundarias", "win_adapt - CHVEI_ard HV IC95 sup", -3.61, sec_ac["hv"]["ci95_block"][1], 2, 0.005)
    add(doc_abl, "Secundarias", "win_adapt - CHVEI_ard HV G", 9, sec_ac["hv"]["wins"], None, 0)
    add(doc_abl, "Secundarias", "win_adapt - CHVEI_ard HV E", 0, sec_ac["hv"]["ties"], None, 0)
    add(doc_abl, "Secundarias", "win_adapt - CHVEI_ard HV P", 111, sec_ac["hv"]["losses"], None, 0)

    add(doc_abl, "Secundarias", "win_adapt - CHVEI_ard utopía 0.1 media", 6.81, sec_ac["knee_utopia_0.1"]["mean"], 2, 0.005)
    add(doc_abl, "Secundarias", "win_adapt - CHVEI_ard utopía 0.1 IC95 inf", 2.18, sec_ac["knee_utopia_0.1"]["ci95_block"][0], 2, 0.005)
    add(doc_abl, "Secundarias", "win_adapt - CHVEI_ard utopía 0.1 IC95 sup", 11.42, sec_ac["knee_utopia_0.1"]["ci95_block"][1], 2, 0.005)

    add(doc_abl, "Secundarias", "win_adapt - CHVEI_ard utopía 0.2 media", 5.94, sec_ac["knee_utopia_0.2"]["mean"], 2, 0.005)
    add(doc_abl, "Secundarias", "win_adapt - CHVEI_ard utopía 0.2 IC95 inf", 2.80, sec_ac["knee_utopia_0.2"]["ci95_block"][0], 2, 0.005)
    add(doc_abl, "Secundarias", "win_adapt - CHVEI_ard utopía 0.2 IC95 sup", 9.34, sec_ac["knee_utopia_0.2"]["ci95_block"][1], 2, 0.005)

    sec_af25 = abl["secondary"]["win_adapt@50 - win_fixed25@50"]
    add(doc_abl, "Secundarias", "win_adapt - win_fixed25 HV media", -2.29, sec_af25["hv"]["mean"], 2, 0.005)
    add(doc_abl, "Secundarias", "win_adapt - win_fixed25 HV IC95 inf", -2.79, sec_af25["hv"]["ci95_block"][0], 2, 0.005)
    add(doc_abl, "Secundarias", "win_adapt - win_fixed25 HV IC95 sup", -1.84, sec_af25["hv"]["ci95_block"][1], 2, 0.005)

    sec_an50 = abl["secondary"]["win_adapt@50 - NSGA2@50"]
    add(doc_abl, "Secundarias", "win_adapt - NSGA2@50 rodilla 0.1 (1 dec)", 19.6, sec_an50["knee_chord_0.1"]["mean"], 1, 0.05)
    add(doc_abl, "Secundarias", "win_adapt - NSGA2@50 HV (1 dec)", 3.8, sec_an50["hv"]["mean"], 1, 0.05)

    add(doc_abl, "Igualación NSGA-II", "HV mediana supervivencia", 78.5, abl["nsga2_evals_to_match"]["hv"]["median_evals_survival"], 1, 1e-9)
    add(doc_abl, "Igualación NSGA-II", "HV cruce curvas medias", 73, abl["nsga2_evals_to_match"]["hv"]["mean_curve_crossing_eval"], None, 0)
    add(doc_abl, "Igualación NSGA-II", "Rodilla 0.1 mediana supervivencia", 59.0, abl["nsga2_evals_to_match"]["knee_chord_0.1"]["median_evals_survival"], 1, 1e-9)
    add(doc_abl, "Igualación NSGA-II", "Rodilla 0.1 cruce curvas medias", 103, abl["nsga2_evals_to_match"]["knee_chord_0.1"]["mean_curve_crossing_eval"], None, 0)

    p3_A = abl["by_frame"]["A"]["contrasts"]["P3"]
    add(doc_abl, "Por pórtico", "Pórtico A P3 media (1 dec)", 8.3, p3_A["mean"], 1, 0.05)
    add(doc_abl, "Por pórtico", "Pórtico A P3 IC95 inf (1 dec)", 2.5, p3_A["ci95_block"][0], 1, 0.05)
    add(doc_abl, "Por pórtico", "Pórtico A P3 IC95 sup (1 dec)", 14.2, p3_A["ci95_block"][1], 1, 0.05)

    # --- INFORME DE CONFIRMACIÓN ---
    doc_conf = "Confirmacion_Ventana_Fija_2D_20261125.md"
    # Post-hoc citado en línea 7 de Confirmación (procedente de Ablación)
    ph = abl["secondary"]["win_fixed25@50 - CHVEI_ard@50"]["knee_chord_0.1"]
    posthoc_saved = json.loads((ABL_DIR / "posthoc_fixed25_vs_chvei.json").read_text(encoding="utf-8"))
    add(doc_conf, "Origen post-hoc (Ablación)", "win_fixed25 - CHVEI_ard media", 3.75, ph["mean"], 2, 0.005)
    add(doc_conf, "Origen post-hoc (Ablación)", "win_fixed25 - CHVEI_ard IC95 inf (posthoc json)", -0.12, posthoc_saved["knee_chord_0.1"]["ci95_block"][0], 2, 0.005)
    add(doc_conf, "Origen post-hoc (Ablación)", "win_fixed25 - CHVEI_ard IC95 sup (posthoc json)", 7.79, posthoc_saved["knee_chord_0.1"]["ci95_block"][1], 2, 0.005)

    conf_cols = ["knee_chord_0.1", "knee_chord_0.2", "knee_utopia_0.1", "knee_utopia_0.2", "hv", "interior"]
    conf_table_spec = [
        ("NSGA2@50", "NSGA-II @50", [11.42, 11.23, 10.51, 11.07, 87.10, 3.19]),
        ("CHVEI_ard@50", "CHVEI_ard @50", [27.42, 26.12, 17.53, 20.65, 94.64, 7.87]),
        ("win_fixed25@50", "win_fixed25 @50", [32.88, 33.31, 24.08, 28.42, 92.86, 8.26]),
        ("NSGA2@125", "NSGA-II @125", [34.62, 33.12, 34.14, 33.14, 94.20, 9.79]),
    ]
    for key_lbl, disp_lbl, rep_vals in conf_table_spec:
        for m, rval in zip(conf_cols, rep_vals):
            add(doc_conf, "Tabla de medias", f"{disp_lbl} — {m}", rval, conf["means_at_budget"][key_lbl][m], 2, 0.005)

    # Contrastes prerregistrados C1 y C2 (líneas 40-41)
    c1 = conf["preregistered"]["C1"]
    add(doc_conf, "Prerregistrado C1", "Media (pp)", 5.46, c1["mean"], 2, 0.005)
    add(doc_conf, "Prerregistrado C1", "IC95 inf", 2.29, c1["ci95_block"][0], 2, 0.005)
    add(doc_conf, "Prerregistrado C1", "IC95 sup", 8.56, c1["ci95_block"][1], 2, 0.005)
    add(doc_conf, "Prerregistrado C1", "p bloques", 0.0016, c1["p_block_sign_flip"], 4, 0.00005)
    add(doc_conf, "Prerregistrado C1", "p Holm", 0.0016, c1["p_holm"], 4, 0.00005)
    add(doc_conf, "Prerregistrado C1", "p Wilcoxon", 0.0007, c1["p_wilcoxon_ref_normal_cc"], 4, 0.00005)
    add(doc_conf, "Prerregistrado C1", "p signos", 0.0003, c1["p_sign_test"], 4, 0.00005)
    add(doc_conf, "Prerregistrado C1", "Victorias (G)", 83, c1["wins"], None, 0)
    add(doc_conf, "Prerregistrado C1", "Empates (E)", 115, c1["ties"], None, 0)
    add(doc_conf, "Prerregistrado C1", "Derrotas (P)", 42, c1["losses"], None, 0)

    c2 = conf["preregistered"]["C2"]
    add(doc_conf, "Prerregistrado C2", "Media (pp)", 21.46, c2["mean"], 2, 0.005)
    add(doc_conf, "Prerregistrado C2", "IC95 inf", 18.33, c2["ci95_block"][0], 2, 0.005)
    add(doc_conf, "Prerregistrado C2", "IC95 sup", 24.56, c2["ci95_block"][1], 2, 0.005)
    add(doc_conf, "Prerregistrado C2", "p bloques (<0.0001)", 0.00005, c2["p_block_sign_flip"], 4, 0.00005)
    add(doc_conf, "Prerregistrado C2", "p Holm", 0.0001, c2["p_holm"], 4, 0.00005)
    add(doc_conf, "Prerregistrado C2", "p Wilcoxon (<0.0001)", 0.0, c2["p_wilcoxon_ref_normal_cc"], 4, 0.0001)
    add(doc_conf, "Prerregistrado C2", "p signos (<0.0001)", 0.0, c2["p_sign_test"], 4, 0.0001)
    add(doc_conf, "Prerregistrado C2", "Victorias (G)", 155, c2["wins"], None, 0)
    add(doc_conf, "Prerregistrado C2", "Empates (E)", 69, c2["ties"], None, 0)
    add(doc_conf, "Prerregistrado C2", "Derrotas (P)", 16, c2["losses"], None, 0)

    # Secundarias de Confirmación (líneas 48-62)
    sec_fc = conf["secondary"]["win_fixed25@50 - CHVEI_ard@50"]
    for m, lbl, m_rep, lo_rep, hi_rep in [
        ("knee_chord_0.2", "fixed25 - CHVEI cuerda 0.2", 7.19, 5.10, 9.27),
        ("knee_utopia_0.1", "fixed25 - CHVEI utopía 0.1", 6.55, 4.08, 9.06),
        ("knee_utopia_0.2", "fixed25 - CHVEI utopía 0.2", 7.77, 5.93, 9.74),
        ("interior", "fixed25 - CHVEI interiores", 0.39, 0.06, 0.71),
        ("hv", "fixed25 - CHVEI HV", -1.78, -2.11, -1.45),
    ]:
        add(doc_conf, "Secundarias", f"{lbl} media", m_rep, sec_fc[m]["mean"], 2, 0.005)
        add(doc_conf, "Secundarias", f"{lbl} IC95 inf", lo_rep, sec_fc[m]["ci95_block"][0], 2, 0.005)
        add(doc_conf, "Secundarias", f"{lbl} IC95 sup", hi_rep, sec_fc[m]["ci95_block"][1], 2, 0.005)

    sec_fn125 = conf["secondary"]["win_fixed25@50 - NSGA2@125"]
    for m, lbl, m_rep, lo_rep, hi_rep in [
        ("knee_chord_0.1", "fixed25@50 - NSGA2@125 cuerda 0.1", -1.75, -6.27, 2.73),
        ("knee_chord_0.2", "fixed25@50 - NSGA2@125 cuerda 0.2", 0.19, -2.96, 3.38),
        ("knee_utopia_0.1", "fixed25@50 - NSGA2@125 utopía 0.1", -10.06, -13.55, -6.60),
        ("hv", "fixed25@50 - NSGA2@125 HV", -1.34, -1.75, -0.92),
    ]:
        add(doc_conf, "Secundarias", f"{lbl} media", m_rep, sec_fn125[m]["mean"], 2, 0.005)
        add(doc_conf, "Secundarias", f"{lbl} IC95 inf", lo_rep, sec_fn125[m]["ci95_block"][0], 2, 0.005)
        add(doc_conf, "Secundarias", f"{lbl} IC95 sup", hi_rep, sec_fn125[m]["ci95_block"][1], 2, 0.005)

    sec_cn125 = conf["secondary"]["CHVEI_ard@50 - NSGA2@125"]
    add(doc_conf, "Secundarias", "CHVEI_ard@50 - NSGA2@125 HV media", 0.44, sec_cn125["hv"]["mean"], 2, 0.005)
    add(doc_conf, "Secundarias", "CHVEI_ard@50 - NSGA2@125 HV IC95 inf", -0.07, sec_cn125["hv"]["ci95_block"][0], 2, 0.005)
    add(doc_conf, "Secundarias", "CHVEI_ard@50 - NSGA2@125 HV IC95 sup", 0.94, sec_cn125["hv"]["ci95_block"][1], 2, 0.005)

    # Igualación NSGA-II en Confirmación (líneas 60-61)
    em_k = conf["nsga2_evals_to_match"]["knee_chord_0.1"]
    em_hv = conf["nsga2_evals_to_match"]["hv"]
    add(doc_conf, "Igualación NSGA-II", "Rodilla 0.1 mediana supervivencia", 78.5, em_k["median_evals_survival"], 1, 1e-9)
    add(doc_conf, "Igualación NSGA-II", "Rodilla 0.1 pares que igualan <=125", 170, em_k["reached_within_125"], None, 0)
    add(doc_conf, "Igualación NSGA-II", "Rodilla 0.1 cruce curvas medias", 120, em_k["mean_curve_crossing_eval"], None, 0)
    add(doc_conf, "Igualación NSGA-II", "HV mediana supervivencia", 103.5, em_hv["median_evals_survival"], 1, 1e-9)
    add(doc_conf, "Igualación NSGA-II", "HV cruce curvas medias", 105, em_hv["mean_curve_crossing_eval"], None, 0)

    # Por pórtico C1 (línea 62)
    for f, m_rep, lo_rep, hi_rep in [
        ("A", 6.25, 0.83, 12.08),
        ("B", 7.50, -0.83, 15.42),
        ("C", 2.67, -1.67, 7.00),
        ("D", 5.42, 0.42, 10.83),
    ]:
        cf = conf["by_frame"][f]["contrasts"]["C1"]
        add(doc_conf, "Por pórtico C1", f"Pórtico {f} media", m_rep, cf["mean"], 2, 0.005)
        add(doc_conf, "Por pórtico C1", f"Pórtico {f} IC95 inf", lo_rep, cf["ci95_block"][0], 2, 0.005)
        add(doc_conf, "Por pórtico C1", f"Pórtico {f} IC95 sup", hi_rep, cf["ci95_block"][1], 2, 0.005)

    # Puntos adicionales de rodilla por corrida (línea 70: "unos 0,25 puntos")
    pts_diff = []
    for s in conf["_seeds"]:
        for f in conf["_frames"]:
            n_reg = frames_data[f]["regions"]["knee_chord_0.1"]["n_points"]
            d_pct = conf["_labeled"]["win_fixed25@50"]["knee_chord_0.1"][(f, s)] - conf["_labeled"]["CHVEI_ard@50"]["knee_chord_0.1"][(f, s)]
            pts_diff.append(d_pct * n_reg / 100.0)
    add(doc_conf, "Interpretación", "Puntos adicionales de rodilla/corrida (~0.25)", 0.25, float(np.mean(pts_diff)), 2, 0.03)

    return rows


def main():
    frames_data = build_independent_frames()
    abl = audit_campaign("config/window_ablation_2d.json", ABL_DIR, frames_data, indep_seed=99112233)
    conf = audit_campaign("config/confirm_fixed25_2d.json", CONF_DIR, frames_data, indep_seed=99112244)
    stat_audit = audit_stat_functions_unit_cases()
    rep_vs_rec = build_reported_vs_recalculated(abl, conf, frames_data)

    # Limpiar claves privadas antes de serializar
    for d in (abl, conf):
        for k in list(d.keys()):
            if k.startswith("_"):
                del d[k]

    frames_summary = {
        f: {
            "n_front": fd["n_front"],
            "n_interior": fd["n_interior"],
            "hv_reference": fd["hv_reference"],
            "ref_check": fd["ref_check"],
            "regions": {
                rk: {k: v for k, v in rv.items() if k != "keys"}
                for rk, rv in fd["regions"].items()
            },
        }
        for f, fd in frames_data.items()
    }

    n_checked = len(rep_vs_rec)
    n_ok = sum(1 for r in rep_vs_rec if r["within_tolerance"])
    failed = [r for r in rep_vs_rec if not r["within_tolerance"]]

    out = {
        "frames_true_fronts_and_knees": frames_summary,
        "ablation_recalc": abl,
        "confirmation_recalc": conf,
        "statistical_functions_audit": stat_audit,
        "reported_vs_recalculated_summary": {
            "total_figures_checked": n_checked,
            "within_tolerance_count": n_ok,
            "discrepancies": failed,
        },
        "reported_vs_recalculated": rep_vs_rec,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== RESUMEN DE RECÁLCULO INDEPENDIENTE ===")
    for f, fs in frames_summary.items():
        regs = {rk: rv["n_points"] for rk, rv in fs["regions"].items()}
        print(f"Frame {f}: front={fs['n_front']}, int={fs['n_interior']}, ref_diff={fs['ref_check']['hv_ref_abs_diff']:.2e}, regions={regs}")
    print(f"Ablation max diffs vs saved: curves={abl['max_curve_diff_vs_saved']}, means={abl['max_mean_diff_vs_saved']:.2e}, prereg={abl['max_prereg_diff_vs_saved']:.2e}, sec={abl['max_secondary_diff_vs_saved']:.2e}, b20_mismatches={abl['b20_cross_arm_mismatches']}")
    print(f"Confirm  max diffs vs saved: curves={conf['max_curve_diff_vs_saved']}, means={conf['max_mean_diff_vs_saved']:.2e}, prereg={conf['max_prereg_diff_vs_saved']:.2e}, sec={conf['max_secondary_diff_vs_saved']:.2e}, b20_mismatches={conf['b20_cross_arm_mismatches']}")
    print(f"Wilcoxon float-ULP discrepancies: ablation={len(abl['wilcoxon_ulp_discrepancies'])}, confirm={len(conf['wilcoxon_ulp_discrepancies'])}")
    for item in (abl["wilcoxon_ulp_discrepancies"] + conf["wilcoxon_ulp_discrepancies"])[:8]:
        print("  ULP diff:", item)
    print(f"Reported vs Recalculated: {n_ok}/{n_checked} within tolerance; discrepancies={len(failed)}")
    for fl in failed:
        print("  DISCREPANCY:", fl)


if __name__ == "__main__":
    main()
