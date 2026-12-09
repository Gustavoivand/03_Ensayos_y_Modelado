"""Auditoría de fugas (NaN), rachet de ventana fija, GP-ARD, equidad de competidores, validez y coherencia global.

No modifica ningún archivo fuera de `docs-local/auditoria-confirmacion-2d/`.
"""
from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path
import numpy as np

TESIS_ROOT = Path(__file__).resolve().parents[3]
ENSAYOS = TESIS_ROOT / "03_Ensayos_y_Modelado"
sys.path.insert(0, str(ENSAYOS))

from src.experiments.geometry_ablation import front_indices, select_mix_c_anchor
from src.ml.gp_ard import GPARD, _d2, _matern52, gp_ard_predict
from src.optimization.geometry import find_knee_point_index
from src.optimization.metrics import hypervolume_2d
from src.optimization.nsga2 import NSGA2Config, NSGA2Optimizer
from tests.orejon_chvei import chvei, gp_predict as gp_iso_predict
from tests.run_planar_oracle_suite import key, load_frame
from tests.run_window_ablation_2d import frame_rng, initial_designs, knee_regions, propose, run_nsga2

AUDIT_DIR = TESIS_ROOT / "docs-local" / "auditoria-confirmacion-2d"
OUT_PATH = AUDIT_DIR / "auditoria_protocolo_validez_coherencia.json"
ABL_DIR = ENSAYOS / "data/results/window_ablation_2d_20261125"
CONF_DIR = ENSAYOS / "data/results/confirm_fixed25_2d_20261125"


# ---------------------------------------------------------------------------
# 1. Prueba canario activa con NaN en oráculo y referencias envenenadas
# ---------------------------------------------------------------------------

def run_poisoned_trajectory(full_data: dict, cfg: dict, arm: str, seed: int, frame: str) -> list[int]:
    """Ejecuta un brazo revelando `mu[i]` únicamente tras consultar `i`; el resto es `NaN` y referencias `None`."""
    spec = cfg["arms"][arm]
    budget = int(spec["budget"])
    n0 = int(cfg["n_initial"])
    init = initial_designs(seed, frame, len(full_data["X"]), n0)

    true_mu = full_data["mu"].copy()
    masked_mu = np.full_like(true_mu, np.nan, dtype=float)
    poisoned = {
        "X": full_data["X"].copy(),
        "mass": full_data["mass"].copy(),
        "mu": masked_mu,
        "front_keys": None,
        "extremes": None,
        "lower": np.array([np.nan, np.nan]),
        "span": np.array([np.nan, np.nan]),
        "hv_ref": np.nan,
    }
    rows = []

    def query(i: int, rule: str, info=None):
        idx = int(i)
        if any(r["design_id"] == idx for r in rows):
            raise RuntimeError(f"Consulta duplicada: {idx}")
        # Revelar únicamente el diseño consultado en este instante
        masked_mu[idx] = float(true_mu[idx])
        mu_val = float(masked_mu[idx])
        if not math.isfinite(mu_val):
            raise RuntimeError("Valor mu no finito tras consulta")
        rows.append({
            "step": len(rows) + 1,
            "design_id": idx,
            "mass": float(poisoned["mass"][idx]),
            "mu": mu_val,
            "rule": rule,
            "info": info,
        })

    if spec["kind"] == "nsga2":
        run_nsga2(poisoned, cfg, spec, seed, frame, init, budget, query)
    else:
        for i in init:
            query(int(i), "initial")
        prev = None
        while len(rows) < budget:
            cand_id, info = propose(poisoned, cfg, rows, arm, seed, frame, prev)
            if math.isnan(float(info.get("score", 0.0))):
                raise RuntimeError(f"Score NaN detectado en {arm} paso {len(rows)+1}")
            if info.get("anchors") is not None:
                prev = info["anchors"]
            query(cand_id, info.get("rule", ""), info)

    return [r["design_id"] for r in rows]


def audit_nan_oracle_leak(abl_cfg: dict, conf_cfg: dict, frames_cache: dict) -> dict:
    abl_checked = 0
    abl_mismatches = 0
    for f in abl_cfg["frames"]:
        for s in abl_cfg["seeds"][:3]:
            for arm in abl_cfg["arms"]:
                abl_checked += 1
                ids_poison = run_poisoned_trajectory(frames_cache[f], abl_cfg, arm, int(s), f)
                saved = json.loads((ABL_DIR / f / str(s) / f"{arm}.json").read_text(encoding="utf-8"))
                ids_saved = [int(r["design_id"]) for r in saved["rows"]]
                if ids_poison != ids_saved:
                    abl_mismatches += 1

    conf_checked = 0
    conf_mismatches = 0
    for f in conf_cfg["frames"]:
        for s in conf_cfg["seeds"][:5]:
            for arm in conf_cfg["arms"]:
                conf_checked += 1
                ids_poison = run_poisoned_trajectory(frames_cache[f], conf_cfg, arm, int(s), f)
                saved = json.loads((CONF_DIR / f / str(s) / f"{arm}.json").read_text(encoding="utf-8"))
                ids_saved = [int(r["design_id"]) for r in saved["rows"]]
                if ids_poison != ids_saved:
                    conf_mismatches += 1

    return {
        "ablation_runs_tested": abl_checked,
        "ablation_mismatches": abl_mismatches,
        "confirmation_runs_tested": conf_checked,
        "confirmation_mismatches": conf_mismatches,
        "total_runs_tested": abl_checked + conf_checked,
        "total_mismatches": abl_mismatches + conf_mismatches,
    }


# ---------------------------------------------------------------------------
# 2. Integridad global (1440 corridas), desacoplamiento y auditoría de radio/piso/trinquete
# ---------------------------------------------------------------------------

def simulate_memoryless_fixed_window(
    full_data: dict, cfg: dict, regions: dict, arm: str, seed: int, frame: str
) -> dict:
    """Ejecuta una ventana fija SIN memoria de `r_applied` previo (`prev_anchors=None` en cada paso):
    garantiza matemáticamente r_t = max(r_0, r_floor_t) en lugar del trinquete max_{s<=t}(r_0, r_floor_s).
    """
    spec = cfg["arms"][arm]
    budget = int(spec["budget"])
    n0 = int(cfg["n_initial"])
    init = initial_designs(seed, frame, len(full_data["X"]), n0)
    rows, observed = [], set()
    front_set = set(full_data["front_keys"])
    curves = {"hv": [], "interior": [], **{f"knee_{k}": [] for k in regions}}

    def query(i: int, rule: str, info=None):
        mu = float(full_data["mu"][i])
        rows.append({"step": len(rows) + 1, "design_id": int(i), "mass": float(full_data["mass"][i]), "mu": mu, "rule": rule, "info": info})
        observed.add(key((full_data["mass"][i], -mu)))
        Y = np.array([(r["mass"], -r["mu"]) for r in rows])
        curves["hv"].append(100.0 * hypervolume_2d((Y - full_data["lower"]) / full_data["span"], cfg["hv_reference"]) / full_data["hv_ref"])
        curves["interior"].append(float(len((front_set - full_data["extremes"]) & observed)))
        for k, reg in regions.items():
            curves[f"knee_{k}"].append(100.0 * len(reg & observed) / len(reg))

    for i in init:
        query(int(i), "initial")
    while len(rows) < budget:
        # `prev_anchors=None` fuerza r_proposed = r_init (0.25 o 0.10) en cada paso, aplicando el piso solo si hace falta hoy
        cand_id, info = propose(full_data, cfg, rows, arm, seed, frame, prev_anchors=None)
        query(cand_id, info.get("rule", ""), info)

    return {"rows": rows, "curves": curves}


def inspect_window_arm(res_dir: Path, cfg: dict, arm: str, nominal_r: float | None) -> dict:
    frames = cfg["frames"]
    seeds = [int(s) for s in cfg["seeds"]]
    total_steps = 0
    window_none_steps = 0
    exact_nominal_steps = 0
    active_floor_min_elig_steps = 0
    active_floor_region_steps = 0
    ratcheted_steps = 0
    ratcheted_runs = []
    floor_runs = set()
    branch_counts = {"knee": 0, "gap": 0, "other": 0}
    fallback_branch_steps = 0
    no_improv_steps = 0
    r_applied_values = []

    # También contar por rama interna (incluso la no sorteada, ya que el estado persiste por rama)
    per_branch_floor_events = {"knee": 0, "gap": 0}
    per_branch_ratchet_events = {"knee": 0, "gap": 0}

    for f in frames:
        for s in seeds:
            traj = json.loads((res_dir / f / str(s) / f"{arm}.json").read_text(encoding="utf-8"))
            post = traj["rows"][20:]
            run_had_ratchet = False
            for r in post:
                total_steps += 1
                if r["rule"] == "no_improvement_max_mean":
                    no_improv_steps += 1
                info = r["info"]
                if info.get("fallback") is not None:
                    fallback_branch_steps += 1
                eff = info.get("effective")
                if eff in ("knee", "gap"):
                    branch_counts[eff] += 1
                else:
                    branch_counts["other"] += 1

                anchors = info.get("anchors") or {}
                if nominal_r is not None:
                    for bname in ("knee", "gap"):
                        b = anchors.get(bname)
                        if b and b.get("available"):
                            ra = float(b["r_applied"])
                            rf = float(b["r_floor"])
                            brule = str(b.get("rule", ""))
                            if "+floor_min_eligible" in brule and ra > nominal_r + 1e-12:
                                per_branch_floor_events[bname] += 1
                            elif ra > nominal_r + 1e-12 and rf <= nominal_r + 1e-12:
                                per_branch_ratchet_events[bname] += 1

                w = info.get("active_window")
                if w is None:
                    window_none_steps += 1
                    continue
                ra = float(w["r_applied"])
                r_applied_values.append(ra)
                wrule = str(w.get("rule", ""))

                if "+floor_min_eligible" in wrule:
                    # En ventana fija, verificar si realmente superó nominal_r o empató
                    if nominal_r is None or ra > nominal_r + 1e-12:
                        active_floor_min_elig_steps += 1
                        floor_runs.add((f, s))
                    else:
                        exact_nominal_steps += 1
                elif "+floor_region" in wrule:
                    active_floor_region_steps += 1
                elif nominal_r is not None:
                    if abs(ra - nominal_r) <= 1e-12:
                        exact_nominal_steps += 1
                    elif ra > nominal_r + 1e-12:
                        ratcheted_steps += 1
                        run_had_ratchet = True
            if run_had_ratchet:
                ratcheted_runs.append((f, s))

    arr_r = np.asarray(r_applied_values, dtype=float)
    return {
        "arm": arm,
        "nominal_radius": nominal_r,
        "total_post_init_steps": total_steps,
        "window_none_steps": window_none_steps,
        "exact_nominal_steps": exact_nominal_steps,
        "active_floor_min_eligible_steps_above_nominal": active_floor_min_elig_steps,
        "active_floor_runs_count": len(floor_runs),
        "active_floor_region_steps": active_floor_region_steps,
        "ratcheted_steps_above_nominal_without_active_floor": ratcheted_steps,
        "ratcheted_runs_count": len(ratcheted_runs),
        "ratcheted_runs_list": [{"frame": f, "seed": s} for f, s in ratcheted_runs],
        "per_branch_floor_events_above_nominal": per_branch_floor_events,
        "per_branch_ratchet_events": per_branch_ratchet_events,
        "effective_branch_counts": branch_counts,
        "fallback_branch_steps": fallback_branch_steps,
        "no_improvement_max_mean_steps": no_improv_steps,
        "r_applied_min": float(arr_r.min()) if len(arr_r) else None,
        "r_applied_median": float(np.median(arr_r)) if len(arr_r) else None,
        "r_applied_mean": float(arr_r.mean()) if len(arr_r) else None,
        "r_applied_max": float(arr_r.max()) if len(arr_r) else None,
    }


def audit_protocol_and_fixed_window_ratchet(
    abl_cfg: dict, conf_cfg: dict, frames_cache: dict, regions_cache: dict
) -> dict:
    # 1. Integridad global en las 1440 trayectorias
    integrity = {}
    for label, cfg, rdir in [
        ("ablation", abl_cfg, ABL_DIR),
        ("confirmation", conf_cfg, CONF_DIR),
    ]:
        dup_runs = 0
        wrong_budget_runs = 0
        unshared_init_pairs = 0
        cross_frame_overlaps = []
        cross_frame_jaccards = []
        arms = list(cfg["arms"].keys())

        for s in cfg["seeds"]:
            init_by_frame = {}
            for f in cfg["frames"]:
                inits_this_pair = []
                for arm in arms:
                    d = json.loads((rdir / f / str(s) / f"{arm}.json").read_text(encoding="utf-8"))
                    ids = [int(r["design_id"]) for r in d["rows"]]
                    if len(set(ids)) != len(ids):
                        dup_runs += 1
                    if len(ids) != int(cfg["arms"][arm]["budget"]):
                        wrong_budget_runs += 1
                    inits_this_pair.append(ids[:20])
                if not all(x == inits_this_pair[0] for x in inits_this_pair[1:]):
                    unshared_init_pairs += 1
                init_by_frame[f] = set(inits_this_pair[0])

            flist = cfg["frames"]
            for i in range(len(flist)):
                for j in range(i + 1, len(flist)):
                    sa, sb = init_by_frame[flist[i]], init_by_frame[flist[j]]
                    cross_frame_overlaps.append(len(sa & sb))
                    cross_frame_jaccards.append(len(sa & sb) / len(sa | sb))

        integrity[label] = {
            "duplicate_query_runs": dup_runs,
            "wrong_budget_runs": wrong_budget_runs,
            "unshared_initial_pairs": unshared_init_pairs,
            "cross_frame_initial_overlap_mean": float(np.mean(cross_frame_overlaps)),
            "cross_frame_initial_overlap_expected_random": 20.0 * 20.0 / 625.0,
            "cross_frame_initial_jaccard_mean": float(np.mean(cross_frame_jaccards)),
            "identical_initial_across_any_frame_pair_count": int(sum(1 for ov in cross_frame_overlaps if ov == 20)),
        }

    # 2. Auditoría de radio, piso y trinquete en win_fixed25, win_fixed10 y win_adapt
    w_conf_f25 = inspect_window_arm(CONF_DIR, conf_cfg, "win_fixed25", 0.25)
    w_abl_f25 = inspect_window_arm(ABL_DIR, abl_cfg, "win_fixed25", 0.25)
    w_abl_f10 = inspect_window_arm(ABL_DIR, abl_cfg, "win_fixed10", 0.10)
    w_abl_adapt = inspect_window_arm(ABL_DIR, abl_cfg, "win_adapt", None)

    # 3. Contrafactual exacto sin trinquete (memoria reiniciada r_t = max(r_0, r_floor_t))
    # Reejecutar únicamente los pares afectados (o verificar si cambia algún design_id en los pares con piso/trinquete)
    counterfactual = {}
    for camp_name, cfg, rdir, arm, nom_r, comp_arm in [
        ("confirmation_win_fixed25", conf_cfg, CONF_DIR, "win_fixed25", 0.25, "CHVEI_ard"),
        ("ablation_win_fixed25", abl_cfg, ABL_DIR, "win_fixed25", 0.25, "win_adapt"),
        ("ablation_win_fixed10", abl_cfg, ABL_DIR, "win_fixed10", 0.10, "win_adapt"),
    ]:
        changed_runs = 0
        orig_k01, memless_k01 = [], []
        orig_hv, memless_hv = [], []
        comp_k01, comp_hv = [], []

        for s in cfg["seeds"]:
            for f in cfg["frames"]:
                s_int = int(s)
                d_orig = json.loads((rdir / f / str(s_int) / f"{arm}.json").read_text(encoding="utf-8"))
                d_comp = json.loads((rdir / f / str(s_int) / f"{comp_arm}.json").read_text(encoding="utf-8"))
                comp_k01.append(float(d_comp["curves"]["knee_chord_0.1"][49]))
                comp_hv.append(float(d_comp["curves"]["hv"][49]))

                # Verificar si en algún paso alguna rama superó nom_r (único caso donde prev_anchors=None puede diferir)
                ever_exceeded = False
                for r in d_orig["rows"][20:]:
                    anc = (r["info"] or {}).get("anchors") or {}
                    for bn in ("knee", "gap"):
                        b = anc.get(bn)
                        if b and b.get("available") and float(b["r_applied"]) > nom_r + 1e-12:
                            ever_exceeded = True
                if not ever_exceeded:
                    orig_k01.append(float(d_orig["curves"]["knee_chord_0.1"][49]))
                    memless_k01.append(float(d_orig["curves"]["knee_chord_0.1"][49]))
                    orig_hv.append(float(d_orig["curves"]["hv"][49]))
                    memless_hv.append(float(d_orig["curves"]["hv"][49]))
                else:
                    sim = simulate_memoryless_fixed_window(frames_cache[f], cfg, regions_cache[f], arm, s_int, f)
                    ids_o = [r["design_id"] for r in d_orig["rows"]]
                    ids_m = [r["design_id"] for r in sim["rows"]]
                    if ids_o != ids_m:
                        changed_runs += 1
                    orig_k01.append(float(d_orig["curves"]["knee_chord_0.1"][49]))
                    memless_k01.append(float(sim["curves"]["knee_chord_0.1"][49]))
                    orig_hv.append(float(d_orig["curves"]["hv"][49]))
                    memless_hv.append(float(sim["curves"]["hv"][49]))

        orig_k01_a, mem_k01_a, comp_k01_a = np.array(orig_k01), np.array(memless_k01), np.array(comp_k01)
        orig_hv_a, mem_hv_a, comp_hv_a = np.array(orig_hv), np.array(memless_hv), np.array(comp_hv)
        # IC95 por bloques y p por permutación de signos del contraste corregido (arm_memless - comp, o comp - arm_memless para P1/P2)
        n_s = len(cfg["seeds"])
        n_f = len(cfg["frames"])
        diff_mem_by_seed = (mem_k01_a - comp_k01_a).reshape(n_s, n_f)
        seed_means_cf = diff_mem_by_seed.mean(axis=1)
        rng_cf = np.random.default_rng(20261130)
        idx_cf = rng_cf.integers(0, n_s, size=(20000, n_s))
        ci_cf = np.percentile(seed_means_cf[idx_cf].mean(axis=1), [2.5, 97.5]).tolist()
        flips_cf = rng_cf.choice([-1.0, 1.0], size=(20000, n_s))
        obs_cf = abs(float(seed_means_cf.mean()))
        p_cf = float((np.sum(np.abs((flips_cf @ seed_means_cf) / n_s) >= obs_cf - 1e-12) + 1) / 20001)
        counterfactual[camp_name] = {
            "total_runs": len(orig_k01),
            "runs_with_changed_trajectories": changed_runs,
            "orig_mean_knee_chord_0.1": float(orig_k01_a.mean()),
            "memoryless_mean_knee_chord_0.1": float(mem_k01_a.mean()),
            "orig_mean_hv": float(orig_hv_a.mean()),
            "memoryless_mean_hv": float(mem_hv_a.mean()),
            "comparator": comp_arm,
            "orig_diff_arm_minus_comp_k01": float((orig_k01_a - comp_k01_a).mean()),
            "memoryless_diff_arm_minus_comp_k01": float((mem_k01_a - comp_k01_a).mean()),
            "memoryless_ci95_block_arm_minus_comp_k01": [float(ci_cf[0]), float(ci_cf[1])],
            "memoryless_p_block_perm_k01": p_cf,
            "orig_diff_arm_minus_comp_hv": float((orig_hv_a - comp_hv_a).mean()),
            "memoryless_diff_arm_minus_comp_hv": float((mem_hv_a - comp_hv_a).mean()),
        }

    return {
        "global_integrity": integrity,
        "window_inspections": {
            "confirmation_win_fixed25": w_conf_f25,
            "ablation_win_fixed25": w_abl_f25,
            "ablation_win_fixed10": w_abl_f10,
            "ablation_win_adapt": w_abl_adapt,
        },
        "memoryless_fixed_window_counterfactual": counterfactual,
    }


# ---------------------------------------------------------------------------
# 3. Auditoría de GP-ARD: escalas, verosimilitud, sensibilidad fina y semillas antiguas
# ---------------------------------------------------------------------------

FINE_GRID = tuple(float(v) for v in np.geomspace(0.015, 40.0, 33))


def gp_ard_fine_predict(train: np.ndarray, target: np.ndarray, candidates: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[float], float]:
    """GP Matérn 5/2 con ARD más fino: rejilla de 33 puntos [0.015, 40], 6 barridos coordenados,
    refinamiento continuo por sección áurea coordenada en log-escala y media GLS exacta."""
    X = np.atleast_2d(np.asarray(train, dtype=float))
    y = np.asarray(target, dtype=float).ravel()
    n, dim = X.shape
    ones = np.ones(n, dtype=float)

    def profile_gls(lengths: np.ndarray):
        Z = X / lengths
        K = _matern52(_d2(Z, Z))
        jitter = 1e-8
        for _ in range(6):
            try:
                L = np.linalg.cholesky(K + jitter * np.eye(n))
                break
            except np.linalg.LinAlgError:
                jitter *= 10.0
        else:
            return np.inf, None
        # Media GLS: beta = (1^T K^-1 y) / (1^T K^-1 1)
        u = np.linalg.solve(L, ones)
        v = np.linalg.solve(L, y)
        beta = float((u @ v) / max(float(u @ u), 1e-300))
        w = v - beta * u
        alpha = max(float(w @ w) / n, 1e-300)
        nll = 0.5 * n * math.log(alpha) + float(np.log(np.diag(L)).sum())
        return nll, (lengths.copy(), L, w, alpha, beta)

    best = (np.inf, None)
    for g in FINE_GRID:
        cand = profile_gls(np.full(dim, g))
        if cand[0] < best[0]:
            best = cand
    current = best[1][0].copy()
    for _ in range(6):
        improved = False
        for j in range(dim):
            for g in FINE_GRID:
                if abs(g - current[j]) <= 1e-12:
                    continue
                trial = current.copy()
                trial[j] = g
                cand = profile_gls(trial)
                if cand[0] < best[0] - 1e-12:
                    best, current, improved = cand, trial, True
        if not improved:
            break

    # Refinamiento continuo local por sección áurea en log(l_j) (2 pasadas, 10 pasos por coordenada)
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(2):
        for j in range(dim):
            lo = math.log(max(0.01, current[j] / 1.8))
            hi = math.log(min(60.0, current[j] * 1.8))
            c1 = hi - phi * (hi - lo)
            c2 = lo + phi * (hi - lo)

            def eval_log(lv: float):
                tr = current.copy()
                tr[j] = math.exp(lv)
                return profile_gls(tr)

            r1 = eval_log(c1)
            r2 = eval_log(c2)
            for _ in range(8):
                if r1[0] < r2[0]:
                    hi = c2
                    c2, r2 = c1, r1
                    c1 = hi - phi * (hi - lo)
                    r1 = eval_log(c1)
                else:
                    lo = c1
                    c1, r1 = c2, r2
                    c2 = lo + phi * (hi - lo)
                    r2 = eval_log(c2)
            cand_local = r1 if r1[0] < r2[0] else r2
            if cand_local[0] < best[0] - 1e-12:
                best = cand_local
                current = best[1][0].copy()

    lengths, L, w, alpha, beta = best[1]
    Xc = np.atleast_2d(np.asarray(candidates, dtype=float))
    cross = _matern52(_d2(X / lengths, Xc / lengths))
    proj = np.linalg.solve(L, cross)
    mean = beta + w @ proj
    sd = np.sqrt(alpha * np.maximum(1.0 - np.sum(proj * proj, axis=0), 0.0))
    return mean, sd, lengths.tolist(), float(best[0])


def audit_gp_ard_and_sensitivity(conf_cfg: dict, frames_cache: dict, regions_cache: dict) -> dict:
    # 1. Estadísticas de escalas ARD ajustadas en las 240 corridas de confirmación (CHVEI_ard)
    lengths_by_frame = {f: {"step21": [], "step50": [], "hit_upper_12": 0, "hit_lower_004": 0, "total_coords": 0} for f in conf_cfg["frames"]}
    for f in conf_cfg["frames"]:
        for s in conf_cfg["seeds"]:
            traj = json.loads((CONF_DIR / f / str(int(s)) / "CHVEI_ard.json").read_text(encoding="utf-8"))
            l21 = traj["rows"][20]["info"]["gp_lengths"]
            l50 = traj["rows"][49]["info"]["gp_lengths"]
            lengths_by_frame[f]["step21"].append(l21)
            lengths_by_frame[f]["step50"].append(l50)
            for r in traj["rows"][20:]:
                for val in r["info"]["gp_lengths"]:
                    lengths_by_frame[f]["total_coords"] += 1
                    if abs(float(val) - 12.0) <= 1e-9:
                        lengths_by_frame[f]["hit_upper_12"] += 1
                    if abs(float(val) - 0.04) <= 1e-9:
                        lengths_by_frame[f]["hit_lower_004"] += 1

    scale_summary = {}
    for f, d in lengths_by_frame.items():
        a21 = np.asarray(d["step21"], dtype=float)
        a50 = np.asarray(d["step50"], dtype=float)
        scale_summary[f] = {
            "median_lengths_step21_c1_c2_b1_b2": np.median(a21, axis=0).tolist(),
            "median_lengths_step50_c1_c2_b1_b2": np.median(a50, axis=0).tolist(),
            "mean_lengths_step50_c1_c2_b1_b2": np.mean(a50, axis=0).tolist(),
            "pct_coords_at_upper_bound_12": 100.0 * d["hit_upper_12"] / d["total_coords"],
            "pct_coords_at_lower_bound_004": 100.0 * d["hit_lower_004"] / d["total_coords"],
        }

    # 2. Comparar NLL y RMSE en diseños no observados en 40 pares (10 semillas x 4 pórticos) a B=20 y B=50
    fit_quality = {"B20": {"iso_rmse": [], "ard_def_rmse": [], "ard_fine_rmse": [], "ard_def_nll": [], "ard_fine_nll": []},
                   "B50": {"iso_rmse": [], "ard_def_rmse": [], "ard_fine_rmse": [], "ard_def_nll": [], "ard_fine_nll": []}}
    for f in conf_cfg["frames"]:
        fdata = frames_cache[f]
        Xn = fdata["X"] / fdata["X"].max(axis=0)
        y_all = -fdata["mu"]
        for s in conf_cfg["seeds"][:10]:
            traj = json.loads((CONF_DIR / f / str(int(s)) / "CHVEI_ard.json").read_text(encoding="utf-8"))
            for b_lbl, n_obs in [("B20", 20), ("B50", 50)]:
                ids = np.array([r["design_id"] for r in traj["rows"][:n_obs]], dtype=int)
                avail = np.array([i for i in range(len(Xn)) if i not in set(ids.tolist())], dtype=int)
                m_iso, _, _ = gp_iso_predict(Xn[ids], y_all[ids], Xn[avail], [0.05, 0.1, 0.2, 0.35, 0.55, 0.8, 1.2, 2.0, 4.0])
                gp_def = GPARD(**conf_cfg["gp_ard"]).fit(Xn[ids], y_all[ids])
                m_def, _ = gp_def.predict(Xn[avail])
                m_fine, _, _, nll_fine = gp_ard_fine_predict(Xn[ids], y_all[ids], Xn[avail])

                fit_quality[b_lbl]["iso_rmse"].append(float(np.sqrt(np.mean((m_iso - y_all[avail]) ** 2))))
                fit_quality[b_lbl]["ard_def_rmse"].append(float(np.sqrt(np.mean((m_def - y_all[avail]) ** 2))))
                fit_quality[b_lbl]["ard_fine_rmse"].append(float(np.sqrt(np.mean((m_fine - y_all[avail]) ** 2))))
                fit_quality[b_lbl]["ard_def_nll"].append(float(gp_def.nll_))
                fit_quality[b_lbl]["ard_fine_nll"].append(float(nll_fine))

    fit_summary = {
        b_lbl: {k: float(np.mean(v)) for k, v in d.items()}
        for b_lbl, d in fit_quality.items()
    }

    # 3. Sensibilidad de trayectorias completas con GPARD_fine en submuestra estratificada (12 semillas x 4 pórticos = 48 pares)
    sub_seeds = [int(s) for s in conf_cfg["seeds"][:12]]
    fine_res = {"CHVEI_ard": {"k01": [], "ut01": [], "hv": []}, "win_fixed25": {"k01": [], "ut01": [], "hv": []}}
    def_res = {"CHVEI_ard": {"k01": [], "ut01": [], "hv": []}, "win_fixed25": {"k01": [], "ut01": [], "hv": []}}

    for s in sub_seeds:
        for f in conf_cfg["frames"]:
            fdata = frames_cache[f]
            regs = regions_cache[f]
            Xn = fdata["X"] / fdata["X"].max(axis=0)
            m_lo, m_hi = fdata["mass"].min(), fdata["mass"].max()
            init = initial_designs(s, f, len(Xn), 20)

            for arm in ("CHVEI_ard", "win_fixed25"):
                saved = json.loads((CONF_DIR / f / str(s) / f"{arm}.json").read_text(encoding="utf-8"))
                def_res[arm]["k01"].append(float(saved["curves"]["knee_chord_0.1"][49]))
                def_res[arm]["ut01"].append(float(saved["curves"]["knee_utopia_0.1"][49]))
                def_res[arm]["hv"].append(float(saved["curves"]["hv"][49]))

                # Simular con gp_ard_fine_predict
                rows = [{"step": idx + 1, "design_id": int(i), "mass": float(fdata["mass"][i]), "mu": float(fdata["mu"][i])} for idx, i in enumerate(init)]
                prev = None
                spec = conf_cfg["arms"][arm]
                while len(rows) < 50:
                    step = len(rows) + 1
                    seen = {r["design_id"] for r in rows}
                    avail = np.array([i for i in range(len(Xn)) if i not in seen], dtype=int)
                    chooser = frame_rng(s, f, step, 12)
                    ids = np.array([r["design_id"] for r in rows], dtype=int)
                    target = -np.array([r["mu"] for r in rows], dtype=float)
                    mean, sd, _, _ = gp_ard_fine_predict(Xn[ids], target, Xn[avail])
                    cheap = (fdata["mass"][avail] - m_lo) / (m_hi - m_lo)
                    obs_arr = np.column_stack([(fdata["mass"][ids] - m_lo) / (m_hi - m_lo), target])
                    score = chvei(cheap, mean, sd, obs_arr, np.asarray(conf_cfg["chvei_reference"]))
                    eligible = np.arange(len(avail))
                    if spec["kind"] == "window":
                        Y = np.column_stack([cheap, mean])
                        fr = front_indices(Y)
                        draw = float(frame_rng(s, f, step, 14).random())
                        params = dict(conf_cfg["window_base"], **spec["window"])
                        _, sel = select_mix_c_anchor(Y[fr], draw, frame_rng(s, f, step, 16), 0.0, 1.0, prev_anchors=prev, params=params)
                        prev = sel["anchors"]
                        w = sel["active_window"]
                        if w is not None:
                            ins = np.flatnonzero(np.abs(cheap - w["center"]) <= w["r_applied"] + 1e-12)
                            if len(ins):
                                eligible = ins
                    sub = score[eligible]
                    if sub.max() <= 0:
                        sub = -mean[eligible]
                    j = int(eligible[chooser.choice(np.flatnonzero(sub == sub.max()))])
                    pick = int(avail[j])
                    rows.append({"step": step, "design_id": pick, "mass": float(fdata["mass"][pick]), "mu": float(fdata["mu"][pick])})

                Y_fin = np.array([(r["mass"], -r["mu"]) for r in rows])
                obs_keys = {key((r["mass"], -r["mu"])) for r in rows}
                fine_res[arm]["hv"].append(100.0 * hypervolume_2d((Y_fin - fdata["lower"]) / fdata["span"], conf_cfg["hv_reference"]) / fdata["hv_ref"])
                fine_res[arm]["k01"].append(100.0 * len(regs["chord_0.1"] & obs_keys) / len(regs["chord_0.1"]))
                fine_res[arm]["ut01"].append(100.0 * len(regs["utopia_0.1"] & obs_keys) / len(regs["utopia_0.1"]))

    def_diff_k01 = np.array(def_res["win_fixed25"]["k01"]) - np.array(def_res["CHVEI_ard"]["k01"])
    fine_diff_k01 = np.array(fine_res["win_fixed25"]["k01"]) - np.array(fine_res["CHVEI_ard"]["k01"])

    return {
        "ard_scales_by_frame": scale_summary,
        "surrogate_fit_quality_40pairs": fit_summary,
        "fine_gp_subsample_sensitivity_48pairs": {
            "n_seeds": len(sub_seeds),
            "n_pairs": len(sub_seeds) * 4,
            "default_gp": {
                "CHVEI_ard_k01": float(np.mean(def_res["CHVEI_ard"]["k01"])),
                "win_fixed25_k01": float(np.mean(def_res["win_fixed25"]["k01"])),
                "diff_C1_k01": float(def_diff_k01.mean()),
                "diff_utopia01": float(np.mean(np.array(def_res["win_fixed25"]["ut01"]) - np.array(def_res["CHVEI_ard"]["ut01"]))),
                "diff_hv": float(np.mean(np.array(def_res["win_fixed25"]["hv"]) - np.array(def_res["CHVEI_ard"]["hv"]))),
            },
            "fine_gp_33grid_6sweeps_golden_gls": {
                "CHVEI_ard_k01": float(np.mean(fine_res["CHVEI_ard"]["k01"])),
                "win_fixed25_k01": float(np.mean(fine_res["win_fixed25"]["k01"])),
                "diff_C1_k01": float(fine_diff_k01.mean()),
                "diff_utopia01": float(np.mean(np.array(fine_res["win_fixed25"]["ut01"]) - np.array(fine_res["CHVEI_ard"]["ut01"]))),
                "diff_hv": float(np.mean(np.array(fine_res["win_fixed25"]["hv"]) - np.array(fine_res["CHVEI_ard"]["hv"]))),
            },
        },
    }


def reproduce_old_seed_diagnostic(abl_cfg: dict, frames_cache: dict, regions_cache: dict) -> dict:
    """Reproduce el diagnóstico reportado en Ablacion_Ventana_2D_20261125.md líneas 68-72 (10 primeras semillas antiguas)."""
    grad = json.loads((ENSAYOS / "config/geometria_20261103/gradient_v2.json").read_text(encoding="utf-8"))
    old_seeds = [int(s) for s in grad["seeds"][:10]]
    res = {arm: {"k01": [], "hv": []} for arm in ("CHVEI_ard", "win_adapt", "win_fixed25")}

    # Comparar también el NLL del GP grueso de la revisión previa (9 puntos [0.05..5.0], 2 barridos, arranque fijo 1.0)
    coarse_grid = tuple(float(v) for v in np.geomspace(0.05, 5.0, 9))
    nll_coarse_b20, nll_ard17_b20 = [], []
    rmse_coarse_b20, rmse_ard17_b20 = [], []

    for f in abl_cfg["frames"]:
        fdata = frames_cache[f]
        regs = regions_cache[f]
        Xn = fdata["X"] / fdata["X"].max(axis=0)
        y_all = -fdata["mu"]

        for s in old_seeds:
            init = [int(i) for i in grad["initial"][f][str(s)]]
            # Comparar ajuste en B=20
            avail0 = np.array([i for i in range(len(Xn)) if i not in set(init)], dtype=int)
            gp17 = GPARD(sweeps=3).fit(Xn[init], y_all[init])
            m17, _ = gp17.predict(Xn[avail0])
            nll_ard17_b20.append(float(gp17.nll_))
            rmse_ard17_b20.append(float(np.sqrt(np.mean((m17 - y_all[avail0]) ** 2))))

            # Emular el GP de arranque fijo l=1.0, 2 barridos, rejilla 9 puntos [0.05, 5.0]
            gp_c = GPARD(grid=coarse_grid, sweeps=2)
            gp_c.X, gp_c.center = Xn[init], float(y_all[init].mean())
            gp_c.y = y_all[init] - gp_c.center
            best_c = gp_c._profile(np.ones(4, dtype=float))
            curr_c = best_c[1][0].copy()
            for _ in range(2):
                for j in range(4):
                    for g in coarse_grid:
                        tr = curr_c.copy()
                        tr[j] = g
                        cand = gp_c._profile(tr)
                        if cand[0] < best_c[0] - 1e-12:
                            best_c, curr_c = cand, tr
            gp_c.nll_ = best_c[0]
            gp_c.lengths_, gp_c.L_, gp_c.w_, gp_c.alpha_ = best_c[1]
            mc, _ = gp_c.predict(Xn[avail0])
            nll_coarse_b20.append(float(gp_c.nll_))
            rmse_coarse_b20.append(float(np.sqrt(np.mean((mc - y_all[avail0]) ** 2))))

            for arm in ("CHVEI_ard", "win_adapt", "win_fixed25"):
                rows = [{"step": idx + 1, "design_id": int(i), "mass": float(fdata["mass"][i]), "mu": float(fdata["mu"][i])} for idx, i in enumerate(init)]
                prev = None
                while len(rows) < 50:
                    pick, info = propose(fdata, abl_cfg, rows, arm, s, f, prev)
                    if info.get("anchors") is not None:
                        prev = info["anchors"]
                    rows.append({"step": len(rows) + 1, "design_id": pick, "mass": float(fdata["mass"][pick]), "mu": float(fdata["mu"][pick])})
                Y_fin = np.array([(r["mass"], -r["mu"]) for r in rows])
                obs_keys = {key((r["mass"], -r["mu"])) for r in rows}
                res[arm]["hv"].append(100.0 * hypervolume_2d((Y_fin - fdata["lower"]) / fdata["span"], abl_cfg["hv_reference"]) / fdata["hv_ref"])
                res[arm]["k01"].append(100.0 * len(regs["chord_0.1"] & obs_keys) / len(regs["chord_0.1"]))

    return {
        "n_pairs": 40,
        "reported_in_ablation_doc": {
            "CHVEI_ard_k01": 28.38,
            "win_adapt_k01": 29.88,
            "CHVEI_ard_hv": 94.46,
            "win_adapt_hv": 89.09,
        },
        "reproduced_exact": {
            "CHVEI_ard_k01": float(np.mean(res["CHVEI_ard"]["k01"])),
            "win_adapt_k01": float(np.mean(res["win_adapt"]["k01"])),
            "win_fixed25_k01": float(np.mean(res["win_fixed25"]["k01"])),
            "CHVEI_ard_hv": float(np.mean(res["CHVEI_ard"]["hv"])),
            "win_adapt_hv": float(np.mean(res["win_adapt"]["hv"])),
            "win_fixed25_hv": float(np.mean(res["win_fixed25"]["hv"])),
        },
        "surrogate_comparison_at_B20_40pairs": {
            "coarse_9grid_fixed1_mean_nll": float(np.mean(nll_coarse_b20)),
            "ard_17grid_isoinit_mean_nll": float(np.mean(nll_ard17_b20)),
            "coarse_9grid_fixed1_mean_rmse": float(np.mean(rmse_coarse_b20)),
            "ard_17grid_isoinit_mean_rmse": float(np.mean(rmse_ard17_b20)),
        },
    }


# ---------------------------------------------------------------------------
# 4. Equidad de CHVEI (referencia 0,0 y empates) y sensibilidad de NSGA-II
# ---------------------------------------------------------------------------

def audit_chvei_and_nsga2(conf_cfg: dict, frames_cache: dict, regions_cache: dict) -> dict:
    # 1. Consultas al diseño de masa mínima (cheap == 0.0, design_id == 0) y regla de respaldo en Confirmación
    chvei_stats = {arm: {"min_mass_in_init": 0, "min_mass_queried_post": 0, "min_mass_step21": 0, "no_improv_steps": 0}
                   for arm in ("CHVEI_ard", "win_fixed25")}
    for f in conf_cfg["frames"]:
        fdata = frames_cache[f]
        m_min = fdata["mass"].min()
        min_ids = set(np.flatnonzero(np.isclose(fdata["mass"], m_min, atol=1e-12)).tolist())
        for s in conf_cfg["seeds"]:
            for arm in ("CHVEI_ard", "win_fixed25"):
                traj = json.loads((CONF_DIR / f / str(int(s)) / f"{arm}.json").read_text(encoding="utf-8"))
                init_ids = {int(r["design_id"]) for r in traj["rows"][:20]}
                post = traj["rows"][20:]
                if init_ids & min_ids:
                    chvei_stats[arm]["min_mass_in_init"] += 1
                else:
                    steps = [int(r["step"]) for r in post if int(r["design_id"]) in min_ids]
                    if steps:
                        chvei_stats[arm]["min_mass_queried_post"] += 1
                        if min(steps) == 21:
                            chvei_stats[arm]["min_mass_step21"] += 1
                for r in post:
                    if r["rule"] == "no_improvement_max_mean":
                        chvei_stats[arm]["no_improv_steps"] += 1

    # 2. Sensibilidad etiquetada de NSGA-II en 30 semillas x 4 pórticos = 120 pares de Confirmación
    sub_seeds = [int(s) for s in conf_cfg["seeds"][:30]]
    nsga_grid = []
    for pop_sz in (8, 10, 14, 20):
        for mut_p in (0.15, 0.25, 0.35):
            k50, k125, hv50, hv125 = [], [], [], []
            spec = {"pop_size": pop_sz, "crossover_prob": 0.9, "mutation_prob": mut_p}
            for s in sub_seeds:
                for f in conf_cfg["frames"]:
                    fdata = frames_cache[f]
                    regs = regions_cache[f]
                    init = initial_designs(s, f, len(fdata["X"]), 20)
                    q_ids = []
                    run_nsga2(fdata, conf_cfg, spec, s, f, init, 125, lambda idx, _r, _info=None: q_ids.append(int(idx)))
                    for b, kl, hvl in [(50, k50, hv50), (125, k125, hv125)]:
                        sub_ids = q_ids[:b]
                        Y_sub = np.column_stack([fdata["mass"][sub_ids], -fdata["mu"][sub_ids]])
                        obs_k = {key((fdata["mass"][i], -fdata["mu"][i])) for i in sub_ids}
                        kl.append(100.0 * len(regs["chord_0.1"] & obs_k) / len(regs["chord_0.1"]))
                        hvl.append(100.0 * hypervolume_2d((Y_sub - fdata["lower"]) / fdata["span"], conf_cfg["hv_reference"]) / fdata["hv_ref"])
            nsga_grid.append({
                "pop_size": pop_sz,
                "mutation_prob": mut_p,
                "knee_chord_0.1_at_50": float(np.mean(k50)),
                "hv_at_50": float(np.mean(hv50)),
                "knee_chord_0.1_at_125": float(np.mean(k125)),
                "hv_at_125": float(np.mean(hv125)),
            })

    return {
        "chvei_reference_and_fallback_stats_240runs": chvei_stats,
        "nsga2_hyperparameter_sensitivity_120pairs": nsga_grid,
    }


# ---------------------------------------------------------------------------
# 5. Validez de constructo, descomposición espacial de HV, potencia y alcance entre pórticos
# ---------------------------------------------------------------------------

def build_extra_compromise_regions(frames_cache: dict) -> dict:
    """Construye 3 definiciones no circulares adicionales de región de compromiso en Z_f normalizado."""
    extra = {}
    for f, fdata in frames_cache.items():
        ref = json.loads((ENSAYOS / "data/results/geometria_gradient_v2_run/analysis" / f"reference_{f}.json").read_text(encoding="utf-8"))
        F = np.asarray(ref["front"], dtype=float)
        F = F[np.argsort(F[:, 0])]
        Z = (F - F.min(axis=0)) / (F.max(axis=0) - F.min(axis=0))

        # 1. Tchebycheff L_inf no ponderado: min_i max(z1, z2)
        i_tcheb = int(np.argmin(np.max(Z, axis=1)))
        # 2. Producto de Nash desde nadir (1, 1): max_i (1 - z1)*(1 - z2)
        i_nash = int(np.argmax((1.0 - Z[:, 0]) * (1.0 - Z[:, 1])))
        # 3. Ángulo reflejo / máxima ganancia marginal combinada de Branke et al. (2004) en interiores
        reflex_scores = np.full(len(Z), -np.inf)
        for i in range(1, len(Z) - 1):
            v_left = Z[i - 1] - Z[i]   # dx < 0, dy > 0
            v_right = Z[i + 1] - Z[i]  # dx > 0, dy < 0
            # Producto cruzado v_right x v_left mide convexidad hacia el origen
            cross = v_right[0] * v_left[1] - v_right[1] * v_left[0]
            denom = max(np.linalg.norm(v_left) * np.linalg.norm(v_right), 1e-12)
            reflex_scores[i] = cross / denom
        i_reflex = int(np.argmax(reflex_scores))

        extra[f] = {}
        for name, k_idx in [("tchebycheff", i_tcheb), ("nash", i_nash), ("reflex_angle", i_reflex)]:
            for rho in (0.1, 0.2):
                pts_in = np.flatnonzero(np.linalg.norm(Z - Z[k_idx], axis=1) <= rho + 1e-12)
                extra[f][f"{name}_{rho}"] = {
                    "knee_index": k_idx,
                    "knee_z": Z[k_idx].tolist(),
                    "n_points": int(len(pts_in)),
                    "keys": {key(F[idx]) for idx in pts_in},
                }
    return extra


def hv_band_contributions(pts_norm: np.ndarray, ref_y: float = 1.1) -> list[float]:
    """Descompone exactamente el HV 2D con referencia (1.1, 1.1) en 4 bandas de masa normalizada."""
    bands = [(0.0, 0.25), (0.25, 0.50), (0.50, 0.75), (0.75, 1.10)]
    valid = pts_norm[(pts_norm[:, 0] <= 1.1) & (pts_norm[:, 1] <= ref_y)]
    if len(valid) == 0:
        return [0.0, 0.0, 0.0, 0.0]
    # Ordenar por x creciente y construir escalera envolvente inferior y(x) = min_{x_i <= x} y_i
    order = np.argsort(valid[:, 0])
    xs = valid[order, 0]
    ys = np.minimum.accumulate(valid[order, 1])

    # Puntos de quiebre en [0, 1.1]
    breaks = sorted(set([0.0, 0.25, 0.50, 0.75, 1.10] + [float(np.clip(x, 0.0, 1.10)) for x in xs]))
    out = [0.0, 0.0, 0.0, 0.0]
    for a, b in zip(breaks[:-1], breaks[1:]):
        if b <= a + 1e-15:
            continue
        mid = 0.5 * (a + b)
        mask = xs <= mid
        if not np.any(mask):
            continue
        y_env = float(ys[mask][-1])
        area = (b - a) * max(0.0, ref_y - y_env)
        for bi, (blo, bhi) in enumerate(bands):
            if mid >= blo and mid <= bhi:
                out[bi] += area
                break
    return out


def audit_validity_and_coherence(abl_cfg: dict, conf_cfg: dict, frames_cache: dict) -> dict:
    extra_regs = build_extra_compromise_regions(frames_cache)
    rng = np.random.default_rng(20261129)

    # 1. Evaluar las 3 definiciones no circulares adicionales en Confirmación (240 pares) y Ablación (120 pares)
    extra_confirm = {}
    for m_name in ("tchebycheff_0.1", "tchebycheff_0.2", "nash_0.1", "nash_0.2", "reflex_angle_0.1", "reflex_angle_0.2"):
        by_seed = []
        f25_vals, chv_vals = [], []
        for s in conf_cfg["seeds"]:
            row = []
            for f in conf_cfg["frames"]:
                rk = extra_regs[f][m_name]["keys"]
                d_f25 = json.loads((CONF_DIR / f / str(int(s)) / "win_fixed25.json").read_text(encoding="utf-8"))
                d_chv = json.loads((CONF_DIR / f / str(int(s)) / "CHVEI_ard.json").read_text(encoding="utf-8"))
                k_f25 = {key((r["mass"], -r["mu"])) for r in d_f25["rows"]}
                k_chv = {key((r["mass"], -r["mu"])) for r in d_chv["rows"]}
                v_f25 = 100.0 * len(rk & k_f25) / len(rk)
                v_chv = 100.0 * len(rk & k_chv) / len(rk)
                f25_vals.append(v_f25)
                chv_vals.append(v_chv)
                row.append(v_f25 - v_chv)
            by_seed.append(row)
        seed_means = np.mean(by_seed, axis=1)
        idx = rng.integers(0, len(seed_means), size=(20000, len(seed_means)))
        lo, hi = np.percentile(seed_means[idx].mean(axis=1), [2.5, 97.5])
        flips = rng.choice([-1.0, 1.0], size=(20000, len(seed_means)))
        obs = abs(float(seed_means.mean()))
        p_perm = float((np.sum(np.abs((flips @ seed_means) / len(seed_means)) >= obs - 1e-12) + 1) / 20001)
        extra_confirm[m_name] = {
            "region_sizes_ABCD": [extra_regs[f][m_name]["n_points"] for f in conf_cfg["frames"]],
            "win_fixed25_mean": float(np.mean(f25_vals)),
            "CHVEI_ard_mean": float(np.mean(chv_vals)),
            "diff_mean": float(seed_means.mean()),
            "ci95_block": [float(lo), float(hi)],
            "p_block_perm": p_perm,
        }

    # 2. Descomposición espacial del sacrificio de HV en Confirmación (win_fixed25 - CHVEI_ard) y Ablación (win_adapt - CHVEI_ard)
    hv_decomp = {}
    for label, cfg, rdir, arm_a, arm_b in [
        ("confirm_fixed25_minus_chvei", conf_cfg, CONF_DIR, "win_fixed25", "CHVEI_ard"),
        ("ablation_adapt_minus_chvei", abl_cfg, ABL_DIR, "win_adapt", "CHVEI_ard"),
        ("ablation_adapt_minus_fixed25", abl_cfg, ABL_DIR, "win_adapt", "win_fixed25"),
    ]:
        band_diffs = []
        for s in cfg["seeds"]:
            for f in cfg["frames"]:
                fdata = frames_cache[f]
                da = json.loads((rdir / f / str(int(s)) / f"{arm_a}.json").read_text(encoding="utf-8"))
                db = json.loads((rdir / f / str(int(s)) / f"{arm_b}.json").read_text(encoding="utf-8"))
                Ya = (np.array([(r["mass"], -r["mu"]) for r in da["rows"]]) - fdata["lower"]) / fdata["span"]
                Yb = (np.array([(r["mass"], -r["mu"]) for r in db["rows"]]) - fdata["lower"]) / fdata["span"]
                ba = 100.0 * np.array(hv_band_contributions(Ya)) / fdata["hv_ref"]
                bb = 100.0 * np.array(hv_band_contributions(Yb)) / fdata["hv_ref"]
                band_diffs.append(ba - bb)
        mean_bd = np.mean(band_diffs, axis=0)
        total_diff = float(np.sum(mean_bd))
        hv_decomp[label] = {
            "total_hv_diff_pp": total_diff,
            "bands_pp": {
                "light_0.00_0.25": float(mean_bd[0]),
                "mid_light_0.25_0.50": float(mean_bd[1]),
                "mid_heavy_0.50_0.75": float(mean_bd[2]),
                "heavy_ductile_0.75_1.10": float(mean_bd[3]),
            },
            "pct_of_loss_in_heavy_band": float(100.0 * mean_bd[3] / total_diff) if abs(total_diff) > 1e-9 else 0.0,
        }

    # 3. Correlación entre pórticos, inferencia tratando pórticos como efecto aleatorio (df=3) y efecto en puntos/corrida
    c1_mat = np.zeros((len(conf_cfg["seeds"]), 4), dtype=float)
    pts_diff_list = []
    for si, s in enumerate(conf_cfg["seeds"]):
        for fi, f in enumerate(conf_cfg["frames"]):
            n_reg = 5 if f == "C" else 4
            d_f25 = json.loads((CONF_DIR / f / str(int(s)) / "win_fixed25.json").read_text(encoding="utf-8"))
            d_chv = json.loads((CONF_DIR / f / str(int(s)) / "CHVEI_ard.json").read_text(encoding="utf-8"))
            diff_pct = float(d_f25["curves"]["knee_chord_0.1"][49]) - float(d_chv["curves"]["knee_chord_0.1"][49])
            c1_mat[si, fi] = diff_pct
            pts_diff_list.append(round(diff_pct * n_reg / 100.0))

    corr_mat = np.corrcoef(c1_mat, rowvar=False)
    off_diag_corrs = [float(corr_mat[i, j]) for i in range(4) for j in range(i + 1, 4)]

    frame_means = c1_mat.mean(axis=0)  # (4,)
    grand_mean = float(frame_means.mean())
    se_across_frames = float(np.std(frame_means, ddof=1) / math.sqrt(4.0))
    t_stat_df3 = grand_mean / se_across_frames
    # Cuantil exacto t_{0.975, df=3} = 3.182446305284263 y CDF bilateral exacta para df=3:
    # Para df=3, CDF(t) = 1/2 + (1/pi)*(t / (1 + t^2/3) * sqrt(1/3) + arctan(t / sqrt(3)))
    t_crit_df3 = 3.182446305284263
    u = abs(t_stat_df3) / math.sqrt(3.0)
    cdf_df3 = 0.5 + (u / (1.0 + u * u) + math.atan(u)) / math.pi
    p_two_sided_df3 = 2.0 * (1.0 - cdf_df3)

    # Heterogeneidad Q de Cochran entre los 4 pórticos
    frame_ses = np.std(c1_mat, axis=0, ddof=1) / math.sqrt(len(conf_cfg["seeds"]))
    weights = 1.0 / (frame_ses ** 2)
    fixed_meta_mean = float(np.sum(weights * frame_means) / np.sum(weights))
    cochran_Q = float(np.sum(weights * (frame_means - fixed_meta_mean) ** 2))
    i_squared_pct = max(0.0, 100.0 * (cochran_Q - 3.0) / cochran_Q)

    # Distribución de saltos discretos en puntos de rodilla por corrida (240 pares)
    unique_pts, counts_pts = np.unique(pts_diff_list, return_counts=True)
    pts_hist = {str(int(k)): int(v) for k, v in zip(unique_pts, counts_pts)}

    # 4. Potencia estadística de la Ablación (n=30 semillas) y consistencia Ablación vs Confirmación
    abl_seed_means = {}
    for cid, arm_a, arm_b in [("P1", "win_adapt", "win_fixed25"), ("P2", "win_adapt", "win_fixed10"), ("P3", "win_adapt", "CHVEI_ard"), ("posthoc_f25_chvei", "win_fixed25", "CHVEI_ard")]:
        sm = []
        for s in abl_cfg["seeds"]:
            vals = []
            for f in abl_cfg["frames"]:
                da = json.loads((ABL_DIR / f / str(int(s)) / f"{arm_a}.json").read_text(encoding="utf-8"))
                db = json.loads((ABL_DIR / f / str(int(s)) / f"{arm_b}.json").read_text(encoding="utf-8"))
                vals.append(float(da["curves"]["knee_chord_0.1"][49]) - float(db["curves"]["knee_chord_0.1"][49]))
            sm.append(np.mean(vals))
        arr_sm = np.asarray(sm, dtype=float)
        se30 = float(np.std(arr_sm, ddof=1) / math.sqrt(30.0))
        # MDE al 80% de potencia: bilateral alpha=0.05 (z=1.96+0.8416=2.8016) y Holm m=3 alpha=0.05/3 (z=2.394+0.8416=3.2356)
        # Con t de Student df=29: t_{0.975,29}=2.045, t_{0.9917,29}=2.541; t_{0.80,29}=0.854
        mde_alpha05 = (2.0452 + 0.8542) * se30
        mde_holm3 = (2.5409 + 0.8542) * se30
        # Potencia para detectar un efecto verdadero de 5.46 pp (el estimado en confirmación)
        ncp_546 = 5.46 / se30
        pow_alpha05_for_546 = 0.5 * math.erfc((2.0452 - ncp_546) / math.sqrt(2.0))
        pow_holm3_for_546 = 0.5 * math.erfc((2.5409 - ncp_546) / math.sqrt(2.0))
        abl_seed_means[cid] = {
            "mean_pp": float(arr_sm.mean()),
            "sd_seed_block_pp": float(np.std(arr_sm, ddof=1)),
            "se_n30_pp": se30,
            "mde_80pct_alpha05_pp": mde_alpha05,
            "mde_80pct_holm3_pp": mde_holm3,
            "power_for_5.46pp_at_alpha05": pow_alpha05_for_546,
            "power_for_5.46pp_at_holm3": pow_holm3_for_546,
        }

    se_conf_c1 = float(np.std(c1_mat.mean(axis=1), ddof=1) / math.sqrt(60.0))
    se_abl_ph = abl_seed_means["posthoc_f25_chvei"]["se_n30_pp"]
    diff_between_campaigns = grand_mean - abl_seed_means["posthoc_f25_chvei"]["mean_pp"]
    se_diff_campaigns = math.hypot(se_conf_c1, se_abl_ph)
    z_consistency = diff_between_campaigns / se_diff_campaigns
    p_consistency = math.erfc(abs(z_consistency) / math.sqrt(2.0))

    return {
        "extra_noncircular_compromise_confirm_240pairs": extra_confirm,
        "spatial_hv_decomposition": hv_decomp,
        "effect_size_and_random_frames_confirm": {
            "mean_additional_knee_points_per_run": float(np.mean(pts_diff_list)),
            "net_additional_knee_points_total_240runs": int(np.sum(pts_diff_list)),
            "discrete_point_diff_histogram_240runs": pts_hist,
            "cross_frame_c1_correlations": off_diag_corrs,
            "cross_frame_c1_correlation_mean": float(np.mean(off_diag_corrs)),
            "frame_means_ABCD_pp": frame_means.tolist(),
            "random_frame_df3_inference": {
                "mean_pp": grand_mean,
                "se_across_4_frames_pp": se_across_frames,
                "t_stat_df3": t_stat_df3,
                "ci95_df3_pp": [grand_mean - t_crit_df3 * se_across_frames, grand_mean + t_crit_df3 * se_across_frames],
                "p_two_sided_df3": p_two_sided_df3,
                "cochran_Q_df3": cochran_Q,
                "I_squared_pct": i_squared_pct,
            },
        },
        "ablation_power_and_cross_campaign_consistency": {
            "ablation_n30_power_table": abl_seed_means,
            "confirmation_c1_se_n60_pp": se_conf_c1,
            "confirm_minus_ablation_fixed25_vs_chvei_pp": diff_between_campaigns,
            "se_of_campaign_difference_pp": se_diff_campaigns,
            "z_consistency": z_consistency,
            "p_consistency_two_sided": p_consistency,
        },
    }


def main():
    abl_cfg = json.loads((ENSAYOS / "config/window_ablation_2d.json").read_text(encoding="utf-8"))
    conf_cfg = json.loads((ENSAYOS / "config/confirm_fixed25_2d.json").read_text(encoding="utf-8"))

    frames_cache = {f: load_frame(conf_cfg, f) for f in conf_cfg["frames"]}
    regions_cache = {f: knee_regions(conf_cfg, f)[0] for f in conf_cfg["frames"]}

    print("1/5 Poisoned NaN canary test...")
    nan_leak = audit_nan_oracle_leak(abl_cfg, conf_cfg, frames_cache)
    print("  ->", nan_leak)

    print("2/5 Global protocol & fixed-window ratchet audit...")
    proto_ratchet = audit_protocol_and_fixed_window_ratchet(abl_cfg, conf_cfg, frames_cache, regions_cache)
    print("  -> Ratchet summary:", {
        k: {
            "floor_steps": v["active_floor_min_eligible_steps_above_nominal"],
            "ratchet_steps": v["ratcheted_steps_above_nominal_without_active_floor"],
            "ratchet_runs": v["ratcheted_runs_count"],
        }
        for k, v in proto_ratchet["window_inspections"].items()
    })
    print("  -> Memoryless counterfactual:", proto_ratchet["memoryless_fixed_window_counterfactual"])

    print("3/5 GP-ARD scales, NLL/RMSE & fine optimization sensitivity...")
    gp_audit = audit_gp_ard_and_sensitivity(conf_cfg, frames_cache, regions_cache)
    print("  -> Fit quality:", gp_audit["surrogate_fit_quality_40pairs"])
    print("  -> Fine GP sensitivity:", gp_audit["fine_gp_subsample_sensitivity_48pairs"])

    print("4/5 Old-seed diagnostic & CHVEI/NSGA-II fairness...")
    old_diag = reproduce_old_seed_diagnostic(abl_cfg, frames_cache, regions_cache)
    print("  -> Old-seed diagnostic:", old_diag)
    comp_fair = audit_chvei_and_nsga2(conf_cfg, frames_cache, regions_cache)

    print("5/5 Construct validity, HV bands, random-frame df=3 & power...")
    val_coh = audit_validity_and_coherence(abl_cfg, conf_cfg, frames_cache)
    print("  -> Extra non-circular knees:", {k: (round(v["diff_mean"], 2), [round(x, 2) for x in v["ci95_block"]]) for k, v in val_coh["extra_noncircular_compromise_confirm_240pairs"].items()})
    print("  -> HV decomposition:", val_coh["spatial_hv_decomposition"]["confirm_fixed25_minus_chvei"])
    print("  -> Random-frame df=3:", val_coh["effect_size_and_random_frames_confirm"]["random_frame_df3_inference"])

    out = {
        "nan_oracle_leak_test": nan_leak,
        "protocol_and_window_ratchet": proto_ratchet,
        "gp_ard_audit": gp_audit,
        "old_seed_diagnostic_reproduction": old_diag,
        "competitor_fairness": comp_fair,
        "validity_and_coherence": val_coh,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("DONE ->", OUT_PATH)


if __name__ == "__main__":
    main()
