"""Adquisición CHVEI de Loka et al. y diagnósticos de la campaña 3D con mix_C_local."""
from math import erfc, sqrt

import numpy as np

from src.experiments.geometry_ablation import (
    digest,
    max_window_radius,
    reconstruct_mix_c_local_state,
)
from src.optimization.pareto import non_dominated_indices


def observed_front(points):
    """Devuelve objetivos distintos ordenados por masa creciente."""
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    front = points[non_dominated_indices(points)]
    return front[np.argsort(front[:, 0])]


def expected_improvement(limit, mean, deviation):
    """E[(limit-Y)+] para una normal, incluido el límite determinista."""
    gain = limit - mean
    uncertain = deviation > 0
    result = np.maximum(gain, 0)
    z = gain[uncertain] / deviation[uncertain]
    cdf = np.fromiter((0.5 * erfc(-x / sqrt(2)) for x in z), float, count=len(z))
    density = np.exp(-0.5 * z * z) / sqrt(2 * np.pi)
    result[uncertain] = np.maximum(gain[uncertain] * cdf + deviation[uncertain] * density, 0)
    return result


def chvei(masses, means, deviations, observed, reference):
    """Integra la mejora de área con masa fija y un único objetivo incierto.

    Loka et al., sección 4, ec. (12). Para cada franja en el eje barato,
    la altura esperada adicional es EI respecto de su escalón observado.
    """
    masses, means, deviations = map(lambda a: np.asarray(a, dtype=float), (masses, means, deviations))
    ref_mass, ref_response = reference
    front = observed_front(observed)
    front = front[(front[:, 0] < ref_mass) & (front[:, 1] < ref_response)]
    edges = np.r_[-np.inf, front[:, 0], ref_mass]
    limits = np.r_[ref_response, front[:, 1]]
    score = np.zeros_like(masses)
    for lower, upper, limit in zip(edges[:-1], edges[1:], limits):
        width = np.maximum(upper - np.maximum(lower, masses), 0)
        useful = width > 0
        score[useful] += width[useful] * expected_improvement(
            limit, means[useful], deviations[useful]
        )
    return score


def distances_squared(a, b):
    return np.maximum(np.sum(a * a, axis=1)[:, None] + np.sum(b * b, axis=1) - 2 * a @ b.T, 0)


def matern52(distance2, length):
    radius = np.sqrt(5 * distance2) / length
    return (1 + radius + radius * radius / 3) * np.exp(-radius)


def gp_predict(train, target, candidates, lengths):
    """GP Matérn 5/2 con longitud isotrópica elegida por verosimilitud en grilla."""
    center = float(np.mean(target))
    scale = max(float(np.std(target)), 1e-6)
    y = (target - center) / scale
    train_distances = distances_squared(train, train)
    np.fill_diagonal(train_distances, 0.)
    best = None
    for length in lengths:
        covariance = matern52(train_distances, length)
        covariance.flat[::len(train) + 1] += 1e-8
        factor = np.linalg.cholesky(covariance)
        white = np.linalg.solve(factor, y)
        loss = 0.5 * (white @ white) + np.log(np.diag(factor)).sum()
        if best is None or loss < best[0]:
            best = (loss, length, factor, white)
    _, length, factor, white = best
    cross = matern52(distances_squared(train, candidates), length)
    projection = np.linalg.solve(factor, cross)
    mean = center + scale * (white @ projection)
    std = scale * np.sqrt(np.maximum(1 - np.sum(projection * projection, axis=0), 0))
    return mean, std, length


def verify_catalog_mass_bounds(problem):
    """Verifica los extremos globales de masa frente a la estructura del catálogo."""
    low, high = problem.catalog.bounds_int
    low = np.asarray(low, dtype=int).ravel()
    high = np.asarray(high, dtype=int).ravel()
    if len(low) != len(problem.catalog.options) or len(high) != len(problem.catalog.options):
        raise ValueError("Dimensiones de límites incompatibles con el catálogo.")
    min_dims = []
    max_dims = []
    for i, values in enumerate(problem.catalog.options):
        vals = np.asarray(values, dtype=float)
        if len(vals) == 0 or not np.all(np.isfinite(vals)) or np.any(vals <= 0):
            raise ValueError(f"Opciones de sección inválidas en el gen {i}.")
        if np.any(np.diff(vals) < 0):
            raise ValueError(f"El catálogo del gen {i} no está ordenado de menor a mayor.")
        if low[i] != 0 or high[i] != len(vals) - 1:
            raise ValueError(f"Los índices extremos del gen {i} no cubren el catálogo.")
        min_dims.append(float(vals[0]))
        max_dims.append(float(vals[-1]))
    lengths = np.asarray(problem.mass_evaluator.lengths, dtype=float)
    rho = float(problem.mass_evaluator.rho)
    fixed = float(problem.mass_evaluator.fixed)
    if np.any(lengths <= 0) or rho <= 0 or fixed <= 0:
        raise ValueError("Parámetros físicos de masa barata inválidos.")
    min_dims = np.asarray(min_dims, dtype=float)
    max_dims = np.asarray(max_dims, dtype=float)
    analytical_min = fixed + rho * float(np.sum(min_dims[0::2] * min_dims[1::2] * lengths))
    analytical_max = fixed + rho * float(np.sum(max_dims[0::2] * max_dims[1::2] * lengths))
    mass_low, mass_high = map(float, problem.mass_evaluator.evaluate_batch_ton([low, high]))
    if not (np.isclose(mass_low, analytical_min, atol=1e-10, rtol=1e-12)
            and np.isclose(mass_high, analytical_max, atol=1e-10, rtol=1e-12)):
        raise ValueError("Los extremos del evaluador barato no coinciden con la suma analítica del catálogo.")
    if not (0.0 < mass_low < mass_high):
        raise ValueError("Rango global de masas inválido.")
    mass_star = 0.5 * (mass_low + mass_high)
    return mass_low, mass_high, mass_star


def analyze_compromise_union(histories, n0, mass_star, mass_low, mass_high):
    """Analiza el frente no dominado de la unión observada al mismo corte."""
    methods = tuple(histories.keys())
    valid_points = [
        np.asarray([(r["mass"], -r["mu"]) for r in rows if r["valid"]], dtype=float).reshape(-1, 2)
        for rows in histories.values()
    ]
    all_pts = np.vstack(valid_points) if valid_points else np.zeros((0, 2), dtype=float)
    pooled = observed_front(all_pts) if len(all_pts) else np.zeros((0, 2), dtype=float)
    initial_rows = histories[methods[0]][:n0] if methods else []
    initial_objs = {(round(float(r["mass"]), 10), round(float(-r["mu"]), 10))
                    for r in initial_rows if r["valid"]}
    initial_designs = {tuple(r["x"]) for r in initial_rows}

    def obj_key(mass_val, neg_mu_val):
        return (round(float(mass_val), 10), round(float(neg_mu_val), 10))

    union_points = []
    new_interior_points = []
    new_interior_keys = set()
    for idx, pt in enumerate(pooled):
        key = obj_key(pt[0], pt[1])
        is_extreme = bool(idx == 0 or idx == len(pooled) - 1)
        from_initial = bool(key in initial_objs)
        is_new_interior = bool((not is_extreme) and (not from_initial))
        if is_new_interior:
            new_interior_keys.add(key)

        methods_all = []
        methods_post = []
        design_map = {}
        for method, rows in histories.items():
            matched_any = False
            matched_post = False
            for r in rows:
                if not r["valid"]:
                    continue
                if obj_key(r["mass"], -r["mu"]) == key:
                    matched_any = True
                    x_tup = tuple(int(v) for v in r["x"])
                    if r["step"] > n0 and x_tup not in initial_designs:
                        matched_post = True
                    entry = design_map.setdefault(x_tup, dict(
                        x=list(x_tup),
                        design_id="design_" + digest(list(x_tup)),
                        mass=float(r["mass"]),
                        mu=float(r["mu"]),
                        from_shared_initial=bool(x_tup in initial_designs),
                        methods=[],
                        post_initial_methods=[],
                        steps_by_method={},
                    ))
                    if method not in entry["methods"]:
                        entry["methods"].append(method)
                    if r["step"] > n0 and method not in entry["post_initial_methods"]:
                        entry["post_initial_methods"].append(method)
                    entry["steps_by_method"].setdefault(method, []).append(int(r["step"]))
            if matched_any:
                methods_all.append(method)
            if matched_post:
                methods_post.append(method)

        designs_list = []
        for entry in design_map.values():
            holders = entry["post_initial_methods"] or entry["methods"]
            entry["ownership"] = (
                "shared_initial" if entry["from_shared_initial"]
                else ("exclusive" if len(holders) == 1 else "shared")
            )
            entry["exclusive_method"] = holders[0] if (not entry["from_shared_initial"] and len(holders) == 1) else None
            designs_list.append(entry)

        holders_obj = methods_post or methods_all
        point_record = dict(
            index=int(idx),
            mass=float(pt[0]),
            mu=float(-pt[1]),
            distance_to_mass_star=float(abs(float(pt[0]) - float(mass_star))),
            is_extreme=is_extreme,
            from_shared_initial=from_initial,
            is_new_interior=is_new_interior,
            methods=methods_all,
            post_initial_methods=methods_post,
            ownership=(
                "shared_initial" if from_initial
                else ("exclusive" if len(holders_obj) == 1 else "shared")
            ),
            exclusive_method=holders_obj[0] if (not from_initial and len(holders_obj) == 1) else None,
            designs=designs_list,
        )
        union_points.append(point_record)
        if is_new_interior:
            new_interior_points.append(point_record)

    by_method = {}
    for method, rows in histories.items():
        method_new_keys = {
            obj_key(r["mass"], -r["mu"]) for r in rows
            if r["valid"] and obj_key(r["mass"], -r["mu"]) in new_interior_keys
        }
        details = [pt for pt in new_interior_points if method in pt["methods"]]
        exclusive_pts = [pt for pt in details if pt["ownership"] == "exclusive" and pt["exclusive_method"] == method]
        shared_pts = [pt for pt in details if pt["ownership"] != "exclusive"]
        by_method[method] = dict(
            new_interior_observed=int(len(method_new_keys)),
            new_interior_exclusive=int(len(exclusive_pts)),
            new_interior_shared=int(len(shared_pts)),
            points=[
                dict(
                    mass=pt["mass"],
                    mu=pt["mu"],
                    ownership=pt["ownership"],
                    methods=pt["methods"],
                    designs=[d["design_id"] for d in pt["designs"]],
                )
                for pt in details
            ],
        )

    return dict(
        reference_kind="empirical_observed_union_non_dominated_front",
        note=(
            "Frente no dominado de la unión observada de las cuatro políticas al mismo corte "
            "de presupuesto, sin oráculo ni frente exhaustivo."
        ),
        mass_min=float(mass_low),
        mass_max=float(mass_high),
        mass_star=float(mass_star),
        n_union_front_points=int(len(union_points)),
        n_new_interior_union_points=int(len(new_interior_points)),
        union_front_points=union_points,
        new_interior_points=new_interior_points,
        by_method=by_method,
    )


def _contraction_stats(radii, alphas):
    radii = [float(r) for r in radii if r is not None]
    alphas = [float(a) for a in alphas if a is not None]
    r_first = radii[0] if radii else None
    r_last = radii[-1] if radii else None
    r_ratio = (r_last / r_first) if (r_first is not None and r_first > 0.0) else None
    r_net = (r_first - r_last) if (r_first is not None and r_last is not None) else None
    r_contractions = sum(1 for a, b in zip(radii[:-1], radii[1:]) if b < a - 1e-12)
    r_expansions = sum(1 for a, b in zip(radii[:-1], radii[1:]) if b > a + 1e-12)
    a_first = alphas[0] if alphas else None
    a_last = alphas[-1] if alphas else None
    a_ratio = (a_last / a_first) if (a_first is not None and a_first > 0.0) else None
    return dict(
        n_steps=int(len(radii)),
        r_first=r_first,
        r_last=r_last,
        r_min_observed=min(radii) if radii else None,
        r_max_observed=max(radii) if radii else None,
        r_ratio_last_to_first=r_ratio,
        r_net_contraction=r_net,
        n_contraction_steps=int(r_contractions),
        n_expansion_steps=int(r_expansions),
        alpha_first=a_first,
        alpha_last=a_last,
        alpha_ratio_last_to_first=a_ratio,
    )


def summarize_mix_c_local(rows, n0, mass_star, mass_min=None, mass_max=None):
    """Resume la evolución de anclas, radios, ventanas y respaldos de mix_C_local."""
    reconstruct_mix_c_local_state(rows, mass_star=mass_star, mass_min=mass_min, mass_max=mass_max)
    r_max_ref = (
        max_window_radius(mass_min, mass_max, mass_star)
        if (mass_min is not None and mass_max is not None)
        else None
    )
    post = [r for r in rows if r["step"] > n0]
    req_counts = dict(knee=0, gap=0, untrained=0)
    eff_counts = dict(knee=0, gap=0, r_min_window=0, random_insufficient_data=0)
    fallback_counts = {}
    adjustment_counts = dict(knee={}, gap={}, active={})
    step_records = []

    branch_radii = dict(knee=[], gap=[], active=[])
    branch_alphas = dict(knee=[], gap=[], active=[])
    min_expansions = dict(knee=[], gap=[], active=[])
    max_saturations = dict(knee=[], gap=[], active=[])
    single_windows = dict(knee=[], gap=[], active=[])
    zero_dist = dict(knee=[], gap=[])
    restarts = dict(knee=[], gap=[])

    for r in post:
        step = int(r["step"])
        req = r.get("requested_branch") or r.get("requested") or "untrained"
        eff = r.get("effective_branch") or r.get("effective") or "random_insufficient_data"
        req_counts[req] = req_counts.get(req, 0) + 1
        eff_counts[eff] = eff_counts.get(eff, 0) + 1
        fb = r.get("fallback")
        if fb:
            fallback_counts[fb] = fallback_counts.get(fb, 0) + 1

        anchors = r.get("anchors") or {}
        active_win = r.get("active_window") or {}
        act_reason = active_win.get("adjustment_reason") or r.get("adjustment_reason") or r.get("reason")
        if act_reason:
            adjustment_counts["active"][act_reason] = adjustment_counts["active"].get(act_reason, 0) + 1
        if active_win.get("r_applied") is not None:
            branch_radii["active"].append(float(active_win["r_applied"]))
        if active_win.get("alpha_applied") is not None:
            branch_alphas["active"].append(float(active_win["alpha_applied"]))
        if active_win.get("expanded_to_r_min"):
            min_expansions["active"].append(step)
        if active_win.get("saturated_to_r_max"):
            max_saturations["active"].append(step)
        if active_win.get("single_design_window"):
            single_windows["active"].append(step)

        for b in ("knee", "gap"):
            ab = anchors.get(b)
            if not ab:
                continue
            b_reason = ab.get("adjustment_reason") or ab.get("rule")
            if b_reason:
                adjustment_counts[b][b_reason] = adjustment_counts[b].get(b_reason, 0) + 1
            if not ab.get("available"):
                continue
            if ab.get("r_applied") is not None:
                branch_radii[b].append(float(ab["r_applied"]))
            if ab.get("alpha_applied") is not None:
                branch_alphas[b].append(float(ab["alpha_applied"]))
            if ab.get("expanded_to_r_min"):
                min_expansions[b].append(step)
            if ab.get("saturated_to_r_max"):
                max_saturations[b].append(step)
            if ab.get("single_design_window"):
                single_windows[b].append(step)
            if ab.get("zero_distance"):
                zero_dist[b].append(step)
            if ab.get("restarted"):
                restarts[b].append(step)

        knee = anchors.get("knee") or {}
        gap = anchors.get("gap") or {}
        step_records.append(dict(
            step=step,
            draw=r.get("draw"),
            requested=req,
            effective=eff,
            fallback=fb,
            reason=r.get("reason"),
            adjustment_reason=act_reason,
            mass_star=r.get("mass_star", float(mass_star)),
            mass_min=r.get("mass_min", float(mass_min) if mass_min is not None else None),
            mass_max=r.get("mass_max", float(mass_max) if mass_max is not None else None),
            r_min=r.get("r_min"),
            r_max=r.get("r_max", r_max_ref),
            front_size=r.get("front_size"),
            chosen_design_id=r.get("design_id"),
            chosen_mass=r.get("mass_cheap", r.get("mass")),
            chosen_mu_predicted=r.get("mu_predicted"),
            chosen_mu_observed=r.get("mu"),
            chosen_valid=r.get("valid"),
            chosen_censored=r.get("censored"),
            active_r_proposed=active_win.get("r_proposed"),
            active_r_applied=active_win.get("r_applied"),
            active_alpha_proposed=active_win.get("alpha_proposed"),
            active_alpha_applied=active_win.get("alpha_applied"),
            active_window_low=active_win.get("window_low"),
            active_window_high=active_win.get("window_high"),
            active_n_eligible=active_win.get("n_eligible"),
            active_saturated_to_r_max=active_win.get("saturated_to_r_max"),
            active_expanded_to_r_min=active_win.get("expanded_to_r_min"),
            active_adjustment_reason=act_reason,
            knee_available=knee.get("available"),
            knee_design_id=knee.get("design_id"),
            knee_mass=knee.get("mass"),
            knee_mu_predicted=knee.get("mu_predicted"),
            knee_d=knee.get("d"),
            knee_delta=knee.get("delta"),
            knee_alpha_proposed=knee.get("alpha_proposed"),
            knee_alpha_applied=knee.get("alpha_applied"),
            knee_r_proposed=knee.get("r_proposed"),
            knee_r_applied=knee.get("r_applied"),
            knee_window_low=knee.get("window_low"),
            knee_window_high=knee.get("window_high"),
            knee_n_eligible=knee.get("n_eligible"),
            knee_saturated_to_r_max=knee.get("saturated_to_r_max"),
            knee_expanded_to_r_min=knee.get("expanded_to_r_min"),
            knee_restarted=knee.get("restarted"),
            knee_adjustment_reason=knee.get("adjustment_reason", knee.get("rule")),
            knee_rule=knee.get("rule"),
            gap_available=gap.get("available"),
            gap_design_id=gap.get("design_id"),
            gap_mass=gap.get("mass"),
            gap_mu_predicted=gap.get("mu_predicted"),
            gap_d=gap.get("d"),
            gap_delta=gap.get("delta"),
            gap_alpha_proposed=gap.get("alpha_proposed"),
            gap_alpha_applied=gap.get("alpha_applied"),
            gap_r_proposed=gap.get("r_proposed"),
            gap_r_applied=gap.get("r_applied"),
            gap_window_low=gap.get("window_low"),
            gap_window_high=gap.get("window_high"),
            gap_n_eligible=gap.get("n_eligible"),
            gap_saturated_to_r_max=gap.get("saturated_to_r_max"),
            gap_expanded_to_r_min=gap.get("expanded_to_r_min"),
            gap_restarted=gap.get("restarted"),
            gap_adjustment_reason=gap.get("adjustment_reason", gap.get("rule")),
            gap_rule=gap.get("rule"),
        ))

    total_post = max(1, len(post))
    return dict(
        n_post_initial_steps=int(len(post)),
        mass_star=float(mass_star),
        mass_min=float(mass_min) if mass_min is not None else None,
        mass_max=float(mass_max) if mass_max is not None else None,
        r_max=r_max_ref,
        requested_frequencies=req_counts,
        requested_rates={k: float(v / total_post) for k, v in req_counts.items()},
        effective_frequencies=eff_counts,
        effective_rates={k: float(v / total_post) for k, v in eff_counts.items()},
        fallback_counts=fallback_counts,
        adjustment_reason_counts=adjustment_counts,
        min_radius_expansions={
            k: dict(count=int(len(v)), steps=v) for k, v in min_expansions.items()
        },
        max_radius_saturations={
            k: dict(count=int(len(v)), steps=v) for k, v in max_saturations.items()
        },
        single_design_windows={
            k: dict(count=int(len(v)), steps=v) for k, v in single_windows.items()
        },
        zero_distance={
            k: dict(count=int(len(v)), steps=v) for k, v in zero_dist.items()
        },
        restarts={
            k: dict(count=int(len(v)), steps=v) for k, v in restarts.items()
        },
        contraction={
            k: _contraction_stats(branch_radii[k], branch_alphas[k])
            for k in ("knee", "gap", "active")
        },
        step_records=step_records,
    )
