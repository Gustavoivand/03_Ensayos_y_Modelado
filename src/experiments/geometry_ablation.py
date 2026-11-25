"""Ablación finita: el selector recibe exclusivamente respuestas ya consultadas."""
import copy
import hashlib
import json
import os
from pathlib import Path
import time
import uuid
import numpy as np
from ..ml.random_forest import RandomForestRegressorScratch
from ..optimization.pareto import non_dominated_indices, normalize_objectives
from ..optimization.geometry import (find_knee_point_index, lower_convex_hull_indices,
    point_to_polyline_distance, point_to_segment_distance)

POLICIES = dict(mix_A=[0,0,1], mix_B=[.25,.25,.5], mix_C=[.5,.25,.25],
                mix_D=[.25,.5,.25], mix_E=[.5,.5,0], knee100=[1,0,0], gap100=[0,1,0],
                conditional_geometry=None)
MIX_C_LOCAL_WEIGHTS = (0.625, 0.375)

def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def atomic(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False)
        f.flush(); os.fsync(f.fileno())
    # Lectores/antivirus de Windows pueden retener brevemente el destino.
    for attempt in range(8):
        try:
            os.replace(tmp, path)
            break
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(.025 * 2**attempt)

def rng(seed, step, role):
    return np.random.default_rng(np.random.SeedSequence([int(seed), int(step), int(role)]))

def front_indices(Y):
    """Dominancia sobre objetivos únicos, conservando TODOS sus diseños asociados."""
    unique, inverse = np.unique(Y, axis=0, return_inverse=True)
    return np.flatnonzero(np.isin(inverse, non_dominated_indices(unique)))

def front_geometry(Y):
    """Geometría común del frente estimado para mix_C y mix_C_local."""
    Y = np.asarray(Y, dtype=float).reshape(-1, 2)
    if len(Y) == 0:
        raise ValueError("El frente estimado está vacío.")
    order = np.lexsort((Y[:,1], Y[:,0])); F = Y[order]
    Z, _, _ = normalize_objectives(F)
    unique, reps = np.unique(Z, axis=0, return_index=True)
    reps = np.sort(reps); U = Z[reps]
    hull = lower_convex_hull_indices(U)
    gaps = np.array([point_to_polyline_distance(p, U[hull]) for p in U])
    knee = find_knee_point_index(U)
    flat = len(U)<3 or max(point_to_segment_distance(p,U[0],U[-1]) for p in U)<=1e-12
    return dict(
        order=order, F=F, Z=Z, U=U, reps=reps, hull=hull, gaps=gaps,
        knee=int(knee), flat=bool(flat),
        knee_available=not flat,
        gap_available=bool(gaps.max() > 1e-12),
        gap_index=int(np.argmax(gaps)) if len(U) else 0,
        delta_nonconvexity=float(gaps.max()) if len(gaps) else 0.0,
    )

def select(Y, policy, draw, chooser):
    if policy not in POLICIES: raise ValueError(policy)
    geom = front_geometry(Y)
    order, F, Z, U = geom['order'], geom['F'], geom['Z'], geom['U']
    hull, gaps, knee, flat = geom['hull'], geom['gaps'], geom['knee'], geom['flat']
    requested = 'conditional_geometry' if POLICIES[policy] is None else (
        ['knee','gap','random_front'][min(2, int(np.searchsorted(np.cumsum(POLICIES[policy]), draw, side='right')))])
    effective, reason = requested, None
    target = None
    if requested == 'conditional_geometry':
        if gaps.max()<=1e-3:
            effective='knee'
        else:
            effective='conditional_chord'
            g=int(np.argmax(gaps)); pocket=next(( (int(a),int(b)) for a,b in zip(hull[:-1],hull[1:]) if a<=g<=b))
            left,right=min(knee,pocket[0]),max(knee,pocket[1])
            if right<=left+1: left,right=0,len(U)-1
            cand=[i for i in range(left+1,right) if gaps[i]>1e-9] or list(range(left+1,right))
            j=max(cand,key=lambda i:point_to_segment_distance(U[i],U[left],U[right]))
            target=U[j]
    if effective=='knee':
        if flat: effective,reason='random_front','knee_unavailable'
        else: target=U[knee]
    if effective=='gap':
        if gaps.max()<=1e-12: effective,reason='random_front','gap_unavailable'
        else: target=U[int(np.argmax(gaps))]
    if effective=='random_front':
        k=int(chooser.integers(len(F)))  # Uniforme sobre diseños, no sobre vectores únicos.
    else:
        candidates=np.flatnonzero(np.all(np.isclose(Z,target,atol=1e-12,rtol=0),axis=1))
        k=int(chooser.choice(candidates))
    return int(order[k]), dict(requested=requested,effective=effective,fallback=reason,
        delta_nonconvexity=float(gaps.max()),target=F[k].tolist(),draw=float(draw))


def max_window_radius(mass_min, mass_max, mass_star=None):
    """Radio máximo r_max = max((M_star - M_min)/2, M_max - M_star)."""
    mass_min = float(mass_min)
    mass_max = float(mass_max)
    if not (np.isfinite(mass_min) and np.isfinite(mass_max) and mass_min < mass_max):
        raise ValueError("Rango de masas del catálogo inválido para calcular r_max.")
    if mass_star is None:
        mass_star = 0.5 * (mass_min + mass_max)
    mass_star = float(mass_star)
    if not np.isfinite(mass_star) or not (mass_min <= mass_star <= mass_max):
        raise ValueError("M_star fuera del rango de masas del catálogo.")
    return float(max(0.5 * (mass_star - mass_min), mass_max - mass_star))


def window_radius_required(masses, mass_star):
    """Radio requerido por diseño para entrar en [M_star - 2*r, M_star + r]."""
    masses = np.asarray(masses, dtype=float)
    mass_star = float(mass_star)
    if not np.isfinite(mass_star) or not np.all(np.isfinite(masses)):
        raise ValueError("Masas o M_star no finitos al calcular r_min.")
    return np.where(masses <= mass_star, 0.5 * (mass_star - masses), masses - mass_star)


def window_bounds(mass_star, radius, mass_min=None, mass_max=None):
    """Extremos de la ventana asimétrica [M_star - 2*r, M_star + r] recortados al catálogo."""
    mass_star = float(mass_star)
    radius = float(radius)
    if not np.isfinite(mass_star) or not np.isfinite(radius) or radius < 0.0:
        raise ValueError("M_star o radio inválido para la ventana asimétrica.")
    low = float(mass_star - 2.0 * radius)
    high = float(mass_star + radius)
    if mass_min is not None:
        low = float(max(float(mass_min), low))
    if mass_max is not None:
        high = float(min(float(mass_max), high))
    return low, high


def window_mask(masses, mass_star, radius, mass_min=None, mass_max=None, tol=1e-12):
    """Pertenencia a [M_star - 2*r, M_star + r] recortada al catálogo y coherente en punto flotante."""
    masses = np.asarray(masses, dtype=float)
    low, high = window_bounds(mass_star, radius, mass_min=mass_min, mass_max=mass_max)
    req = window_radius_required(masses, mass_star)
    scale = max(1.0, abs(float(mass_star)), float(radius))
    eps = float(tol) * scale
    in_bounds = (masses >= low - eps) & (masses <= high + eps)
    in_req = req <= float(radius) + eps
    if mass_min is not None:
        in_req = in_req & (masses >= float(mass_min) - eps)
    if mass_max is not None:
        in_req = in_req & (masses <= float(mass_max) + eps)
    return in_bounds | in_req


def _resolve_catalog_bounds(mass_star, front_masses, mass_min=None, mass_max=None):
    mass_star = float(mass_star)
    if mass_min is not None and mass_max is not None:
        return float(mass_min), float(mass_max)
    front_masses = np.asarray(front_masses, dtype=float)
    half_span = max(
        float(mass_star - np.min(front_masses)) if len(front_masses) else 1.0,
        float(np.max(front_masses) - mass_star) if len(front_masses) else 1.0,
        1e-9,
    )
    resolved_min = float(mass_min) if mass_min is not None else float(mass_star - half_span)
    resolved_max = float(mass_max) if mass_max is not None else float(mass_star + half_span)
    return resolved_min, resolved_max


def anchor_descriptor(geom, branch, X_front=None):
    """Describe el ancla ('knee' o 'gap') usando la misma disponibilidad que mix_C."""
    if branch == 'knee':
        available = bool(geom['knee_available'])
        u_idx = int(geom['knee'])
    elif branch == 'gap':
        available = bool(geom['gap_available'])
        u_idx = int(geom['gap_index'])
    else:
        raise ValueError(f"Rama desconocida: {branch}")
    if not available:
        return dict(
            branch=branch, available=False, x=None, design_id=None,
            front_index=None, mass=None, mu_predicted=None, tied_designs=0,
        )
    F, Z, U, reps, order = geom['F'], geom['Z'], geom['U'], geom['reps'], geom['order']
    target_z = U[u_idx]
    candidates = np.flatnonzero(np.all(np.isclose(Z, target_z, atol=1e-12, rtol=0), axis=1))
    rep_k = int(reps[u_idx])
    front_idx = int(order[rep_k])
    mass = float(F[rep_k, 0])
    mu_pred = float(-F[rep_k, 1])
    if X_front is not None:
        x_vec = [int(v) for v in np.asarray(X_front[front_idx]).tolist()]
        design_id = "design_" + digest(x_vec)
    else:
        x_vec = None
        design_id = f"front_{front_idx}"
    return dict(
        branch=branch, available=True, x=x_vec, design_id=design_id,
        front_index=front_idx, mass=mass, mu_predicted=mu_pred,
        tied_designs=int(len(candidates)),
    )


def update_anchor_branch(branch, desc, mass_star, front_masses, r_min, prev_state=None,
                         mass_min=None, mass_max=None):
    """Actualiza el estado independiente de alfa y radio de una rama ('knee' o 'gap').

    Ley cuadrática inversa cuando d_{t-1} > 0 y d_t > 0:
        r_propuesto,t = r_aplicado,t-1 * (d_{t-1} / d_t)^2
        alpha_propuesto,t = alpha_aplicado,t-1 * (1 + delta)^(-3) = r_propuesto,t / d_t
    """
    mass_star = float(mass_star)
    r_min = float(r_min)
    if not np.isfinite(mass_star) or not np.isfinite(r_min) or r_min < 0.0:
        raise ValueError("M_star o r_min inválido.")
    mass_min_val, mass_max_val = _resolve_catalog_bounds(mass_star, front_masses, mass_min, mass_max)
    r_max = max_window_radius(mass_min_val, mass_max_val, mass_star)
    had_prior = bool(prev_state is not None and (prev_state.get("available") or prev_state.get("had_prior_appearance")))
    if not desc["available"]:
        reason_unavail = f"{branch}_unavailable"
        return dict(
            **desc,
            d=None,
            d_previous=prev_state.get("d") if prev_state else None,
            delta=None,
            alpha_proposed=None,
            alpha_applied=None,
            r_proposed=None,
            r_applied=None,
            r_max=r_max,
            window_low=None,
            window_high=None,
            n_eligible=0,
            single_design_window=False,
            saturated_to_r_max=False,
            expanded_to_r_min=False,
            expansion_reason=None,
            adjustment_reason=reason_unavail,
            restarted=False,
            had_prior_appearance=had_prior,
            zero_distance=False,
            rule=reason_unavail,
        ), np.zeros(0, dtype=int)

    d_actual = float(abs(float(desc["mass"]) - mass_star))
    if not np.isfinite(d_actual) or d_actual < 0.0:
        raise ValueError("Distancia base d no finita.")
    restarted = bool(prev_state is not None and not prev_state.get("available", False))
    first_active = (prev_state is None) or restarted
    d_prev = float(prev_state["d"]) if (not first_active and prev_state.get("d") is not None) else None
    alpha_prev = prev_state.get("alpha_applied") if not first_active else None
    r_prev = prev_state.get("r_applied") if not first_active else None

    if d_actual == 0.0:
        delta = float((d_actual - d_prev) / d_prev) if (d_prev is not None and d_prev > 0.0) else None
        alpha_proposed = None
        alpha_applied = None
        r_proposed = float(r_max)
        r_applied = float(r_max)
        saturated_to_r_max = True
        expanded_to_r_min = False
        expansion_reason = "zero_distance_r_max"
        rule = "restarted_zero_distance_r_max" if restarted else "zero_distance_r_max"
        win_idx = np.flatnonzero(
            window_mask(front_masses, mass_star, r_applied, mass_min=mass_min_val, mass_max=mass_max_val)
        )
    else:
        if first_active:
            delta = None
            alpha_proposed = 1.0
            r_proposed = float(d_actual)
            base_rule = "restarted_alpha_one" if restarted else "initial_alpha_one"
        elif d_prev == 0.0:
            delta = None
            if r_prev is not None and float(r_prev) > 0.0:
                r_proposed = float(r_prev)
                alpha_proposed = float(r_proposed / d_actual)
                base_rule = "exit_zero_distance_preserve_r"
            else:
                alpha_proposed = 1.0
                r_proposed = float(d_actual)
                base_rule = "exit_zero_distance_alpha_one"
        else:
            if d_prev is None or d_prev <= 0.0 or r_prev is None or float(r_prev) <= 0.0:
                raise ValueError(f"Estado previo inválido en la rama {branch}.")
            delta = float((d_actual - d_prev) / d_prev)
            if not np.isfinite(delta) or delta <= -1.0:
                raise ValueError("Variación relativa delta inválida.")
            ratio = float(d_prev / d_actual)
            r_proposed = float(float(r_prev) * (ratio ** 2))
            if alpha_prev is not None and float(alpha_prev) > 0.0:
                alpha_proposed = float(float(alpha_prev) * ((1.0 + delta) ** -3))
            else:
                alpha_proposed = float(r_proposed / d_actual)
            if d_actual < d_prev - 1e-12:
                base_rule = "approach_expand_r"
            elif d_actual > d_prev + 1e-12:
                base_rule = "retreat_contract_r"
            else:
                base_rule = "unchanged_distance"

        if not np.isfinite(alpha_proposed) or alpha_proposed <= 0.0:
            raise ValueError(f"Alfa propuesto no finito o no positivo en {branch}: {alpha_proposed}")
        if not np.isfinite(r_proposed) or r_proposed <= 0.0:
            raise ValueError(f"Radio propuesto inválido en {branch}: {r_proposed}")

        if r_proposed > r_max:
            r_capped = float(r_max)
            saturated_to_r_max = True
        else:
            r_capped = float(r_proposed)
            saturated_to_r_max = False

        win_idx = np.flatnonzero(
            window_mask(front_masses, mass_star, r_capped, mass_min=mass_min_val, mass_max=mass_max_val)
        )
        if len(win_idx) > 0:
            r_applied = float(r_capped)
            alpha_applied = float(r_applied / d_actual) if saturated_to_r_max else float(alpha_proposed)
            expanded_to_r_min = False
            expansion_reason = "saturated_at_r_max" if saturated_to_r_max else None
            rule = f"{base_rule}+saturated_r_max" if saturated_to_r_max else base_rule
        else:
            r_applied = float(min(r_min, r_max))
            alpha_applied = float(r_applied / d_actual)
            if not np.isfinite(alpha_applied) or alpha_applied < 0.0:
                raise ValueError(f"Alfa ampliado inválido en {branch}: {alpha_applied}")
            saturated_to_r_max = False
            expanded_to_r_min = True
            expansion_reason = "empty_proposed_window"
            rule = f"{base_rule}+min_radius_expansion"
            win_idx = np.flatnonzero(
                window_mask(front_masses, mass_star, r_applied, mass_min=mass_min_val, mass_max=mass_max_val)
            )

    if len(win_idx) == 0:
        raise RuntimeError(f"La ventana efectiva quedó vacía en la rama {branch}.")
    w_low, w_high = window_bounds(mass_star, r_applied, mass_min=mass_min_val, mass_max=mass_max_val)
    state = dict(
        **desc,
        d=d_actual,
        d_previous=d_prev,
        delta=delta,
        alpha_proposed=alpha_proposed,
        alpha_applied=alpha_applied,
        r_proposed=r_proposed,
        r_applied=r_applied,
        r_max=r_max,
        window_low=w_low,
        window_high=w_high,
        n_eligible=int(len(win_idx)),
        single_design_window=bool(len(win_idx) == 1),
        saturated_to_r_max=saturated_to_r_max,
        expanded_to_r_min=expanded_to_r_min,
        expansion_reason=expansion_reason,
        adjustment_reason=rule,
        restarted=restarted,
        had_prior_appearance=True,
        zero_distance=bool(d_actual == 0.0),
        rule=rule,
    )
    return state, win_idx


def select_mix_c_local(Y, mass_star, draw, chooser, prev_anchors=None, X_front=None,
                       mass_min=None, mass_max=None):
    """Adquisición mix_C_local con ventana asimétrica adaptativa centrada en M_star."""
    geom = front_geometry(Y)
    order, F = geom['order'], geom['F']
    front_masses = F[:, 0]
    mass_min_val, mass_max_val = _resolve_catalog_bounds(mass_star, front_masses, mass_min, mass_max)
    r_max = max_window_radius(mass_min_val, mass_max_val, mass_star)
    r_min = float(np.min(window_radius_required(front_masses, mass_star)))
    anchors = {}
    branch_windows = {}
    for branch in ('knee', 'gap'):
        desc = anchor_descriptor(geom, branch, X_front=X_front)
        prev_b = prev_anchors.get(branch) if prev_anchors else None
        state, win_idx = update_anchor_branch(
            branch, desc, mass_star, front_masses, r_min, prev_b,
            mass_min=mass_min_val, mass_max=mass_max_val,
        )
        anchors[branch] = state
        branch_windows[branch] = win_idx

    requested = ['knee', 'gap'][min(1, int(np.searchsorted(np.cumsum(MIX_C_LOCAL_WEIGHTS), draw, side='right')))]
    other = 'gap' if requested == 'knee' else 'knee'
    if anchors[requested]['available']:
        effective = requested
        active = anchors[requested]
        win_idx = branch_windows[requested]
        fallback = active['expansion_reason']
        reason = active['rule']
        active_window = dict(
            source_branch=requested,
            alpha_proposed=active['alpha_proposed'],
            alpha_applied=active['alpha_applied'],
            r_proposed=active['r_proposed'],
            r_applied=active['r_applied'],
            r_max=active['r_max'],
            window_low=active['window_low'],
            window_high=active['window_high'],
            n_eligible=active['n_eligible'],
            single_design_window=active['single_design_window'],
            saturated_to_r_max=active['saturated_to_r_max'],
            expanded_to_r_min=active['expanded_to_r_min'],
            expansion_reason=active['expansion_reason'],
            adjustment_reason=active['adjustment_reason'],
            restarted=active['restarted'],
            zero_distance=active['zero_distance'],
        )
    elif anchors[other]['available']:
        effective = other
        active = anchors[other]
        win_idx = branch_windows[other]
        fallback = f"{requested}_unavailable_used_{other}"
        reason = f"{fallback}:{active['rule']}"
        active_window = dict(
            source_branch=other,
            alpha_proposed=active['alpha_proposed'],
            alpha_applied=active['alpha_applied'],
            r_proposed=active['r_proposed'],
            r_applied=active['r_applied'],
            r_max=active['r_max'],
            window_low=active['window_low'],
            window_high=active['window_high'],
            n_eligible=active['n_eligible'],
            single_design_window=active['single_design_window'],
            saturated_to_r_max=active['saturated_to_r_max'],
            expanded_to_r_min=active['expanded_to_r_min'],
            expansion_reason=active['expansion_reason'],
            adjustment_reason=reason,
            restarted=active['restarted'],
            zero_distance=active['zero_distance'],
        )
    else:
        effective = 'r_min_window'
        r_fallback = float(min(r_min, r_max))
        win_idx = np.flatnonzero(
            window_mask(front_masses, mass_star, r_fallback, mass_min=mass_min_val, mass_max=mass_max_val)
        )
        w_low, w_high = window_bounds(mass_star, r_fallback, mass_min=mass_min_val, mass_max=mass_max_val)
        fallback = 'both_anchors_unavailable_r_min'
        reason = 'both_anchors_unavailable_r_min'
        active_window = dict(
            source_branch='r_min_window',
            alpha_proposed=None,
            alpha_applied=None,
            r_proposed=r_fallback,
            r_applied=r_fallback,
            r_max=r_max,
            window_low=w_low,
            window_high=w_high,
            n_eligible=int(len(win_idx)),
            single_design_window=bool(len(win_idx) == 1),
            saturated_to_r_max=False,
            expanded_to_r_min=True,
            expansion_reason='both_anchors_unavailable_r_min',
            adjustment_reason='both_anchors_unavailable_r_min',
            restarted=False,
            zero_distance=False,
        )

    k = int(chooser.choice(win_idx))
    return int(order[k]), dict(
        requested=requested,
        effective=effective,
        requested_branch=requested,
        effective_branch=effective,
        fallback=fallback,
        fallback_reason=fallback,
        expansion_reason=active_window['expansion_reason'],
        adjustment_reason=active_window['adjustment_reason'],
        reason=reason,
        draw=float(draw),
        mass_star=float(mass_star),
        mass_min=float(mass_min_val),
        mass_max=float(mass_max_val),
        r_min=float(r_min),
        r_max=float(r_max),
        front_size=int(len(F)),
        delta_nonconvexity=float(geom['delta_nonconvexity']),
        target=F[k].tolist(),
        active_window=active_window,
        anchors=anchors,
    )


def reconstruct_mix_c_local_state(rows, mass_star=None, mass_min=None, mass_max=None):
    """Reconstruye y verifica el estado de ambas ramas desde los checkpoints guardados."""
    prev_anchors = None
    for row in rows:
        anchors = row.get("anchors")
        if anchors is None:
            continue
        row_m_star = float(row["mass_star"]) if mass_star is None else float(mass_star)
        row_m_min = (
            float(mass_min) if mass_min is not None
            else (float(row["mass_min"]) if row.get("mass_min") is not None else None)
        )
        row_m_max = (
            float(mass_max) if mass_max is not None
            else (float(row["mass_max"]) if row.get("mass_max") is not None else None)
        )
        r_min = float(row["r_min"])
        r_max_row = row.get("r_max")
        if r_max_row is not None:
            r_max = float(r_max_row)
        elif row_m_min is not None and row_m_max is not None:
            r_max = max_window_radius(row_m_min, row_m_max, row_m_star)
        else:
            r_max = None

        for branch in ("knee", "gap"):
            curr = anchors[branch]
            prev = prev_anchors.get(branch) if prev_anchors else None
            if not curr["available"]:
                if curr["alpha_applied"] is not None or curr["r_applied"] is not None:
                    raise ValueError(f"Ancla no disponible con alfa/radio en paso {row.get('step')}.")
                continue
            b_r_max = float(curr["r_max"]) if curr.get("r_max") is not None else r_max
            if b_r_max is None:
                raise ValueError(f"Falta r_max en {branch}, paso {row.get('step')}.")
            d_expected = abs(float(curr["mass"]) - row_m_star)
            if not np.isclose(curr["d"], d_expected, atol=1e-12, rtol=1e-12):
                raise ValueError(f"Distancia base inconsistente en {branch}, paso {row.get('step')}.")
            restarted_expected = bool(prev is not None and not prev.get("available", False))
            if bool(curr["restarted"]) != restarted_expected:
                raise ValueError(f"Bandera de reinicio inconsistente en {branch}, paso {row.get('step')}.")
            first_active = (prev is None) or restarted_expected
            if curr["d"] == 0.0:
                if curr["alpha_proposed"] is not None or curr["alpha_applied"] is not None:
                    raise ValueError(f"Alfa debe ser None cuando d==0 en {branch}, paso {row.get('step')}.")
                if not np.isclose(curr["r_proposed"], b_r_max, atol=1e-12, rtol=1e-12):
                    raise ValueError(f"Radio propuesto distinto de r_max con d==0 en {branch}, paso {row.get('step')}.")
                if not np.isclose(curr["r_applied"], b_r_max, atol=1e-12, rtol=1e-12):
                    raise ValueError(f"Radio aplicado distinto de r_max con d==0 en {branch}, paso {row.get('step')}.")
            else:
                if first_active:
                    alpha_prop_exp = 1.0
                    r_prop_exp = curr["d"]
                elif float(prev["d"]) == 0.0:
                    r_prev = prev.get("r_applied")
                    if r_prev is not None and float(r_prev) > 0.0:
                        r_prop_exp = float(r_prev)
                        alpha_prop_exp = r_prop_exp / curr["d"]
                    else:
                        alpha_prop_exp = 1.0
                        r_prop_exp = curr["d"]
                else:
                    d_prev = float(prev["d"])
                    r_prev = float(prev["r_applied"])
                    delta_exp = (curr["d"] - d_prev) / d_prev
                    if not np.isclose(curr["delta"], delta_exp, atol=1e-12, rtol=1e-12):
                        raise ValueError(f"Delta inconsistente en {branch}, paso {row.get('step')}.")
                    ratio = d_prev / curr["d"]
                    r_prop_exp = r_prev * (ratio ** 2)
                    alpha_prop_exp = float(prev["alpha_applied"]) * ((1.0 + delta_exp) ** -3)
                if not np.isclose(curr["r_proposed"], r_prop_exp, atol=1e-10, rtol=1e-10):
                    raise ValueError(f"Radio propuesto inconsistente en {branch}, paso {row.get('step')}.")
                if not np.isclose(curr["alpha_proposed"], alpha_prop_exp, atol=1e-10, rtol=1e-10):
                    raise ValueError(f"Alfa propuesto inconsistente en {branch}, paso {row.get('step')}.")
                if curr.get("expanded_to_r_min"):
                    r_app_exp = min(r_min, b_r_max)
                    if not np.isclose(curr["r_applied"], r_app_exp, atol=1e-10, rtol=1e-10):
                        raise ValueError(f"Ampliación mínima inconsistente en {branch}, paso {row.get('step')}.")
                    if not np.isclose(curr["alpha_applied"], r_app_exp / curr["d"], atol=1e-10, rtol=1e-10):
                        raise ValueError(f"Alfa ajustado por r_min inconsistente en {branch}, paso {row.get('step')}.")
                elif curr.get("saturated_to_r_max") or r_prop_exp > b_r_max:
                    if not np.isclose(curr["r_applied"], b_r_max, atol=1e-10, rtol=1e-10):
                        raise ValueError(f"Saturación a r_max inconsistente en {branch}, paso {row.get('step')}.")
                    if not np.isclose(curr["alpha_applied"], b_r_max / curr["d"], atol=1e-10, rtol=1e-10):
                        raise ValueError(f"Alfa saturado a r_max inconsistente en {branch}, paso {row.get('step')}.")
                else:
                    if not np.isclose(curr["r_applied"], r_prop_exp, atol=1e-10, rtol=1e-10):
                        raise ValueError(f"Radio aplicado inconsistente en {branch}, paso {row.get('step')}.")
                    if not np.isclose(curr["alpha_applied"], alpha_prop_exp, atol=1e-10, rtol=1e-10):
                        raise ValueError(f"Alfa aplicado inconsistente en {branch}, paso {row.get('step')}.")
            if row_m_min is not None and row_m_max is not None:
                w_low_exp, w_high_exp = window_bounds(
                    row_m_star, curr["r_applied"], mass_min=row_m_min, mass_max=row_m_max
                )
                if not (np.isclose(curr["window_low"], w_low_exp, atol=1e-10, rtol=1e-10)
                        and np.isclose(curr["window_high"], w_high_exp, atol=1e-10, rtol=1e-10)):
                    raise ValueError(f"Extremos recortados de ventana inconsistentes en {branch}, paso {row.get('step')}.")
        prev_anchors = anchors
    return copy.deepcopy(prev_anchors) if prev_anchors is not None else None

def propose(X, mass, rows, policy, seed):
    step=len(rows); seen={r['design_id'] for r in rows}
    available=np.array([i for i in range(len(X)) if i not in seen])
    valid=[r for r in rows if r['response']['valid']]
    t=time.perf_counter()
    if len(valid)<2:
        i=int(rng(seed,step,2).choice(available))
        return dict(design_id=i,prediction=None,front=[],predictions=None,n_train=len(valid),
                    requested='untrained',effective='random_catalog',fallback='insufficient_training',
                    target=None,fit_seconds=0.,selection_seconds=time.perf_counter()-t)
    forest=RandomForestRegressorScratch(n_estimators=60,max_depth=10)
    forest.fit_all(X[[r['design_id'] for r in valid]],
        np.array([-r['response']['mu'] for r in valid]),rng(seed,step,3))
    fit=time.perf_counter()-t; t=time.perf_counter()
    Y=np.column_stack([mass,forest.predict(X)])
    prediction_seconds=time.perf_counter()-t; t=time.perf_counter()
    front=available[front_indices(Y[available])]
    j,info=select(Y[front],policy,float(rng(seed,step,1).random()),rng(seed,step,2))
    i=int(front[j])
    return dict(design_id=i,prediction=Y[i].tolist(),front=front.tolist(),predictions=Y.tolist(),
                n_train=len(valid),fit_seconds=fit,prediction_seconds=prediction_seconds,
                selection_seconds=time.perf_counter()-t,**info)

def trajectory(X, mass, initial, policy, seed, budget, query, path, identity):
    """Journal previo a consulta; RNG por paso hace la reanudación determinista."""
    state=read(path) if Path(path).exists() else dict(identity=identity,rows=[],pending=None)
    if state['identity']!=identity: raise ValueError('Identidad de trayectoria incompatible')
    rows=state['rows']
    if len({r['design_id'] for r in rows})!=len(rows): raise ValueError('Consulta duplicada en checkpoint')
    while len(rows)<budget:
        if state['pending'] is None:
            if len(rows)<len(initial):
                p=dict(design_id=int(initial[len(rows)]),prediction=None,front=[],predictions=None,
                       n_train=0,requested='initial',effective='initial',fallback=None,target=None)
            else: p=propose(X,mass,rows,policy,seed)
            state['pending']=p; atomic(path,state)
        p=state['pending']; response=query(p['design_id'])
        rows.append(dict(step=len(rows)+1,**p,response=response))
        state['pending']=None; atomic(path,state)
    return state

def worker(conn, X, mass, initial, policy, seed, budget, path, identity):
    """Proceso hijo sin tabla de respuestas ni ruta de acceso al oráculo."""
    def query(i):
        conn.send(('query',i)); return conn.recv()
    try:
        trajectory(X,mass,initial,policy,seed,budget,query,path,identity)
        conn.send(('done',None))
    except BaseException as exc:
        conn.send(('error',repr(exc)))
    finally: conn.close()


# ---------------------------------------------------------------------------
# mix_C_anchor: ventana centrada en el ancla con radio según su desplazamiento
# ---------------------------------------------------------------------------
# A diferencia de mix_C_local, la ventana W_t = [a_t - r_t, a_t + r_t] se centra
# en el valor barato a_t del ancla (rodilla o GAP) y no en M*. El radio de cada
# rama se actualiza con el desplazamiento del ancla entre pasos, d_t = |a_t - a_{t-1}|:
#   d_t >  r_{t-1}                 -> el ancla salió de la ventana: r_t = expand * r_{t-1}
#   d_t <= contract_below * r_{t-1} -> el ancla quedó casi fija:     r_t = contract * r_{t-1}
#   en otro caso                    -> r_t = r_{t-1}
# y se acota a [r_floor_t, r_max]. r_floor_t es el radio mínimo para que la
# ventana contenga min_eligible diseños del frente estimado del paso t.

MIX_C_ANCHOR_DEFAULTS = dict(
    weights=(0.625, 0.375),
    initial_fraction=0.25,
    max_fraction=0.5,
    expand=2.0,
    contract=0.5,
    contract_below=0.25,
    min_eligible=3,
    # Piso adicional del radio como fracción del rango barato del frente estimado
    # (tamaño declarado de la región de interés). 0 conserva la variante original.
    min_radius_front_fraction=0.0,
)


def anchor_window_floor(front_cheap, anchor, min_eligible):
    """Radio mínimo para que [anchor - r, anchor + r] contenga min_eligible diseños."""
    front_cheap = np.asarray(front_cheap, dtype=float)
    if len(front_cheap) == 0:
        raise ValueError("Frente estimado vacío.")
    k = int(min(max(1, int(min_eligible)), len(front_cheap)))
    return float(np.sort(np.abs(front_cheap - float(anchor)))[k - 1])


def update_anchor_centered_branch(branch, desc, front_cheap, cheap_min, cheap_max,
                                  prev_state=None, params=None):
    """Actualiza la rama 'knee' o 'gap' de mix_C_anchor y devuelve (estado, índices elegibles)."""
    p = dict(MIX_C_ANCHOR_DEFAULTS, **(params or {}))
    cheap_min, cheap_max = float(cheap_min), float(cheap_max)
    if not (np.isfinite(cheap_min) and np.isfinite(cheap_max) and cheap_min < cheap_max):
        raise ValueError("Rango del objetivo barato inválido.")
    span = cheap_max - cheap_min
    r_max = float(p["max_fraction"] * span)
    r_init = float(min(p["initial_fraction"] * span, r_max))
    if not desc["available"]:
        return dict(**desc, center=None, d=None, r_previous=None, r_proposed=None,
                    r_floor=None, r_applied=None, r_max=r_max, window_low=None,
                    window_high=None, n_eligible=0, rule=f"{branch}_unavailable",
                    restarted=False), np.zeros(0, dtype=int)
    front_cheap = np.asarray(front_cheap, dtype=float)
    center = float(desc["mass"])
    prev_ok = bool(prev_state is not None and prev_state.get("available")
                   and prev_state.get("r_applied") is not None)
    restarted = bool(prev_state is not None and not prev_state.get("available", False))
    if not prev_ok:
        d, r_prev, r_prop = None, None, r_init
        rule = "restarted_initial_radius" if restarted else "initial_radius"
    else:
        d = float(abs(center - float(prev_state["center"])))
        r_prev = float(prev_state["r_applied"])
        if d > r_prev:
            r_prop, rule = p["expand"] * r_prev, "anchor_left_window_expand"
        elif d <= p["contract_below"] * r_prev:
            r_prop, rule = p["contract"] * r_prev, "anchor_stable_contract"
        else:
            r_prop, rule = r_prev, "anchor_moved_keep"
    r_floor = anchor_window_floor(front_cheap, center, p["min_eligible"])
    region_floor = float(p.get("min_radius_front_fraction", 0.0)) * float(np.ptp(front_cheap))
    floor_reason = "+floor_region" if region_floor > r_floor else "+floor_min_eligible"
    r_floor = max(r_floor, region_floor)
    r_applied = float(r_prop)
    if r_applied > r_max:
        r_applied, rule = r_max, rule + "+saturated_r_max"
    if r_applied < r_floor:
        r_applied, rule = r_floor, rule + floor_reason
    low = max(cheap_min, center - r_applied)
    high = min(cheap_max, center + r_applied)
    eps = 1e-12 * max(1.0, abs(center), r_applied)
    idx = np.flatnonzero(np.abs(front_cheap - center) <= r_applied + eps)
    if len(idx) == 0:
        raise RuntimeError(f"Ventana vacía en la rama {branch}.")
    return dict(**desc, center=center, d=d, r_previous=r_prev, r_proposed=float(r_prop),
                r_floor=r_floor, r_applied=r_applied, r_max=r_max, window_low=float(low),
                window_high=float(high), n_eligible=int(len(idx)), rule=rule,
                restarted=restarted), idx


def select_mix_c_anchor(Y, draw, chooser, cheap_min, cheap_max, prev_anchors=None,
                        X_front=None, params=None):
    """Sorteo de rama (rodilla/GAP) y sorteo uniforme dentro de la ventana centrada en su ancla.

    Y: objetivos estimados del frente (columna 0 barata exacta, columna 1 costosa predicha),
    ambos en minimización.
    """
    p = dict(MIX_C_ANCHOR_DEFAULTS, **(params or {}))
    geom = front_geometry(Y)
    order, F = geom['order'], geom['F']
    front_cheap = F[:, 0]
    anchors, windows = {}, {}
    for branch in ('knee', 'gap'):
        desc = anchor_descriptor(geom, branch, X_front=X_front)
        prev = (prev_anchors or {}).get(branch)
        anchors[branch], windows[branch] = update_anchor_centered_branch(
            branch, desc, front_cheap, cheap_min, cheap_max, prev, p)
    weights = np.asarray(p["weights"], dtype=float)
    requested = ['knee', 'gap'][min(1, int(np.searchsorted(np.cumsum(weights), draw, side='right')))]
    other = 'gap' if requested == 'knee' else 'knee'
    if anchors[requested]['available']:
        effective, fallback = requested, None
    elif anchors[other]['available']:
        effective, fallback = other, f"{requested}_unavailable_used_{other}"
    else:
        effective, fallback = 'random_front', 'both_anchors_unavailable'
    win = windows[effective] if effective != 'random_front' else np.arange(len(F))
    k = int(chooser.choice(win))
    return int(order[k]), dict(
        requested=requested, effective=effective, fallback=fallback, draw=float(draw),
        front_size=int(len(F)), delta_nonconvexity=float(geom['delta_nonconvexity']),
        target=F[k].tolist(), anchors=anchors,
        active_window=(None if effective == 'random_front' else dict(
            source_branch=effective, center=anchors[effective]['center'],
            r_applied=anchors[effective]['r_applied'], window_low=anchors[effective]['window_low'],
            window_high=anchors[effective]['window_high'], n_eligible=anchors[effective]['n_eligible'],
            rule=anchors[effective]['rule'])),
    )
