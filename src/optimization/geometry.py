"""Geometría del frente de Pareto estimado, detección de Knee Point, Convex Gap
e inversión numérica hacia el espacio de variables de entrada R^n.

Implementa las ecuaciones del Capítulo 3 del Plan de Tesis y la política activa:
1. Cadena convexa eficiente inferior H(S) y discrepancia de no convexidad delta_nc(S).
2. Si el frente estimado es convexo (delta_nc <= tau): selecciona el Punto de Rodilla
   (Knee Point) respecto a la cuerda extrema.
3. Si el frente estimado NO es convexo (delta_nc > tau): traza la cuerda que une los
   extremos entre el Knee Point y la brecha convexa (Convex Gap), obtiene el punto y*
   más alejado a dicha cuerda, e invierte el mapeo buscando el vector de variables de
   entrada x* in R^n no evaluado cuya salida predicha reproduce mejor y* para corregir
   el surrogate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Set, Tuple
import numpy as np

from ..importer.section_catalog import SectionCatalog
from .pareto import normalize_objectives


@dataclass
class ParetoGeometryAnalysis:
    is_convex: bool
    branch_selected: str
    delta_nonconvexity: float
    front_points_raw: np.ndarray
    front_points_norm: np.ndarray
    lower_hull_indices: np.ndarray
    knee_index: int
    knee_point_raw: np.ndarray
    chord_start_raw: np.ndarray
    chord_end_raw: np.ndarray
    target_point_raw: np.ndarray
    target_point_norm: np.ndarray
    selected_x: np.ndarray
    selected_pred_y_raw: np.ndarray
    inverse_distance_norm: float


def point_to_segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """Distancia euclídea exacta del punto `p` al segmento cerrado `[a, b]` (Ec. 3.16)."""
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom <= 1.0e-15:
        return float(np.linalg.norm(p - a))
    t = float(np.clip(np.dot(p - a, ab) / denom, 0.0, 1.0))
    proj = a + t * ab
    return float(np.linalg.norm(p - proj))


def point_to_polyline_distance(p: np.ndarray, poly: np.ndarray) -> float:
    """Distancia mínima de un punto `p` a una cadena poligonal ordenada `poly`."""
    if poly.shape[0] == 1:
        return float(np.linalg.norm(p - poly[0]))
    best = np.inf
    for i in range(poly.shape[0] - 1):
        d = point_to_segment_distance(p, poly[i], poly[i + 1])
        if d < best:
            best = d
    return float(best)


def lower_convex_hull_indices(Y_sorted: np.ndarray, eps: float = 1.0e-12) -> np.ndarray:
    """Obtiene los índices de la cadena eficiente convexa inferior H(S) para un
    frente biobjetivo ordenado con primera coordenada estrictamente creciente.

    Un trío consecutivo (u, v, w) mantiene convexidad decreciente si y solo si las
    pendientes son crecientes: (v_1 - u_1)(w_2 - u_2) - (v_2 - u_2)(w_1 - u_1) > 0.
    Nota: si v es colineal sobre un segmento recto convexo, pertenece a H(S) con
    distancia nula; aquí conservamos los vértices extremos de H(S) para identificar
    exactamente los bolsillos de brecha no convexa (h_m, h_{m+1}).
    """
    q = Y_sorted.shape[0]
    if q <= 2:
        return np.arange(q, dtype=int)

    hull: List[int] = []
    for idx in range(q):
        w = Y_sorted[idx]
        while len(hull) >= 2:
            u = Y_sorted[hull[-2]]
            v = Y_sorted[hull[-1]]
            cross = (v[0] - u[0]) * (w[1] - u[1]) - (v[1] - u[1]) * (w[0] - u[0])
            if cross <= eps:
                hull.pop()
            else:
                break
        hull.append(idx)
    return np.array(hull, dtype=int)


def find_knee_point_index(Y_norm: np.ndarray) -> int:
    """Identifica el índice del Knee Point sobre el frente normalizado en [0, 1]^2."""
    q = Y_norm.shape[0]
    if q <= 2:
        return 0

    a_ext = Y_norm[0]
    b_ext = Y_norm[-1]

    # Protuberancia firmada hacia el punto ideal (0, 0) respecto de la recta que une a_ext y b_ext
    # Vector normal unitario apuntando hacia abajo-izquierda:
    chord = b_ext - a_ext
    chord_len = float(np.linalg.norm(chord))
    if chord_len <= 1.0e-12:
        return q // 2

    # Como a_ext=(0,1) y b_ext=(1,0), chord=(1, -1), normal hacia (0,0) es (-1, -1)/sqrt(2)
    normal_to_ideal = np.array([chord[1], -chord[0]], dtype=float) / chord_len
    if np.dot(normal_to_ideal, -a_ext) < 0:
        normal_to_ideal = -normal_to_ideal

    interior = np.arange(1, q - 1)
    bulges = np.array([float(np.dot(Y_norm[j] - a_ext, normal_to_ideal)) for j in interior])

    if np.max(bulges) > 1.0e-9:
        return int(interior[int(np.argmax(bulges))])

    # Si todos los puntos interiores están por encima de la cuerda extrema, usar máxima distancia a cuerda
    dists = np.array(
        [point_to_segment_distance(Y_norm[j], a_ext, b_ext) for j in interior]
    )
    return int(interior[int(np.argmax(dists))])


def analyze_pareto_geometry_and_select(
    X_front: np.ndarray,
    Y_front: np.ndarray,
    X_archive: np.ndarray,
    Y_archive: np.ndarray,
    evaluated_keys: Set[Tuple[int, ...]],
    catalog: SectionCatalog,
    eval_surrogate_batch_fn: Callable[[np.ndarray], np.ndarray],
    rng: np.random.Generator,
    convexity_tol: float = 1.0e-3,
    extra_inverse_samples: int = 300,
) -> ParetoGeometryAnalysis:
    """Analiza la geometría del frente estimado y obtiene el punto de evaluación x* in R^n."""
    # Ordenar el frente estimado por primera coordenada creciente
    order = np.argsort(Y_front[:, 0])
    Xf = X_front[order]
    Yf = Y_front[order]
    q = Yf.shape[0]

    Y_norm, a_bound, b_bound = normalize_objectives(Yf)

    if q == 1:
        hull_idx = np.array([0], dtype=int)
        knee_idx = 0
        is_convex = True
        delta_nc = 0.0
        branch = "convex_single_point"
        chord_s, chord_e = Yf[0], Yf[0]
        y_target_raw = Yf[0]
        y_target_norm = Y_norm[0]
        ref_x = Xf[0]
    elif q == 2:
        hull_idx = np.array([0, 1], dtype=int)
        knee_idx = 0
        is_convex = True
        delta_nc = 0.0
        branch = "convex_two_point_chord_midpoint"
        chord_s, chord_e = Yf[0], Yf[1]
        y_target_raw = 0.5 * (Yf[0] + Yf[1])
        y_target_norm = 0.5 * (Y_norm[0] + Y_norm[1])
        ref_x = Xf[0]
    else:
        hull_idx = lower_convex_hull_indices(Y_norm)
        hull_poly = Y_norm[hull_idx]

        # Discrepancia de no convexidad delta_nc(S) = max_{y in S} d(y, H_S) (Ec. 3.13)
        gap_dists = np.array(
            [point_to_polyline_distance(Y_norm[j], hull_poly) for j in range(q)],
            dtype=float,
        )
        delta_nc = float(np.max(gap_dists))
        knee_idx = find_knee_point_index(Y_norm)

        if delta_nc <= convexity_tol:
            # Frente convexo -> agregar el Punto de Rodilla (Knee Point)
            is_convex = True
            branch = "convex_knee_point"
            chord_s, chord_e = Yf[0], Yf[-1]
            target_idx = knee_idx
            y_target_raw = Yf[target_idx]
            y_target_norm = Y_norm[target_idx]
            ref_x = Xf[target_idx]
        else:
            # Frente NO convexo -> cuerda entre los extremos del Knee Point y la Brecha Convexa (Convex Gap)
            is_convex = False
            branch = "nonconvex_knee_convex_gap_chord"
            idx_max_gap = int(np.argmax(gap_dists))

            # Localizar el bolsillo de brecha convexa [h_m, h_{m+1}] que contiene la mayor discrepancia
            pocket_left = 0
            pocket_right = q - 1
            for m in range(hull_idx.size - 1):
                if hull_idx[m] <= idx_max_gap <= hull_idx[m + 1]:
                    pocket_left = int(hull_idx[m])
                    pocket_right = int(hull_idx[m + 1])
                    break

            # Extremos conjuntos que abarcan el Knee Point y la Brecha Convexa
            span_left = min(knee_idx, pocket_left)
            span_right = max(knee_idx, pocket_right)
            if span_right <= span_left + 1:
                span_left = 0
                span_right = q - 1

            a_chord = Y_norm[span_left]
            b_chord = Y_norm[span_right]
            chord_s = Yf[span_left]
            chord_e = Yf[span_right]

            # Buscar el punto más alejado a dicha cuerda, priorizando los puntos en la brecha no convexa
            cand_indices = [
                k for k in range(span_left + 1, span_right) if gap_dists[k] > 1.0e-9
            ]
            if not cand_indices:
                cand_indices = list(range(span_left + 1, span_right))

            chord_dists = [
                point_to_segment_distance(Y_norm[k], a_chord, b_chord)
                for k in cand_indices
            ]
            target_idx = int(cand_indices[int(np.argmax(chord_dists))])
            y_target_raw = Yf[target_idx]
            y_target_norm = Y_norm[target_idx]
            ref_x = Xf[target_idx]

    # Análisis inverso en R^n: encontrar el vector de entrada x* no evaluado cuya salida
    # predicha (M(x*), f2_hat(x*)) reproduce de forma óptima y_target_raw para corregir al surrogate.
    sel_x, sel_pred_y, inv_dist = _solve_inverse_design(
        y_target_norm=y_target_norm,
        a_bound=a_bound,
        b_bound=b_bound,
        ref_x=ref_x,
        X_front=Xf,
        X_archive=X_archive,
        Y_archive=Y_archive,
        evaluated_keys=evaluated_keys,
        catalog=catalog,
        eval_surrogate_batch_fn=eval_surrogate_batch_fn,
        rng=rng,
        extra_samples=extra_inverse_samples,
    )

    return ParetoGeometryAnalysis(
        is_convex=is_convex,
        branch_selected=branch,
        delta_nonconvexity=delta_nc,
        front_points_raw=Yf,
        front_points_norm=Y_norm,
        lower_hull_indices=hull_idx,
        knee_index=knee_idx,
        knee_point_raw=Yf[knee_idx],
        chord_start_raw=chord_s,
        chord_end_raw=chord_e,
        target_point_raw=y_target_raw,
        target_point_norm=y_target_norm,
        selected_x=sel_x,
        selected_pred_y_raw=sel_pred_y,
        inverse_distance_norm=inv_dist,
    )


def _solve_inverse_design(
    y_target_norm: np.ndarray,
    a_bound: np.ndarray,
    b_bound: np.ndarray,
    ref_x: np.ndarray,
    X_front: np.ndarray,
    X_archive: np.ndarray,
    Y_archive: np.ndarray,
    evaluated_keys: Set[Tuple[int, ...]],
    catalog: SectionCatalog,
    eval_surrogate_batch_fn: Callable[[np.ndarray], np.ndarray],
    rng: np.random.Generator,
    extra_samples: int,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Busca en el espacio de entrada R^n el diseño factible no evaluado x* cuya salida
    estimada minimiza ||F_hat_tilde(x) - y_target_norm||_2."""
    low, high = catalog.bounds_int
    dim = catalog.dimension

    # 1. Filtrar archivo de NSGA-II excluyendo puntos ya simulados en OpenSeesPy
    cand_x_list: List[np.ndarray] = []
    cand_y_list: List[np.ndarray] = []
    seen_local: Set[Tuple[int, ...]] = set(evaluated_keys)

    for i in range(X_archive.shape[0]):
        key = tuple(int(v) for v in X_archive[i])
        if key not in seen_local:
            seen_local.add(key)
            cand_x_list.append(X_archive[i])
            cand_y_list.append(Y_archive[i])

    # 2. Generar vecindario estructurado alrededor de ref_x y del frente + exploración
    new_neighbors: List[np.ndarray] = []
    seeds = [ref_x] + [X_front[i] for i in range(min(8, X_front.shape[0]))]

    for seed in seeds:
        # Perturbaciones unidimensionales de paso +/-1 y +/-2
        for j in range(dim):
            for delta in (-2, -1, 1, 2):
                val = int(seed[j]) + delta
                if low[j] <= val <= high[j]:
                    nb = seed.copy()
                    nb[j] = val
                    k_nb = tuple(int(v) for v in nb)
                    if k_nb not in seen_local:
                        seen_local.add(k_nb)
                        new_neighbors.append(nb)

    # Perturbaciones de 2 coordenadas alrededor de ref_x
    for _ in range(min(120, extra_samples // 2)):
        nb = ref_x.copy()
        j1, j2 = rng.choice(dim, size=min(2, dim), replace=False)
        nb[j1] = int(np.clip(nb[j1] + int(rng.choice([-2, -1, 1, 2])), low[j1], high[j1]))
        nb[j2] = int(np.clip(nb[j2] + int(rng.choice([-2, -1, 1, 2])), low[j2], high[j2]))
        k_nb = tuple(int(v) for v in nb)
        if k_nb not in seen_local:
            seen_local.add(k_nb)
            new_neighbors.append(nb)

    # Muestras aleatorias adicionales en el universo VAR
    for _ in range(extra_samples):
        rnd = np.array([rng.integers(low[j], high[j] + 1) for j in range(dim)], dtype=int)
        k_rnd = tuple(int(v) for v in rnd)
        if k_rnd not in seen_local:
            seen_local.add(k_rnd)
            new_neighbors.append(rnd)

    if new_neighbors:
        X_new = np.vstack(new_neighbors)
        Y_new = eval_surrogate_batch_fn(X_new)
        cand_x_list.extend(list(X_new))
        cand_y_list.extend(list(Y_new))

    if not cand_x_list:
        fallback_x = catalog.sample_random(1, rng, exclude_keys=evaluated_keys)[0]
        fallback_y = eval_surrogate_batch_fn(fallback_x.reshape(1, -1))[0]
        return fallback_x, fallback_y, 0.0

    X_cands = np.vstack(cand_x_list)
    Y_cands = np.vstack(cand_y_list)
    Y_cands_norm, _, _ = normalize_objectives(Y_cands, bounds=(a_bound, b_bound))

    dists = np.linalg.norm(Y_cands_norm - y_target_norm.reshape(1, 2), axis=1)
    best_i = int(np.argmin(dists))
    return X_cands[best_i].copy(), Y_cands[best_i].copy(), float(dists[best_i])
