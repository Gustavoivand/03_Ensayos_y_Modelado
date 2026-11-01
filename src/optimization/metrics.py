"""Métricas exactas de calidad multiobjetivo implementadas desde cero en NumPy.

Incluye:
- Hipervolumen 2D exacto por descomposición en franjas (Ec. 3.19 del marco teórico).
- Distancia Generacional Invertida (IGD, Ec. 3.20) e IGD+ (débilmente Pareto-compatible).
"""

from __future__ import annotations

import numpy as np

from .pareto import non_dominated_indices


def hypervolume_2d(Y: np.ndarray, ref_point: np.ndarray) -> float:
    """Calcula el hipervolumen exacto en R^2 para minimización (Ec. 3.19):
    HV(A; r) = sum_{j=1}^q (r_1 - a_1^j) * (a_2^{j-1} - a_2^j), con a_2^0 = r_2."""
    Y_arr = np.atleast_2d(np.asarray(Y, dtype=float))
    if Y_arr.size == 0:
        return 0.0

    r1, r2 = float(ref_point[0]), float(ref_point[1])
    # Conservar únicamente puntos que dominan estrictamente al punto de referencia
    valid_mask = (Y_arr[:, 0] <= r1) & (Y_arr[:, 1] <= r2)
    Y_dom = Y_arr[valid_mask]
    if Y_dom.shape[0] == 0:
        return 0.0

    nd_idx = non_dominated_indices(Y_dom)
    pts = Y_dom[nd_idx]
    order = np.argsort(pts[:, 0])
    pts = pts[order]

    hv = 0.0
    prev_f2 = r2
    for j in range(pts.shape[0]):
        a1, a2 = float(pts[j, 0]), float(pts[j, 1])
        width = max(0.0, r1 - a1)
        height = max(0.0, prev_f2 - a2)
        hv += width * height
        prev_f2 = min(prev_f2, a2)

    return float(hv)


def igd(Y_approx: np.ndarray, Y_ref: np.ndarray) -> float:
    """Distancia Generacional Invertida respecto a un frente de referencia R (Ec. 3.20)."""
    A = np.atleast_2d(np.asarray(Y_approx, dtype=float))
    R = np.atleast_2d(np.asarray(Y_ref, dtype=float))
    if A.size == 0 or R.size == 0:
        return float("inf")

    diffs = R[:, None, :] - A[None, :, :]
    dists = np.linalg.norm(diffs, axis=2)
    return float(np.mean(np.min(dists, axis=1)))


def igd_plus(Y_approx: np.ndarray, Y_ref: np.ndarray) -> float:
    """Indicador IGD+ (Ishibuchi et al., 2015) compatible con dominancia de Pareto."""
    A = np.atleast_2d(np.asarray(Y_approx, dtype=float))
    R = np.atleast_2d(np.asarray(Y_ref, dtype=float))
    if A.size == 0 or R.size == 0:
        return float("inf")

    plus_diffs = np.maximum(0.0, A[None, :, :] - R[:, None, :])
    dists = np.linalg.norm(plus_diffs, axis=2)
    return float(np.mean(np.min(dists, axis=1)))
