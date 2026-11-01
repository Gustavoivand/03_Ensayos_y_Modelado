"""Operadores fundamentales de dominancia de Pareto y normalización afín en R^2."""

from __future__ import annotations

from typing import Optional, Tuple
import numpy as np


def dominates(a: np.ndarray, b: np.ndarray) -> bool:
    """Retorna True si el vector `a` domina en sentido de Pareto (minimización) a `b`."""
    return bool(np.all(a <= b) and np.any(a < b))


def non_dominated_indices(Y: np.ndarray) -> np.ndarray:
    """Obtiene los índices de los puntos no dominados ND(Y) en O(N log N) para R^2
    (y exacto general para cualquier dimensión m >= 2)."""
    Y_arr = np.atleast_2d(np.asarray(Y, dtype=float))
    n = Y_arr.shape[0]
    if n == 0:
        return np.zeros(0, dtype=int)

    if Y_arr.shape[1] == 2:
        # Ordenar por f1 creciente y, en empate, por f2 creciente
        order = np.lexsort((Y_arr[:, 1], Y_arr[:, 0]))
        keep = []
        best_f2 = np.inf
        for idx in order:
            f1_val, f2_val = Y_arr[idx, 0], Y_arr[idx, 1]
            if not keep:
                keep.append(int(idx))
                best_f2 = f2_val
            else:
                prev_idx = keep[-1]
                # Si es idéntico en ambos objetivos, conservar el primero; si mejora estrictamente f2, agregar
                if f2_val < best_f2 - 1.0e-12:
                    if abs(f1_val - Y_arr[prev_idx, 0]) <= 1.0e-12:
                        keep[-1] = int(idx)
                    else:
                        keep.append(int(idx))
                    best_f2 = f2_val
        return np.array(keep, dtype=int)

    is_nd = np.ones(n, dtype=bool)
    for i in range(n):
        if not is_nd[i]:
            continue
        for j in range(n):
            if i != j and is_nd[j]:
                if np.all(Y_arr[j] <= Y_arr[i]) and np.any(Y_arr[j] < Y_arr[i]):
                    is_nd[i] = False
                    break
    return np.flatnonzero(is_nd)


def non_dominated_filter(X: np.ndarray, Y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Filtra (X, Y) conservando únicamente el conjunto no dominado ordenado por f_1."""
    idx = non_dominated_indices(Y)
    return X[idx], Y[idx], idx


def normalize_objectives(
    Y: np.ndarray,
    bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Transformación afín por componente (Ec. 3.4 del marco teórico):
    y_tilde_i = (y_i - a_i) / (b_i - a_i), manejando rangos degenerados de forma segura."""
    Y_arr = np.atleast_2d(np.asarray(Y, dtype=float))
    if bounds is None:
        a = np.min(Y_arr, axis=0)
        b = np.max(Y_arr, axis=0)
    else:
        a = np.asarray(bounds[0], dtype=float)
        b = np.asarray(bounds[1], dtype=float)

    span = np.where((b - a) > 1.0e-12, b - a, 1.0)
    Y_norm = (Y_arr - a) / span
    return Y_norm, a, b
