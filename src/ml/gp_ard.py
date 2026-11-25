"""Proceso gaussiano Matérn 5/2 con ARD y varianza de señal perfilada por máxima verosimilitud.

Sigue la especificación del sustituto de Loka et al. (2024, apéndice 2): una escala de
longitud por variable y varianza de señal estimadas por verosimilitud. Diferencia
declarada: sin SciPy disponible, las escalas se optimizan por descenso coordenado sobre una
rejilla logarítmica (determinista), partiendo del mejor valor isotrópico; la varianza se
perfila analíticamente, alpha_hat(l) = y^T K_l^{-1} y / n. Media constante (la media muestral)
y un nugget mínimo para estabilidad numérica (respuestas deterministas del oráculo).
"""
from __future__ import annotations

import numpy as np

DEFAULT_GRID = tuple(float(v) for v in np.geomspace(0.04, 12.0, 17))


def _d2(a, b):
    return np.maximum(np.sum(a * a, axis=1)[:, None] + np.sum(b * b, axis=1) - 2 * a @ b.T, 0.0)


def _matern52(d2):
    r = np.sqrt(5.0 * d2)
    return (1.0 + r + r * r / 3.0) * np.exp(-r)


class GPARD:
    def __init__(self, grid=DEFAULT_GRID, sweeps=3, nugget=1e-8):
        self.grid = tuple(grid)
        self.sweeps = int(sweeps)
        self.nugget = float(nugget)

    def _profile(self, lengths):
        Z = self.X / lengths
        K = _matern52(_d2(Z, Z))
        n = len(Z)
        jitter = self.nugget
        for _ in range(6):
            try:
                L = np.linalg.cholesky(K + jitter * np.eye(n))
                break
            except np.linalg.LinAlgError:
                jitter *= 10.0
        else:
            return np.inf, None
        w = np.linalg.solve(L, self.y)
        alpha = max(float(w @ w) / n, 1e-300)
        nll = 0.5 * n * np.log(alpha) + float(np.log(np.diag(L)).sum())
        return nll, (lengths.copy(), L, w, alpha)

    def fit(self, X, y):
        X = np.atleast_2d(np.asarray(X, dtype=float))
        y = np.asarray(y, dtype=float).ravel()
        if len(X) != len(y) or len(y) < 2:
            raise ValueError("Se requieren al menos dos observaciones.")
        self.X, self.center = X, float(y.mean())
        self.y = y - self.center
        dim = X.shape[1]
        best = (np.inf, None)
        for g in self.grid:  # arranque isotrópico
            cand = self._profile(np.full(dim, g))
            if cand[0] < best[0]:
                best = cand
        if best[1] is None:
            raise np.linalg.LinAlgError("No se pudo factorizar la covarianza.")
        current = best[1][0]
        for _ in range(self.sweeps):
            improved = False
            for j in range(dim):
                for g in self.grid:
                    if g == current[j]:
                        continue
                    trial = current.copy()
                    trial[j] = g
                    cand = self._profile(trial)
                    if cand[0] < best[0] - 1e-12:
                        best, current, improved = cand, trial, True
            if not improved:
                break
        self.nll_ = best[0]
        self.lengths_, self.L_, self.w_, self.alpha_ = best[1]
        return self

    def predict(self, Xc):
        Xc = np.atleast_2d(np.asarray(Xc, dtype=float))
        cross = _matern52(_d2(self.X / self.lengths_, Xc / self.lengths_))
        proj = np.linalg.solve(self.L_, cross)
        mean = self.center + self.w_ @ proj
        sd = np.sqrt(self.alpha_ * np.maximum(1.0 - np.sum(proj * proj, axis=0), 0.0))
        return mean, sd


def gp_ard_predict(train, target, candidates, **kw):
    gp = GPARD(**kw).fit(train, target)
    mean, sd = gp.predict(candidates)
    return mean, sd, gp.lengths_.tolist()
