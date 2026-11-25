"""Problemas sintéticos restringidos BNH y SRN de la suite de Loka et al. (2024).

Loka et al. (Engineering with Computers 40:2143-2159, tabla 5) usan BNH y SRN con
d=2, un objetivo costoso, uno barato, una restricción costosa y una barata, y puntos
de referencia [150, 100] y [800, 200]. El artículo no indica qué objetivo y qué
restricción son baratos: aquí se ASUME f1 y g1 baratos, f2 y g2 costosos (configurable
mediante `swap_objectives`). Todas las funciones en minimización con g(x) <= 0.

Definiciones estándar:
  BNH (Binh y Korn, 1997), x1 en [0,5], x2 en [0,3]
    f1 = 4 x1^2 + 4 x2^2            f2 = (x1-5)^2 + (x2-5)^2
    g1 = (x1-5)^2 + x2^2 - 25       g2 = 7.7 - (x1-8)^2 - (x2+3)^2
  SRN (Srinivas y Deb, 1994), x en [-20,20]^2
    f1 = 2 + (x1-2)^2 + (x2-1)^2    f2 = 9 x1 - (x2-1)^2
    g1 = x1^2 + x2^2 - 225          g2 = x1 - 3 x2 + 10
"""
from dataclasses import dataclass
from typing import Callable

import numpy as np

from ..optimization.metrics import hypervolume_2d


@dataclass(frozen=True)
class CheapExpensiveProblem:
    name: str
    lower: np.ndarray
    upper: np.ndarray
    f_cheap: Callable
    f_expensive: Callable
    g_cheap: Callable
    g_expensive: Callable
    reference: np.ndarray

    @property
    def dim(self):
        return len(self.lower)

    def evaluate(self, X):
        """Evaluación completa (la parte costosa es la que el presupuesto contabiliza)."""
        X = np.atleast_2d(np.asarray(X, dtype=float))
        f1, f2 = self.f_cheap(X), self.f_expensive(X)
        g1, g2 = self.g_cheap(X), self.g_expensive(X)
        return dict(f_cheap=f1, f_expensive=f2, g_cheap=g1, g_expensive=g2,
                    feasible=(g1 <= 0) & (g2 <= 0))

    def scale(self, U):
        return self.lower + np.asarray(U, dtype=float) * (self.upper - self.lower)

    def unit(self, X):
        return (np.asarray(X, dtype=float) - self.lower) / (self.upper - self.lower)


def _bnh():
    return CheapExpensiveProblem(
        name="BNH",
        lower=np.array([0.0, 0.0]), upper=np.array([5.0, 3.0]),
        f_cheap=lambda X: 4 * X[:, 0] ** 2 + 4 * X[:, 1] ** 2,
        f_expensive=lambda X: (X[:, 0] - 5) ** 2 + (X[:, 1] - 5) ** 2,
        g_cheap=lambda X: (X[:, 0] - 5) ** 2 + X[:, 1] ** 2 - 25,
        g_expensive=lambda X: 7.7 - (X[:, 0] - 8) ** 2 - (X[:, 1] + 3) ** 2,
        reference=np.array([150.0, 100.0]),
    )


def _srn():
    return CheapExpensiveProblem(
        name="SRN",
        lower=np.array([-20.0, -20.0]), upper=np.array([20.0, 20.0]),
        f_cheap=lambda X: 2 + (X[:, 0] - 2) ** 2 + (X[:, 1] - 1) ** 2,
        f_expensive=lambda X: 9 * X[:, 0] - (X[:, 1] - 1) ** 2,
        g_cheap=lambda X: X[:, 0] ** 2 + X[:, 1] ** 2 - 225,
        g_expensive=lambda X: X[:, 0] - 3 * X[:, 1] + 10,
        reference=np.array([800.0, 200.0]),
    )


PROBLEMS = dict(BNH=_bnh, SRN=_srn)


def get_problem(name, swap_objectives=False):
    p = PROBLEMS[name]()
    if not swap_objectives:
        return p
    return CheapExpensiveProblem(p.name + "_swap", p.lower, p.upper, p.f_expensive, p.f_cheap,
                                 p.g_expensive, p.g_cheap, p.reference[::-1].copy())


_PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)


def halton(n, d, shift=None):
    """Secuencia de Halton (radical inverso) con rotación de Cranley-Patterson opcional."""
    if d > len(_PRIMES):
        raise ValueError("Dimensión no soportada.")
    out = np.empty((n, d))
    for j in range(d):
        base = _PRIMES[j]
        for i in range(n):
            k, f, r = i + 1, 1.0, 0.0
            while k > 0:
                f /= base
                r += f * (k % base)
                k //= base
            out[i, j] = r
    if shift is not None:
        out = (out + np.asarray(shift, dtype=float)) % 1.0
    return out


def dense_reference(problem, per_axis=1500):
    """Malla densa: frente factible verdadero aproximado, HV y rango barato factible."""
    g = np.linspace(0, 1, per_axis)
    U = np.array(np.meshgrid(g, g)).reshape(2, -1).T
    ev = problem.evaluate(problem.scale(U))
    Y = np.column_stack([ev["f_cheap"], ev["f_expensive"]])[ev["feasible"]]
    cheap_ok = ev["g_cheap"] <= 0
    return dict(
        hv=hypervolume_2d(Y, problem.reference),
        cheap_min=float(ev["f_cheap"][cheap_ok].min()),
        cheap_max=float(ev["f_cheap"][cheap_ok].max()),
        n_grid=int(len(U)),
    )


def true_front_and_knee(problem, per_axis=1500):
    """Frente factible verdadero en malla densa, normalizado a [0,1]^2, y su rodilla.

    La rodilla usa la misma definición que el selector (máxima distancia a la cuerda
    entre extremos en objetivos normalizados), aplicada al frente verdadero.
    """
    from ..optimization.geometry import find_knee_point_index
    from ..optimization.pareto import non_dominated_indices
    g = np.linspace(0, 1, per_axis)
    U = np.array(np.meshgrid(g, g)).reshape(2, -1).T
    ev = problem.evaluate(problem.scale(U))
    Y = np.column_stack([ev["f_cheap"], ev["f_expensive"]])[ev["feasible"]]
    F = Y[non_dominated_indices(Y)]
    F = F[np.argsort(F[:, 0])]
    lo, hi = F.min(axis=0), F.max(axis=0)
    Z = (F - lo) / (hi - lo)
    knee = Z[find_knee_point_index(Z)]  # misma regla que el selector, sin la envolvente O(n^2)
    return dict(front=Z, lo=lo, span=hi - lo, knee_norm=knee, knee=lo + knee * (hi - lo))


def knee_recovery(points, truth, eps, rho):
    """Puntos observados factibles 'recuperados en la rodilla'.

    Un punto cuenta si (i) su distancia aditiva IGD+ al frente verdadero normalizado es
    <= eps y (ii) el punto del frente verdadero más cercano en ese sentido está a
    distancia euclídea <= rho de la rodilla verdadera. Devuelve una máscara booleana.
    """
    P = np.asarray(points, dtype=float).reshape(-1, 2)
    if len(P) == 0:
        return np.zeros(0, dtype=bool)
    Z = (P - truth["lo"]) / truth["span"]
    F = truth["front"]
    dplus = np.linalg.norm(np.maximum(Z[:, None, :] - F[None, :, :], 0), axis=2)
    j = np.argmin(dplus, axis=1)
    near_front = dplus[np.arange(len(Z)), j] <= eps
    in_region = np.linalg.norm(F[j] - truth["knee_norm"], axis=1) <= rho
    return near_front & in_region


def knee_coverage(points, truth, eps, rho):
    """Cobertura distinta de la región de rodilla del frente verdadero.

    Fracción de los puntos del frente verdadero normalizado situados a <= rho de la
    rodilla que tienen al menos un punto observado a distancia euclídea <= eps. A
    diferencia de `knee_recovery`, repetir consultas en el mismo sitio no la aumenta.
    """
    F = truth["front"]
    region = F[np.linalg.norm(F - truth["knee_norm"], axis=1) <= rho]
    P = np.asarray(points, dtype=float).reshape(-1, 2)
    if len(region) == 0:
        raise ValueError("Región de rodilla vacía.")
    if len(P) == 0:
        return 0.0
    Z = (P - truth["lo"]) / truth["span"]
    dist = np.linalg.norm(region[:, None, :] - Z[None, :, :], axis=2)
    return float(np.mean(dist.min(axis=1) <= eps))
