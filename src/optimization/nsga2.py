"""Implementación propia desde cero de NSGA-II (Deb et al., 2002) en Python/NumPy.

Soporta variables discretas/enteras de catálogos estructurales (`VAR_C` y `VAR_V`)
y se emplea tanto para:
1. Optimizar rápidamente sobre el par `(M(x), f2_hat(x))` asistido por el surrogate.
2. Ejecutar el Método 3 de control (`Direct_NSGA2`) directamente sobre OpenSeesPy
   partiendo de la misma población inicial y presupuesto de parada.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple
import numpy as np

from .pareto import non_dominated_filter


@dataclass
class NSGA2Config:
    pop_size: int = 60
    n_generations: int = 35
    crossover_prob: float = 0.90
    mutation_prob: float = 0.20


@dataclass
class NSGA2Result:
    X_front: np.ndarray
    Y_front: np.ndarray
    X_pop: np.ndarray
    Y_pop: np.ndarray
    X_archive: np.ndarray
    Y_archive: np.ndarray


class NSGA2Optimizer:
    """Optimizador evolutivo biobjetivo NSGA-II sin librerías externas."""

    def __init__(
        self,
        lower_bounds: np.ndarray,
        upper_bounds: np.ndarray,
        config: Optional[NSGA2Config] = None,
    ) -> None:
        self.low = np.asarray(lower_bounds, dtype=int).ravel()
        self.high = np.asarray(upper_bounds, dtype=int).ravel()
        self.dim = self.low.size
        self.config = config or NSGA2Config()

    @staticmethod
    def fast_non_dominated_sort(Y: np.ndarray) -> Tuple[List[List[int]], np.ndarray]:
        """Ordenamiento rápido no dominado vectorizado en NumPy en frentes F_0, F_1, ..."""
        n = Y.shape[0]
        if n == 0:
            return [[]], np.zeros(0, dtype=int)

        le = np.all(Y[:, None, :] <= Y[None, :, :], axis=2)
        lt = np.any(Y[:, None, :] < Y[None, :, :], axis=2)
        dom_mat = le & lt  # dom_mat[p, q] == True ssi p domina a q

        dom_counts = np.sum(dom_mat, axis=0).astype(int)
        dominated_sets: List[List[int]] = [
            np.flatnonzero(dom_mat[p]).tolist() for p in range(n)
        ]
        ranks = np.zeros(n, dtype=int)
        first_front = np.flatnonzero(dom_counts == 0).tolist()
        fronts: List[List[int]] = [first_front]

        i = 0
        while i < len(fronts) and fronts[i]:
            next_front: List[int] = []
            for p in fronts[i]:
                for q in dominated_sets[p]:
                    dom_counts[q] -= 1
                    if dom_counts[q] == 0:
                        ranks[q] = i + 1
                        next_front.append(q)
            i += 1
            if next_front:
                fronts.append(next_front)

        return fronts, ranks

    @staticmethod
    def crowding_distance(Y: np.ndarray, front: List[int]) -> np.ndarray:
        """Distancia de hacinamiento de Deb et al. (2002) dentro de un frente."""
        k = len(front)
        dist = np.zeros(k, dtype=float)
        if k <= 2:
            dist[:] = np.inf
            return dist

        m_obj = Y.shape[1]
        front_Y = Y[front]

        for m in range(m_obj):
            order = np.argsort(front_Y[:, m])
            dist[order[0]] = np.inf
            dist[order[-1]] = np.inf
            f_min = front_Y[order[0], m]
            f_max = front_Y[order[-1], m]
            span = f_max - f_min
            if span <= 1.0e-12:
                continue
            for j in range(1, k - 1):
                if not np.isinf(dist[order[j]]):
                    dist[order[j]] += (
                        front_Y[order[j + 1], m] - front_Y[order[j - 1], m]
                    ) / span
        return dist

    def environmental_selection(
        self, X_comb: np.ndarray, Y_comb: np.ndarray, target_size: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Selección elitista (mu + lambda) por rango de frente y distancia de hacinamiento."""
        fronts, _ = self.fast_non_dominated_sort(Y_comb)
        chosen: List[int] = []

        for front in fronts:
            if len(chosen) + len(front) <= target_size:
                chosen.extend(front)
            else:
                rem = target_size - len(chosen)
                if rem > 0:
                    cd = self.crowding_distance(Y_comb, front)
                    order = np.argsort(-cd)
                    chosen.extend(front[idx] for idx in order[:rem])
                break

        sel = np.array(chosen, dtype=int)
        return X_comb[sel], Y_comb[sel]

    def generate_offspring(
        self,
        X_pop: np.ndarray,
        Y_pop: np.ndarray,
        n_offspring: int,
        rng: np.random.Generator,
        exclude_keys: Optional[set[Tuple[int, ...]]] = None,
    ) -> np.ndarray:
        """Genera `n_offspring` hijos mediante torneo binario, cruce uniforme/aritmético y mutación."""
        n_pop = X_pop.shape[0]
        fronts, ranks = self.fast_non_dominated_sort(Y_pop)
        crowding = np.zeros(n_pop, dtype=float)
        for front in fronts:
            cd = self.crowding_distance(Y_pop, front)
            for loc_i, glob_i in enumerate(front):
                crowding[glob_i] = cd[loc_i]

        def tournament_pick() -> int:
            i1, i2 = int(rng.integers(0, n_pop)), int(rng.integers(0, n_pop))
            if ranks[i1] < ranks[i2]:
                return i1
            if ranks[i2] < ranks[i1]:
                return i2
            if crowding[i1] > crowding[i2]:
                return i1
            if crowding[i2] > crowding[i1]:
                return i2
            return i1 if rng.random() < 0.5 else i2

        children: List[np.ndarray] = []
        seen = set() if exclude_keys is None else set(exclude_keys)
        attempts = 0
        max_attempts = max(400, n_offspring * 40)

        while len(children) < n_offspring and attempts < max_attempts:
            attempts += 1
            p1 = X_pop[tournament_pick()].copy()
            p2 = X_pop[tournament_pick()].copy()

            # Cruce híbrido (uniforme o combinación entera redondeada)
            if rng.random() < self.config.crossover_prob:
                if rng.random() < 0.65:
                    mask = rng.random(self.dim) < 0.5
                    c1 = np.where(mask, p1, p2)
                else:
                    alpha = rng.uniform(0.25, 0.75, size=self.dim)
                    c1 = np.rint(alpha * p1 + (1.0 - alpha) * p2).astype(int)
            else:
                c1 = p1

            # Mutación entera por coordenada (paso corto o reasignación de catálogo)
            for j in range(self.dim):
                if rng.random() < self.config.mutation_prob:
                    if rng.random() < 0.70:
                        step = int(rng.choice([-2, -1, 1, 2]))
                        c1[j] = int(np.clip(c1[j] + step, self.low[j], self.high[j]))
                    else:
                        c1[j] = int(rng.integers(self.low[j], self.high[j] + 1))

            c1 = np.clip(c1, self.low, self.high)
            key = tuple(int(v) for v in c1)
            if key not in seen:
                seen.add(key)
                children.append(c1)

        # Completar con muestreo uniforme si el vecindario se saturó
        while len(children) < n_offspring:
            cand = np.array(
                [rng.integers(self.low[j], self.high[j] + 1) for j in range(self.dim)],
                dtype=int,
            )
            key = tuple(int(v) for v in cand)
            if key not in seen or attempts > max_attempts + 200:
                seen.add(key)
                children.append(cand)
            attempts += 1

        return np.vstack(children)

    def optimize_batch_function(
        self,
        eval_batch_fn: Callable[[np.ndarray], np.ndarray],
        rng: np.random.Generator,
        initial_X: Optional[np.ndarray] = None,
    ) -> NSGA2Result:
        """Ejecuta NSGA-II completo sobre una función rápida vectorizada (ej. Surrogate + Masa)."""
        pop_size = self.config.pop_size
        seen_archive: dict[Tuple[int, ...], Tuple[np.ndarray, np.ndarray]] = {}

        if initial_X is not None and initial_X.shape[0] > 0:
            if initial_X.shape[0] >= pop_size:
                X_pop = initial_X[:pop_size].astype(int).copy()
            else:
                n_extra = pop_size - initial_X.shape[0]
                extra = np.column_stack(
                    [rng.integers(self.low[j], self.high[j] + 1, size=n_extra) for j in range(self.dim)]
                )
                X_pop = np.vstack([initial_X.astype(int), extra])
        else:
            X_pop = np.column_stack(
                [rng.integers(self.low[j], self.high[j] + 1, size=pop_size) for j in range(self.dim)]
            )

        Y_pop = eval_batch_fn(X_pop)
        for i in range(X_pop.shape[0]):
            seen_archive[tuple(int(v) for v in X_pop[i])] = (X_pop[i].copy(), Y_pop[i].copy())

        for _ in range(self.config.n_generations):
            X_off = self.generate_offspring(X_pop, Y_pop, pop_size, rng)
            Y_off = eval_batch_fn(X_off)
            for i in range(X_off.shape[0]):
                key = tuple(int(v) for v in X_off[i])
                if key not in seen_archive:
                    seen_archive[key] = (X_off[i].copy(), Y_off[i].copy())

            X_comb = np.vstack([X_pop, X_off])
            Y_comb = np.vstack([Y_pop, Y_off])
            X_pop, Y_pop = self.environmental_selection(X_comb, Y_comb, pop_size)

        X_arch = np.vstack([ pair[0] for pair in seen_archive.values() ])
        Y_arch = np.vstack([ pair[1] for pair in seen_archive.values() ])
        X_front, Y_front, _ = non_dominated_filter(X_arch, Y_arch)

        return NSGA2Result(
            X_front=X_front,
            Y_front=Y_front,
            X_pop=X_pop,
            Y_pop=Y_pop,
            X_archive=X_arch,
            Y_archive=Y_arch,
        )
