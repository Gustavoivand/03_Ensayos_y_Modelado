"""Implementación propia desde cero de NSGA-II (Deb et al., 2002) en Python/NumPy.

Soporta:
1. Variables discretas/enteras de catálogos estructurales (`VAR_C` y `VAR_V`).
2. Dominancia restringida exacta de Deb et al. (2002) mediante el vector opcional
   `cv` de violación de restricciones (`cv <= 0` factible; `cv > 0` infactible),
   sin distorsionar las escalas físicas de los objetivos.
3. Control estricto de agotamiento del dominio discreto finito: nunca devuelve
   individuos pertenecientes a `exclude_keys`.
"""

from __future__ import annotations

from dataclasses import dataclass
import itertools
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
    cv_archive: Optional[np.ndarray] = None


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

    @property
    def domain_cardinality(self) -> int:
        total = 1
        for j in range(self.dim):
            total *= int(self.high[j] - self.low[j] + 1)
        return total

    @staticmethod
    def fast_non_dominated_sort(
        Y: np.ndarray,
        cv: Optional[np.ndarray] = None,
    ) -> Tuple[List[List[int]], np.ndarray]:
        """Ordenamiento rápido no dominado en frentes F_0, F_1, ... con soporte
        exacto del principio de dominancia restringida de Deb et al. (2002)."""
        n = Y.shape[0]
        if n == 0:
            return [[]], np.zeros(0, dtype=int)

        le = np.all(Y[:, None, :] <= Y[None, :, :], axis=2)
        lt = np.any(Y[:, None, :] < Y[None, :, :], axis=2)
        pareto_dom = le & lt

        if cv is None:
            dom_mat = pareto_dom
        else:
            cv_arr = np.maximum(0.0, np.asarray(cv, dtype=float).ravel())
            feas = cv_arr <= 1.0e-12
            if np.all(feas):
                dom_mat = pareto_dom
            else:
                both_feas = feas[:, None] & feas[None, :]
                feas_beats_infeas = feas[:, None] & (~feas[None, :])
                both_infeas = (~feas[:, None]) & (~feas[None, :])
                less_viol = cv_arr[:, None] < (cv_arr[None, :] - 1.0e-12)
                tie_viol_pareto = (
                    np.abs(cv_arr[:, None] - cv_arr[None, :]) <= 1.0e-12
                ) & pareto_dom
                dom_mat = (
                    (both_feas & pareto_dom)
                    | feas_beats_infeas
                    | (both_infeas & (less_viol | tie_viol_pareto))
                )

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

    def _select_indices(
        self,
        Y_comb: np.ndarray,
        target_size: int,
        cv_comb: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        fronts, _ = self.fast_non_dominated_sort(Y_comb, cv=cv_comb)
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

        return np.array(chosen, dtype=int)

    def environmental_selection(
        self,
        X_comb: np.ndarray,
        Y_comb: np.ndarray,
        target_size: int,
        cv_comb: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Selección elitista (mu + lambda) por rango de frente y distancia de hacinamiento."""
        sel = self._select_indices(Y_comb, target_size, cv_comb=cv_comb)
        return X_comb[sel], Y_comb[sel]

    def environmental_selection_with_cv(
        self,
        X_comb: np.ndarray,
        Y_comb: np.ndarray,
        cv_comb: np.ndarray,
        target_size: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Selección elitista retornando también las violaciones `cv` seleccionadas."""
        sel = self._select_indices(Y_comb, target_size, cv_comb=cv_comb)
        return X_comb[sel], Y_comb[sel], cv_comb[sel]

    def generate_offspring(
        self,
        X_pop: np.ndarray,
        Y_pop: np.ndarray,
        n_offspring: int,
        rng: np.random.Generator,
        exclude_keys: Optional[set[Tuple[int, ...]]] = None,
        cv_pop: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Genera hasta `n_offspring` hijos únicos no incluidos en `exclude_keys`.

        Si el dominio discreto finito tiene menos combinaciones libres que `n_offspring`,
        retorna únicamente los individuos genuinamente no evaluados (pudiendo ser un
        arreglo `(0, dim)` cuando el universo completo ya fue agotado).
        """
        if n_offspring <= 0 or X_pop.shape[0] == 0:
            return np.empty((0, self.dim), dtype=int)

        n_pop = X_pop.shape[0]
        fronts, ranks = self.fast_non_dominated_sort(Y_pop, cv=cv_pop)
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

            if rng.random() < self.config.crossover_prob:
                if rng.random() < 0.65:
                    mask = rng.random(self.dim) < 0.5
                    c1 = np.where(mask, p1, p2)
                else:
                    alpha = rng.uniform(0.25, 0.75, size=self.dim)
                    c1 = np.rint(alpha * p1 + (1.0 - alpha) * p2).astype(int)
            else:
                c1 = p1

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

        # Muestreo aleatorio adicional estricto sin duplicados
        rand_attempts = 0
        max_rand_attempts = max(400, n_offspring * 40)
        while len(children) < n_offspring and rand_attempts < max_rand_attempts:
            rand_attempts += 1
            cand = np.array(
                [rng.integers(self.low[j], self.high[j] + 1) for j in range(self.dim)],
                dtype=int,
            )
            key = tuple(int(v) for v in cand)
            if key not in seen:
                seen.add(key)
                children.append(cand)

        # Si el dominio es pequeño y sigue incompleto, enumerar exactamente los remanentes libres (H08)
        if len(children) < n_offspring and self.domain_cardinality <= 50_000:
            ranges = [range(int(self.low[j]), int(self.high[j]) + 1) for j in range(self.dim)]
            rem_candidates = [
                pt for pt in itertools.product(*ranges) if pt not in seen
            ]
            if rem_candidates:
                perm = rng.permutation(len(rem_candidates))
                need = n_offspring - len(children)
                for idx_p in perm[:need]:
                    pt = rem_candidates[int(idx_p)]
                    seen.add(pt)
                    children.append(np.array(pt, dtype=int))

        if not children:
            return np.empty((0, self.dim), dtype=int)
        return np.vstack(children)

    def optimize_batch_function(
        self,
        eval_batch_fn: Callable[[np.ndarray], np.ndarray],
        rng: np.random.Generator,
        initial_X: Optional[np.ndarray] = None,
        eval_cv_batch_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ) -> NSGA2Result:
        """Ejecuta NSGA-II completo sobre una función rápida vectorizada (Surrogate + Masa)."""
        pop_size = self.config.pop_size
        seen_archive: dict[Tuple[int, ...], Tuple[np.ndarray, np.ndarray, float]] = {}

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
        cv_pop = (
            np.maximum(0.0, np.asarray(eval_cv_batch_fn(X_pop), dtype=float).ravel())
            if eval_cv_batch_fn is not None
            else np.zeros(X_pop.shape[0], dtype=float)
        )
        for i in range(X_pop.shape[0]):
            seen_archive[tuple(int(v) for v in X_pop[i])] = (
                X_pop[i].copy(),
                Y_pop[i].copy(),
                float(cv_pop[i]),
            )

        for _ in range(self.config.n_generations):
            X_off = self.generate_offspring(
                X_pop,
                Y_pop,
                pop_size,
                rng,
                cv_pop=cv_pop if eval_cv_batch_fn is not None else None,
            )
            if X_off.shape[0] == 0:
                break
            Y_off = eval_batch_fn(X_off)
            cv_off = (
                np.maximum(0.0, np.asarray(eval_cv_batch_fn(X_off), dtype=float).ravel())
                if eval_cv_batch_fn is not None
                else np.zeros(X_off.shape[0], dtype=float)
            )
            for i in range(X_off.shape[0]):
                key = tuple(int(v) for v in X_off[i])
                if key not in seen_archive:
                    seen_archive[key] = (
                        X_off[i].copy(),
                        Y_off[i].copy(),
                        float(cv_off[i]),
                    )

            X_comb = np.vstack([X_pop, X_off])
            Y_comb = np.vstack([Y_pop, Y_off])
            if eval_cv_batch_fn is not None:
                cv_comb = np.concatenate([cv_pop, cv_off])
                X_pop, Y_pop, cv_pop = self.environmental_selection_with_cv(
                    X_comb, Y_comb, cv_comb, pop_size
                )
            else:
                X_pop, Y_pop = self.environmental_selection(X_comb, Y_comb, pop_size)
                cv_pop = np.zeros(X_pop.shape[0], dtype=float)

        X_arch = np.vstack([pair[0] for pair in seen_archive.values()])
        Y_arch = np.vstack([pair[1] for pair in seen_archive.values()])
        cv_arch = np.array([pair[2] for pair in seen_archive.values()], dtype=float)

        feas_mask = cv_arch <= 1.0e-12
        if np.any(feas_mask):
            X_front, Y_front, _ = non_dominated_filter(X_arch[feas_mask], Y_arch[feas_mask])
        else:
            # Si ninguna solución predicha es factible aún, priorizar las de menor violación
            min_idx = int(np.argmin(cv_arch))
            X_front = X_arch[min_idx : min_idx + 1].copy()
            Y_front = Y_arch[min_idx : min_idx + 1].copy()

        return NSGA2Result(
            X_front=X_front,
            Y_front=Y_front,
            X_pop=X_pop,
            Y_pop=Y_pop,
            X_archive=X_arch,
            Y_archive=Y_arch,
            cv_archive=cv_arch if eval_cv_batch_fn is not None else None,
        )
