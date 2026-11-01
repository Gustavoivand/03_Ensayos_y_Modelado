"""Pruebas unitarias del Módulo 3: Random Forest desde cero (regla del 70%),
Geometría de Pareto (Ec. 3.17: S1 convexo vs S2 no convexo, frente mixto e inversión),
NSGA-II propio y métricas de Hipervolumen."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.importer import SectionCatalog, parse_e2k_file
from src.ml import RandomForestRegressorScratch
from src.optimization import (
    NSGA2Config,
    NSGA2Optimizer,
    analyze_pareto_geometry_and_select,
    hypervolume_2d,
)
from src.experiments import BenchmarkRunner


class TestGeometryAndSurrogateScratch(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        e2k_path = ROOT_DIR / "data" / "e2k" / "portico_prueba_var.e2k"
        cls.model = parse_e2k_file(e2k_path)
        cls.catalog = SectionCatalog(cls.model, grouping_mode="section")

    def test_random_forest_70_percent_split_and_fit(self) -> None:
        rng = np.random.default_rng(42)
        # Caso mínimo de 10 pruebas iniciales: 70% = 7 entrenamiento, 30% = 3 validación
        X_10 = rng.integers(0, 8, size=(10, 6)).astype(float)
        y_10 = np.sum(X_10[:, :3], axis=1) - 0.5 * np.sum(X_10[:, 3:], axis=1)

        rf10 = RandomForestRegressorScratch(n_estimators=40, train_fraction=0.70)
        m10 = rf10.fit_with_validation_split(X_10, y_10, rng)
        self.assertEqual(m10.n_total, 10)
        self.assertEqual(m10.n_train, 7)
        self.assertEqual(m10.n_val, 3)

        # Caso de 80 muestras con relación no lineal conocida
        X_80 = rng.uniform(0.0, 7.0, size=(80, 4))
        y_80 = np.sin(X_80[:, 0] * 0.5) + 0.3 * (X_80[:, 1] ** 2) - 0.8 * X_80[:, 2]
        rf80 = RandomForestRegressorScratch(n_estimators=80, max_depth=12, train_fraction=0.70)
        m80 = rf80.fit_with_validation_split(X_80, y_80, rng)
        self.assertEqual(m80.n_train, 56)
        self.assertEqual(m80.n_val, 24)
        self.assertGreater(m80.val_r2, 0.75)

    def test_chapter3_eq_3_17_convex_and_nonconvex_examples(self) -> None:
        rng = np.random.default_rng(99)

        def dummy_surrogate(X_batch: np.ndarray) -> np.ndarray:
            # Mapea linealmente candidatos en R^6 al plano [0, 1]^2
            u = np.mean(X_batch[:, :3], axis=1) / 7.0
            v = 1.0 - np.mean(X_batch[:, 3:], axis=1) / 7.0
            return np.column_stack([u, v])

        # S1 = {(0,1), (0.5, 0.25), (1,0)} -> Convexo, delta_nc = 0, Knee = (0.5, 0.25)
        X_s1 = np.array([[0, 0, 0, 0, 0, 0], [3, 4, 4, 5, 5, 5], [7, 7, 7, 7, 7, 7]], dtype=int)
        Y_s1 = np.array([[0.0, 1.0], [0.5, 0.25], [1.0, 0.0]], dtype=float)

        g1 = analyze_pareto_geometry_and_select(
            X_front=X_s1,
            Y_front=Y_s1,
            X_archive=X_s1,
            Y_archive=Y_s1,
            evaluated_keys=set(),
            catalog=self.catalog,
            eval_surrogate_batch_fn=dummy_surrogate,
            rng=rng,
            convexity_tol=1.0e-3,
        )
        self.assertTrue(g1.is_convex)
        self.assertAlmostEqual(g1.delta_nonconvexity, 0.0, places=9)
        self.assertEqual(g1.branch_selected, "convex_knee_point")
        np.testing.assert_allclose(g1.target_point_raw, [0.5, 0.25], atol=1e-9)

        # S2 = {(0,1), (0.5, 0.75), (1,0)} -> No Convexo, delta_nc = 1 / (4 * sqrt(2))
        Y_s2 = np.array([[0.0, 1.0], [0.5, 0.75], [1.0, 0.0]], dtype=float)
        g2 = analyze_pareto_geometry_and_select(
            X_front=X_s1,
            Y_front=Y_s2,
            X_archive=X_s1,
            Y_archive=Y_s2,
            evaluated_keys={self.catalog.vector_key(X_s1[1])},  # Forzar búsqueda inversa fuera del ya evaluado
            catalog=self.catalog,
            eval_surrogate_batch_fn=dummy_surrogate,
            rng=rng,
            convexity_tol=1.0e-3,
        )
        self.assertFalse(g2.is_convex)
        self.assertAlmostEqual(g2.delta_nonconvexity, 1.0 / (4.0 * math.sqrt(2.0)), places=7)
        self.assertEqual(g2.branch_selected, "nonconvex_knee_convex_gap_chord")
        np.testing.assert_allclose(g2.target_point_raw, [0.5, 0.75], atol=1e-9)
        # Verificar que el punto inverso elegido NO pertenezca a evaluated_keys
        self.assertNotEqual(self.catalog.vector_key(g2.selected_x), self.catalog.vector_key(X_s1[1]))

    def test_hypervolume_monotonicity_and_nsga2(self) -> None:
        ref = np.array([1.1, 1.1])
        A = np.array([[0.2, 0.8], [0.8, 0.2]])
        B = np.vstack([A, [[0.4, 0.4]]])
        self.assertLess(hypervolume_2d(A, ref), hypervolume_2d(B, ref))

        low, high = self.catalog.bounds_int
        opt = NSGA2Optimizer(low, high, NSGA2Config(pop_size=24, n_generations=10))
        rng = np.random.default_rng(7)
        res = opt.optimize_batch_function(
            lambda X: np.column_stack([np.sum(X, axis=1), -np.sum(np.sqrt(X + 1.0), axis=1)]),
            rng,
        )
        self.assertGreaterEqual(res.X_front.shape[0], 3)

    def test_minimum_10_initial_evaluations_enforced(self) -> None:
        bad_cfg = {
            "e2k_path": "data/e2k/portico_prueba_var.e2k",
            "budget": {"n_initial": 8, "max_evaluations": 20},
        }
        with self.assertRaises(ValueError):
            BenchmarkRunner(bad_cfg, ROOT_DIR)


if __name__ == "__main__":
    unittest.main()
