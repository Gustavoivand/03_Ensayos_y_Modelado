"""Pruebas unitarias del Módulo 3 y Módulo 4: Random Forest desde cero (regla del 70%),
Geometría de Pareto (Ec. 3.17, ablaciones H11, dominio 1D H08), NSGA-II con dominancia
restringida de Deb (2002), frente vacío H05, huella criptográfica H06 y referencia común H12."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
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
from src.experiments import (
    BenchmarkRunner,
    MethodRunData,
    compute_multiseed_common_reference_stats,
    compute_problem_fingerprint,
)
from tests.run_multiseed_vm import validate_completed_seed_dir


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
            evaluated_keys={self.catalog.vector_key(X_s1[1])},
            catalog=self.catalog,
            eval_surrogate_batch_fn=dummy_surrogate,
            rng=rng,
            convexity_tol=1.0e-3,
        )
        self.assertFalse(g2.is_convex)
        self.assertAlmostEqual(g2.delta_nonconvexity, 1.0 / (4.0 * math.sqrt(2.0)), places=7)
        self.assertEqual(g2.branch_selected, "nonconvex_knee_convex_gap_chord")
        np.testing.assert_allclose(g2.target_point_raw, [0.5, 0.75], atol=1e-9)
        self.assertNotEqual(self.catalog.vector_key(g2.selected_x), self.catalog.vector_key(X_s1[1]))

        # Ablaciones H11: forzar knee_only sobre un frente no convexo
        g_knee_ablation = analyze_pareto_geometry_and_select(
            X_front=X_s1,
            Y_front=Y_s2,
            X_archive=X_s1,
            Y_archive=Y_s2,
            evaluated_keys=set(),
            catalog=self.catalog,
            eval_surrogate_batch_fn=dummy_surrogate,
            rng=rng,
            policy="knee_only",
        )
        self.assertEqual(g_knee_ablation.branch_selected, "ablation_knee_only")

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

    def test_too_few_initial_evaluations_rejected(self) -> None:
        bad_cfg = {
            "e2k_path": "data/e2k/portico_prueba_var.e2k",
            "budget": {"n_initial": 1, "max_evaluations": 10},
        }
        with self.assertRaises(ValueError):
            BenchmarkRunner(bad_cfg, ROOT_DIR)

    def test_h05_empty_valid_front_igd_is_none(self) -> None:
        good_rec = SimpleNamespace(
            is_valid=True, f1_mass_ton=150.0, f2_neg_ductility=-4.2, x_vector=[1, 2, 3, 1, 2, 3]
        )
        bad_rec = SimpleNamespace(
            is_valid=False, f1_mass_ton=140.0, f2_neg_ductility=0.0, x_vector=[0, 0, 0, 0, 0, 0]
        )
        methods = {
            "valid": MethodRunData(method_name="valid", records=[good_rec]),
            "empty": MethodRunData(method_name="empty", records=[bad_rec]),
        }
        runner = BenchmarkRunner.__new__(BenchmarkRunner)
        runner.config = {}
        runner._compute_comparative_metrics(methods)
        self.assertTrue(methods["valid"].has_valid_front)
        self.assertEqual(methods["valid"].igd_plus_norm, 0.0)
        self.assertFalse(methods["empty"].has_valid_front)
        self.assertEqual(methods["empty"].hv_final_norm, 0.0)
        self.assertIsNone(methods["empty"].igd_norm)
        self.assertIsNone(methods["empty"].igd_plus_norm)
        runner.config = {'reference_bounds':dict(f1_min=100.,f1_max=200.,f2_min=-10.,f2_max=-1.)}
        a,b,_,_ = runner._compute_comparative_metrics(methods)
        np.testing.assert_allclose(a,[100.,-10.])
        np.testing.assert_allclose(b,[200.,-1.])

    def test_h06_problem_fingerprint_and_resume_validation(self) -> None:
        base_cfg = json.loads(
            (ROOT_DIR / "config" / "default_experiment.json").read_text(encoding="utf-8")
        )
        fp1 = compute_problem_fingerprint(base_cfg, ROOT_DIR)["problem_fingerprint_sha256"]

        # Cambiar únicamente la semilla o nombre del experimento NO altera la huella del problema
        same_problem_cfg = copy.deepcopy(base_cfg)
        same_problem_cfg["random_seed"] = 999999
        same_problem_cfg["experiment_name"] = "otro_nombre"
        fp_same = compute_problem_fingerprint(same_problem_cfg, ROOT_DIR)["problem_fingerprint_sha256"]
        self.assertEqual(fp1, fp_same)

        # Cambiar presupuesto B o amplificador sísmico DEBE cambiar la huella SHA-256
        diff_budget_cfg = copy.deepcopy(base_cfg)
        diff_budget_cfg["budget"]["max_evaluations"] = 60
        fp_diff = compute_problem_fingerprint(diff_budget_cfg, ROOT_DIR)["problem_fingerprint_sha256"]
        self.assertNotEqual(fp1, fp_diff)

        with tempfile.TemporaryDirectory() as tmp:
            sdir = Path(tmp)
            # Sin RUN_COMPLETE.json pero con summary parcial -> rechazado como incompleto
            (sdir / "experiment_summary.json").write_text("{}", encoding="utf-8")
            ok_inc, reason_inc = validate_completed_seed_dir(sdir, expected_seed=101, expected_problem_fp=fp1)
            self.assertFalse(ok_inc)
            self.assertEqual(reason_inc, "incomplete_missing_marker")

            # Con RUN_COMPLETE.json válido pero huella incompatible -> rechazado
            (sdir / "RUN_COMPLETE.json").write_text(
                json.dumps(
                    {
                        "completed": True,
                        "seed": 101,
                        "problem_fingerprint_sha256": fp_diff,
                        "artifacts": ["experiment_summary.json"],
                    }
                ),
                encoding="utf-8",
            )
            ok_mis, reason_mis = validate_completed_seed_dir(sdir, expected_seed=101, expected_problem_fp=fp1)
            self.assertFalse(ok_mis)
            self.assertTrue(reason_mis.startswith("fingerprint_mismatch"))

            # Con huella y artefactos exactos -> aceptado
            (sdir / "RUN_COMPLETE.json").write_text(
                json.dumps(
                    {
                        "completed": True,
                        "seed": 101,
                        "problem_fingerprint_sha256": fp1,
                        "artifacts": ["experiment_summary.json"],
                    }
                ),
                encoding="utf-8",
            )
            ok_good, reason_good = validate_completed_seed_dir(sdir, expected_seed=101, expected_problem_fp=fp1)
            self.assertTrue(ok_good)
            self.assertEqual(reason_good, "ok")

    def test_h08_single_variable_inverse_and_exhausted_domain(self) -> None:
        # 1. Dominio unidimensional (dim == 1) en búsqueda inversa geométrica
        one_catalog = SimpleNamespace(dimension=1, bounds_int=(np.array([0]), np.array([7])))
        res_1d = analyze_pareto_geometry_and_select(
            X_front=np.array([[0], [4], [7]]),
            Y_front=np.array([[0.0, 1.0], [0.5, 0.25], [1.0, 0.0]]),
            X_archive=np.array([[0], [4], [7]]),
            Y_archive=np.array([[0.0, 1.0], [0.5, 0.25], [1.0, 0.0]]),
            evaluated_keys={(4,)},
            catalog=one_catalog,
            eval_surrogate_batch_fn=lambda x: np.column_stack([x[:, 0] / 7.0, 1.0 - x[:, 0] / 7.0]),
            rng=np.random.default_rng(1),
            extra_inverse_samples=4,
        )
        self.assertEqual(res_1d.selected_x.shape, (1,))
        self.assertNotEqual(tuple(int(v) for v in res_1d.selected_x), (4,))

        # 2. Saturación total del dominio {0, 1}: generate_offspring nunca devuelve excluidos
        opt = NSGA2Optimizer(np.array([0]), np.array([1]))
        children_empty = opt.generate_offspring(
            np.array([[0], [1]]),
            np.array([[0.0, 1.0], [1.0, 0.0]]),
            n_offspring=2,
            rng=np.random.default_rng(0),
            exclude_keys={(0,), (1,)},
        )
        self.assertEqual(children_empty.shape, (0, 1))

        # Si solo queda {1} libre, devuelve únicamente [[1]]
        children_one = opt.generate_offspring(
            np.array([[0], [1]]),
            np.array([[0.0, 1.0], [1.0, 0.0]]),
            n_offspring=3,
            rng=np.random.default_rng(0),
            exclude_keys={(0,)},
        )
        self.assertEqual(children_one.tolist(), [[1]])

    def test_deb_constrained_dominance_and_h12_common_reference(self) -> None:
        # 1. Dominancia restringida literal de Deb (2002):
        # Punto 0: factible (cv=0) aunque peor en objetivos crudos (200, -2.0)
        # Punto 1: infactible leve (cv=0.10) con objetivos aparentes mejores (120, -6.0)
        # Punto 2: infactible severo (cv=0.50) con objetivos aparentes aún mejores (100, -8.0)
        Y = np.array([[200.0, -2.0], [120.0, -6.0], [100.0, -8.0]])
        cv = np.array([0.0, 0.10, 0.50])
        fronts, ranks = NSGA2Optimizer.fast_non_dominated_sort(Y, cv)
        self.assertEqual(fronts, [[0], [1], [2]])
        self.assertEqual(ranks.tolist(), [0, 1, 2])

        # 2. Reconstrucción en referencia común multirréplica (H12) + manejo de frente vacío
        seed_1 = {
            "provenance": {"seed": 11},
            "methods": {
                "Active_Pareto_Geometry": {
                    "n_valid_evals": 2,
                    "hv_final_norm": 0.90,
                    "igd_plus_norm": 0.01,
                    "total_opensees_sec": 10.0,
                    "total_wall_sec": 12.0,
                    "records": [
                        {"is_valid": True, "f1_mass_ton": 140.0, "f2_neg_ductility": -4.0, "x_vector": [1, 1]},
                        {"is_valid": True, "f1_mass_ton": 160.0, "f2_neg_ductility": -5.0, "x_vector": [2, 2]},
                    ],
                },
                "Pure_Random_Search": {
                    "n_valid_evals": 1,
                    "hv_final_norm": 0.50,
                    "igd_plus_norm": 0.20,
                    "total_opensees_sec": 10.0,
                    "total_wall_sec": 10.1,
                    "records": [
                        {"is_valid": True, "f1_mass_ton": 170.0, "f2_neg_ductility": -3.5, "x_vector": [3, 1]},
                    ],
                },
                "Direct_NSGA2": {
                    "n_valid_evals": 0,
                    "hv_final_norm": 0.0,
                    "igd_plus_norm": None,
                    "total_opensees_sec": 10.0,
                    "total_wall_sec": 10.2,
                    "records": [
                        {"is_valid": False, "f1_mass_ton": 130.0, "f2_neg_ductility": 0.0, "x_vector": [0, 0]},
                    ],
                },
            },
        }
        seed_2 = {
            "provenance": {"seed": 22},
            "methods": {
                "Active_Pareto_Geometry": {
                    "n_valid_evals": 1,
                    "hv_final_norm": 0.95,
                    "igd_plus_norm": 0.0,
                    "total_opensees_sec": 11.0,
                    "total_wall_sec": 13.0,
                    "records": [
                        {"is_valid": True, "f1_mass_ton": 135.0, "f2_neg_ductility": -5.5, "x_vector": [1, 3]},
                    ],
                },
                "Pure_Random_Search": {
                    "n_valid_evals": 1,
                    "hv_final_norm": 0.60,
                    "igd_plus_norm": 0.15,
                    "total_opensees_sec": 11.0,
                    "total_wall_sec": 11.1,
                    "records": [
                        {"is_valid": True, "f1_mass_ton": 180.0, "f2_neg_ductility": -3.0, "x_vector": [4, 1]},
                    ],
                },
                "Direct_NSGA2": {
                    "n_valid_evals": 1,
                    "hv_final_norm": 0.70,
                    "igd_plus_norm": 0.10,
                    "total_opensees_sec": 11.0,
                    "total_wall_sec": 11.2,
                    "records": [
                        {"is_valid": True, "f1_mass_ton": 150.0, "f2_neg_ductility": -4.2, "x_vector": [2, 1]},
                    ],
                },
            },
        }

        common = compute_multiseed_common_reference_stats([seed_1, seed_2])
        self.assertEqual(common["common_reference"]["a_global_raw"], [135.0, -5.5])
        self.assertEqual(common["common_reference"]["b_global_raw"], [180.0, -3.0])
        self.assertEqual(
            common["global_common_reference_by_method"]["Direct_NSGA2"]["n_runs_with_valid_front"],
            1,
        )
        self.assertIsNone(
            common["per_seed_runs"][0]["methods"]["Direct_NSGA2"]["igd_plus_empirical_global_norm"]
        )
        self.assertEqual(
            common["paired_differences_global_hv"]["geom_minus_pure_random_search"]["wins"],
            2,
        )


if __name__ == "__main__":
    unittest.main()
