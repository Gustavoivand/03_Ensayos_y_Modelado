"""Pruebas unitarias e integración del Módulo 1 (Importador .e2k -> OpenSeesPy)
y Módulo 2 (Masa sísmica directa y Pushover F: R^n -> R^m con recorders)."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.importer import OpenSeesModelBuilder, SectionCatalog, parse_e2k_file
from src.evaluator import MassEvaluator, ModelPreEvaluator, PushoverConfig, PushoverRunner


class TestE2KAndOpenSeesEvaluator(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.e2k_path = ROOT_DIR / "data" / "e2k" / "portico_prueba_var.e2k"
        cls.model = parse_e2k_file(cls.e2k_path)

    def test_e2k_topology_and_var_catalogs(self) -> None:
        self.assertEqual(len(self.model.stories_bottom_up), 4)
        self.assertAlmostEqual(self.model.total_height_m, 9.9, places=5)
        self.assertIn("D1", self.model.diaphragms)
        self.assertTrue(self.model.diaphragms["D1"].is_rigid)

        cat_sec = SectionCatalog(self.model, grouping_mode="section")
        self.assertEqual(len(cat_sec.var_c_names), 8)
        self.assertEqual(len(cat_sec.var_v_names), 8)
        self.assertIn("VIGA-TRANSV_25X45", cat_sec.fixed_sections)
        self.assertEqual(cat_sec.dimension, 6)
        self.assertEqual(cat_sec.universe_size, 8 ** 6)

        cat_frame = SectionCatalog(self.model, grouping_mode="frame")
        # 18 columnas VAR + 12 vigas longitudinales VAR = 30 frames variables (9 vigas transversales son fijas)
        self.assertEqual(cat_frame.dimension, 30)
        self.assertEqual(len(cat_frame.fixed_frame_tags), 9)

    def test_mass_evaluator_exact_equivalence_and_monotonicity(self) -> None:
        cat = SectionCatalog(self.model, grouping_mode="section")
        builder = OpenSeesModelBuilder(self.model, cat)
        mass_eval = MassEvaluator(self.model, cat, builder)

        x_min = np.zeros(cat.dimension, dtype=int)
        x_init = cat.get_initial_vector()
        x_max = np.full(cat.dimension, 7, dtype=int)

        m_min_ops = mass_eval.evaluate_opensees_ton(x_min)
        m_init_ops = mass_eval.evaluate_opensees_ton(x_init)
        m_max_ops = mass_eval.evaluate_opensees_ton(x_max)

        self.assertLess(m_min_ops, m_init_ops)
        self.assertLess(m_init_ops, m_max_ops)

        rng = np.random.default_rng(1234)
        X_rand = cat.sample_random(8, rng)
        batch_masses = mass_eval.evaluate_batch_ton(X_rand)
        for i in range(X_rand.shape[0]):
            m_ops = mass_eval.evaluate_opensees_ton(X_rand[i])
            self.assertAlmostEqual(m_ops, float(batch_masses[i]), places=9)

    def test_pushover_recorders_and_lateral_load_normalization(self) -> None:
        cat = SectionCatalog(self.model, grouping_mode="section")
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = PushoverConfig(
                direction="X",
                normative_amplifier=1.35,
                height_exponent_k=0.0,
                target_drift_ratio=0.065,
                num_steps_m=50,
                keep_recorder_files=True,
                recorder_output_dir=tmpdir,
            )
            runner = PushoverRunner(self.model, cat, cfg)
            x0 = cat.get_initial_vector()
            res = runner.evaluate(x0, eval_id="unit_test")

            self.assertTrue(res.is_valid)
            self.assertEqual(res.states_disp_m.size, 50)
            self.assertEqual(res.states_base_shear_kn.size, 50)
            self.assertGreater(res.ductility_mu, 1.5)

            # La suma del patrón lateral normalizado por masa debe igualar el amplificador normativo
            sum_lat = sum(res.lateral_load_pattern_n.values())
            self.assertAlmostEqual(sum_lat, 1.35, places=6)

            # Verificar que los archivos físicos del recorder de OpenSeesPy se grabaron
            self.assertTrue((Path(tmpdir) / "roof_disp_unit_test.txt").exists())
            self.assertTrue((Path(tmpdir) / "base_react_unit_test.txt").exists())

    def test_pre_evaluator_and_bidirectional_normative_pushover(self) -> None:
        cat = SectionCatalog(self.model, grouping_mode="section")
        pre = ModelPreEvaluator(self.model, cat, num_steps_m=40)
        summary = pre.evaluate_seed_model()

        self.assertGreater(summary.seismic_weight_tonf, 100.0)
        self.assertAlmostEqual(
            summary.direction_x.static_unit_shear_tonf,
            summary.seismic_weight_tonf,
            places=6,
        )
        self.assertGreater(summary.direction_x.period_t_s, 0.1)
        self.assertGreater(summary.direction_y.period_t_s, 0.1)
        self.assertGreater(summary.direction_x.modal_mass_ratio, 0.65)
        self.assertGreater(summary.direction_y.modal_mass_ratio, 0.65)
        self.assertTrue(summary.direction_x.pushover_is_valid)
        self.assertTrue(summary.direction_y.pushover_is_valid)
        self.assertAlmostEqual(
            summary.critical_ductility_mu_min,
            min(summary.direction_x.ductility_mu, summary.direction_y.ductility_mu),
            places=6,
        )

        # Evaluación bidireccional cumpliendo cortante basal normativa (Cs = 0.15)
        x0 = cat.get_initial_vector()
        cfg_ok = PushoverConfig(
            direction="BOTH",
            amplifier_x=0.15,
            amplifier_y=0.15,
            demand_reference="weight",
            enforce_min_base_shear=True,
            num_steps_m=40,
        )
        res_ok = PushoverRunner(self.model, cat, cfg_ok).evaluate(x0)
        self.assertTrue(res_ok.is_valid)
        self.assertTrue(res_ok.meets_normative_shear)
        self.assertGreater(res_ok.shear_capacity_ratio_min, 1.0)
        self.assertAlmostEqual(
            res_ok.ductility_mu,
            min(res_ok.ductility_mu_x, res_ok.ductility_mu_y),
            places=6,
        )
        self.assertAlmostEqual(res_ok.f2_neg_ductility, -res_ok.ductility_mu, places=6)

        # Evaluación bidireccional cuando la demanda supera la capacidad lateral (penalización)
        cfg_high = PushoverConfig(
            direction="BOTH",
            amplifier_x=0.90,
            amplifier_y=0.90,
            demand_reference="weight",
            enforce_min_base_shear=True,
            num_steps_m=40,
        )
        res_pen = PushoverRunner(self.model, cat, cfg_high).evaluate(x0)
        self.assertTrue(res_pen.converged_numerically)
        self.assertFalse(res_pen.meets_normative_shear)
        self.assertFalse(res_pen.is_valid)
        self.assertEqual(res_pen.status, "insufficient_base_shear")
        self.assertGreater(res_pen.f2_neg_ductility, 0.25)


if __name__ == "__main__":
    unittest.main()
