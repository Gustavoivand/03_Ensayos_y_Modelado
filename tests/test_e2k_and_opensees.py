"""Pruebas unitarias e integración del Módulo 1 (Importador .e2k -> OpenSeesPy)
y Módulo 2 (Masa sísmica directa, bilinealización, gravedad controlada y Pushover F: R^n -> R^m)."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import openseespy.opensees as ops

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.importer import OpenSeesModelBuilder, SectionCatalog, parse_e2k_file
import src.importer.opensees_builder as builder_module
from src.evaluator import (
    MassEvaluator,
    ModelPreEvaluator,
    PushoverConfig,
    PushoverRunner,
    idealize_capacity_curve,
)


class _CaptureFibers:
    """Captura fibras de acero generadas por `_build_fiber_section` para verificar inercia."""

    def __init__(self) -> None:
        self.steel_fibers: list[tuple[float, float, float]] = []

    def section(self, *args: object) -> None:
        pass

    def patch(self, *args: object) -> None:
        pass

    def fiber(self, y: float, z: float, area: float, material: int) -> None:
        self.steel_fibers.append((float(y), float(z), float(area)))

    def layer(
        self,
        kind: str,
        material: int,
        number: int,
        area: float,
        y0: float,
        z0: float,
        y1: float,
        z1: float,
    ) -> None:
        if number == 1:
            self.steel_fibers.append((float(y0), float(z0), float(area)))
            return
        for t in np.linspace(0.0, 1.0, number):
            y = float(y0 + t * (y1 - y0))
            z = float(z0 + t * (z1 - z0))
            self.steel_fibers.append((y, z, float(area)))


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
            self.assertIsNone(res.meets_normative_shear)
            self.assertEqual(res.states_disp_m.size, 50)
            self.assertEqual(res.states_base_shear_kn.size, 50)
            self.assertGreater(res.ductility_mu, 1.5)

            # La suma del patrón lateral legacy_unit_n debe igualar el amplificador configurado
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
        self.assertEqual(res_ok.constraint_violation, 0.0)
        self.assertGreater(res_ok.shear_capacity_ratio_min, 1.0)
        self.assertAlmostEqual(
            res_ok.ductility_mu,
            min(res_ok.ductility_mu_x, res_ok.ductility_mu_y),
            places=6,
        )
        self.assertAlmostEqual(res_ok.f2_neg_ductility, -res_ok.ductility_mu, places=6)

        # Evaluación bidireccional cuando la demanda supera la capacidad lateral:
        # El objetivo físico f2 permanece puro (-mu < 0) y la infactibilidad se separa en constraint_violation > 0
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
        self.assertAlmostEqual(res_pen.f2_neg_ductility, -res_pen.ductility_mu, places=6)
        self.assertLess(res_pen.f2_neg_ductility, -1.0)
        self.assertGreater(res_pen.constraint_violation, 0.10)

    def test_h01_bilinear_linear_elastic_rejected_and_elastoplastic_exact(self) -> None:
        d = np.linspace(0.01, 1.0, 100)
        # Curva puramente elástica V = 100 * Delta: NO debe inventar fluencia ni mu > 1
        linear = idealize_capacity_curve(d, 100.0 * d)
        self.assertFalse(linear.is_valid)
        self.assertEqual(linear.status, "elastic_or_unidentified_yield")
        self.assertEqual(linear.ductility_mu, 1.0)

        # Curva elastoplástica perfecta con Delta_y = 0.20, Delta_u = 1.00 -> mu = 5.0
        plastic = idealize_capacity_curve(d, np.minimum(100.0 * d, 20.0))
        self.assertTrue(plastic.is_valid)
        self.assertFalse(plastic.limit_state_reached)
        self.assertEqual(plastic.status, "ok_at_displacement_cap")
        self.assertAlmostEqual(plastic.ductility_mu, 5.0, places=5)
        self.assertLess(plastic.area_residual_rel, 1.0e-6)

        # Curva con degradación pospico hasta 0.80 * V_max -> estado límite físico alcanzado
        v_soft = np.where(d <= 0.20, 100.0 * d, np.where(d <= 0.60, 20.0, 20.0 - 15.0 * (d - 0.60)))
        soft = idealize_capacity_curve(d, v_soft)
        self.assertTrue(soft.is_valid)
        self.assertTrue(soft.limit_state_reached)
        self.assertEqual(soft.status, "ok_drop_20pct")

    def test_h02_premature_solver_truncation_rejected_and_capped_labeled(self) -> None:
        cat = SectionCatalog(self.model, grouping_mode="section")
        x0 = cat.get_initial_vector()
        cfg = PushoverConfig(direction="X", num_steps_m=80, target_drift_ratio=0.065)

        # Inyectar interrupción prematura del solver tras 20 pasos de 80
        real_analyze = ops.analyze
        calls = {"n": 0}

        def stop_after_20(*args: object) -> int:
            calls["n"] += 1
            if calls["n"] > 21:  # 1 paso gravedad + 20 pasos laterales
                return -1
            return int(real_analyze(*args))

        with patch.object(ops, "analyze", side_effect=stop_after_20):
            res_trunc = PushoverRunner(self.model, cat, cfg).evaluate(x0)

        self.assertFalse(res_trunc.is_valid)
        self.assertFalse(res_trunc.converged_numerically)
        self.assertEqual(res_trunc.termination_cause, "premature_numerical_failure")
        self.assertEqual(res_trunc.ductility_mu, 0.0)

        # Caso 1: Deriva alta (6.5%) en x0 alcanza estado límite físico por caída del 20% de Vmax
        cfg_drop = PushoverConfig(
            direction="X", num_steps_m=40, target_drift_ratio=0.065, accept_capped_ductility=True
        )
        res_drop = PushoverRunner(self.model, cat, cfg_drop).evaluate(x0)
        self.assertTrue(res_drop.is_valid)
        self.assertTrue(res_drop.limit_state_reached)
        self.assertEqual(res_drop.termination_cause, "strength_drop_20pct")
        self.assertEqual(res_drop.status, "ok_drop_20pct")

        # Caso 2: Deriva prescrita moderada (3.0%, en meseta plástica previa a la caída del 20%):
        # verifica distinción explícita entre ductilidad al tope vs censura estricta
        cfg_cap_ok = PushoverConfig(
            direction="X", num_steps_m=40, target_drift_ratio=0.030, accept_capped_ductility=True
        )
        res_cap_ok = PushoverRunner(self.model, cat, cfg_cap_ok).evaluate(x0)
        self.assertTrue(res_cap_ok.is_valid)
        self.assertFalse(res_cap_ok.limit_state_reached)
        self.assertEqual(res_cap_ok.termination_cause, "target_drift_cap")
        self.assertEqual(res_cap_ok.status, "ok_at_displacement_cap")

        cfg_cap_strict = PushoverConfig(
            direction="X", num_steps_m=40, target_drift_ratio=0.030, accept_capped_ductility=False
        )
        res_cap_strict = PushoverRunner(self.model, cat, cfg_cap_strict).evaluate(x0)
        self.assertFalse(res_cap_strict.is_valid)
        self.assertEqual(res_cap_strict.termination_cause, "target_drift_cap")
        self.assertEqual(res_cap_strict.status, "censored_at_target_drift")

    def test_h03_partial_gravity_recovery_exact_unity_load_factor(self) -> None:
        cat = SectionCatalog(self.model, grouping_mode="section")
        x0 = cat.get_initial_vector()
        cfg = PushoverConfig(direction="X", num_steps_m=40, target_drift_ratio=0.065)

        res_clean = PushoverRunner(self.model, cat, cfg).evaluate(x0)

        real_analyze = ops.analyze
        real_loadconst = ops.loadConst
        state = {"first": True}
        loadconst_times: list[float] = []

        def partial_gravity(*args: object) -> int:
            if state["first"]:
                state["first"] = False
                ok2 = int(real_analyze(2))  # Avanza factor gravitacional hasta 0.40 y simula fallo
                self.assertEqual(ok2, 0)
                return -1
            return int(real_analyze(*args))

        def capture_loadconst(*args: object) -> object:
            loadconst_times.append(float(ops.getTime()))
            return real_loadconst(*args)

        with (
            patch.object(ops, "analyze", side_effect=partial_gravity),
            patch.object(ops, "loadConst", side_effect=capture_loadconst),
        ):
            res_rec = PushoverRunner(self.model, cat, cfg).evaluate(x0)

        self.assertEqual(len(loadconst_times), 1)
        self.assertAlmostEqual(loadconst_times[0], 1.0, places=6)
        self.assertAlmostEqual(res_rec.gravity_load_factor, 1.0, places=6)
        self.assertTrue(res_rec.is_valid)
        self.assertAlmostEqual(res_rec.ductility_mu, res_clean.ductility_mu, places=5)
        self.assertAlmostEqual(res_rec.bilinear.v_max_kn, res_clean.bilinear.v_max_kn, places=4)

    def test_h04_and_h09_rebar_face_symmetry_and_concrete_modulus(self) -> None:
        cat = SectionCatalog(self.model, grouping_mode="section")
        builder = OpenSeesModelBuilder(self.model, cat)

        # 1. Columnas cuadradas R-4-4 y R-5-5 deben tener simetría exacta Iy / Iz == 1.0
        for sec_name, expected_bars in (("VAR-C_40X40-V1", 12), ("VAR-C_50X50-V2", 16)):
            cap = _CaptureFibers()
            sec = self.model.sections[sec_name]
            with patch.object(builder_module, "ops", cap):
                builder._build_fiber_section(1, sec, 1, 2, 3, 1.0e6)
            self.assertEqual(len(cap.steel_fibers), expected_bars)
            tot_area = sum(a for _, _, a in cap.steel_fibers)
            self.assertAlmostEqual(tot_area, expected_bars * sec.bar_area_m2, places=9)
            iy = sum(a * (z ** 2) for _, z, a in cap.steel_fibers)
            iz = sum(a * (y ** 2) for y, _, a in cap.steel_fibers)
            self.assertAlmostEqual(iy / iz, 1.0, places=9)

        # 2. Columna rectangular VAR-C_35X40-V2 (D=0.40, B=0.35, PATTERN R-4-3 -> 4 en cara D, 3 en cara B)
        sec_rect = self.model.sections["VAR-C_35X40-V2"]
        self.assertEqual(sec_rect.bars_along_d, 4)
        self.assertEqual(sec_rect.bars_along_b, 3)
        cap_rect = _CaptureFibers()
        with patch.object(builder_module, "ops", cap_rect):
            builder._build_fiber_section(1, sec_rect, 1, 2, 3, 1.0e6)
        self.assertEqual(len(cap_rect.steel_fibers), 10)
        # y corresponde al peralte D (0.40 m) y z al ancho B (0.35 m), por lo que Sigma(A*y^2) > Sigma(A*z^2)
        iz_depth = sum(a * (y ** 2) for y, _, a in cap_rect.steel_fibers)
        iy_width = sum(a * (z ** 2) for _, z, a in cap_rect.steel_fibers)
        self.assertGreater(iz_depth, iy_width)

        # 3. Concrete01 no confinado debe reproducir exactamente el módulo elástico inicial E del .e2k (2*fc/|epsc0| == E)
        conc_calls: list[tuple[object, ...]] = []
        real_uniaxial = ops.uniaxialMaterial

        def spy_uniaxial(*args: object) -> object:
            if args and args[0] == "Concrete01":
                conc_calls.append(args)
            return real_uniaxial(*args)

        with patch.object(ops, "uniaxialMaterial", side_effect=spy_uniaxial):
            builder.build(cat.get_initial_vector())
        ops.wipe()

        self.assertGreaterEqual(len(conc_calls), 2)
        # El primer Concrete01 de cada par corresponde al recubrimiento no confinado
        _, _, fpc_cov, epsc0_cov, _, _ = conc_calls[0]
        e_initial_ops = 2.0 * abs(float(fpc_cov)) / abs(float(epsc0_cov))
        # Comparar contra el módulo E de CONC210 o CONC280 leído del .e2k
        known_e_values = [
            m.E_pa for m in self.model.materials.values() if m.mat_type.lower() == "concrete"
        ]
        self.assertTrue(
            any(abs(e_initial_ops - e_ref) / e_ref < 1.0e-6 for e_ref in known_e_values)
        )


if __name__ == "__main__":
    unittest.main()
