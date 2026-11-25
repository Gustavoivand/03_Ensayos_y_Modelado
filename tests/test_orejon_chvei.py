"""Comprueba CHVEI, la adquisición adaptativa mix_C_local, separación de checkpoints y reanudación."""
from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from src.experiments.checkpointing import CheckpointStore
from src.experiments.geometry_ablation import (
    max_window_radius,
    reconstruct_mix_c_local_state,
    select_mix_c_local,
    update_anchor_branch,
    window_bounds,
    window_mask,
    window_radius_required,
)
from src.experiments.orejon_problem import OrejonProblem
from src.optimization.metrics import hypervolume_2d
from tests.orejon_chvei import chvei, verify_catalog_mass_bounds
from tests.run_orejon_chvei import (
    Case,
    DEFAULT_CONFIG,
    METHODS,
    ROOT,
    _method_checkpoint_paths,
    load_config,
    report,
)


class TestCHVEI(unittest.TestCase):
    def test_agrees_with_exact_hv_gain_without_uncertainty(self):
        points = np.array([[0.25, -1.], [0.5, -2.], [0.9, -3.], [0.6, -0.5]])
        ref = np.array([1.1, 0.])
        candidates = np.array([[0.1, -1.5], [0.35, -3.], [0.5, -2.],
                               [0.95, -2.1], [1.2, -5.], [0.3, 1.]])
        for archive in (points, points[:0]):
            hv = hypervolume_2d(archive, ref)
            expected = [hypervolume_2d(np.vstack([archive, candidate]), ref) - hv
                        for candidate in candidates]
            actual = chvei(*candidates.T, np.zeros(len(candidates)), archive, ref)
            np.testing.assert_allclose(actual, expected, atol=1e-12)

    def test_agrees_with_independent_integration_of_hv_gain(self):
        points = np.array([[0.3, -1.], [0.6, -2.], [0.85, -3.]])
        ref = np.array([1.1, 0.])
        mass, mean, sd = 0.42, -1.8, 0.65
        hv = hypervolume_2d(points, ref)
        # Independiente de la descomposición en franjas de CHVEI.
        z = np.linspace(-9, 9, 6001)
        gain = [hypervolume_2d(np.vstack([points, [mass, mean + sd * v]]), ref) - hv for v in z]
        integral = np.trapezoid(gain * np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi), z)
        actual = chvei([mass], [mean], [sd], points, ref)[0]
        self.assertAlmostEqual(actual, integral, places=6)

    def test_catalog_mass_bounds_and_center(self):
        _, profile, geometry = load_config(Path(DEFAULT_CONFIG))
        for frame in ("A", "B", "C", "D"):
            problem = OrejonProblem(frame, geometry[frame], profile)
            m_min, m_max, m_star = verify_catalog_mass_bounds(problem)
            r_max = max_window_radius(m_min, m_max, m_star)
            self.assertLess(m_min, m_star)
            self.assertLess(m_star, m_max)
            self.assertAlmostEqual(m_star, 0.5 * (m_min + m_max), places=12)
            self.assertAlmostEqual(r_max, max(0.5 * (m_star - m_min), m_max - m_star), places=12)
            w_low, w_high = window_bounds(m_star, r_max, mass_min=m_min, mass_max=m_max)
            self.assertAlmostEqual(w_low, m_min, places=12)
            self.assertAlmostEqual(w_high, m_max, places=12)

    def test_asymmetric_window_clipping_and_min_radius_expansion(self):
        mass_min, mass_max, mass_star = 400.0, 600.0, 500.0
        r_max = max_window_radius(mass_min, mass_max, mass_star)
        self.assertAlmostEqual(r_max, 100.0, places=12)

        # Recorte directo de [M* - 2r, M* + r] al rango [M_min, M_max]
        # Con r=60: M* - 2r = 380 < 400 -> se recorta a 400; M* + r = 560 <= 600.
        low_clip, high_clip = window_bounds(mass_star, 60.0, mass_min=mass_min, mass_max=mass_max)
        self.assertAlmostEqual(low_clip, 400.0, places=12)
        self.assertAlmostEqual(high_clip, 560.0, places=12)

        # Masas en el frente: 470 requiere (500-470)/2 = 15; 520 requiere 520-500 = 20.
        front_masses = np.array([440.0, 470.0, 470.0, 520.0, 560.0])
        req = window_radius_required(front_masses, mass_star)
        np.testing.assert_allclose(req, [30.0, 15.0, 15.0, 20.0, 60.0], atol=1e-12)
        r_min = float(np.min(req))
        self.assertAlmostEqual(r_min, 15.0, places=12)

        # Con r=10 la ventana [480, 510] está vacía; al expandir a r_min=15 la ventana [470, 515]
        # incluye los dos diseños discretos en 470 y excluye 520 (> 515 = M* + r_min).
        self.assertEqual(
            np.flatnonzero(window_mask(front_masses, mass_star, 10.0, mass_min=mass_min, mass_max=mass_max)).tolist(),
            [],
        )
        self.assertEqual(
            np.flatnonzero(window_mask(front_masses, mass_star, r_min, mass_min=mass_min, mass_max=mass_max)).tolist(),
            [1, 2],
        )

        desc = dict(
            branch="knee", available=True, x=[0] * 14, design_id="design_test",
            front_index=3, mass=520.0, mu_predicted=3.0, tied_designs=1,
        )
        # Arranque con alpha=1: d=20, r_prop=20 -> ventana [460, 520] contiene [1, 2, 3].
        state1, win1 = update_anchor_branch(
            "knee", desc, mass_star, front_masses, r_min, prev_state=None,
            mass_min=mass_min, mass_max=mass_max,
        )
        self.assertAlmostEqual(state1["alpha_proposed"], 1.0, places=12)
        self.assertAlmostEqual(state1["alpha_applied"], 1.0, places=12)
        self.assertAlmostEqual(state1["r_proposed"], 20.0, places=12)
        self.assertAlmostEqual(state1["r_applied"], 20.0, places=12)
        self.assertFalse(state1["expanded_to_r_min"])
        self.assertFalse(state1["saturated_to_r_max"])
        self.assertEqual(state1["adjustment_reason"], "initial_alpha_one")
        self.assertEqual(win1.tolist(), [1, 2, 3])

        # Si el estado previo dejó r_applied=8.0 (alpha=0.4) y d=20 -> r_prop=8 < r_min=15 (vacío),
        # se aplica r_min=15 y se ajusta alpha_applied = r_min / d = 15 / 20 = 0.75.
        prev_small = dict(state1, d=20.0, alpha_applied=0.4, r_applied=8.0)
        state2, win2 = update_anchor_branch(
            "knee", desc, mass_star, front_masses, r_min, prev_state=prev_small,
            mass_min=mass_min, mass_max=mass_max,
        )
        self.assertAlmostEqual(state2["alpha_proposed"], 0.4, places=12)
        self.assertAlmostEqual(state2["r_proposed"], 8.0, places=12)
        self.assertTrue(state2["expanded_to_r_min"])
        self.assertEqual(state2["expansion_reason"], "empty_proposed_window")
        self.assertEqual(state2["adjustment_reason"], "unchanged_distance+min_radius_expansion")
        self.assertAlmostEqual(state2["r_applied"], 15.0, places=12)
        self.assertAlmostEqual(state2["alpha_applied"], 0.75, places=12)
        self.assertEqual(win2.tolist(), [1, 2])

        # El paso siguiente parte de r_aplicado=15.0 y alpha_aplicado=0.75:
        # si d sube de 20 a 25 (+25 %, delta=0.25), r_prop = 15 * (20/25)^2 = 9.6 < r_min=15 -> vuelve a expandir a 15.
        desc_next = dict(desc, mass=525.0)
        state3, _ = update_anchor_branch(
            "knee", desc_next, mass_star, front_masses, r_min, prev_state=state2,
            mass_min=mass_min, mass_max=mass_max,
        )
        self.assertAlmostEqual(state3["delta"], 0.25, places=12)
        self.assertAlmostEqual(state3["r_proposed"], 15.0 * (20.0 / 25.0) ** 2, places=12)
        self.assertAlmostEqual(state3["alpha_proposed"], 0.75 * (1.25 ** -3), places=12)
        self.assertTrue(state3["expanded_to_r_min"])
        self.assertAlmostEqual(state3["r_applied"], 15.0, places=12)
        self.assertAlmostEqual(state3["alpha_applied"], 15.0 / 25.0, places=12)

    def test_approach_retreat_ge_100pct_and_saturation_at_r_max(self):
        mass_min, mass_max, mass_star = 300.0, 700.0, 500.0
        r_max = max_window_radius(mass_min, mass_max, mass_star)
        self.assertAlmostEqual(r_max, 200.0, places=12)
        front_masses = np.linspace(mass_min, mass_max, 81)
        r_min = float(np.min(window_radius_required(front_masses, mass_star)))

        def make_desc(mass, branch="knee"):
            return dict(
                branch=branch, available=True, x=[0] * 14, design_id="d",
                front_index=0, mass=float(mass), mu_predicted=2.5, tied_designs=1,
            )

        # Paso 1: d_1 = 50 (masa 550) -> alpha_1 = 1.0, r_1 = 50.0
        s1, _ = update_anchor_branch(
            "knee", make_desc(550.0), mass_star, front_masses, r_min, None,
            mass_min=mass_min, mass_max=mass_max,
        )
        self.assertAlmostEqual(s1["d"], 50.0, places=12)
        self.assertAlmostEqual(s1["alpha_applied"], 1.0, places=12)
        self.assertAlmostEqual(s1["r_applied"], 50.0, places=12)
        self.assertEqual(s1["adjustment_reason"], "initial_alpha_one")

        # Paso 2 (acercamiento a M*): d_2 = 40 (masa 540, delta = -0.20)
        # r_prop = 50 * (50/40)^2 = 78.125 > 50 (el radio aumenta al acercarse a M*)
        # alpha_prop = 1.0 * (1 - 0.20)^(-3) = 1.953125 = 78.125 / 40
        s2, _ = update_anchor_branch(
            "knee", make_desc(540.0), mass_star, front_masses, r_min, s1,
            mass_min=mass_min, mass_max=mass_max,
        )
        self.assertAlmostEqual(s2["delta"], -0.20, places=12)
        self.assertGreater(s2["r_proposed"], s1["r_applied"])
        self.assertAlmostEqual(s2["r_proposed"], 50.0 * (50.0 / 40.0) ** 2, places=12)
        self.assertAlmostEqual(s2["alpha_proposed"], 1.0 * (0.80 ** -3), places=12)
        self.assertAlmostEqual(s2["r_applied"], s2["r_proposed"], places=12)
        self.assertAlmostEqual(s2["alpha_applied"], s2["alpha_proposed"], places=12)
        self.assertFalse(s2["saturated_to_r_max"])
        self.assertEqual(s2["adjustment_reason"], "approach_expand_r")

        # Paso 3 (alejamiento moderado): d_3 = 50 (masa 550, delta = +0.25)
        # r_prop = 78.125 * (40/50)^2 = 50.0 < 78.125 (el radio disminuye al alejarse de M*)
        s3, _ = update_anchor_branch(
            "knee", make_desc(550.0), mass_star, front_masses, r_min, s2,
            mass_min=mass_min, mass_max=mass_max,
        )
        self.assertAlmostEqual(s3["delta"], 0.25, places=12)
        self.assertLess(s3["r_proposed"], s2["r_applied"])
        self.assertAlmostEqual(s3["r_proposed"], 50.0, places=12)
        self.assertAlmostEqual(s3["alpha_proposed"], 1.0, places=12)
        self.assertEqual(s3["adjustment_reason"], "retreat_contract_r")

        # Paso 4 (alejamiento del +100 %): d_4 = 100 (masa 600, delta = +1.0)
        # r_prop = 50 * (50/100)^2 = 12.5 < 50 (disminuye a 1/4, sin congelarse)
        # alpha_prop = 1.0 * (1 + 1.0)^(-3) = 0.125
        s4, _ = update_anchor_branch(
            "knee", make_desc(600.0), mass_star, front_masses, r_min, s3,
            mass_min=mass_min, mass_max=mass_max,
        )
        self.assertAlmostEqual(s4["delta"], 1.0, places=12)
        self.assertLess(s4["r_proposed"], s3["r_applied"])
        self.assertAlmostEqual(s4["r_proposed"], 12.5, places=12)
        self.assertAlmostEqual(s4["alpha_proposed"], 0.125, places=12)
        self.assertAlmostEqual(s4["r_applied"], 12.5, places=12)
        self.assertEqual(s4["adjustment_reason"], "retreat_contract_r")

        # Paso 5 (alejamiento > 100 %, +100 % adicional hasta d_5 = 200, o desde s3 a d=150 con delta=+2.0):
        s4_gt100, _ = update_anchor_branch(
            "knee", make_desc(650.0), mass_star, front_masses, r_min, s3,
            mass_min=mass_min, mass_max=mass_max,
        )
        self.assertAlmostEqual(s4_gt100["delta"], 2.0, places=12)
        self.assertAlmostEqual(s4_gt100["r_proposed"], 50.0 / 9.0, places=12)
        self.assertAlmostEqual(s4_gt100["alpha_proposed"], 1.0 / 27.0, places=12)
        self.assertLess(s4_gt100["r_applied"], s3["r_applied"])
        self.assertEqual(s4_gt100["adjustment_reason"], "retreat_contract_r")

        # Paso 6 (acercamiento fuerte con saturación en r_max = 200):
        # Desde s3 (d=50, r=50), si el ancla se acerca a d=10 (masa 510):
        # r_prop = 50 * (50/10)^2 = 1250 > r_max=200 -> r_aplicado se limita a r_max=200,
        # alpha_aplicado = 200 / 10 = 20.0 y la ventana se recorta a [M_min, M_max] = [300, 700].
        s_sat, _ = update_anchor_branch(
            "knee", make_desc(510.0), mass_star, front_masses, r_min, s3,
            mass_min=mass_min, mass_max=mass_max,
        )
        self.assertAlmostEqual(s_sat["r_proposed"], 1250.0, places=12)
        self.assertAlmostEqual(s_sat["alpha_proposed"], 125.0, places=12)
        self.assertTrue(s_sat["saturated_to_r_max"])
        self.assertAlmostEqual(s_sat["r_applied"], r_max, places=12)
        self.assertAlmostEqual(s_sat["alpha_applied"], r_max / 10.0, places=12)
        self.assertAlmostEqual(s_sat["window_low"], mass_min, places=12)
        self.assertAlmostEqual(s_sat["window_high"], mass_max, places=12)
        self.assertEqual(s_sat["adjustment_reason"], "approach_expand_r+saturated_r_max")

    def test_zero_distance_r_max_and_exit_transition(self):
        mass_min, mass_max, mass_star = 400.0, 600.0, 500.0
        r_max = max_window_radius(mass_min, mass_max, mass_star)
        self.assertAlmostEqual(r_max, 100.0, places=12)
        front_masses = np.array([488.0, 508.0, 530.0])  # r_min = 6.0
        r_min = float(np.min(window_radius_required(front_masses, mass_star)))
        self.assertAlmostEqual(r_min, 6.0, places=12)

        desc_zero = dict(
            branch="gap", available=True, x=[1] * 14, design_id="d0",
            front_index=0, mass=500.0, mu_predicted=3.0, tied_designs=1,
        )
        # Con d_t == 0 aplica r_max=100 directamente y registra alfa como None (indefinido).
        sz, _ = update_anchor_branch(
            "gap", desc_zero, mass_star, front_masses, r_min, None,
            mass_min=mass_min, mass_max=mass_max,
        )
        self.assertEqual(sz["d"], 0.0)
        self.assertIsNone(sz["alpha_proposed"])
        self.assertIsNone(sz["alpha_applied"])
        self.assertAlmostEqual(sz["r_proposed"], r_max, places=12)
        self.assertAlmostEqual(sz["r_applied"], r_max, places=12)
        self.assertAlmostEqual(sz["window_low"], mass_min, places=12)
        self.assertAlmostEqual(sz["window_high"], mass_max, places=12)
        self.assertTrue(sz["zero_distance"])
        self.assertTrue(sz["saturated_to_r_max"])
        self.assertEqual(sz["adjustment_reason"], "zero_distance_r_max")

        # Al salir de d=0 (p. ej. d=25 en masa 525), conserva el último radio aplicado (r_max=100)
        # durante esa transición: r_propuesto = 100, alpha_propuesto = 100 / 25 = 4.0.
        desc_pos = dict(desc_zero, mass=525.0)
        s_exit_zero, _ = update_anchor_branch(
            "gap", desc_pos, mass_star, front_masses, r_min, sz,
            mass_min=mass_min, mass_max=mass_max,
        )
        self.assertAlmostEqual(s_exit_zero["d"], 25.0, places=12)
        self.assertIsNone(s_exit_zero["delta"])
        self.assertAlmostEqual(s_exit_zero["r_proposed"], r_max, places=12)
        self.assertAlmostEqual(s_exit_zero["r_applied"], r_max, places=12)
        self.assertAlmostEqual(s_exit_zero["alpha_proposed"], r_max / 25.0, places=12)
        self.assertAlmostEqual(s_exit_zero["alpha_applied"], r_max / 25.0, places=12)
        self.assertEqual(s_exit_zero["adjustment_reason"], "exit_zero_distance_preserve_r")

        # En el paso siguiente con d > 0 consecutivo (d sube de 25 a 50), ya contrae con (25/50)^2 = 1/4:
        desc_pos2 = dict(desc_zero, mass=550.0)
        s_after_exit, _ = update_anchor_branch(
            "gap", desc_pos2, mass_star, front_masses, r_min, s_exit_zero,
            mass_min=mass_min, mass_max=mass_max,
        )
        self.assertAlmostEqual(s_after_exit["r_proposed"], 25.0, places=12)
        self.assertAlmostEqual(s_after_exit["r_applied"], 25.0, places=12)
        self.assertAlmostEqual(s_after_exit["alpha_applied"], 0.5, places=12)
        self.assertEqual(s_after_exit["adjustment_reason"], "retreat_contract_r")

        # Paso con ancla no disponible -> al reaparecer reinicia con alpha=1 y registra restarted=True.
        desc_missing = dict(
            branch="gap", available=False, x=None, design_id=None,
            front_index=None, mass=None, mu_predicted=None, tied_designs=0,
        )
        s_miss, _ = update_anchor_branch(
            "gap", desc_missing, mass_star, front_masses, r_min, s_after_exit,
            mass_min=mass_min, mass_max=mass_max,
        )
        self.assertFalse(s_miss["available"])
        self.assertEqual(s_miss["adjustment_reason"], "gap_unavailable")
        s_reappear, _ = update_anchor_branch(
            "gap", desc_pos, mass_star, front_masses, r_min, s_miss,
            mass_min=mass_min, mass_max=mass_max,
        )
        self.assertTrue(s_reappear["restarted"])
        self.assertAlmostEqual(s_reappear["alpha_proposed"], 1.0, places=12)
        self.assertAlmostEqual(s_reappear["r_proposed"], 25.0, places=12)
        self.assertEqual(s_reappear["adjustment_reason"], "restarted_alpha_one")

    def test_independent_branch_radii_and_select_mix_c_local_fallbacks(self):
        mass_min, mass_max, mass_star = 10.0, 90.0, 50.0
        # Paso 1: frente no convexo donde rodilla está en masa 30 (d_knee=20) y GAP en masa 60 (d_gap=10)
        Y_step1 = np.array([[10.0, -1.0], [30.0, -3.2], [50.0, -3.22], [60.0, -3.25], [90.0, -4.0]])
        _, info1 = select_mix_c_local(
            Y_step1, mass_star, 0.2, np.random.default_rng(1),
            prev_anchors=None, mass_min=mass_min, mass_max=mass_max,
        )
        self.assertAlmostEqual(info1["anchors"]["knee"]["d"], 20.0, places=12)
        self.assertAlmostEqual(info1["anchors"]["knee"]["r_applied"], 20.0, places=12)
        self.assertAlmostEqual(info1["anchors"]["gap"]["d"], 10.0, places=12)
        self.assertAlmostEqual(info1["anchors"]["gap"]["r_applied"], 10.0, places=12)

        # Paso 2: la rodilla se acerca a M* (masa 40, d_knee: 20 -> 10, radio se cuadruplica a 80 -> satura en r_max=40),
        # mientras el GAP se aleja de M* (masa 70, d_gap: 10 -> 20, radio se contrae a 10*(10/20)^2 = 2.5).
        Y_step2 = np.array([[10.0, -1.0], [40.0, -3.3], [50.0, -3.32], [70.0, -3.35], [90.0, -4.0]])
        _, info2 = select_mix_c_local(
            Y_step2, mass_star, 0.8, np.random.default_rng(2),
            prev_anchors=info1["anchors"], mass_min=mass_min, mass_max=mass_max,
        )
        knee2 = info2["anchors"]["knee"]
        gap2 = info2["anchors"]["gap"]
        self.assertAlmostEqual(knee2["d"], 10.0, places=12)
        self.assertAlmostEqual(knee2["r_proposed"], 80.0, places=12)
        self.assertTrue(knee2["saturated_to_r_max"])
        self.assertAlmostEqual(knee2["r_applied"], 40.0, places=12)
        self.assertEqual(knee2["adjustment_reason"], "approach_expand_r+saturated_r_max")

        self.assertAlmostEqual(gap2["d"], 20.0, places=12)
        self.assertAlmostEqual(gap2["r_proposed"], 2.5, places=12)
        self.assertAlmostEqual(gap2["r_applied"], 2.5, places=12)
        self.assertEqual(gap2["adjustment_reason"], "retreat_contract_r")

        # Verificar que reconstruct_mix_c_local_state valida exactamente ambos pasos
        reconstructed = reconstruct_mix_c_local_state(
            [dict(step=11, **info1), dict(step=12, **info2)],
            mass_star=mass_star, mass_min=mass_min, mass_max=mass_max,
        )
        self.assertAlmostEqual(reconstructed["knee"]["r_applied"], 40.0, places=12)
        self.assertAlmostEqual(reconstructed["gap"]["r_applied"], 2.5, places=12)

        # Frente convexo sin bolsillo no convexo: rodilla disponible, GAP no disponible.
        Y_convex = np.array([[10.0, -1.0], [30.0, -2.8], [90.0, -3.0]])
        _, info_knee = select_mix_c_local(
            Y_convex, mass_star, 0.2, np.random.default_rng(1),
            mass_min=mass_min, mass_max=mass_max,
        )
        self.assertEqual(info_knee["requested"], "knee")
        self.assertEqual(info_knee["effective"], "knee")
        self.assertTrue(info_knee["anchors"]["knee"]["available"])
        self.assertFalse(info_knee["anchors"]["gap"]["available"])

        # Si sortea GAP (draw >= 0.625) pero GAP no existe, respalda con la rama rodilla disponible.
        _, info_fb = select_mix_c_local(
            Y_convex, mass_star, 0.8, np.random.default_rng(1),
            mass_min=mass_min, mass_max=mass_max,
        )
        self.assertEqual(info_fb["requested"], "gap")
        self.assertEqual(info_fb["effective"], "knee")
        self.assertEqual(info_fb["fallback"], "gap_unavailable_used_knee")

        # Frente colineal de 2 puntos: ni rodilla ni GAP existen -> respalda con r_min_window.
        Y_flat = np.array([[40.0, -1.0], [70.0, -2.0]])
        idx_flat, info_flat = select_mix_c_local(
            Y_flat, mass_star, 0.1, np.random.default_rng(1),
            mass_min=mass_min, mass_max=mass_max,
        )
        self.assertEqual(info_flat["effective"], "r_min_window")
        self.assertEqual(info_flat["fallback"], "both_anchors_unavailable_r_min")
        # 40 requiere (50-40)/2=5; 70 requiere 20 -> r_min=5 -> único diseño elegible es índice 0 (masa 40).
        self.assertEqual(idx_flat, 0)

        # Proporciones de sorteo 5/8 (62,5 %) rodilla y 3/8 (37,5 %) GAP en 800 sorteos equiespaciados.
        Y_nonconvex = np.array([[10.0, -1.0], [30.0, -2.8], [55.0, -2.85], [90.0, -4.0]])
        counts = dict(knee=0, gap=0)
        for u in (np.arange(800) + 0.5) / 800:
            _, inf = select_mix_c_local(
                Y_nonconvex, mass_star, float(u), np.random.default_rng(2),
                mass_min=mass_min, mass_max=mass_max,
            )
            counts[inf["requested"]] += 1
        self.assertEqual(counts["knee"], 500)
        self.assertEqual(counts["gap"], 300)

    def test_checkpoint_glob_separation_and_paired_four_methods_resume(self):
        config, profile, geometry = load_config(Path(DEFAULT_CONFIG))
        config["candidate_count"] = 120
        problem = OrejonProblem("A", geometry["A"], profile)
        seed = config["seeds"][0]
        calls = []

        def evaluate(x, key):
            calls.append(tuple(x))
            # 10 iniciales + 4 políticas en el paso 11 = 14 llamadas; interrumpimos en la 15 (paso 12 de mix_A)
            if len(calls) == 15:
                raise InterruptedError("Interrupción tras guardar el candidato")
            mass = problem.mass_evaluator.evaluate_fast_ton(x)
            return SimpleNamespace(
                is_valid=True,
                ductility_mu=1.0 + sum(x) / 10.0,
                status="ok_drop_15pct",
                has_censored_axis=False,
                mass_ton=mass,
                elapsed_sec=1.0,
                ductility_mu_x=1.0 + sum(x) / 10.0,
                ductility_mu_y=1.0 + sum(x) / 10.0,
                direction_diagnostics={
                    "X": {"status": "ok_drop_15pct", "termination_cause": "strength_drop_15pct", "endpoint_censored": False},
                    "Y": {"status": "ok_drop_15pct", "termination_cause": "strength_drop_15pct", "endpoint_censored": False},
                },
            )

        problem.make_runner = lambda cfg: SimpleNamespace(evaluate=evaluate)
        with TemporaryDirectory(dir=ROOT / "data/results") as tmp, redirect_stdout(io.StringIO()):
            folder = Path(tmp) / "case"
            store = CheckpointStore(folder, {"test": True})
            case1 = Case(problem, store, config, "A", seed)
            first = case1.run(11)
            self.assertEqual(len(calls), 14)

            # Verificar que _method_checkpoint_paths separa estrictamente mix_C y mix_C_local
            obs_dir = folder / "checkpoints/observations"
            mix_c_files = [p.name for p in _method_checkpoint_paths(obs_dir, "mix_C")]
            mix_c_local_files = [p.name for p in _method_checkpoint_paths(obs_dir, "mix_C_local")]
            self.assertEqual(mix_c_files, ["mix_C_000011.json"])
            self.assertEqual(mix_c_local_files, ["mix_C_local_000011.json"])

            with self.assertRaises(InterruptedError):
                Case(problem, store, config, "A", seed).run(12)
            saved = store.read_json("choices", "mix_A_000012")
            self.assertIsNotNone(saved)

            reopened = CheckpointStore(folder, {"test": True}, resume=True)
            case2 = Case(problem, reopened, config, "A", seed)
            final = case2.run(12)
            self.assertEqual(calls[14], calls[15])
            self.assertEqual(len(calls), 19)

            for method in METHODS:
                self.assertEqual(len(final[method]), 12)
                self.assertEqual(final[method][:11], first[method])
                self.assertEqual(final[method][:10], final["mix_A"][:10])
                # Exclusión de diseños previos en cada trayectoria
                self.assertEqual(len({tuple(r["x"]) for r in final[method]}), 12)

            self.assertEqual(final["mix_A"][-1]["x"], saved["x"])
            self.assertIsNotNone(final["CHVEI"][-1]["mu_sd"])

            # Verificar reconstrucción exacta de mix_C_local desde checkpoints y generación de informe
            state_reconstructed = reconstruct_mix_c_local_state(final["mix_C_local"], mass_star=case2.mass_star)
            self.assertIsNotNone(state_reconstructed)
            self.assertIn("knee", state_reconstructed)
            self.assertIn("gap", state_reconstructed)

            summary = report(case2, final)
            self.assertEqual(summary["budget"], 12)
            self.assertTrue(summary["is_partial_prefix"])
            for ctrl in ("mix_A", "mix_C", "CHVEI"):
                self.assertIn(ctrl, summary["paired_vs_mix_C_local"])
            for method in METHODS:
                self.assertTrue(summary["methods"][method]["objective_distance_matches_abs_error_mu"])
            rep_dir = folder / "reports/B12"
            for name in ("summary.json", "progress.csv", "progress.png",
                         "mix_c_local_diagnostics.png", "mix_c_local_steps.csv", "compromise_union.csv"):
                self.assertTrue((rep_dir / name).exists(), name)


if __name__ == "__main__":
    unittest.main()
