"""Pruebas de mix_C_anchor: ventana centrada en el ancla y radio según su desplazamiento."""
import unittest

import numpy as np

from src.experiments.geometry_ablation import (
    anchor_window_floor,
    select_mix_c_anchor,
    update_anchor_centered_branch,
)

PARAMS = dict(initial_fraction=0.25, max_fraction=0.5, expand=2.0, contract=0.5,
              contract_below=0.25, min_eligible=3)


def desc(center):
    return dict(branch="knee", available=True, x=None, design_id="d", front_index=0,
                mass=float(center), mu_predicted=0.0, tied_designs=1)


FRONT = np.linspace(0.0, 100.0, 101)  # un diseño por unidad de objetivo barato


class AnchorWindowTests(unittest.TestCase):
    def test_initial_radius_and_window_centered_on_anchor(self):
        state, idx = update_anchor_centered_branch("knee", desc(30.0), FRONT, 0.0, 100.0, None, PARAMS)
        self.assertEqual(state["rule"], "initial_radius")
        self.assertAlmostEqual(state["r_applied"], 25.0)
        self.assertAlmostEqual(state["window_low"], 5.0)
        self.assertAlmostEqual(state["window_high"], 55.0)
        self.assertEqual(state["n_eligible"], 51)
        self.assertTrue(np.all(np.abs(FRONT[idx] - 30.0) <= 25.0 + 1e-9))

    def test_window_clipped_to_cheap_range(self):
        state, _ = update_anchor_centered_branch("knee", desc(5.0), FRONT, 0.0, 100.0, None, PARAMS)
        self.assertEqual(state["window_low"], 0.0)
        self.assertAlmostEqual(state["window_high"], 30.0)

    def test_stable_anchor_contracts(self):
        prev, _ = update_anchor_centered_branch("knee", desc(30.0), FRONT, 0.0, 100.0, None, PARAMS)
        state, _ = update_anchor_centered_branch("knee", desc(33.0), FRONT, 0.0, 100.0, prev, PARAMS)
        self.assertAlmostEqual(state["d"], 3.0)
        self.assertTrue(state["rule"].startswith("anchor_stable_contract"))
        self.assertAlmostEqual(state["r_applied"], 12.5)

    def test_moderate_move_keeps_radius(self):
        prev, _ = update_anchor_centered_branch("knee", desc(30.0), FRONT, 0.0, 100.0, None, PARAMS)
        state, _ = update_anchor_centered_branch("knee", desc(45.0), FRONT, 0.0, 100.0, prev, PARAMS)
        self.assertEqual(state["rule"], "anchor_moved_keep")
        self.assertAlmostEqual(state["r_applied"], 25.0)
        self.assertAlmostEqual(state["window_low"], 20.0)

    def test_anchor_leaving_window_expands_and_saturates(self):
        prev, _ = update_anchor_centered_branch("knee", desc(20.0), FRONT, 0.0, 100.0, None, PARAMS)
        state, _ = update_anchor_centered_branch("knee", desc(80.0), FRONT, 0.0, 100.0, prev, PARAMS)
        self.assertEqual(state["rule"], "anchor_left_window_expand")
        self.assertAlmostEqual(state["r_applied"], 50.0)
        state2, _ = update_anchor_centered_branch("knee", desc(10.0), FRONT, 0.0, 100.0, state, PARAMS)
        self.assertEqual(state2["rule"], "anchor_left_window_expand+saturated_r_max")
        self.assertAlmostEqual(state2["r_applied"], 50.0)

    def test_floor_guarantees_min_eligible(self):
        sparse = np.array([0.0, 10.0, 50.0, 90.0, 100.0])
        state = dict(desc(50.0), available=True, center=50.0, r_applied=0.5)
        new, idx = update_anchor_centered_branch("knee", desc(50.0), sparse, 0.0, 100.0, state, PARAMS)
        self.assertIn("floor_min_eligible", new["rule"])
        self.assertAlmostEqual(new["r_applied"], 40.0)
        self.assertEqual(len(idx), 3)
        self.assertAlmostEqual(anchor_window_floor(sparse, 50.0, 3), 40.0)

    def test_region_floor_from_front_span(self):
        prev = dict(desc(50.0), available=True, center=50.0, r_applied=2.0)
        params = dict(PARAMS, min_radius_front_fraction=0.2)
        state, idx = update_anchor_centered_branch("knee", desc(50.0), FRONT, 0.0, 100.0, prev, params)
        self.assertIn("floor_region", state["rule"])
        self.assertAlmostEqual(state["r_applied"], 20.0)  # 0,2 x rango 100 del frente
        base, _ = update_anchor_centered_branch("knee", desc(50.0), FRONT, 0.0, 100.0, prev, PARAMS)
        self.assertAlmostEqual(base["r_applied"], 1.0)  # sin piso de región: contrae a la mitad

    def test_restart_after_unavailable(self):
        prev = dict(desc(30.0), available=False, center=None, r_applied=None)
        state, _ = update_anchor_centered_branch("knee", desc(60.0), FRONT, 0.0, 100.0, prev, PARAMS)
        self.assertEqual(state["rule"], "restarted_initial_radius")
        self.assertTrue(state["restarted"])

    def test_select_returns_design_inside_active_window(self):
        x = np.linspace(0, 1, 60)
        Y = np.column_stack([100 * x, 100 * (1 - np.sqrt(x))])  # frente convexo
        rng = np.random.default_rng(0)
        for draw in (0.1, 0.9):
            j, info = select_mix_c_anchor(Y, draw, rng, 0.0, 100.0, None, None, PARAMS)
            w = info["active_window"]
            self.assertIsNotNone(w)
            self.assertLessEqual(abs(Y[j, 0] - w["center"]), w["r_applied"] + 1e-9)
        self.assertEqual(info["requested"], "gap")

    def test_select_chains_state(self):
        x = np.linspace(0, 1, 60)
        Y = np.column_stack([100 * x, 100 * (1 - x ** 0.3)])
        rng = np.random.default_rng(1)
        _, first = select_mix_c_anchor(Y, 0.1, rng, 0.0, 100.0, None, None, PARAMS)
        _, second = select_mix_c_anchor(Y, 0.1, rng, 0.0, 100.0, first["anchors"], None, PARAMS)
        self.assertEqual(second["anchors"]["knee"]["d"], 0.0)
        self.assertTrue(second["anchors"]["knee"]["rule"].startswith("anchor_stable_contract"))


if __name__ == "__main__":
    unittest.main()
