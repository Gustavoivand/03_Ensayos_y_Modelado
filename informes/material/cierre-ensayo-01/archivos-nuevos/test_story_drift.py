"""Regresiones del límite local y del diagnóstico bidireccional."""
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.importer import parse_e2k_file, SectionCatalog
from src.evaluator import PushoverRunner, PushoverConfig
from src.evaluator.capacity_curve import idealize_capacity_curve


class TestStoryDrift(unittest.TestCase):
    def test_critical_story_changes_between_states(self):
        # derivas [0.02,0.01] -> [0.025,0.04]: el cruce correcto es 2/3, no 1/2.
        a, b = np.array([.02, .03]), np.array([.025, .065])
        t = PushoverRunner._first_drift_crossing_fraction(a, b, np.ones(2), .03)
        self.assertAlmostEqual(t, 2/3)
        self.assertAlmostEqual(PushoverRunner._story_drift_matrix(a+t*(b-a), np.ones(2)).max(), .03)

    def test_signed_drift_reversal(self):
        t = PushoverRunner._first_drift_crossing_fraction(np.array([-.02]), np.array([.04]), np.ones(1), .03)
        self.assertAlmostEqual(t, 5/6)

    def test_invalid_limits_rejected(self):
        for limit in (0., -1., float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                PushoverConfig(story_drift_limit_x=limit).story_drift_limit('X')

    def test_bilinear_area_and_secant_consistency(self):
        d = np.linspace(.001, 1., 1000)
        v = np.minimum(100*d, 20+2*np.maximum(d-.2, 0))
        r = idealize_capacity_curve(d, v)
        self.assertTrue(r.is_valid)
        d60 = np.interp(.6*r.v_y_kn, v, d)
        self.assertAlmostEqual(r.k_initial_kn_m, .6*r.v_y_kn/d60, places=6)
        area = r.v_y_kn*r.delta_u_m - .5*r.v_y_kn*r.delta_y_m
        self.assertAlmostEqual(r.area_residual_rel, abs(area-r.energy_kn_m)/r.energy_kn_m)

    def test_bidirectional_local_limit_and_diagnostics(self):
        model = parse_e2k_file(ROOT/'data/e2k/portico_prueba_var.e2k')
        cat = SectionCatalog(model, 'section')
        cfg = PushoverConfig(direction='BOTH', amplifier_x=.15, amplifier_y=.15,
            demand_reference='weight', enforce_min_base_shear=True,
            num_steps_m=160, story_drift_limit_x=.03, story_drift_limit_y=.04,
            accept_capped_ductility=False)
        r = PushoverRunner(model, cat, cfg).evaluate(cat.get_initial_vector())
        self.assertTrue(r.converged_numerically)
        self.assertEqual(set(r.direction_diagnostics), {'X','Y'})
        gov = r.direction_diagnostics[r.governing_direction]
        self.assertEqual(r.termination_cause, gov['termination_cause'])
        self.assertEqual(r.story_drift_limit_reached, gov['story_drift_limit_reached'])
        self.assertEqual(r.limit_state_reached, gov['limit_state_reached'])
        for axis, limit in [('X', .03), ('Y', .04)]:
            diag = r.direction_diagnostics[axis]
            self.assertLessEqual(diag['max_story_drift_ratio'], limit+1e-7)
            if diag['story_drift_limit_reached']:
                self.assertAlmostEqual(diag['max_story_drift_ratio'], limit, places=6)
        self.assertEqual(r.states_story_drift_x.shape[0], r.states_disp_x_m.size)
        self.assertEqual(r.states_story_drift_y.shape[0], r.states_disp_y_m.size)


if __name__ == '__main__':
    unittest.main()
