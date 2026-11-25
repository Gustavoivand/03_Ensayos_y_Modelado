"""Selección aleatoria sobre puntos únicos y políticas geométricas degeneradas."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.optimization.geometry import analyze_pareto_geometry_and_select


class TestSelectorPolicies(unittest.TestCase):
    def select(self, front, policy, seed=17):
        front=np.asarray(front,dtype=float)
        x=np.arange(len(front)).reshape(-1,1)
        with patch('src.optimization.geometry._solve_inverse_design',
                   return_value=(np.array([99]),np.array([0.,0.]),0.)) as inverse:
            result=analyze_pareto_geometry_and_select(
                x,front,x,front,set(),SimpleNamespace(),lambda v:v,
                np.random.default_rng(100),policy=policy,target_rng=np.random.default_rng(seed))
        self.assertEqual(inverse.call_count,1)
        return result

    def test_random_uses_actual_front_point_even_with_two_points(self):
        front=[[0.,1.],[1.,0.]]
        seen={tuple(self.select(front,'random_front',s).target_point_raw) for s in range(12)}
        self.assertEqual(seen,{(0.,1.),(1.,0.)})

    def test_random_is_uniform_over_unique_objective_vectors(self):
        a=self.select([[0.,1.],[.5,.5],[1.,0.]],'random_front')
        b=self.select([[0.,1.],[.5,.5],[.5,.5],[1.,0.]],'random_front')
        np.testing.assert_array_equal(a.target_point_raw,b.target_point_raw)

    def test_gap_does_not_fall_back_to_knee_on_convex_front(self):
        front=[[0.,1.],[.5,.2],[1.,0.]]
        result=self.select(front,'gap_only')
        self.assertEqual(result.branch_selected,'gap_unavailable_random_front')
        self.assertEqual(self.select(front,'knee_only').branch_selected,'ablation_knee_only')
        self.assertEqual(self.select(front,'conditional_geometry').branch_selected,'convex_knee_point')

    def test_gap_targets_maximum_convex_separation(self):
        front=[[0.,1.],[.5,.9],[1.,0.]]
        result=self.select(front,'gap_only')
        np.testing.assert_array_equal(result.target_point_raw,[.5,.9])
        self.assertFalse(result.is_convex)
        self.assertEqual(self.select(front,'conditional_geometry').branch_selected,'nonconvex_knee_convex_gap_chord')

    def test_unknown_policy_rejected(self):
        with self.assertRaises(ValueError):
            self.select([[0.,1.],[1.,0.]],'typo')


if __name__=='__main__':
    unittest.main()
