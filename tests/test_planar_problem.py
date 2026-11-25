"""Equilibrio, masa independiente, dimensionalidad y sensibilidad del evaluador 2D."""
from pathlib import Path
import copy
import json
import sys
import unittest
import numpy as np
import openseespy.opensees as ops
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.experiments.planar_problem import PlanarProblem
from src.evaluator.pushover_runner import PushoverConfig
from tests.run_orejon_vm import validate_config, problem_type


class TestPlanarProblem(unittest.TestCase):
    def setUp(self):
        self.config=json.loads((ROOT/'config/planar_20261102/B50.json').read_text(encoding='utf-8'))
        self.profile=self.config['profile']
        self.buildings=json.loads((ROOT/self.profile['reference_geometry']).read_text(encoding='utf-8'))['buildings']

    def tearDown(self):
        ops.wipe()

    def test_mass_matches_independent_member_and_floor_sum(self):
        for key,b in self.buildings.items():
            problem=PlanarProblem(key,b,self.profile)
            x=np.array([1,2,3,4]); dims=problem.catalog.dimensions(x)
            column_volume=(len(b['spans_m'])+1)*sum(np.prod(dims[2*f])*h for f,h in enumerate(b['heights_m']))
            beam_volume=sum(b['spans_m'])*sum(np.prod(dims[2*f+1]) for f in range(2))
            floor_mass=2*sum(b['spans_m'])*b['tributary_width_m']*self.profile['floor_mass_kg_m2']
            expected=((column_volume+beam_volume)*self.profile['density_kg_m3']+floor_mass)/1000
            self.assertAlmostEqual(problem.mass_evaluator.evaluate_fast_ton(x),expected,places=10)
            self.assertGreater(problem.mass_evaluator.evaluate_fast_ton([4]*4),problem.mass_evaluator.evaluate_fast_ton([0]*4))

    def test_campaign_pools_and_persistent_delegate_are_2d(self):
        validate_config(self.config)
        problem=problem_type(self.config)('A',self.buildings['A'],self.profile,store=None)
        self.assertIsInstance(problem,PlanarProblem)
        self.assertEqual(problem.catalog.dimension,4)
        self.assertEqual(problem.catalog.universe_size,625)

    def test_native_equilibrium_limit_and_step_sensitivity(self):
        problem=PlanarProblem('A',self.buildings['A'],self.profile)
        cfg=PushoverConfig(**self.profile['pushover'])
        base=problem.evaluate([2]*4,cfg)
        self.assertEqual(ops.getNDM(),[2])
        self.assertEqual(ops.getNDF(),[3])
        self.assertTrue(base.is_valid,base.status)
        self.assertFalse(base.has_censored_axis)
        self.assertAlmostEqual(base.gravity_load_factor,1.,places=8)
        self.assertLess(base.direction_diagnostics['X']['gravity_equilibrium_rel_error'],1e-6)
        self.assertGreater(base.ductility_mu,1.)
        self.assertAlmostEqual(base.f2_neg_ductility,-base.ductility_mu)
        self.assertLessEqual(base.max_story_drift_ratio,.03000001)
        refined=copy.deepcopy(cfg); refined.num_steps_m*=2
        second=problem.make_runner(refined).evaluate([2]*4)
        self.assertTrue(second.is_valid,second.status)
        self.assertLess(abs(second.ductility_mu/base.ductility_mu-1),.05)


if __name__=='__main__': unittest.main()
