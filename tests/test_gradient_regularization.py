import copy
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
import openseespy.opensees as ops
from tests.run_geometry_ablation import read, evaluate
from src.experiments.planar_problem import PlanarProblem
from src.evaluator.pushover_runner import PushoverConfig

ROOT = Path(__file__).resolve().parents[1]


class TestGradientRegularization(unittest.TestCase):
    def test_quadrature_and_elastic_stiffness(self):
        config = read(ROOT / 'config/geometria_20261103/gradient_v2.json')
        stiffness = []
        original_integration = ops.beamIntegration
        captured = []

        def inspect_integration(*args):
            if args[0] == 'UserDefined':
                count = args[2]
                locations = np.array(args[3+count:3+2*count])
                weights = np.array(args[3+2*count:3+3*count])
                for power in range(4):
                    self.assertAlmostEqual(float(weights @ locations**power), 1/(power+1), places=12)
                self.assertEqual(locations[0], 0.)
                self.assertEqual(locations[-1], 1.)
                captured.append(count)
            return original_integration(*args)

        for gradient in (False, True):
            profile = copy.deepcopy(config['profile'])
            if not gradient:
                profile.pop('gradient_regularization')
            push = PushoverConfig(**profile['pushover'])
            push.target_drift_ratio = 1e-5
            push.num_steps_m = 10
            problem = PlanarProblem('A', config['buildings']['A'], profile)
            with patch.object(ops, 'beamIntegration', inspect_integration):
                result = problem.make_runner(push).evaluate([0]*4)
            stiffness.append(result.states_base_shear_kn[1]/result.states_disp_m[1])
        self.assertEqual(len(captured), 4)
        self.assertLess(abs(stiffness[0]/stiffness[1]-1), .01)

    def test_central_design_refinement(self):
        config = read(ROOT / 'config/geometria_20261103/gradient_v2.json')
        coarse = evaluate(config, 'A', [2]*4)
        fine = evaluate(config, 'A', [2]*4, {'gradient_points':51})
        self.assertTrue(coarse['valid'] and fine['valid'])
        self.assertEqual(coarse['termination'], fine['termination'])
        for objective in ('mu', 'vmax'):
            self.assertLess(abs(coarse[objective]/fine[objective]-1), .05)


if __name__ == '__main__':
    unittest.main()
