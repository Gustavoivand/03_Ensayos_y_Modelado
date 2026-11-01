"""Criterio nuevo: bilineal de tres puntos y promedio sin ocultar ejes fallidos."""
from dataclasses import replace
from pathlib import Path
import sys
import json
import unittest
from unittest.mock import patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluator.capacity_curve import idealize_capacity_curve
from src.evaluator.pushover_runner import PushoverConfig, PushoverRunner, PushoverResult
from src.importer import parse_e2k_file, SectionCatalog
from src.importer.orejon_models import build_orejon_model
from src.importer.e2k_parser import GRAVITY_M_S2
from src.experiments.runner import compute_problem_fingerprint


class TestOrejonCriterion(unittest.TestCase):
    def test_recovers_known_hardening_bilinear(self):
        d = np.linspace(0., 1., 1001)
        v = np.where(d <= .2, 100*d, 20+10*(d-.2))
        r = idealize_capacity_curve(d, v, idealization='bilinear_endpoint', ultimate_drop_ratio=.85)
        self.assertTrue(r.is_valid)
        self.assertAlmostEqual(r.delta_y_m, .2, places=6)
        self.assertAlmostEqual(r.v_y_kn, 20., places=6)
        self.assertAlmostEqual(r.post_yield_stiffness_kn_m, 10., places=6)
        self.assertAlmostEqual(r.ductility_mu, 5., places=6)
        self.assertLess(r.area_residual_rel, 1e-8)

    def test_interpolates_85_percent_crossing(self):
        d = np.linspace(0., 1., 1001)
        v = np.where(d <= .2, 100*d, np.where(d <= .6, 20., 20.-20*(d-.6)))
        r = idealize_capacity_curve(d, v, idealization='bilinear_endpoint', ultimate_drop_ratio=.85)
        self.assertTrue(r.limit_state_reached)
        self.assertTrue(r.is_valid)
        self.assertAlmostEqual(r.delta_u_m, .75, places=6)
        self.assertAlmostEqual(r.v_u_kn, 17., places=6)
        self.assertLess(r.area_residual_rel, 1e-8)

    def test_elastic_response_does_not_manufacture_ductility(self):
        d = np.linspace(0., 1., 1001)
        r = idealize_capacity_curve(d, 100*d, idealization='bilinear_endpoint')
        self.assertFalse(r.is_valid)
        self.assertEqual(r.ductility_mu, 1.)

    def test_average_and_failed_axis(self):
        model = parse_e2k_file(ROOT/'data/e2k/portico_prueba_var.e2k')
        catalog = SectionCatalog(model)
        runner = PushoverRunner(model,catalog,PushoverConfig(direction='BOTH',ductility_aggregation='mean'))
        bil = idealize_capacity_curve(np.linspace(0,1,1001),np.minimum(100*np.linspace(0,1,1001),20))
        r = PushoverResult(True,'ok',100.,2.,100.,-2.,np.array([0.,1.]),np.array([0.,20.]),{},bil,100,100,1.)
        rx, ry = r, replace(r,ductility_mu=6.,f2_neg_ductility=-6.)
        with patch.object(runner,'_evaluate_single_dir',side_effect=[(rx,1.),(ry,1.)]):
            mean = runner.evaluate(catalog.get_initial_vector())
        self.assertTrue(mean.is_valid)
        self.assertEqual(mean.ductility_mu,4.)
        self.assertEqual(mean.f2_neg_ductility,-4.)
        self.assertEqual(mean.governing_direction,'X')
        with patch.object(runner,'_evaluate_single_dir',side_effect=[(replace(rx,has_censored_axis=True),1.),(replace(ry,limit_state_reached=True),1.)]):
            mixed = runner.evaluate(catalog.get_initial_vector())
        self.assertTrue(mixed.has_censored_axis)
        self.assertFalse(mixed.limit_state_reached)
        self.assertEqual(mixed.status,'ok_mean_with_censored_axis')
        with patch.object(runner,'_evaluate_single_dir',side_effect=[(rx,1.),(replace(ry,converged_numerically=False,is_valid=False),1.)]):
            failed = runner.evaluate(catalog.get_initial_vector())
        self.assertFalse(failed.is_valid)
        self.assertEqual(failed.ductility_mu,0.)

    def test_reconstructed_loads_and_diaphragm_planes(self):
        cfg = json.loads((ROOT/'config/orejon_reconstruccion.json').read_text(encoding='utf-8'))
        buildings = json.loads((ROOT/cfg['reference_geometry']).read_text(encoding='utf-8'))['buildings']
        for key,b in buildings.items():
            model = build_orejon_model(b,b['op_vector'],cfg)
            for node in model.nodes.values():
                self.assertEqual(node.z_m,model.stories_by_name[node.story_name].elev_m)
            area = b['floor_area_m2']
            permanent = sum(f.distributed_grav_loads_n_m.get('SUPERDEAD',0.)*f.length_m for f in model.frames.values())
            live = sum(f.distributed_grav_loads_n_m.get('LIVE',0.)*f.length_m for f in model.frames.values())
            self.assertAlmostEqual(permanent/GRAVITY_M_S2,area*4*400,places=5,msg=key)
            self.assertAlmostEqual(live/GRAVITY_M_S2,area*(3*300+100),places=5,msg=key)
            weight = sum(model.sections[f.initial_section].area_m2*f.length_m*2400 for f in model.frames.values())+permanent/GRAVITY_M_S2
            self.assertAlmostEqual(weight/1000,b['op_computed_tonf'],places=6,msg=key)

    def test_changed_criterion_invalidates_fingerprint(self):
        cfg = json.loads((ROOT/'config/ensayo_03_deriva007_B50_s20261101.json').read_text(encoding='utf-8'))
        initial = compute_problem_fingerprint(cfg,ROOT)['problem_fingerprint_sha256']
        for field,value in [('ductility_aggregation','mean'),('capacity_idealization','bilinear_endpoint'),
                            ('ultimate_drop_ratio',.85),('fiber_mesh_scale',2),('n_integration_pts',7)]:
            other = json.loads(json.dumps(cfg))
            other['pushover'][field]=value
            self.assertNotEqual(initial,compute_problem_fingerprint(other,ROOT)['problem_fingerprint_sha256'])


if __name__ == '__main__':
    unittest.main()
