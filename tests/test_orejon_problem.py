"""Regresiones del espacio físico y del objetivo barato de la campaña pequeña."""
from pathlib import Path
import sys
import json
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.experiments.orejon_problem import OrejonProblem
from src.evaluator.mass_evaluator import MassEvaluator
from src.importer.orejon_models import build_orejon_model
from src.importer.section_catalog import SectionCatalog
from src.importer.opensees_builder import OpenSeesModelBuilder
from src.experiments.runner import BenchmarkRunner


class TestOrejonProblem(unittest.TestCase):
    def setUp(self):
        self.cfg=json.loads((ROOT/'config/orejon_reconstruccion.json').read_text(encoding='utf-8'))
        self.buildings=json.loads((ROOT/self.cfg['reference_geometry']).read_text(encoding='utf-8'))['buildings']

    def test_domain_and_initial_dimensions(self):
        for key,b in self.buildings.items():
            p=OrejonProblem(key,b,self.cfg)
            self.assertEqual(p.catalog.dimension,14)
            self.assertEqual(p.catalog.universe_size,16**4*64**3)
            np.testing.assert_allclose(p.catalog.decode_dimensions(p.catalog.get_initial_vector()),b['op_vector'])
            sample=p.catalog.sample_random(5,np.random.default_rng(20261031))
            self.assertEqual(len({tuple(x) for x in sample}),5)

    def test_cheap_mass_matches_independent_member_sum(self):
        for key,b in self.buildings.items():
            problem=OrejonProblem(key,b,self.cfg)
            samples=problem.catalog.sample_random(3,np.random.default_rng(123))
            for x in samples:
                model=build_orejon_model(b,problem.catalog.decode_dimensions(x),self.cfg)
                cat=SectionCatalog(model)
                independent=MassEvaluator(model,cat,OpenSeesModelBuilder(model,cat)).evaluate_fast_ton([])
                self.assertAlmostEqual(problem.mass_evaluator.evaluate_fast_ton(x),independent,places=9)

    def test_five_initial_designs_are_accepted(self):
        key='A'
        cfg=dict(problem_source_path=self.cfg['reference_geometry'],
            budget=dict(n_initial=5,max_evaluations=10),pushover=self.cfg['pushover'])
        runner=BenchmarkRunner(cfg,ROOT,problem=OrejonProblem(key,self.buildings[key],self.cfg))
        self.assertEqual(runner.n_initial,5)
        self.assertEqual(runner.max_evals,10)


if __name__=='__main__': unittest.main()
