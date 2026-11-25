"""Pruebas de la suite BNH/SRN: híbrida anchor_CHVEI y métrica de rodilla."""
import unittest

import numpy as np

from src.experiments.loka_benchmarks import get_problem, halton, knee_coverage, knee_recovery
from tests.run_loka_suite import candidate_lot, propose

CFG = dict(candidate_count=512, gp_lengths=[0.1, 0.35, 1.2],
           mix_c_anchor=dict(weights=[0.625, 0.375], initial_fraction=0.25, max_fraction=0.5,
                             expand=2.0, contract=0.5, contract_below=0.25, min_eligible=3))


def history_for(problem, n=12):
    X = problem.scale(halton(n, 2, [0.3, 0.7]))
    ev = problem.evaluate(X)
    return [dict(step=i + 1, x=list(x), f_cheap=float(ev["f_cheap"][i]),
                 f_expensive=float(ev["f_expensive"][i]), g_cheap=float(ev["g_cheap"][i]),
                 g_expensive=float(ev["g_expensive"][i]), feasible=bool(ev["feasible"][i]))
            for i, x in enumerate(X)]


class HybridTests(unittest.TestCase):
    def test_choice_inside_window_and_state_chains(self):
        p = get_problem("BNH")
        ref = dict(cheap_min=0.0, cheap_max=136.0, mass_star=68.0)
        hist = history_for(p)
        x, info = propose(p, CFG, ref, 7, 13, "anchor_CHVEI", hist, None)
        w = info["active_window"]
        self.assertIsNotNone(w)
        self.assertLessEqual(abs(p.f_cheap(np.atleast_2d(x))[0] - w["center"]), w["r_applied"] + 1e-9)
        self.assertGreaterEqual(info["n_window_candidates"], 1)
        x2, info2 = propose(p, CFG, ref, 7, 14, "anchor_CHVEI", hist, info["anchors"])
        self.assertIsNotNone(info2["anchors"]["knee"]["d"])

    def test_hybrid_is_max_of_global_score_within_window(self):
        p = get_problem("BNH")
        ref = dict(cheap_min=0.0, cheap_max=136.0, mass_star=68.0)
        hist = history_for(p)
        _, glob = propose(p, CFG, ref, 7, 13, "CHVEI_C", hist, None)
        _, hyb = propose(p, CFG, ref, 7, 13, "anchor_CHVEI", hist, None)
        # El máximo restringido nunca supera al máximo global del mismo lote.
        self.assertLessEqual(hyb["score"], glob["score"] + 1e-12)


class KneeMetricTests(unittest.TestCase):
    def test_recovery_mask(self):
        F = np.column_stack([np.linspace(0, 1, 101), 1 - np.linspace(0, 1, 101)])
        truth = dict(front=F, lo=np.zeros(2), span=np.ones(2), knee_norm=np.array([0.5, 0.5]))
        pts = [(0.5, 0.505), (0.5, 0.6), (0.9, 0.1005), (0.45, 0.55)]
        mask = knee_recovery(pts, truth, eps=0.01, rho=0.1)
        self.assertEqual(mask.tolist(), [True, False, False, True])

    def test_coverage_ignores_repetitions(self):
        F = np.column_stack([np.linspace(0, 1, 1001), 1 - np.linspace(0, 1, 1001)])
        truth = dict(front=F, lo=np.zeros(2), span=np.ones(2), knee_norm=np.array([0.5, 0.5]))
        one = knee_coverage([(0.5, 0.5)], truth, eps=0.01, rho=0.1)
        many = knee_coverage([(0.5, 0.5)] * 20, truth, eps=0.01, rho=0.1)
        spread = knee_coverage([(0.45, 0.55), (0.5, 0.5), (0.55, 0.45)], truth, eps=0.01, rho=0.1)
        self.assertEqual(one, many)
        self.assertAlmostEqual(spread, 3 * one, places=2)
        self.assertGreater(one, 0)


if __name__ == "__main__":
    unittest.main()
