"""Pruebas de la ablación de ventana 2D: GP con ARD, estadística y protocolo."""
import copy
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.ml.gp_ard import GPARD
from tests.run_window_ablation_2d import (
    ROOT, block_bootstrap, holm, initial_designs, run_one, sign_test_p, wilcoxon_p,
)

CFG = json.loads((ROOT / "config/window_ablation_2d.json").read_text(encoding="utf-8"))
ORACLE = ROOT / CFG["oracle_dir"] / "A.json"


class GPARDTests(unittest.TestCase):
    def test_interpolates_and_detects_relevant_dimension(self):
        r = np.random.default_rng(0)
        X = r.random((40, 3))
        y = np.sin(6 * X[:, 0])
        gp = GPARD().fit(X, y)
        mean, sd = gp.predict(X[:5])
        self.assertLess(np.abs(mean - y[:5]).max(), 1e-4)
        self.assertLess(sd.max(), 1e-2)
        self.assertLess(gp.lengths_[0], min(gp.lengths_[1], gp.lengths_[2]))

    def test_deterministic(self):
        r = np.random.default_rng(1)
        X, y = r.random((20, 4)), r.random(20)
        a, b = GPARD().fit(X, y), GPARD().fit(X, y)
        self.assertEqual(a.lengths_.tolist(), b.lengths_.tolist())


class StatsTests(unittest.TestCase):
    def test_holm(self):
        self.assertEqual(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])

    def test_sign_and_wilcoxon(self):
        self.assertAlmostEqual(sign_test_p([1] * 10), 2 / 2 ** 10)
        self.assertEqual(sign_test_p([0, 0]), 1.0)
        self.assertLess(wilcoxon_p(np.arange(1, 21)), 0.001)
        self.assertGreater(wilcoxon_p([1, -1, 2, -2, 3, -3]), 0.9)

    def test_block_bootstrap_constant(self):
        ci = block_bootstrap([[2.0, 2.0], [2.0, 2.0], [2.0, 2.0]], np.random.default_rng(0), reps=200)
        self.assertEqual(ci, [2.0, 2.0])


class ProtocolTests(unittest.TestCase):
    def test_initial_designs_decoupled_by_frame(self):
        s = CFG["seeds"][0]
        a, b = initial_designs(s, "A", 625, 20), initial_designs(s, "B", 625, 20)
        self.assertNotEqual(a, b)
        self.assertEqual(a, initial_designs(s, "A", 625, 20))
        self.assertEqual(len(set(a)), 20)

    @unittest.skipUnless(ORACLE.exists(), "Oráculo 2D no disponible en esta copia.")
    def test_fixed_window_keeps_radius_and_shared_initial(self):
        cfg = copy.deepcopy(CFG)
        for arm in ("win_fixed25", "win_adapt", "CHVEI_ard"):
            cfg["arms"][arm]["budget"] = 25
        tmp = tempfile.mkdtemp(dir=ROOT / "data")
        try:
            seed = cfg["seeds"][0]
            runs = {}
            for arm in ("win_fixed25", "win_adapt", "CHVEI_ard"):
                run_one(("A", seed, arm, cfg, tmp))
                runs[arm] = json.loads((Path(tmp) / "A" / str(seed) / f"{arm}.json").read_text(encoding="utf-8"))
            first = [r["design_id"] for r in runs["CHVEI_ard"]["rows"][:20]]
            for arm, d in runs.items():
                ids = [r["design_id"] for r in d["rows"]]
                self.assertEqual(ids[:20], first)
                self.assertEqual(len(ids), len(set(ids)))
            radii = [r["info"]["active_window"]["r_applied"] for r in runs["win_fixed25"]["rows"][20:]]
            self.assertTrue(all(abs(x - 0.25) < 1e-12 or x > 0.25 for x in radii))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
