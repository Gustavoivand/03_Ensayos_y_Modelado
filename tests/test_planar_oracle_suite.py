"""Pruebas del banco 2D con oráculo: inicio compartido, sin repeticiones y ventana respetada."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from tests.run_planar_oracle_suite import ROOT, run_one

CFG = json.loads((ROOT / "config/planar_oracle_suite_20261125.json").read_text(encoding="utf-8"))
ORACLE = ROOT / CFG["oracle_dir"] / "A.json"


@unittest.skipUnless(ORACLE.exists(), "Oráculo 2D no disponible en esta copia.")
class PlanarOracleSuiteTests(unittest.TestCase):
    def setUp(self):
        self.cfg = copy.deepcopy(CFG)
        self.cfg["budget"] = dict(random=26, CHVEI=26, anchor_CHVEI_f10=26, NSGA2=30)
        self.seed = 2588673155
        self.tmp = tempfile.mkdtemp(dir=ROOT / "data")

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def load(self, method):
        run_one(("A", self.seed, method, self.cfg, self.tmp))
        return json.loads((Path(self.tmp) / "A" / str(self.seed) / f"{method}.json").read_text(encoding="utf-8"))

    def test_shared_initial_and_no_repeats(self):
        runs = {m: self.load(m) for m in ("CHVEI", "anchor_CHVEI_f10", "NSGA2")}
        first = [r["design_id"] for r in runs["CHVEI"]["rows"][:20]]
        for m, d in runs.items():
            ids = [r["design_id"] for r in d["rows"]]
            self.assertEqual(ids[:20], first, m)
            self.assertEqual(len(ids), len(set(ids)), m)
            self.assertEqual(len(ids), self.cfg["budget"][m])

    def test_hybrid_choice_inside_window(self):
        d = self.load("anchor_CHVEI_f10")
        src = json.loads((ROOT / CFG["oracle_dir"] / "A.json").read_text(encoding="utf-8"))["responses"]
        masses = [r["mass"] for r in src]
        lo, hi = min(masses), max(masses)
        for r in d["rows"][20:]:
            w = r["info"]["active_window"]
            if w is not None:
                cheap = (r["mass"] - lo) / (hi - lo)
                self.assertLessEqual(abs(cheap - w["center"]), w["r_applied"] + 1e-9)


if __name__ == "__main__":
    unittest.main()
