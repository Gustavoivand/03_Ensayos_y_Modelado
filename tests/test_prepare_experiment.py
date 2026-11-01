"""Contrato mínimo de entrada del preparador autónomo."""
from pathlib import Path
import tempfile
import unittest
from prepare_experiment import inspect_model

ROOT = Path(__file__).resolve().parents[1]


class TestPrepareExperiment(unittest.TestCase):
    def test_rectangular_benchmarks_are_accepted(self):
        names=['portico_prueba_var.e2k']+[f'portico_3d_4x4_{n}pisos.e2k' for n in (2,3,4)]
        for name in names:
            path=ROOT/'data/e2k'/name
            info, catalog = inspect_model(path, 'section')
            self.assertGreater(info['frames'], 0)
            self.assertGreater(catalog.dimension, 0)

    def test_unsupported_units_are_rejected(self):
        original = (ROOT/'data/e2k/portico_prueba_var.e2k').read_text(encoding='utf-8')
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'units.e2k'
            path.write_text(original.replace('"TONF"', '"UNKNOWN_FORCE"'),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'Unidades'):
                inspect_model(path,'section')

    def test_nonrectangular_shape_is_rejected(self):
        original=(ROOT/'data/e2k/portico_prueba_var.e2k').read_text(encoding='utf-8')
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'shape.e2k'
            path.write_text(original.replace('Concrete Rectangular','Concrete Circular'),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'no rectangular'):
                inspect_model(path,'section')

    def test_missing_variable_groups_are_rejected(self):
        original=(ROOT/'data/e2k/portico_prueba_var.e2k').read_text(encoding='utf-8')
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'fixed.e2k'
            path.write_text(original.replace('VAR-C_','FIX-C_').replace('VAR-V_','FIX-V_'),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'grupos variables'):
                inspect_model(path,'section')


if __name__ == '__main__':
    unittest.main()
