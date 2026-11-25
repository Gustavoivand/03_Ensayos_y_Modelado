"""Interrupción y reanudación: mismos diseños y ninguna simulación comprometida repetida."""
from pathlib import Path
import json
import hashlib
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.experiments.checkpointing import (CheckpointStore, PersistentOrejonProblem,
    PersistentBenchmarkRunner, input_text_matches_sha256)
from src.experiments.orejon_problem import OrejonProblem
from src.evaluator.pushover_runner import PushoverResult
from src.evaluator.capacity_curve import BilinearCapacityResult
from src.experiments.runner import MethodRunData
from tests.run_orejon_vm import validate_config, exclusive_job


class TestOrejonVM(unittest.TestCase):
    def setUp(self):
        self.profile=json.loads((ROOT/'config/orejon_reconstruccion.json').read_text(encoding='utf-8'))
        self.building=json.loads((ROOT/self.profile['reference_geometry']).read_text(encoding='utf-8'))['buildings']['A']
        self.cfg=dict(problem_source_path=self.profile['reference_geometry'],
            problem=dict(kind='test_only'),random_seed=123,
            budget=dict(n_initial=5,max_evaluations=8,periodic_random_interval=0),
            pushover=self.profile['pushover'],surrogate=dict(n_estimators=5,train_fraction=.7),
            nsga2_surrogate=dict(pop_size=8,n_generations=2),
            geometry=dict(inverse_candidates_extra=12,policy='conditional_geometry'),
            reference_bounds=dict(f1_min=500,f1_max=1000,f2_min=-30,f2_max=-1))
        self.counter={'completed':0,'attempts':0,'stop_after':None}

    def run_fake(self,folder,resume=False,full=False):
        store=CheckpointStore(folder,{'fixture':'deterministic-v1'},resume)
        problem=PersistentOrejonProblem('A',self.building,self.profile,store=store)
        # Predictor sintético sólo para probar persistencia; no es evidencia estructural.
        # El delegado recibe un modelo por evaluación; sustituir sólo su análisis nativo.
        def make_current(instance,push):
            class NativeFake:
                def evaluate(_,x,eval_id=None):
                    self.counter['attempts']+=1
                    if self.counter['stop_after'] is not None and self.counter['completed']>=self.counter['stop_after']:
                        raise KeyboardInterrupt('Interrupción de prueba')
                    self.counter['completed']+=1
                    dims=instance.catalog.decode_dimensions(x)
                    mu=2+float(dims.sum())*.2
                    mass=instance.mass_evaluator.evaluate_fast_ton(x)
                    bil=BilinearCapacityResult(True,'fixture',mu,.1,.1*mu,20.,18.,180.,2.)
                    a=np.array([0.,.1,.2,.3])
                    return PushoverResult(True,'test_fixture',mass,mu,mass,-mu,a,a*30,{},bil,4,4,.01,
                        ductility_mu_x=mu-.1,ductility_mu_y=mu+.1,
                        states_disp_x_m=a,states_base_shear_x_kn=a*30,
                        states_disp_y_m=a*2,states_base_shear_y_kn=a*25,ductility_aggregation='mean')
            return NativeFake()
        with patch.object(OrejonProblem,'make_runner',make_current):
            runner=PersistentBenchmarkRunner(self.cfg,ROOT,problem=problem,store=store,
                initial_pool=problem.catalog.sample_random(200,np.random.default_rng(123)))
        if full:
            summary=runner.run(output_subdir=str(folder/'export'),allow_overwrite=resume)
            return runner,store,list(summary.methods.values())
        # No exportar figuras en esta prueba de trayectoria.
        initial=runner._initial_designs(np.random.default_rng(123))
        initial_results=[runner._evaluate_and_store(x,f'init_{i}') for i,x in enumerate(initial,1)]
        methods=list(runner._run_methods(initial,initial_results,123).values())
        return runner,store,methods

    def test_four_selectors_resume_and_export_without_checkpoint_collisions(self):
        self.cfg['active_policies']=['conditional_geometry','gap_only','knee_only','random_front']
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/'selectors'
            self.counter['stop_after']=10 # Dentro de gap_only; condicional ya comprometido.
            with self.assertRaises(KeyboardInterrupt):
                self.run_fake(folder)
            self.counter['stop_after']=None
            runner,store,methods=self.run_fake(folder,True,full=True)
            self.assertEqual(self.counter['completed'],17) # 5 comunes + 4*3 adicionales.
            self.assertEqual(store.computed,7)
            self.assertEqual(len({m.method_name for m in methods}),4)
            self.assertEqual(len(runner._curves_store),17)
            for method in methods:
                self.assertEqual(len(method.records),8)
                self.assertEqual(len({tuple(r.x_vector) for r in method.records}),8)
                self.assertEqual([r.x_vector for r in method.records[:5]],
                                 [r.x_vector for r in methods[0].records[:5]])
                self.assertEqual(len(method.active_diagnostics),3)
            # Antes de adquirir el primer dato, mismos RF y frente predicho.
            self.assertTrue(all(m.active_diagnostics[0].front_size_q==methods[0].active_diagnostics[0].front_size_q
                                for m in methods))
            self.assertTrue(all(m.active_diagnostics[0].surrogate_val_rmse==methods[0].active_diagnostics[0].surrogate_val_rmse
                                for m in methods))
            before=self.counter['completed']
            _,again,cached=self.run_fake(folder,True)
            self.assertEqual(self.counter['completed'],before)
            self.assertEqual(again.computed,0)
            for a,b in zip(methods,cached):
                self.assertEqual([r.x_vector for r in a.records],[r.x_vector for r in b.records])
                self.assertEqual(a.total_wall_sec,b.total_wall_sec)
            summary=json.loads((folder/'export/experiment_summary.json').read_text(encoding='utf-8'))
            self.assertEqual(len(summary['methods']),4)
            from src.experiments.runner import compute_multiseed_common_reference_stats
            aggregate=compute_multiseed_common_reference_stats([summary])
            self.assertEqual(len(aggregate['paired_differences_global_hv']),3)

    def test_interruption_replays_without_new_simulations_for_committed_points(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for stopped in (6,9,12): # Interrumpir activo, aleatorio y una generación directa.
                with self.subTest(stopped=stopped):
                    self.counter={'completed':0,'attempts':0,'stop_after':stopped}
                    folder=root/f'resumed_{stopped}'
                    with self.assertRaises(KeyboardInterrupt): self.run_fake(folder)
                    self.assertEqual(self.counter['completed'],stopped)
                    self.counter['stop_after']=None
                    runner,store,resumed=self.run_fake(folder,True)
                    self.assertEqual(self.counter['completed'],14) # 5 + 3*3, ningún punto comprometido repetido.
                    self.assertEqual(store.computed,14-stopped)
                    self.assertEqual(len(runner._curves_store),14)
                    before=self.counter['completed']
                    _,again,cached=self.run_fake(folder,True)
                    self.assertEqual(self.counter['completed'],before)
                    self.assertEqual(again.computed,0)
                    self.counter={'completed':0,'attempts':0,'stop_after':None}
                    _,_,fresh=self.run_fake(root/f'fresh_{stopped}')
                    for a,b,c in zip(resumed,fresh,cached):
                        self.assertEqual([r.x_vector for r in a.records],[r.x_vector for r in b.records])
                        self.assertEqual([r.ductility_mu for r in a.records],[r.ductility_mu for r in b.records])
                        self.assertEqual(a.total_wall_sec,c.total_wall_sec)
                    saved=store.load_result('init_1',resumed[0].records[0].x_vector)
                    np.testing.assert_array_equal(saved.states_disp_y_m,[0.,.2,.4,.6])

    def test_pool_manifest_and_profiles(self):
        folder=ROOT/'config/orejon_vm_20261101'
        seeds=json.loads((folder/'seed_manifest.json').read_text(encoding='utf-8'))['seeds']
        self.assertEqual(len(seeds),10)
        self.assertEqual(len(set(seeds)),10)
        self.assertNotIn(20261031,seeds)
        for name,budget,n0 in [('B50',50,20),('B100',100,20),('B200',200,20),('P200_G20',4200,200)]:
            cfg=json.loads((folder/f'{name}.json').read_text(encoding='utf-8'))
            validate_config(cfg)
            self.assertEqual(cfg['budget']['max_evaluations'],budget)
            self.assertEqual(cfg['budget']['n_initial'],n0)

    def test_input_hash_accepts_only_line_ending_translation(self):
        lf=b'{\n  "length": 4.0\n}\n'
        crlf=lf.replace(b'\n',b'\r\n')
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'input.json'
            for data in (lf,crlf):
                path.write_bytes(data)
                for original in (lf,crlf):
                    self.assertTrue(input_text_matches_sha256(path,hashlib.sha256(original).hexdigest()))
            for changed in (lf.replace(b'4.0',b'4.1'),lf.replace(b'  "',b' "')):
                path.write_bytes(changed)
                self.assertFalse(input_text_matches_sha256(path,hashlib.sha256(crlf).hexdigest()))

    def test_all_profiles_validate_with_linux_checkout_bytes_and_reject_changed_data(self):
        from unittest.mock import patch
        import tests.run_orejon_vm as launcher
        configs=ROOT/'config/orejon_vm_20261101'
        with tempfile.TemporaryDirectory() as tmp:
            clone=Path(tmp)
            cfg=json.loads((configs/'B200.json').read_text(encoding='utf-8'))
            paths=[cfg['profile']['reference_geometry']]+[r['path'] for r in cfg['replicates']]
            for name in paths:
                path=clone/name
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_bytes((ROOT/name).read_bytes().replace(b'\r\n',b'\n'))
            with patch.object(launcher,'ROOT',clone):
                for name in ('B50','B100','B200','P200_G20'):
                    launcher.validate_config(json.loads((configs/f'{name}.json').read_text(encoding='utf-8')))
                geometry=clone/paths[0]
                original=geometry.read_bytes()
                data=json.loads(original)
                data['buildings']['A']['members'][0]['length']+=.01
                geometry.write_text(json.dumps(data),encoding='utf-8')
                with self.assertRaisesRegex(ValueError,'geometría'): launcher.validate_config(cfg)
                geometry.write_bytes(original)
                pool=clone/paths[1]
                data=json.loads(pool.read_bytes())
                data['indices'][0][0]=1-data['indices'][0][0]
                pool.write_text(json.dumps(data),encoding='utf-8')
                with self.assertRaisesRegex(ValueError,'pool inicial'): launcher.validate_config(cfg)

    def test_corruption_and_identity_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/'store'
            store=CheckpointStore(folder,{'code':'a'})
            store.json_value('stage','x',{'seconds':1.})
            with self.assertRaises(ValueError): CheckpointStore(folder,{'code':'b'},True)
            path=folder/'checkpoints/stage/x.json'
            path.write_text('{"payload":{"seconds":2},"sha256":"wrong"}')
            with self.assertRaises(ValueError): store.read_json('stage','x')

    def test_job_lock_excludes_duplicate_worker(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'job.lock'
            with exclusive_job(path):
                with self.assertRaises(OSError):
                    with exclusive_job(path): pass

    def test_all_invalid_preserves_zero_hv_and_full_history(self):
        runner=PersistentBenchmarkRunner.__new__(PersistentBenchmarkRunner)
        runner.config=self.cfg
        methods={name:MethodRunData(name,[SimpleNamespace(is_valid=False) for _ in range(8)])
                 for name in ('active','random','direct')}
        a,b,ref,_=runner._compute_comparative_metrics(methods)
        np.testing.assert_array_equal(ref,[1.1,1.1])
        for method in methods.values():
            self.assertEqual(method.hv_history_norm,[0.]*8)
            self.assertEqual(method.n_failed_evals,8)
            self.assertFalse(method.has_valid_front)

    def test_incomplete_attempt_preserved_and_committed_corruption_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            store=CheckpointStore(Path(tmp)/'run',{'test':'transaction'})
            incomplete=store.folder/'checkpoints/evaluations/init_1/incomplete'
            incomplete.mkdir(parents=True)
            (incomplete/'curves.npz').write_bytes(b'unfinished')
            self.assertIsNone(store.load_result('init_1',[0]*14))
            self.assertTrue((incomplete/'curves.npz').exists())
            mu=2.
            bil=BilinearCapacityResult(True,'fixture',mu,.1,.2,20.,18.,180.,2.)
            array=np.array([0.,.1,.2])
            result=PushoverResult(True,'fixture',600.,mu,600.,-mu,array,array*10,{},bil,3,3,.1)
            store.save_result('init_1',[0]*14,result)
            marker=next((store.folder/'checkpoints/evaluations/init_1').glob('*/COMPLETE.json'))
            (marker.parent/'curves.npz').write_bytes(b'changed')
            with self.assertRaises(ValueError): store.load_result('init_1',[0]*14)


if __name__=='__main__': unittest.main()
