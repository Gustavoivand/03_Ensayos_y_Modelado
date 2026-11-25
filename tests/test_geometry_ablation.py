import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import os
import numpy as np
from src.experiments.geometry_ablation import (POLICIES,atomic,read,select,front_indices,trajectory,propose)
from src.ml.random_forest import RandomForestRegressorScratch
from tests.run_geometry_ablation import run, require_gate
from tests.analyze_geometry_ablation import analyze, sign_p, holm

class GeometryAblationTest(unittest.TestCase):
    def test_atomic_windows_temporary_lock(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as d:
            path=Path(d)/'state.json'
            atomic(path,{'step':1})
            replace=os.replace
            calls=[]
            def temporary_lock(source,destination):
                calls.append(1)
                if len(calls)==1:
                    raise PermissionError('Temporary Windows reader lock')
                return replace(source,destination)
            with patch('src.experiments.geometry_ablation.os.replace',side_effect=temporary_lock):
                atomic(path,{'step':2})
            self.assertEqual(read(path),{'step':2})
            self.assertEqual(len(calls),2)
            self.assertEqual(list(Path(d).glob('*.tmp')),[])

    def test_probabilities(self):
        Y=np.array([[0,1],[.3,.3],[1,0.]])
        for policy,weights in POLICIES.items():
            if weights is None: continue
            counts=dict(knee=0,gap=0,random_front=0)
            for u in (np.arange(100)+.5)/100:
                _,info=select(Y,policy,u,np.random.default_rng(1)); counts[info['requested']]+=1
            self.assertEqual(list(counts.values()),[int(100*w) for w in weights])

    def test_front_keeps_duplicate_designs(self):
        self.assertEqual(front_indices(np.array([[0,1],[0,1],[1,0],[1,1.]])).tolist(),[0,1,2])

    def test_gap_and_degenerate_fallback(self):
        _,info=select(np.array([[0,1],[.5,.8],[1,0.]]),'gap100',.5,np.random.default_rng(1))
        self.assertEqual(info['effective'],'gap')
        for Y in [np.array([[0,1.]]),np.array([[0,1],[1,0.]]),np.array([[0,1],[.5,.5],[1,0.]])]:
            for p in ['gap100','knee100']:
                _,info=select(Y,p,.5,np.random.default_rng(1))
                self.assertEqual(info['effective'],'random_front')

    def test_all_training(self):
        f=RandomForestRegressorScratch(n_estimators=5).fit_all(np.arange(8).reshape(-1,1),np.arange(8),np.random.default_rng(1))
        self.assertEqual(f.n_training_samples_,8)
        self.assertIsNone(f.last_metrics)

    def test_resume_and_prediction_before_query(self):
        X=np.arange(12).reshape(-1,1); mass=np.arange(12.)+10
        response=lambda i:dict(valid=i!=3,mu=float(i+1),mass=float(mass[i]))
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as d:
            a=Path(d)/'a.json'; b=Path(d)/'b.json'; calls=[]
            def interrupted(i):
                self.assertIsNotNone(read(a)['pending'])
                if len(calls)==4: raise InterruptedError()
                calls.append(i); return response(i)
            with self.assertRaises(InterruptedError): trajectory(X,mass,[0,1,2],'mix_B',42,8,interrupted,a,{'test':1})
            resumed=trajectory(X,mass,[0,1,2],'mix_B',42,8,response,a,{'test':1})
            fresh=trajectory(X,mass,[0,1,2],'mix_B',42,8,response,b,{'test':1})
            for state in [resumed,fresh]:
                for r in state['rows']:
                    for field in ['fit_seconds','selection_seconds','prediction_seconds']: r.pop(field,None)
            self.assertEqual(resumed,fresh)
            self.assertEqual(len(set(r['design_id'] for r in resumed['rows'])),8)
            self.assertEqual(resumed['rows'][3]['n_train'],3)

    def test_invalid_budget_and_unseen_labels(self):
        X=np.arange(10).reshape(-1,1); mass=np.arange(10.)
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as d:
            state=trajectory(X,mass,[0,1],'mix_E',1,6,lambda i:dict(valid=False,mu=0.,mass=float(i)),Path(d)/'a.json',{})
            self.assertEqual(len(state['rows']),6)
            self.assertEqual(state['rows'][2]['effective'],'random_catalog')
        rows=[dict(design_id=i,response=dict(valid=True,mu=float(i+1))) for i in range(3)]
        # propose sólo acepta filas consultadas; ninguna etiqueta restante forma parte de su interfaz.
        a=propose(X,mass,rows,'mix_C',99); b=propose(X,mass,copy.deepcopy(rows),'mix_C',99)
        self.assertEqual(a['design_id'],b['design_id']); self.assertEqual(a['predictions'],b['predictions'])

    def test_statistics(self):
        self.assertEqual(sign_p(np.zeros(30)),1)
        self.assertAlmostEqual(sign_p(np.ones(10)),2/1024)
        np.testing.assert_allclose(holm([.01,.03,.5]),[.03,.06,.5])

    def test_campaign_manifest(self):
        cfg=read(Path(__file__).resolve().parents[1]/'config/geometria_20261103/B50.json')
        self.assertEqual(len(set(cfg['seeds'])),30)
        self.assertEqual(cfg['policies'],POLICIES)
        for seed in cfg['seeds']:
            pools=[cfg['initial'][k][str(seed)] for k in cfg['buildings']]
            self.assertTrue(all(p==pools[0] for p in pools))
            self.assertEqual(len(set(pools[0])),20)
            self.assertTrue(all(0<=i<625 for i in pools[0]))

    def test_gate_block_and_process_smoke(self):
        cfg=dict(buildings={'A':dict(heights_m=[3],column_sections_m=[[1,1]]*3,beam_sections_m=[[1,1]]*3)},
            seeds=[123],initial={'A':{'123':[0,1,2]}},budget=8,n_initial=3,reference=[1.1,1.1])
        ident={'synthetic_test':True}
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as d:
            out=Path(d)
            atomic(out/'verification.json',dict(identity=ident,passed=False))
            with self.assertRaises(ValueError): require_gate(out,ident)
            atomic(out/'verification.json',dict(identity=ident,passed=True))
            responses=[dict(valid=True,mu=float(i+1),mass=float(10+i),seconds=.1,termination='synthetic',censored=False) for i in range(9)]
            atomic(out/'oracle/A.json',dict(identity=ident,responses=responses))
            run(cfg,out,ident,['A'],1,['mix_A'])
            first=read(out/'runs/A/123/mix_A.json')
            run(cfg,out,ident,['A'],1,['mix_A'])
            self.assertEqual(first,read(out/'runs/A/123/mix_A.json'))
            analyze(cfg,out,ident)
            status=read(out/'analysis/status.json')
            self.assertFalse(status['complete']); self.assertEqual(status['completed_runs'],1)
            self.assertTrue((out/'analysis/evolution_pareto_A.png').exists())

if __name__=='__main__': unittest.main()
