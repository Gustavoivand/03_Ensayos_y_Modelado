"""Checkpoints transaccionales y reproducción de trayectorias para campañas largas."""
from dataclasses import asdict, fields
from pathlib import Path
import hashlib
import json
import os
import time
import uuid
import numpy as np

from .runner import (BenchmarkRunner, EvaluationRecord, ActiveStepDiagnostic,
                     MethodRunData, compute_code_fingerprint, collect_environment_versions)
from .orejon_problem import OrejonProblem
from .planar_problem import PlanarProblem
from ..evaluator.pushover_runner import PushoverResult
from ..evaluator.capacity_curve import BilinearCapacityResult


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def input_text_matches_sha256(path, expected):
    """Valida entradas textuales con manifiestos antiguos LF o CRLF.

    Sólo se admite la traducción de saltos de línea que hace Git. Cualquier
    cambio en valores, espacios, orden o bytes restantes conserva su rechazo.
    Los checkpoints y artefactos binarios siguen usando sha256 sin normalizar.
    """
    raw=Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest()==expected:
        return True
    lf=raw.replace(b'\r\n',b'\n')
    return any(hashlib.sha256(value).hexdigest()==expected
               for value in (lf,lf.replace(b'\n',b'\r\n')))


def atomic_json(path, payload):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp_'+uuid.uuid4().hex)
    with temp.open('w',encoding='utf-8') as stream:
        json.dump(payload,stream,indent=2,ensure_ascii=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp,path)


def digest(payload):
    return hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()


class CheckpointStore:
    """Cada intento es inmutable; COMPLETE se escribe después de ambos artefactos."""
    def __init__(self, folder, identity, resume=False):
        self.folder=Path(folder)
        identity_path=self.folder/'IDENTITY.json'
        if self.folder.exists():
            if not resume:
                raise FileExistsError(f'La salida existe: {self.folder}; usar --resume.')
            if not identity_path.exists():
                raise ValueError('Falta IDENTITY.json: no se reutilizan datos sin procedencia.')
            if json.loads(identity_path.read_text(encoding='utf-8'))!=identity:
                raise ValueError('Cambió código, configuración, entradas o entorno; usar otra salida.')
        else:
            self.folder.mkdir(parents=True)
            atomic_json(identity_path,identity)
        self.hits=0
        self.computed=0

    def json_value(self,group,key,payload):
        path=self.folder/'checkpoints'/group/(key+'.json')
        if path.exists():
            saved=json.loads(path.read_text(encoding='utf-8'))
            if digest(saved['payload'])!=saved['sha256']:
                raise ValueError(f'Checkpoint alterado: {path}')
            return saved['payload']
        atomic_json(path,dict(payload=payload,sha256=digest(payload)))
        return payload

    def read_json(self,group,key):
        path=self.folder/'checkpoints'/group/(key+'.json')
        if not path.exists(): return None
        saved=json.loads(path.read_text(encoding='utf-8'))
        if digest(saved['payload'])!=saved['sha256']:
            raise ValueError(f'Checkpoint alterado: {path}')
        return saved['payload']

    def load_result(self,key,x):
        folder=self.folder/'checkpoints'/'evaluations'/key
        if not folder.exists(): return None
        for attempt in sorted(folder.iterdir(),reverse=True):
            marker=attempt/'COMPLETE.json'
            if not marker.exists(): continue
            data=json.loads(marker.read_text(encoding='utf-8'))
            if data['x']!=[int(v) for v in x]:
                raise ValueError(f'Divergió la trayectoria en {key}; no se mezclan respuestas.')
            for name,expected in data['files'].items():
                if sha256(attempt/name)!=expected:
                    raise ValueError(f'Checkpoint corrupto: {attempt/name}')
            values=json.loads((attempt/'result.json').read_text(encoding='utf-8'))
            values['bilinear']=BilinearCapacityResult(**values['bilinear'])
            values['lateral_load_pattern_n']={int(k):v for k,v in values['lateral_load_pattern_n'].items()}
            with np.load(attempt/'curves.npz',allow_pickle=False) as curves:
                values.update({name:curves[name].copy() for name in curves.files})
            self.hits+=1
            return PushoverResult(**values)
        return None

    def save_result(self,key,x,result):
        folder=self.folder/'checkpoints'/'evaluations'/key/(str(time.time_ns())+'_'+uuid.uuid4().hex[:8])
        folder.mkdir(parents=True)
        arrays={field.name:getattr(result,field.name) for field in fields(result)
                if isinstance(getattr(result,field.name),np.ndarray)}
        values={k:v for k,v in asdict(result).items() if k not in arrays}
        with (folder/'curves.npz').open('wb') as stream:
            np.savez_compressed(stream,**arrays)
            stream.flush();os.fsync(stream.fileno())
        atomic_json(folder/'result.json',values)
        atomic_json(folder/'COMPLETE.json',dict(x=[int(v) for v in x],
            files={name:sha256(folder/name) for name in ('result.json','curves.npz')}))
        self.computed+=1


class PersistentOrejonProblem(OrejonProblem):
    def __init__(self,*args,store,**kwargs):
        super().__init__(*args,**kwargs)
        self.store=store

    def make_runner(self,config):
        delegate=super().make_runner(config)
        store=self.store
        class Runner:
            def evaluate(self,x,eval_id=None):
                if eval_id is None: raise ValueError('Se requiere identificador estable de evaluación.')
                result=store.load_result(eval_id,x)
                if result is not None: return result
                if config.keep_recorder_files:
                    # Conservar también recorders de intentos interrumpidos dentro
                    # del solver nativo, antes de poder comprometer un resultado.
                    config.recorder_output_dir=str(store.folder/'recorders'/eval_id/
                        (str(time.time_ns())+'_'+uuid.uuid4().hex[:8]))
                result=delegate.evaluate(x,eval_id)
                store.save_result(eval_id,x,result)
                return result
        return Runner()


class PersistentPlanarProblem(PersistentOrejonProblem, PlanarProblem):
    """El envoltorio persistente delega al evaluador 2D mediante super/MRO."""


class PersistentBenchmarkRunner(BenchmarkRunner):
    def __init__(self,*args,store,initial_pool,**kwargs):
        super().__init__(*args,**kwargs)
        self.store=store
        self.initial_pool=np.asarray(initial_pool,dtype=int)
        self.pending_records={}

    def _initial_designs(self,rng):
        expected=super()._initial_designs(rng)
        chosen=self.initial_pool[:self.n_initial]
        if chosen.shape!=expected.shape or not np.array_equal(chosen,expected):
            raise ValueError('El pool inicial no corresponde a la semilla y al dominio declarados.')
        return chosen.copy()

    def _make_record(self,*args,**kwargs):
        record=super()._make_record(*args,**kwargs)
        if record.method_name.startswith('Active_'):
            self.pending_records[(record.method_name,record.eval_index)]=record
        return record

    def _finalize_active_diagnostic(self,diagnostic):
        method=getattr(self,'_active_method_name','Active_Pareto_Geometry')
        record=self.pending_records[(method,diagnostic.eval_index)]
        payload=dict(record=asdict(record),diagnostic=asdict(diagnostic))
        key=str(diagnostic.eval_index) if method=='Active_Pareto_Geometry' else f'{method}_{diagnostic.eval_index}'
        saved=self.store.json_value('active_steps',key,payload)
        # La selección, predicción y respuesta deben ser reproducibles; sólo varían los relojes.
        def without_times(value):
            return {k:v for k,v in value.items() if k not in
                ('opensees_time_sec','overhead_time_sec','rf_time_sec','nsga2_time_sec','geometry_time_sec')}
        if digest(without_times(saved['record']))!=digest(without_times(payload['record'])) or digest(without_times(saved['diagnostic']))!=digest(without_times(payload['diagnostic'])):
            raise ValueError('La reconstrucción barata divergió del checkpoint; no se continúa.')
        record.overhead_time_sec=saved['record']['overhead_time_sec']
        return ActiveStepDiagnostic(**saved['diagnostic'])

    def _finalize_stage_time(self,method,stage,seconds):
        return self.store.json_value('stage_times',method+'_'+stage,dict(seconds=seconds))['seconds']

    def _method(self,name,implementation,X_init,init_results,rng):
        saved=self.store.read_json('methods',name)
        if saved is not None:
            result=MethodRunData(**{**saved,
                'records':[EvaluationRecord(**r) for r in saved['records']],
                'active_diagnostics':[ActiveStepDiagnostic(**d) for d in saved['active_diagnostics']]})
            if len(result.records)!=self.max_evals or not np.array_equal([r.x_vector for r in result.records[:self.n_initial]],X_init):
                raise ValueError('Método guardado incompatible con presupuesto/inicialización.')
            prefix={'Active_Pareto_Geometry':'m1','Pure_Random_Search':'m2','Direct_NSGA2':'m3'}.get(name,name)
            for r in result.records[self.n_initial:]:
                key=f'{prefix}_{r.eval_index}'
                curve=self.store.load_result(key,r.x_vector)
                if curve is None: raise ValueError('Faltan curvas de un método completo.')
                self._curves_store[key]=(r.x_vector,curve)
            return result
        result=implementation(X_init,init_results,rng)
        if name.startswith('Active_'):
            result.total_surrogate_sec=sum(d.rf_time_sec for d in result.active_diagnostics)
            result.total_search_sec=sum(d.nsga2_time_sec for d in result.active_diagnostics)
            result.total_geometry_sec=sum(d.geometry_time_sec for d in result.active_diagnostics)
            result.total_wall_sec=result.total_opensees_sec+result.total_surrogate_sec+result.total_search_sec+result.total_geometry_sec
        self.store.json_value('methods',name,asdict(result))
        return result

    def _run_active_geometry_method(self,X_init,init_results,rng):
        return self._method(getattr(self,'_active_method_name','Active_Pareto_Geometry'),super()._run_active_geometry_method,X_init,init_results,rng)

    def _run_pure_random_method(self,X_init,init_results,rng):
        return self._method('Pure_Random_Search',super()._run_pure_random_method,X_init,init_results,rng)

    def _run_direct_nsga2_method(self,X_init,init_results,rng):
        return self._method('Direct_NSGA2',super()._run_direct_nsga2_method,X_init,init_results,rng)

    def _compute_comparative_metrics(self,methods):
        if any(r.is_valid for method in methods.values() for r in method.records):
            return super()._compute_comparative_metrics(methods)
        box=self.config['reference_bounds']
        a=np.array([box['f1_min'],box['f2_min']]);b=np.array([box['f1_max'],box['f2_max']])
        for method in methods.values():
            method.hv_history_norm=[0.]*len(method.records)
            method.n_failed_evals=len(method.records)
        return a,b,np.array([1.1,1.1]),b+.1*(b-a)


def execution_identity(config,base_dir,pool_hash,geometry_hash):
    return dict(format_version=1,config_sha256=digest(config),code_sha256=compute_code_fingerprint(Path(base_dir)),
        initial_pool_sha256=pool_hash,geometry_sha256=geometry_hash,environment=collect_environment_versions())
