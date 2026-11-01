"""Adaptador de A-D al comparador común: 14 dimensiones discretas y masa barata."""
from dataclasses import asdict
from pathlib import Path
import json
import time
import numpy as np

from ..importer.orejon_models import build_orejon_model
from ..importer.section_catalog import SectionCatalog, VariableGroup
from ..evaluator.pushover_runner import PushoverRunner


class OrejonDesignSpace(SectionCatalog):
    """Cada base/peralte es un gen, conservando el dominio físico del antecedente."""
    def __init__(self, building_key, building):
        self.building=building
        self.options=[]
        self.variables=[]
        for g in range(1,8):
            for dimension in ('b','h'):
                vals=([.25,.30] if dimension=='b' else [.25+.05*i for i in range(8)]) if g<=4 else [(.35 if building_key=='B' else .25)+.05*i for i in range(8)]
                vals=np.round(vals,8)
                idx=len(self.options)
                names=[f'{dimension}={v:.2f}m' for v in vals]
                init=building['op_vector'][idx]
                group=VariableGroup(idx,f'GD{g}_{dimension}','Beam' if g<=4 else 'Column',
                    [i for i,e in enumerate(building['members'],1) if e['group']==g],
                    names[int(np.argmin(abs(vals-init)))],names)
                self.options.append(vals)
                self.variables.append(group)
        self.var_c_names=[f'{v:.2f}m' for v in self.options[-1]]
        self.var_v_names=[f'{v:.2f}m' for v in self.options[1]]

    def decode_dimensions(self,x):
        indices=self.sanitize_vector(x)
        return np.array([values[i] for values,i in zip(self.options,indices)])


class OrejonCheapMass:
    """Misma masa que el constructor; incluye sólo masa asignada a nodos libres."""
    def __init__(self,catalog,config):
        self.catalog=catalog
        b=catalog.building
        self.lengths=np.zeros(7)
        for e in b['members']:
            # La mitad inferior de columnas de primer piso queda en apoyos fijos.
            factor=.5 if e['kind']=='column' and e['floor']==1 else 1.
            self.lengths[e['group']-1]+=factor*e['length']
        loads=config['loads']
        self.fixed=b['floor_area_m2']*(4*loads['permanent_kgf_m2']+
            loads['live_fraction_for_mass_and_gravity']*(3*loads['live_floor_kgf_m2']+loads['live_roof_kgf_m2']))/1000
        self.rho=config['materials']['concrete_density_kg_m3']/1000

    def evaluate_batch_ton(self,X):
        X=np.atleast_2d(np.asarray(X,dtype=int))
        dims=np.column_stack([values[X[:,i]] for i,values in enumerate(self.catalog.options)])
        return self.fixed+self.rho*np.sum(dims[:,::2]*dims[:,1::2]*self.lengths,axis=1)

    def evaluate_fast_ton(self,x):
        return float(self.evaluate_batch_ton(self.catalog.sanitize_vector(x))[0])


class OrejonProblem:
    def __init__(self,key,building,config,journal_dir=None):
        self.key=key
        self.building=building
        self.config=config
        self.catalog=OrejonDesignSpace(key,building)
        self.mass_evaluator=OrejonCheapMass(self.catalog,config)
        self.initial_model=build_orejon_model(building,building['op_vector'],config)
        self.journal_dir=Path(journal_dir) if journal_dir else None

    def make_runner(self,push_config):
        problem=self
        class Runner:
            def evaluate(self,x,eval_id=None):
                start=time.perf_counter()
                dims=problem.catalog.decode_dimensions(x)
                model=build_orejon_model(problem.building,dims,problem.config)
                catalog=SectionCatalog(model)
                result=PushoverRunner(model,catalog,push_config).evaluate(catalog.get_initial_vector(),eval_id)
                result.elapsed_sec=time.perf_counter()-start
                cheap=problem.mass_evaluator.evaluate_fast_ton(x)
                if not np.isclose(result.mass_ton,cheap,atol=1e-8,rtol=1e-10):
                    raise RuntimeError('Masa barata y OpenSees no coinciden.')
                if problem.journal_dir:
                    folder=problem.journal_dir
                    folder.mkdir(parents=True,exist_ok=True)
                    name=eval_id or 'evaluation'
                    np.savez_compressed(folder/f'{name}.npz',dx=result.states_disp_x_m,vx=result.states_base_shear_x_kn,
                        dy=result.states_disp_y_m,vy=result.states_base_shear_y_kn,
                        drift_x=result.states_story_drift_x,drift_y=result.states_story_drift_y)
                    record={k:v for k,v in asdict(result).items() if not isinstance(v,np.ndarray)}
                    record.update(x_indices=[int(v) for v in x],dimensions_m=dims.tolist())
                    (folder/f'{name}.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
                return result
        return Runner()
