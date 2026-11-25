"""Marcos RC realmente 2D (ndm=2/ndf=3), unidades N-m-kg-s.

Benchmark metodológico propio: no representa diseño de refuerzo normativo.
Patrón de implementación contrastado con RCFrameGravity/RCFramePushOver de OpenSeesPy.
"""
from types import SimpleNamespace
import time
import numpy as np
import openseespy.opensees as ops
from .orejon_problem import OrejonProblem
from ..importer.section_catalog import SectionCatalog, VariableGroup
from ..evaluator.capacity_curve import idealize_capacity_curve
from ..evaluator.pushover_runner import PushoverResult, PushoverRunner


class PlanarCatalog(SectionCatalog):
    def __init__(self, building):
        self.building=building
        self.options=[]
        self.variables=[]
        for floor in range(len(building['heights_m'])):
            for role,options in [('Column',building['column_sections_m']),('Beam',building['beam_sections_m'])]:
                names=[f'{b:.3f}x{h:.3f}' for b,h in options]
                i=len(self.options)
                self.options.append(np.asarray(options,dtype=float))
                self.variables.append(VariableGroup(i,f'P{floor+1}_{role}',role,[],names[0],names))
        self.var_c_names=self.variables[0].catalog_names
        self.var_v_names=self.variables[1].catalog_names

    def dimensions(self,x):
        return np.array([opt[i] for opt,i in zip(self.options,self.sanitize_vector(x))])


class PlanarMass:
    def __init__(self,catalog,profile):
        self.catalog=catalog
        self.profile=profile

    def nodal_masses(self,x):
        b=self.catalog.building
        spans=np.asarray(b['spans_m']); heights=b['heights_m']
        dims=self.catalog.dimensions(x)
        masses=np.zeros((len(heights)+1,len(spans)+1))
        rho=self.profile['density_kg_m3']
        for floor,height in enumerate(heights,1):
            area_col=np.prod(dims[2*(floor-1)])
            masses[floor-1,:]+=rho*area_col*height/2
            masses[floor,:]+=rho*area_col*height/2
            area_beam=np.prod(dims[2*(floor-1)+1])
            line_mass=b['tributary_width_m']*self.profile['floor_mass_kg_m2']+rho*area_beam
            for j,L in enumerate(spans):
                masses[floor,j:j+2]+=line_mass*L/2
        return masses

    def evaluate_fast_ton(self,x):
        # Masa total del marco y carga tributaria, incluidos elementos en apoyos.
        return float(self.nodal_masses(x).sum()/1000)

    def evaluate_batch_ton(self,X):
        return np.array([self.evaluate_fast_ton(x) for x in np.atleast_2d(X)])


class PlanarProblem(OrejonProblem):
    def __init__(self,key,building,config,journal_dir=None):
        self.key,self.building,self.config=key,building,config
        if not building['heights_m'] or not building['spans_m']:
            raise ValueError('Se requieren pisos y vanos.')
        if min(building['heights_m']+building['spans_m'])<=0:
            raise ValueError('Geometría no positiva.')
        self.catalog=PlanarCatalog(building)
        self.mass_evaluator=PlanarMass(self.catalog,config)
        self.initial_model=SimpleNamespace(name='planar2d_'+key)

    def make_runner(self,push_config):
        problem=self
        class Runner:
            def evaluate(self,x,eval_id=None):
                try:
                    return problem.evaluate(x,push_config)
                finally:
                    ops.wipe()
        return Runner()

    def evaluate(self,x,cfg):
        start=time.perf_counter()
        if cfg.direction!='X' or cfg.enforce_min_base_shear:
            raise ValueError('El benchmark 2D exige X, sin verificación normativa supuesta.')
        b,p=self.building,self.config
        hs=np.asarray(b['heights_m']); xs=np.r_[0.,np.cumsum(b['spans_m'])]
        zs=np.r_[0.,np.cumsum(hs)]; width=len(xs)
        tag=lambda f,j: 1+f*width+j
        masses=self.mass_evaluator.nodal_masses(x)
        dims=self.catalog.dimensions(x)
        ops.wipe(); ops.model('basic','-ndm',2,'-ndf',3)
        for f,z in enumerate(zs):
            for j,xx in enumerate(xs):
                ops.node(tag(f,j),float(xx),float(z))
                if f==0: ops.fix(tag(f,j),1,1,1)
                else: ops.mass(tag(f,j),float(masses[f,j]),float(masses[f,j]),0.)
        for f in range(1,len(zs)):
            for j in range(1,width): ops.equalDOF(tag(f,0),tag(f,j),1)
        fc=p['fc_pa']
        ops.uniaxialMaterial('Concrete01',1,-fc,-.002,-.05*fc,-.006)
        ops.uniaxialMaterial('Concrete01',2,-1.2*fc,-.004,-.2*fc,-.018)
        ops.uniaxialMaterial('Steel02',3,p['fy_pa'],200e9,.01,18.,.925,.15)
        ops.geomTransf('PDelta' if cfg.pdelta else 'Linear',1)
        mesh=cfg.fiber_mesh_scale
        for i,(bb,hh) in enumerate(dims,1):
            cover=p['cover_m']; y,z=hh/2,bb/2; yc,zc=y-cover,z-cover
            if min(yc,zc)<=0: raise ValueError('Recubrimiento incompatible.')
            ops.section('Fiber',i)
            ops.patch('rect',2,10*mesh,1,-yc,-zc,yc,zc)
            ops.patch('rect',1,2*mesh,1,-y,-z,-yc,z)
            ops.patch('rect',1,2*mesh,1,yc,-z,y,z)
            ops.patch('rect',1,10*mesh,1,-yc,-z,yc,-zc)
            ops.patch('rect',1,10*mesh,1,-yc,zc,yc,z)
            ratio=p['column_steel_ratio'] if i%2 else p['beam_steel_ratio']
            # Dos capas simétricas; área total de acero = ratio*b*h.
            area=ratio*bb*hh/6
            for yy in (-yc,yc): ops.layer('straight',3,3,area,yy,-zc,yy,zc)
            gradient = p.get('gradient_regularization')
            if gradient:
                points = gradient['integration_points']
                if points < 3 or points % 2 != 1:
                    raise ValueError('CompositeSimpson requiere un número impar de puntos >= 3.')
                locations = np.linspace(0., 1., points)
                weights = np.ones(points)
                weights[1:-1:2] = 4.
                weights[2:-1:2] = 2.
                weights /= 3 * (points - 1)
                ops.beamIntegration('UserDefined', i, points, *([i] * points),
                                    *locations.tolist(), *weights.tolist())
            else:
                ops.beamIntegration('Lobatto',i,i,cfg.n_integration_pts)

        def add_member(element_tag, node_i, node_j, section_tag, length, is_column):
            if not gradient:
                ops.element('forceBeamColumn', element_tag, node_i, node_j, 1, section_tag)
                return
            section_width, section_depth = dims[section_tag - 1]
            if is_column:
                bar_diameter = np.sqrt(4 * p['column_steel_ratio'] * section_width * section_depth / (6 * np.pi))
                fy_mpa = p['fy_pa'] / 1e6
                # Contraflexión a media altura como hipótesis explícita del benchmark.
                characteristic_length = max(.08 * length / 2 + .022 * fy_mpa * bar_diameter,
                                            .044 * fy_mpa * bar_diameter)
            else:
                # Estimación de Mattock para vigas, L y h en metros.
                characteristic_length = .05 * length + .5 * section_depth
            if points <= 1.5 * length / characteristic_length + 1:
                raise ValueError('Resolución insuficiente respecto a la longitud característica.')
            ops.element('gradientInelasticBeamColumn', element_tag, node_i, node_j, 1,
                        section_tag, float(characteristic_length), '-iter', 100, 1e-10, 1e-8)
        e=0
        for f in range(1,len(zs)):
            for j in range(width):
                e+=1; add_member(e,tag(f-1,j),tag(f,j),2*f-1,hs[f-1],True)
            for j in range(width-1):
                e+=1; add_member(e,tag(f,j),tag(f,j+1),2*f,b['spans_m'][j],False)
        ops.timeSeries('Linear',1); ops.pattern('Plain',1,1)
        for f in range(1,len(zs)):
            for j in range(width): ops.load(tag(f,j),0.,-float(masses[f,j]*9.80665),0.)
        ops.constraints('Transformation'); ops.numberer('RCM'); ops.system('BandGeneral')
        ops.test('NormDispIncr',1e-8,60); ops.algorithm('Newton')
        ops.integrator('LoadControl',.1); ops.analysis('Static')
        gravity_ok=ops.analyze(10)==0
        factor=float(ops.getTime())
        ops.reactions()
        reaction=sum(ops.nodeReaction(tag(0,j),2) for j in range(width))
        load=float(masses[1:].sum()*9.80665)
        gravity_ok=gravity_ok and abs(factor-1)<1e-8 and abs(reaction-load)<max(1e-4,load*1e-6)
        ops.loadConst('-time',0.)
        floor_tags=[tag(f,0) for f in range(1,len(zs))]
        offsets=np.array([ops.nodeDisp(t,1) for t in floor_tags])
        ops.timeSeries('Linear',2); ops.pattern('Plain',2,2)
        pattern={}
        weights=masses[1:]*zs[1:,None]
        for f in range(1,len(zs)):
            for j in range(width):
                force=float(weights[f-1,j]/weights.sum()*load)
                ops.load(tag(f,j),force,0.,0.); pattern[tag(f,j)]=force
        target=float(zs[-1]*cfg.target_drift_ratio)
        increment=target/cfg.num_steps_m
        disp=[0.]; shear=[0.]; stories=[np.zeros(len(hs))]
        drift_hit=False; dropped=False; aborted=not gravity_ok
        if gravity_ok:
            for _ in range(cfg.num_steps_m*8):
                if disp[-1]>=target-1e-10: break
                step=min(increment,target-disp[-1])
                code=-1
                for divisor in (1,2,4,8):
                    ops.integrator('DisplacementControl',floor_tags[-1],1,step/divisor)
                    for algorithm in ('Newton','NewtonLineSearch','ModifiedNewton'):
                        ops.algorithm(algorithm)
                        code=ops.analyze(1)
                        if code==0: break
                    if code==0: break
                if code: aborted=True; break
                ops.reactions()
                u=np.array([ops.nodeDisp(t,1) for t in floor_tags])-offsets
                v=-sum(ops.nodeReaction(tag(0,j),1) for j in range(width))/1000
                limit=cfg.story_drift_limit_x
                if limit is not None and np.max(np.abs(np.diff(np.r_[0.,u])/hs))>=limit:
                    frac=PushoverRunner._first_drift_crossing_fraction(stories[-1],u,hs,limit)
                    u=stories[-1]+frac*(u-stories[-1]); v=shear[-1]+frac*(v-shear[-1])
                    drift_hit=True
                disp.append(float(u[-1])); shear.append(float(v)); stories.append(u)
                dropped=len(shear)>4 and max(shear)>0 and v<=cfg.ultimate_drop_ratio*max(shear)
                if dropped or drift_hit: break
        d,v=np.array(disp),np.array(shear)
        bil=idealize_capacity_curve(d,v,ultimate_drop_ratio=cfg.ultimate_drop_ratio,idealization=cfg.capacity_idealization)
        if not aborted and not dropped and not drift_hit and disp[-1]<target-1e-8:
            aborted=True
        capped=not aborted and not dropped and not drift_hit
        valid=bool(gravity_ok and not aborted and bil.is_valid and (dropped or drift_hit or cfg.accept_capped_ductility))
        term=('gravity_non_convergence' if not gravity_ok else 'premature_numerical_failure' if aborted else
              f'strength_drop_{int(round(100*(1-cfg.ultimate_drop_ratio)))}pct' if dropped else 'story_drift_limit' if drift_hit else 'target_drift_cap')
        mu=bil.ductility_mu if valid else 0.
        theta=np.abs(np.diff(np.column_stack([np.zeros(len(stories)),np.array(stories)]),axis=1)/hs)
        profile=[float(np.interp(bil.delta_u_m,d,theta[:,i])) for i in range(len(hs))]
        mass=self.mass_evaluator.evaluate_fast_ton(x)
        result=PushoverResult(valid,('ok_' if valid else 'invalid_')+term,mass,mu,mass,-mu,d,v,pattern,bil,
            len(d)-1,cfg.num_steps_m,time.perf_counter()-start,termination_cause=term,
            limit_state_reached=bil.limit_state_reached,gravity_load_factor=factor,
            converged_numerically=bool(gravity_ok and not aborted),governing_direction='X',
            ductility_mu_x=mu,states_disp_x_m=d,states_base_shear_x_kn=v,
            story_drift_limit_x=cfg.story_drift_limit_x,story_drift_limit_reached=drift_hit,
            story_drift_profile=profile,max_story_drift_ratio=max(profile),max_story_drift_x=max(profile),
            states_story_drift_x=theta,has_censored_axis=capped,ductility_aggregation='minimum',
            direction_diagnostics={'X':dict(termination_cause=term,endpoint_censored=capped,
                gravity_equilibrium_rel_error=abs(reaction-load)/max(load,1.))})
        return result
