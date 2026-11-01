"""Modelos propios A–D desde geometrías cotejadas; refuerzo supuesto configurable."""
import math
from .e2k_parser import (E2KModel, StoryDef, DiaphragmDef, MaterialDef, SectionDef,
                         Node3D, FrameElement, GRAVITY_M_S2)


def build_orejon_model(building, vector, config):
    if len(vector) != 14 or any(not math.isfinite(v) or v <= 0 for v in vector):
        raise ValueError('Se requieren 14 dimensiones positivas finitas, en metros.')
    mats, steel, loads = config['materials'], config['reinforcement_assumptions'], config['loads']
    n_bars = steel['column_bars']
    if n_bars != 8:
        raise ValueError('Este perfil representa columnas con ocho barras perimetrales.')
    if not 0 < steel['column_gross_ratio'] < .1 or not 0 < steel['beam_top_gross_ratio'] < .1 or not 0 < steel['beam_bottom_gross_ratio'] < .1:
        raise ValueError('Revisar cuantías de acero supuestas.')
    g = GRAVITY_M_S2
    materials = {
        'CONC': MaterialDef('CONC', E_pa=mats['concrete_E_pa'],
                            fc_pa=mats['concrete_fc_kgf_cm2']*g*1e4,
                            rho_kg_m3=mats['concrete_density_kg_m3'],
                            weight_n_m3=mats['concrete_density_kg_m3']*g),
        'STEEL': MaterialDef('STEEL', mat_type='Rebar', E_pa=mats['steel_E_pa'],
                             fy_pa=mats['steel_fy_kgf_cm2']*g*1e4)
    }
    sections = {}
    for group in range(1,8):
        b, h = vector[2*(group-1):2*group]
        area = steel['column_gross_ratio']*b*h/n_bars
        cov = steel['cover_to_bar_centroid_m']
        if min(b,h) <= 2*cov:
            raise ValueError('Sección incompatible con el recubrimiento supuesto.')
        sections[f'GD{group}'] = SectionDef(f'GD{group}','CONC', width_m=b,depth_m=h,
            sec_role='Beam' if group<=4 else 'Column',long_rebar_mat='STEEL',confine_rebar_mat='STEEL',
            cover_m=cov,num_bars=n_bars,bars_along_d=3,bars_along_b=3,
            bar_area_m2=area,corner_bar_area_m2=area,bar_dia_m=math.sqrt(4*area/math.pi),
            top_area_m2=steel['beam_top_gross_ratio']*b*h,
            bot_area_m2=steel['beam_bottom_gross_ratio']*b*h,
            confine_bar_area_m2=steel['tie_area_m2'],confine_spacing_m=steel['tie_spacing_m'])
    stories = [StoryDef('BASE',0.,0.,0)]
    for i, h in enumerate(building['floor_heights_m'],1):
        stories.append(StoryDef(f'P{i}',h,stories[-1].elev_m+h,i))
    # Redondear sólo las claves topológicas, sin alterar dimensiones de las barras.
    def coord_key(p):
        return tuple(round(v,8) for v in p)
    coords = sorted({coord_key(e[end]) for e in building['members'] for end in ('i','j')},key=lambda p:(p[2],p[1],p[0]))
    coord_tag = {p:i for i,p in enumerate(coords,1)}
    nodes = {}
    for p, tag in coord_tag.items():
        story = min(stories,key=lambda st:abs(st.elev_m-p[2]))
        # Usar exactamente la elevación del maestro: OpenSees comprueba el plano
        # del diafragma con igualdad estricta y 7.2 != 2.4+2.4+2.4 en binario.
        nodes[tag] = Node3D(tag,str(tag),story.name,p[0],p[1],story.elev_m,
            restraints=(1,1,1,1,1,1) if story.name=='BASE' else (0,0,0,0,0,0),
            diaphragm=None if story.name=='BASE' else 'D')
    frames = {}
    y_beams = {}
    for tag, e in enumerate(building['members'],1):
        ni,nj = coord_tag[coord_key(e['i'])],coord_tag[coord_key(e['j'])]
        frames[tag] = FrameElement(tag,str(tag),f"P{e['floor']}",e['kind'].upper(),ni,nj,
                                    f"GD{e['group']}",e['length'])
        if e['kind']=='beam' and abs(e['i'][0]-e['j'][0])<1e-8:
            y_beams[(e['floor'],round(e['i'][0],8),round(min(e['i'][1],e['j'][1]),8))] = tag
    area_by_floor = {}
    xs,ys = building['x_m'],building['y_m']
    for level in range(1,5):
        z = stories[level].elev_m
        floor_area = 0.
        for xa, xb in zip(xs[:-1],xs[1:]):
            for ya,yb in zip(ys[:-1],ys[1:]):
                if not all(coord_key((xx,yy,z)) in coord_tag for xx in (xa,xb) for yy in (ya,yb)):
                    continue
                floor_area += (xb-xa)*(yb-ya)
                live = loads['live_roof_kgf_m2'] if level==4 else loads['live_floor_kgf_m2']
                for xx in (xa,xb):
                    beam = frames[y_beams[(level,round(xx,8),round(ya,8))]]
                    for case,q in [('SUPERDEAD',loads['permanent_kgf_m2']),('LIVE',live)]:
                        beam.distributed_grav_loads_n_m[case] = beam.distributed_grav_loads_n_m.get(case,0.) + .5*(xb-xa)*q*g
        area_by_floor[level] = floor_area
        if abs(floor_area-building['floor_area_m2'])>1e-8:
            raise ValueError('Las celdas tributarias no reproducen el área de planta.')
    return E2KModel('orejon_independent_reconstruction','N','M',stories,{s.name:s for s in stories},
        {'D':DiaphragmDef('D')},materials,{},sections,nodes,
        {(n.point_id,n.story_name):tag for tag,n in nodes.items()},frames,
        {(f.line_id,f.story_name):tag for tag,f in frames.items()},
        {'DEAD':1.},{'SUPERDEAD':1.,'LIVE':loads['live_fraction_for_mass_and_gravity']})
