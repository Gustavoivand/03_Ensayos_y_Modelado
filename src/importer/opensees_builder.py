"""Constructor paramétrico del modelo estructural 3D en OpenSeesPy.

A partir de un `E2KModel`, un `SectionCatalog` y un vector de entrada `x` en R^n:
1. Construye los nodos 3D, restricciones de apoyo en la base y diafragmas rígidos.
2. Genera leyes constitutivas no lineales (`Concrete01` para recubrimiento y
   núcleo confinado por Mander, y `Steel02` para acero longitudinal).
3. Ensambla secciones de fibras 3D (`FiberSection` con rigidez torsional `-GJ`).
4. Crea transformaciones geométricas (`PDelta` o `Linear`) con orientación exacta
   de ejes locales y elementos inelásticos (`dispBeamColumn` / `forceBeamColumn`).
5. Calcula y asigna masas sísmicas nodales en OpenSeesPy dependientes de `x`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Sequence, Tuple
import numpy as np
import openseespy.opensees as ops

from .e2k_parser import E2KModel, GRAVITY_M_S2, MaterialDef, SectionDef
from .section_catalog import SectionCatalog


@dataclass
class BuiltModelInfo:
    frame_sections: Dict[int, str]
    nodal_masses_kg: Dict[int, float]
    story_masses_kg: Dict[str, float]
    story_master_nodes: Dict[str, int]
    roof_control_node: int
    base_node_tags: List[int]
    element_gravity_wx_wy_wz: Dict[int, Tuple[float, float, float]]
    nodal_gravity_fz_n: Dict[int, float]


class OpenSeesModelBuilder:
    """Construye en memoria el dominio de OpenSeesPy para cualquier diseño x in R^n."""

    def __init__(
        self,
        model: E2KModel,
        catalog: SectionCatalog,
        pdelta: bool = True,
        elem_formulation: str = "dispBeamColumn",
        n_integration_pts: int = 5,
        fiber_mesh_scale: int = 1,
    ) -> None:
        self.model = model
        self.catalog = catalog
        self.pdelta = pdelta
        self.elem_formulation = elem_formulation
        self.n_int_pts = n_integration_pts
        if int(fiber_mesh_scale) != fiber_mesh_scale or fiber_mesh_scale < 1:
            raise ValueError("fiber_mesh_scale debe ser entero >= 1.")
        self.fiber_mesh_scale = int(fiber_mesh_scale)

    @staticmethod
    def _rectangular_torsion_j(b: float, h: float) -> float:
        a = max(b, h)
        c = min(b, h)
        return a * (c ** 3) * (1.0 / 3.0 - 0.21 * (c / a) * (1.0 - (c ** 4) / (12.0 * (a ** 4))))

    def build(self, x: Sequence[float] | np.ndarray) -> BuiltModelInfo:
        frame_sections = self.catalog.decode_frame_sections(x)

        ops.wipe()
        ops.model("basic", "-ndm", 3, "-ndf", 6)

        # 1. Crear nodos estructurales y restricciones de base
        base_node_tags: List[int] = []
        for tag, nd in self.model.nodes.items():
            ops.node(tag, nd.x_m, nd.y_m, nd.z_m)
            if any(r == 1 for r in nd.restraints):
                ops.fix(tag, *nd.restraints)
                if nd.restraints[0] == 1 or nd.restraints[1] == 1:
                    base_node_tags.append(tag)

        # 2. Calcular masas sísmicas y cargas gravitacionales inducidas por x
        nodal_masses_kg: Dict[int, float] = {
            tag: nd.extra_mass_kg for tag, nd in self.model.nodes.items()
        }
        nodal_gravity_fz_n: Dict[int, float] = {tag: 0.0 for tag in self.model.nodes}
        for tag, nd in self.model.nodes.items():
            for lc, fz in nd.point_loads_fz_n.items():
                mult = self.model.mass_source_load_mults.get(lc, 1.0 if lc.upper() == "DEAD" else 0.25)
                nodal_gravity_fz_n[tag] += fz * mult
                if fz < 0.0 and lc in self.model.mass_source_load_mults:
                    nodal_masses_kg[tag] += abs(fz) * self.model.mass_source_load_mults[lc] / GRAVITY_M_S2

        elem_grav_loads: Dict[int, Tuple[float, float, float]] = {}

        # Multiplicador de peso propio en carga muerta
        sw_mult = sum(self.model.load_patterns_selfwt.values())
        if sw_mult <= 0.0:
            sw_mult = 1.0

        for etag, fr in self.model.frames.items():
            sec_name = frame_sections[etag]
            sec = self.model.sections[sec_name]
            mat = self.model.materials[sec.material_name]

            # Masa propia del elemento según sección asignada en x
            m_elem_self = (
                mat.rho_kg_m3 * sec.area_m2 * fr.length_m
                if self.model.include_element_mass
                else 0.0
            )
            w_self_n_m = mat.weight_n_m3 * sec.area_m2 * sw_mult

            # Cargas distribuidas adicionales (losa, acabados, viva sísmica)
            w_super_grav_n_m = 0.0
            m_elem_loads = 0.0
            for lc, w_val in fr.distributed_grav_loads_n_m.items():
                ms_factor = self.model.mass_source_load_mults.get(
                    lc, 1.0 if lc.upper() == "DEAD" else 0.25
                )
                w_super_grav_n_m += w_val * ms_factor
                if lc in self.model.mass_source_load_mults:
                    m_elem_loads += (w_val * ms_factor * fr.length_m) / GRAVITY_M_S2

            m_total_elem = m_elem_self + m_elem_loads
            nodal_masses_kg[fr.node_i_tag] += 0.5 * m_total_elem
            nodal_masses_kg[fr.node_j_tag] += 0.5 * m_total_elem

            total_w_grav_n_m = w_self_n_m + w_super_grav_n_m
            if fr.elem_type.upper() == "COLUMN":
                # En columnas verticales la carga axial va por fuerza nodal equivalente
                nodal_gravity_fz_n[fr.node_i_tag] -= 0.5 * total_w_grav_n_m * fr.length_m
                nodal_gravity_fz_n[fr.node_j_tag] -= 0.5 * total_w_grav_n_m * fr.length_m
                elem_grav_loads[etag] = (0.0, 0.0, 0.0)
            else:
                # En vigas horizontales local_y apunta hacia +Z global -> carga gravitacional es -wy
                elem_grav_loads[etag] = (-total_w_grav_n_m, 0.0, 0.0)

        # Asignar masas en OpenSeesPy únicamente en nodos libres sobre la base
        story_masses_kg: Dict[str, float] = {st.name: 0.0 for st in self.model.stories_bottom_up}
        for tag, nd in self.model.nodes.items():
            if any(r == 1 for r in nd.restraints[:2]):
                nodal_masses_kg[tag] = 0.0
                continue
            m_val = nodal_masses_kg[tag]
            if m_val > 0.0:
                rot_m = 1.0e-6 * m_val
                ops.mass(tag, m_val, m_val, 1.0e-6 * m_val, rot_m, rot_m, rot_m)
                story_masses_kg[nd.story_name] = story_masses_kg.get(nd.story_name, 0.0) + m_val

        # 3. Construir Diafragmas Rígidos por nivel (cuando están definidos en ETABS)
        story_master_nodes: Dict[str, int] = {}
        master_tag_counter = 10001

        for st in self.model.stories_bottom_up:
            if st.index_bottom_up == 0:
                continue  # Nivel BASE
            diaph_groups: Dict[str, List[int]] = {}
            for tag, nd in self.model.nodes.items():
                if nd.story_name == st.name and nd.diaphragm is not None:
                    d_def = self.model.diaphragms.get(nd.diaphragm)
                    if d_def is None or d_def.is_rigid:
                        if not any(r == 1 for r in nd.restraints[:2]):
                            diaph_groups.setdefault(nd.diaphragm, []).append(tag)

            for d_name, slave_tags in diaph_groups.items():
                if len(slave_tags) < 2:
                    continue
                # Calcular centro de masa del nivel para ubicar el nodo maestro del diafragma
                tot_m = sum(nodal_masses_kg[t] for t in slave_tags)
                if tot_m > 0.0:
                    x_cm = sum(self.model.nodes[t].x_m * nodal_masses_kg[t] for t in slave_tags) / tot_m
                    y_cm = sum(self.model.nodes[t].y_m * nodal_masses_kg[t] for t in slave_tags) / tot_m
                else:
                    x_cm = sum(self.model.nodes[t].x_m for t in slave_tags) / len(slave_tags)
                    y_cm = sum(self.model.nodes[t].y_m for t in slave_tags) / len(slave_tags)

                m_tag = master_tag_counter
                master_tag_counter += 1
                ops.node(m_tag, x_cm, y_cm, st.elev_m)
                # Para diafragma rígido perpendicular a Z (perpDirn=3), grados libres: UX, UY, RZ
                ops.fix(m_tag, 0, 0, 1, 1, 1, 0)
                ops.rigidDiaphragm(3, m_tag, *slave_tags)
                story_master_nodes[st.name] = m_tag

        # Determinar nodo de control en el techo
        roof_name = self.model.roof_story.name
        if roof_name in story_master_nodes:
            roof_control_node = story_master_nodes[roof_name]
        else:
            roof_nodes = [
                t for t, nd in self.model.nodes.items() if nd.story_name == roof_name
            ]
            roof_control_node = roof_nodes[0]

        # 4. Crear materiales constitutivos y secciones de fibras usadas en este diseño x
        used_sec_names = sorted(set(frame_sections.values()))
        sec_tag_map: Dict[str, int] = {}
        int_tag_map: Dict[str, int] = {}
        mat_tag_counter = 1

        # Materiales de acero de refuerzo con envolvente de deformación última MinMax
        steel_tag_map: Dict[str, int] = {}
        for m_name, mat in self.model.materials.items():
            if mat.mat_type.lower() in ("rebar", "steel") or mat.fy_pa > 1.0e8:
                raw_stag = mat_tag_counter
                mat_tag_counter += 1
                ops.uniaxialMaterial(
                    "Steel02",
                    raw_stag,
                    mat.fy_pa,
                    mat.E_pa,
                    0.012,
                    18.0,
                    0.925,
                    0.15,
                )
                stag = mat_tag_counter
                mat_tag_counter += 1
                ops.uniaxialMaterial("MinMax", stag, raw_stag, "-min", -0.030, "-max", 0.055)
                steel_tag_map[m_name] = stag

        if not steel_tag_map:
            raw_stag = mat_tag_counter
            mat_tag_counter += 1
            ops.uniaxialMaterial("Steel02", raw_stag, 420.0e6, 200.0e9, 0.012, 18.0, 0.925, 0.15)
            stag = mat_tag_counter
            mat_tag_counter += 1
            ops.uniaxialMaterial("MinMax", stag, raw_stag, "-min", -0.030, "-max", 0.055)
            steel_tag_map["DEFAULT_STEEL"] = stag

        default_steel_tag = next(iter(steel_tag_map.values()))

        for idx_s, s_name in enumerate(used_sec_names, start=1):
            sec = self.model.sections[s_name]
            c_mat = self.model.materials[sec.material_name]
            s_tag = steel_tag_map.get(sec.long_rebar_mat, default_steel_tag)

            # Concreto no confinado (recubrimiento): epsc0 calibrado SIEMPRE a -2*fc/E para reproducir E exacto
            # en Concrete01 (rigidez inicial = 2*fc/|epsc0|). Se prioriza E sobre STRAINATFC: el parser lee
            # `eps_c0` del .e2k pero el constructor NO lo usa, porque en Concrete01 ambos parámetros están
            # vinculados y no pueden preservarse simultáneamente.
            cov_tag = mat_tag_counter
            mat_tag_counter += 1
            fc = c_mat.fc_pa
            epsc0_cov = -2.0 * fc / max(c_mat.E_pa, 1.0e9)
            epsu_cov = -max(abs(c_mat.eps_cu or 0.0045), 1.6 * abs(epsc0_cov))
            ops.uniaxialMaterial("Concrete01", cov_tag, -fc, epsc0_cov, -0.05 * fc, epsu_cov)

            # Concreto confinado en el núcleo (Mander con ramas reales NUMCONFINEBARS3/2 del .e2k)
            core_b = max(0.08, sec.width_m - 2.0 * sec.cover_m)
            core_d = max(0.08, sec.depth_m - 2.0 * sec.cover_m)
            legs_3 = max(2, sec.num_confine_bars_3)
            legs_2 = max(2, sec.num_confine_bars_2)
            sp = max(0.04, sec.confine_spacing_m)
            rho_x_b = (legs_3 * sec.confine_bar_area_m2) / max(1.0e-6, core_d * sp)
            rho_y_d = (legs_2 * sec.confine_bar_area_m2) / max(1.0e-6, core_b * sp)
            rho_s = rho_x_b + rho_y_d
            fy_conf = self.model.materials.get(
                sec.confine_rebar_mat, MaterialDef(name="tmp", fy_pa=420.0e6)
            ).fy_pa
            fl_eff = 0.65 * 0.5 * rho_s * fy_conf
            k_mander = min(1.45, max(1.06, 1.0 + 3.2 * (fl_eff / max(fc, 1.0e6))))

            core_tag = mat_tag_counter
            mat_tag_counter += 1
            fc_core = k_mander * fc
            eps0_core = epsc0_cov * (1.0 + 5.0 * (k_mander - 1.0))
            eps_cu_core = -min(
                0.025,
                max(
                    abs(epsu_cov) * 1.6,
                    0.004 + 1.4 * rho_s * fy_conf * 0.09 / max(fc_core, 1.0e6),
                ),
            )
            ops.uniaxialMaterial(
                "Concrete01", core_tag, -fc_core, eps0_core, -0.20 * fc_core, eps_cu_core
            )

            # Construir FiberSection 3D con rigidez torsional GJ
            G_mod = c_mat.E_pa / (2.0 * (1.0 + c_mat.nu))
            J_tors = self._rectangular_torsion_j(sec.width_m, sec.depth_m)
            GJ = max(1.0e4, 0.25 * G_mod * J_tors)

            sec_tag = idx_s
            self._build_fiber_section(sec_tag, sec, core_tag, cov_tag, s_tag, GJ, self.fiber_mesh_scale)
            sec_tag_map[s_name] = sec_tag

            int_tag = idx_s
            ops.beamIntegration("Lobatto", int_tag, sec_tag, self.n_int_pts)
            int_tag_map[s_name] = int_tag

        # 5. Crear transformaciones geométricas y elementos frame 3D
        transf_cache: Dict[Tuple[str, float, float, float], int] = {}
        next_transf_tag = 1

        for etag, fr in self.model.frames.items():
            ni = self.model.nodes[fr.node_i_tag]
            nj = self.model.nodes[fr.node_j_tag]
            dx = (nj.x_m - ni.x_m) / fr.length_m
            dy = (nj.y_m - ni.y_m) / fr.length_m
            dz = (nj.z_m - ni.z_m) / fr.length_m

            if abs(dz) > 0.99:
                # Elemento vertical (columna): rotación de ejes locales ANG respecto a +X/+Y
                theta_rad = math.radians(fr.local_ang_deg)
                vx = round(-math.sin(theta_rad), 6)
                vy = round(math.cos(theta_rad), 6)
                vecxz = (0.0 if abs(vx) < 1e-9 else vx, 0.0 if abs(vy) < 1e-9 else vy, 0.0)
                t_type = "PDelta" if self.pdelta else "Linear"
            else:
                # Elemento horizontal/inclinado (viga): local_y = +Z global (arriba)
                horiz = math.hypot(dx, dy)
                if horiz > 1e-8:
                    vecxz = (round(dy / horiz, 6), round(-dx / horiz, 6), 0.0)
                else:
                    vecxz = (0.0, 1.0, 0.0)
                t_type = "Linear"

            t_key = (t_type, vecxz[0], vecxz[1], vecxz[2])
            if t_key not in transf_cache:
                ttag = next_transf_tag
                next_transf_tag += 1
                ops.geomTransf(t_type, ttag, vecxz[0], vecxz[1], vecxz[2])
                transf_cache[t_key] = ttag

            ttag = transf_cache[t_key]
            int_tag = int_tag_map[frame_sections[etag]]
            ops.element(
                self.elem_formulation,
                etag,
                fr.node_i_tag,
                fr.node_j_tag,
                ttag,
                int_tag,
            )

        return BuiltModelInfo(
            frame_sections=frame_sections,
            nodal_masses_kg=nodal_masses_kg,
            story_masses_kg=story_masses_kg,
            story_master_nodes=story_master_nodes,
            roof_control_node=roof_control_node,
            base_node_tags=sorted(base_node_tags),
            element_gravity_wx_wy_wz=elem_grav_loads,
            nodal_gravity_fz_n=nodal_gravity_fz_n,
        )

    @staticmethod
    def _build_fiber_section(
        sec_tag: int,
        sec: SectionDef,
        core_mat_tag: int,
        cover_mat_tag: int,
        steel_mat_tag: int,
        GJ: float,
        mesh_scale: int = 1,
    ) -> None:
        half_d = 0.5 * sec.depth_m
        half_b = 0.5 * sec.width_m
        cov = min(sec.cover_m, 0.25 * min(sec.depth_m, sec.width_m))
        y_core = half_d - cov
        z_core = half_b - cov

        ops.section("Fiber", sec_tag, "-GJ", GJ)

        # Núcleo confinado discretizado en 10 x 8 fibras
        ops.patch("rect", core_mat_tag, 10*mesh_scale, 8*mesh_scale, -y_core, -z_core, y_core, z_core)

        # Recubrimiento no confinado (superior, inferior, izquierdo y derecho)
        ops.patch("rect", cover_mat_tag, 2*mesh_scale, 8*mesh_scale, y_core, -half_b, half_d, half_b)
        ops.patch("rect", cover_mat_tag, 2*mesh_scale, 8*mesh_scale, -half_d, -half_b, -y_core, half_b)
        ops.patch("rect", cover_mat_tag, 10*mesh_scale, 2*mesh_scale, -y_core, -half_b, y_core, -z_core)
        ops.patch("rect", cover_mat_tag, 10*mesh_scale, 2*mesh_scale, -y_core, z_core, y_core, half_b)

        if sec.sec_role == "Beam":
            # Acero superior (+y_top) e inferior (-y_bot) respetando COVERTOP / COVERBOTTOM
            cov_t = min(
                sec.cover_top_m if sec.cover_top_m is not None else cov,
                0.35 * sec.depth_m,
            )
            cov_b = min(
                sec.cover_bot_m if sec.cover_bot_m is not None else cov,
                0.35 * sec.depth_m,
            )
            y_top = half_d - cov_t
            y_bot = -(half_d - cov_b)
            n_top = 3
            n_bot = 3
            if sec.top_area_m2 > 0.0:
                ops.layer(
                    "straight",
                    steel_mat_tag,
                    n_top,
                    sec.top_area_m2 / n_top,
                    y_top,
                    -z_core,
                    y_top,
                    z_core,
                )
            if sec.bot_area_m2 > 0.0:
                ops.layer(
                    "straight",
                    steel_mat_tag,
                    n_bot,
                    sec.bot_area_m2 / n_bot,
                    y_bot,
                    -z_core,
                    y_bot,
                    z_core,
                )
        else:
            # Columna: preservar el patrón por cara (PATTERN R-n_d-n_b y CORNERBARAREA)
            a_edge = sec.bar_area_m2
            a_corner = (
                sec.corner_bar_area_m2
                if sec.corner_bar_area_m2 is not None
                else a_edge
            )

            if sec.bars_along_d is not None and sec.bars_along_b is not None:
                n_d = max(2, int(sec.bars_along_d))
                n_b = max(2, int(sec.bars_along_b))
            else:
                n_total = max(4, int(sec.num_bars))
                if (n_total - 4) % 4 == 0 and abs(sec.depth_m - sec.width_m) <= 1.0e-6:
                    n_side_bars = (n_total + 4) // 4
                    n_d, n_b = n_side_bars, n_side_bars
                else:
                    rem_total = max(0, (n_total - 4) // 2)
                    share_d = sec.depth_m / max(1.0e-6, sec.depth_m + sec.width_m)
                    int_d = int(round(rem_total * share_d))
                    int_b = max(0, rem_total - int_d)
                    n_d = 2 + int_d
                    n_b = 2 + int_b
                    actual_bars = 4 + 2 * int_d + 2 * int_b
                    scale_a = n_total / max(4, actual_bars)
                    a_edge *= scale_a
                    a_corner *= scale_a

            # 4 barras de esquina exactas
            for sy in (-1.0, 1.0):
                for sz in (-1.0, 1.0):
                    ops.fiber(sy * y_core, sz * z_core, a_corner, steel_mat_tag)

            # Barras intermedias en caras superior (+y_core) e inferior (-y_core), a lo largo de B (z)
            n_int_b = max(0, n_b - 2)
            if n_int_b > 0:
                dz_step = (2.0 * z_core) / (n_b - 1)
                for m in range(1, n_int_b + 1):
                    zm = -z_core + m * dz_step
                    ops.fiber(y_core, zm, a_edge, steel_mat_tag)
                    ops.fiber(-y_core, zm, a_edge, steel_mat_tag)

            # Barras intermedias en caras laterales (-z_core y +z_core), a lo largo de D (y)
            n_int_d = max(0, n_d - 2)
            if n_int_d > 0:
                dy_step = (2.0 * y_core) / (n_d - 1)
                for k in range(1, n_int_d + 1):
                    yk = -y_core + k * dy_step
                    ops.fiber(yk, -z_core, a_edge, steel_mat_tag)
                    ops.fiber(yk, z_core, a_edge, steel_mat_tag)
