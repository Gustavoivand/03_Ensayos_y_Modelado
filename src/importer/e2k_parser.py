"""Lector e intérprete de archivos de texto .e2k exportados desde CSI ETABS.

Normaliza todas las unidades de entrada al Sistema Internacional (N, m, kg, Pa)
y reconstruye la topología 3D (nodos por nivel, apoyos, diafragmas rígidos,
conectividad de vigas/columnas, cargas gravitacionales, fuente de masa y
catálogo completo de materiales y secciones de concreto armado).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import math
import shlex
from typing import Dict, List, Optional, Tuple

GRAVITY_M_S2 = 9.80665

FORCE_TO_NEWTON: Dict[str, float] = {
    "N": 1.0,
    "KN": 1000.0,
    "MN": 1.0e6,
    "KGF": GRAVITY_M_S2,
    "KG": GRAVITY_M_S2,
    "TONF": 1000.0 * GRAVITY_M_S2,
    "TON": 1000.0 * GRAVITY_M_S2,
    "TF": 1000.0 * GRAVITY_M_S2,
    "LB": 4.4482216152605,
    "LBF": 4.4482216152605,
    "KIP": 4448.2216152605,
}

LENGTH_TO_METER: Dict[str, float] = {
    "M": 1.0,
    "CM": 0.01,
    "MM": 0.001,
    "IN": 0.0254,
    "FT": 0.3048,
}

STANDARD_REBAR_M: Dict[str, Tuple[float, float]] = {
    "#3": (0.000071, 0.009525),
    "#4": (0.000129, 0.012700),
    "#5": (0.000199, 0.015875),
    "#6": (0.000284, 0.019050),
    "#7": (0.000387, 0.022225),
    "#8": (0.000510, 0.025400),
    "#9": (0.000645, 0.028650),
    "#10": (0.000819, 0.032260),
    "3/8\"": (0.000071, 0.009525),
    "1/2\"": (0.000129, 0.012700),
    "5/8\"": (0.000199, 0.015875),
    "3/4\"": (0.000284, 0.019050),
    "1\"": (0.000510, 0.025400),
    "8MM": (0.0000503, 0.008),
    "10MM": (0.0000785, 0.010),
    "12MM": (0.0001131, 0.012),
    "16MM": (0.0002011, 0.016),
    "20MM": (0.0003142, 0.020),
    "25MM": (0.0004909, 0.025),
}


@dataclass
class StoryDef:
    name: str
    height_m: float
    elev_m: float
    index_bottom_up: int = 0


@dataclass
class DiaphragmDef:
    name: str
    is_rigid: bool = True


@dataclass
class MaterialDef:
    name: str
    mat_type: str = "Concrete"
    E_pa: float = 2.15e10
    nu: float = 0.20
    rho_kg_m3: float = 2400.0
    weight_n_m3: float = 2400.0 * GRAVITY_M_S2
    fc_pa: float = 21.0e6
    fy_pa: float = 420.0e6
    fu_pa: float = 630.0e6
    eps_c0: Optional[float] = None
    eps_cu: Optional[float] = None


@dataclass
class SectionDef:
    name: str
    material_name: str
    shape: str = "Concrete Rectangular"
    depth_m: float = 0.40
    width_m: float = 0.30
    sec_role: str = "Column"  # "Column" o "Beam"
    long_rebar_mat: str = "A615Gr60"
    confine_rebar_mat: str = "A615Gr60"
    cover_m: float = 0.04
    cover_top_m: Optional[float] = None
    cover_bot_m: Optional[float] = None
    num_bars: int = 8
    bars_along_d: Optional[int] = None
    bars_along_b: Optional[int] = None
    rebar_size: str = "#6"
    bar_area_m2: float = 0.000284
    corner_bar_area_m2: Optional[float] = None
    bar_dia_m: float = 0.01905
    confine_bar_size: str = "#4"
    confine_bar_area_m2: float = 0.000129
    confine_bar_dia_m: float = 0.0127
    confine_spacing_m: float = 0.10
    num_confine_bars_3: int = 2
    num_confine_bars_2: int = 2
    top_area_m2: float = 0.0
    bot_area_m2: float = 0.0

    @property
    def area_m2(self) -> float:
        return self.depth_m * self.width_m


@dataclass
class Node3D:
    tag: int
    point_id: str
    story_name: str
    x_m: float
    y_m: float
    z_m: float
    restraints: Tuple[int, int, int, int, int, int] = (0, 0, 0, 0, 0, 0)
    diaphragm: Optional[str] = None
    extra_mass_kg: float = 0.0
    point_loads_fz_n: Dict[str, float] = field(default_factory=dict)


@dataclass
class FrameElement:
    tag: int
    line_id: str
    story_name: str
    elem_type: str  # "COLUMN" o "BEAM"
    node_i_tag: int
    node_j_tag: int
    initial_section: str
    length_m: float
    local_ang_deg: float = 0.0
    distributed_grav_loads_n_m: Dict[str, float] = field(default_factory=dict)


@dataclass
class E2KModel:
    source_path: str
    force_unit_raw: str
    length_unit_raw: str
    stories_bottom_up: List[StoryDef]
    stories_by_name: Dict[str, StoryDef]
    diaphragms: Dict[str, DiaphragmDef]
    materials: Dict[str, MaterialDef]
    rebar_defs: Dict[str, Tuple[float, float]]
    sections: Dict[str, SectionDef]
    nodes: Dict[int, Node3D]
    node_lookup: Dict[Tuple[str, str], int]
    frames: Dict[int, FrameElement]
    frame_lookup: Dict[Tuple[str, str], int]
    load_patterns_selfwt: Dict[str, float]
    mass_source_load_mults: Dict[str, float]
    include_element_mass: bool = True

    @property
    def roof_story(self) -> StoryDef:
        return self.stories_bottom_up[-1]

    @property
    def base_story(self) -> StoryDef:
        return self.stories_bottom_up[0]

    @property
    def total_height_m(self) -> float:
        return self.roof_story.elev_m - self.base_story.elev_m


class E2KParser:
    """Parser estructurado por bloques `$ ...` para archivos `.e2k` de ETABS."""

    def __init__(self) -> None:
        self.force_unit = "TONF"
        self.length_unit = "M"
        self.f_scale = FORCE_TO_NEWTON["TONF"]
        self.l_scale = LENGTH_TO_METER["M"]

    @staticmethod
    def _match_rebar_dia(
        area_m2: float, rebar_defs: Dict[str, Tuple[float, float]]
    ) -> float:
        for r_area, r_dia in rebar_defs.values():
            if abs(r_area - area_m2) <= 1.5e-6:
                return r_dia
        return math.sqrt(max(0.0, 4.0 * area_m2 / math.pi))

    @staticmethod
    def _kv_pairs(tokens: List[str], start_idx: int) -> Dict[str, str]:
        out: Dict[str, str] = {}
        i = start_idx
        n = len(tokens)
        while i < n:
            key = tokens[i].upper()
            if i + 1 < n:
                out[key] = tokens[i + 1]
                i += 2
            else:
                out[key] = ""
                i += 1
        return out

    def parse(self, file_path: str | Path) -> E2KModel:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"No se encontró el archivo .e2k: {path}")

        raw_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()

        # Bloques temporales antes de ensamblar la topología 3D
        raw_stories_top_down: List[Tuple[str, Dict[str, str]]] = []
        diaphragms: Dict[str, DiaphragmDef] = {}
        materials: Dict[str, MaterialDef] = {}
        rebar_defs: Dict[str, Tuple[float, float]] = dict(STANDARD_REBAR_M)
        sections: Dict[str, SectionDef] = {}
        plan_points: Dict[str, Tuple[float, float, Optional[float]]] = {}
        line_conns: Dict[str, Tuple[str, str, str, int]] = {}
        point_assigns: List[Tuple[str, str, Dict[str, str]]] = []
        line_assigns: List[Tuple[str, str, Dict[str, str]]] = []
        load_patterns_selfwt: Dict[str, float] = {}
        mass_source_mults: Dict[str, float] = {}
        include_elem_mass = True
        line_loads: List[Tuple[str, str, Dict[str, str]]] = []
        point_loads: List[Tuple[str, str, Dict[str, str]]] = []
        point_masses: List[Tuple[str, str, Dict[str, str]]] = []
        shell_props: Dict[str, Dict[str, str]] = {}
        floor_conns: Dict[str, List[str]] = {}
        area_assigns: List[Tuple[str, str, Dict[str, str]]] = []
        area_loads: List[Tuple[str, str, Dict[str, str]]] = []

        current_section = ""

        for raw in raw_lines:
            stripped = raw.strip()
            if not stripped:
                continue

            if stripped.startswith("$"):
                header = stripped[1:].strip().upper()
                # En ETABS .e2k, los encabezados de tabla inician en columna 0 (`$ ...`),
                # mientras que comentarios internos suelen ir indentados (`  $ ...`).
                known_headers = (
                    "PROGRAM INFORMATION",
                    "CONTROLS",
                    "STORIES",
                    "DIAPHRAGM",
                    "MATERIAL PROPERTIES",
                    "REBAR DEFINITIONS",
                    "FRAME SECTIONS",
                    "CONCRETE SECTIONS",
                    "SLAB PROPERTIES",
                    "DECK PROPERTIES",
                    "POINT COORDINATES",
                    "LINE CONNECTIVITIES",
                    "AREA CONNECTIVITIES",
                    "POINT ASSIGNS",
                    "LINE ASSIGNS",
                    "AREA ASSIGNS",
                    "LOAD PATTERNS",
                    "MASS SOURCE",
                    "LINE OBJECT LOADS",
                    "FRAME OBJECT LOADS",
                    "SHELL OBJECT LOADS",
                    "POINT OBJECT LOADS",
                    "POINT OBJECT MASSES",
                    "END OF MODEL FILE",
                )
                if any(header.startswith(h) for h in known_headers):
                    current_section = header
                elif not raw.startswith((" ", "\t")) and not header.startswith("FILE "):
                    # Otro bloque nativo de ETABS (ej. $ GRIDS, $ LOG): desactivar bloque previo
                    current_section = header
                continue

            tokens = shlex.split(stripped, comments=False)
            if not tokens:
                continue
            cmd = tokens[0].upper()

            if current_section.startswith("CONTROLS") and cmd == "UNITS":
                if len(tokens) >= 3:
                    self.force_unit = tokens[1].upper()
                    self.length_unit = tokens[2].upper()
                    self.f_scale = FORCE_TO_NEWTON.get(self.force_unit, 1.0)
                    self.l_scale = LENGTH_TO_METER.get(self.length_unit, 1.0)

            elif current_section.startswith("STORIES") and cmd == "STORY":
                story_name = tokens[1]
                kv = self._kv_pairs(tokens, 2)
                raw_stories_top_down.append((story_name, kv))

            elif current_section.startswith("DIAPHRAGM") and cmd == "DIAPHRAGM":
                d_name = tokens[1]
                kv = self._kv_pairs(tokens, 2)
                is_rigid = kv.get("TYPE", "RIGID").upper() == "RIGID"
                diaphragms[d_name] = DiaphragmDef(name=d_name, is_rigid=is_rigid)

            elif current_section.startswith("MATERIAL PROPERTIES") and cmd == "MATERIAL":
                m_name = tokens[1]
                kv = self._kv_pairs(tokens, 2)
                mat = materials.setdefault(m_name, MaterialDef(name=m_name))
                stress_scale = self.f_scale / (self.l_scale ** 2)
                wt_vol_scale = self.f_scale / (self.l_scale ** 3)
                mass_vol_scale = self.f_scale / (self.l_scale ** 4)

                if "TYPE" in kv:
                    mat.mat_type = kv["TYPE"]
                if "WEIGHTPERVOLUME" in kv:
                    mat.weight_n_m3 = float(kv["WEIGHTPERVOLUME"]) * wt_vol_scale
                    mat.rho_kg_m3 = mat.weight_n_m3 / GRAVITY_M_S2
                if "MASS" in kv:
                    m_val = float(kv["MASS"]) * mass_vol_scale
                    if m_val > 0:
                        mat.rho_kg_m3 = m_val
                if "E" in kv:
                    mat.E_pa = float(kv["E"]) * stress_scale
                if "U" in kv:
                    mat.nu = float(kv["U"])
                if "FC" in kv:
                    mat.fc_pa = abs(float(kv["FC"])) * stress_scale
                if "FY" in kv:
                    mat.fy_pa = abs(float(kv["FY"])) * stress_scale
                if "FU" in kv:
                    mat.fu_pa = abs(float(kv["FU"])) * stress_scale
                if "STRAINATFC" in kv:
                    val_ec0 = abs(float(kv["STRAINATFC"]))
                    if val_ec0 > 0.0:
                        mat.eps_c0 = val_ec0
                if "STRAINATULTIMATE" in kv:
                    val_ecu = abs(float(kv["STRAINATULTIMATE"]))
                    if val_ecu > 0.0:
                        mat.eps_cu = val_ecu

            elif current_section.startswith("REBAR DEFINITIONS") and cmd == "REBARDEFINITION":
                r_name = tokens[1].upper()
                kv = self._kv_pairs(tokens, 2)
                area_m2 = float(kv.get("AREA", "0.0002")) * (self.l_scale ** 2)
                dia_m = float(kv.get("DIA", "0.016")) * self.l_scale
                rebar_defs[r_name] = (area_m2, dia_m)
                rebar_defs[tokens[1]] = (area_m2, dia_m)

            elif current_section.startswith("FRAME SECTIONS") and cmd == "FRAMESECTION":
                s_name = tokens[1]
                kv = self._kv_pairs(tokens, 2)
                sec = sections.setdefault(
                    s_name,
                    SectionDef(
                        name=s_name,
                        material_name=kv.get("MATERIAL", "CONC210"),
                    ),
                )
                if "MATERIAL" in kv:
                    sec.material_name = kv["MATERIAL"]
                if "SHAPE" in kv:
                    sec.shape = kv["SHAPE"]
                if "D" in kv:
                    sec.depth_m = float(kv["D"]) * self.l_scale
                if "B" in kv:
                    sec.width_m = float(kv["B"]) * self.l_scale
                # Inferencia preliminar del rol por nombre si no aparece CONCRETESECTION
                up_name = s_name.upper()
                if "VIGA" in up_name or "BEAM" in up_name or "VAR-V" in up_name or "VAR_V" in up_name:
                    sec.sec_role = "Beam"
                else:
                    sec.sec_role = "Column"

            elif current_section.startswith("CONCRETE SECTIONS") and cmd == "CONCRETESECTION":
                s_name = tokens[1]
                kv = self._kv_pairs(tokens, 2)
                if s_name not in sections:
                    continue
                sec = sections[s_name]
                if "LONGBARMATERIAL" in kv or "LONGREBARMATERIAL" in kv:
                    sec.long_rebar_mat = kv.get(
                        "LONGBARMATERIAL", kv.get("LONGREBARMATERIAL", sec.long_rebar_mat)
                    )
                if "CONFINEBARMATERIAL" in kv:
                    sec.confine_rebar_mat = kv["CONFINEBARMATERIAL"]
                if "TYPE" in kv:
                    sec.sec_role = "Beam" if kv["TYPE"].upper().startswith("BEAM") else "Column"
                if "COVER" in kv:
                    sec.cover_m = float(kv["COVER"]) * self.l_scale
                if "COVERTOP" in kv:
                    ct = float(kv["COVERTOP"]) * self.l_scale
                    cb = float(
                        kv.get("COVERBOTTOM", kv.get("COVERBOT", kv["COVERTOP"]))
                    ) * self.l_scale
                    sec.cover_top_m = ct
                    sec.cover_bot_m = cb
                    sec.cover_m = 0.5 * (ct + cb)

                if "NUMBERBARS" in kv:
                    sec.num_bars = max(4, int(float(kv["NUMBERBARS"])))
                elif "PATTERN" in kv:
                    pat_parts = kv["PATTERN"].upper().strip().split("-")
                    if len(pat_parts) == 3 and pat_parts[0] == "R":
                        try:
                            n_d = max(2, int(pat_parts[1]))
                            n_b = max(2, int(pat_parts[2]))
                            sec.bars_along_d = n_d
                            sec.bars_along_b = n_b
                            sec.num_bars = max(4, 2 * n_d + 2 * max(0, n_b - 2))
                        except ValueError:
                            pass

                area_scale = self.l_scale ** 2
                if "LONGBARAREA" in kv:
                    l_area_m2 = float(kv["LONGBARAREA"]) * area_scale
                    sec.bar_area_m2 = l_area_m2
                    sec.bar_dia_m = self._match_rebar_dia(l_area_m2, rebar_defs)
                else:
                    bar_key = kv.get(
                        "REBARSIZE", kv.get("CORNERBAR", kv.get("LONGBARSIZE", sec.rebar_size))
                    )
                    sec.rebar_size = bar_key
                    if bar_key in rebar_defs:
                        sec.bar_area_m2, sec.bar_dia_m = rebar_defs[bar_key]
                    elif bar_key.upper() in rebar_defs:
                        sec.bar_area_m2, sec.bar_dia_m = rebar_defs[bar_key.upper()]

                if "CORNERBARAREA" in kv:
                    sec.corner_bar_area_m2 = float(kv["CORNERBARAREA"]) * area_scale
                elif "CORNERBAR" in kv:
                    cb_key = kv["CORNERBAR"]
                    if cb_key in rebar_defs:
                        sec.corner_bar_area_m2 = rebar_defs[cb_key][0]
                    elif cb_key.upper() in rebar_defs:
                        sec.corner_bar_area_m2 = rebar_defs[cb_key.upper()][0]

                if "CONFINEBARAREA" in kv:
                    c_area_m2 = float(kv["CONFINEBARAREA"]) * area_scale
                    sec.confine_bar_area_m2 = c_area_m2
                    sec.confine_bar_dia_m = self._match_rebar_dia(c_area_m2, rebar_defs)
                else:
                    conf_key = kv.get("CONFINEBARSIZE", sec.confine_bar_size)
                    sec.confine_bar_size = conf_key
                    if conf_key in rebar_defs:
                        sec.confine_bar_area_m2, sec.confine_bar_dia_m = rebar_defs[conf_key]
                    elif conf_key.upper() in rebar_defs:
                        sec.confine_bar_area_m2, sec.confine_bar_dia_m = rebar_defs[conf_key.upper()]

                if "CONFINEBARSPACING" in kv or "CONFINESPACING" in kv:
                    sp_raw = kv.get("CONFINEBARSPACING", kv.get("CONFINESPACING", "0.10"))
                    sec.confine_spacing_m = float(sp_raw) * self.l_scale
                if "NUMCONFINEBARS3" in kv:
                    sec.num_confine_bars_3 = max(2, int(float(kv["NUMCONFINEBARS3"])))
                if "NUMCONFINEBARS2" in kv:
                    sec.num_confine_bars_2 = max(2, int(float(kv["NUMCONFINEBARS2"])))

                if "ATI" in kv or "ATJ" in kv:
                    ati = float(kv.get("ATI", kv.get("ATJ", "0.0"))) * area_scale
                    atj = float(kv.get("ATJ", kv.get("ATI", "0.0"))) * area_scale
                    sec.top_area_m2 = 0.5 * (ati + atj)
                if "ABI" in kv or "ABJ" in kv:
                    abi = float(kv.get("ABI", kv.get("ABJ", "0.0"))) * area_scale
                    abj = float(kv.get("ABJ", kv.get("ABI", "0.0"))) * area_scale
                    sec.bot_area_m2 = 0.5 * (abi + abj)

            elif (
                current_section.startswith("SLAB PROPERTIES")
                or current_section.startswith("DECK PROPERTIES")
            ) and cmd == "SHELLPROP":
                sp_name = tokens[1]
                kv = self._kv_pairs(tokens, 2)
                shell_props.setdefault(sp_name, {}).update(kv)

            elif current_section.startswith("POINT COORDINATES") and cmd == "POINT":
                pt_id = tokens[1]
                x_m = float(tokens[2]) * self.l_scale
                y_m = float(tokens[3]) * self.l_scale
                z_m = float(tokens[4]) * self.l_scale if len(tokens) >= 5 else None
                plan_points[pt_id] = (x_m, y_m, z_m)

            elif current_section.startswith("LINE CONNECTIVITIES") and cmd == "LINE":
                line_id = tokens[1]
                l_type = tokens[2].upper()
                pt_i = tokens[3]
                pt_j = tokens[4]
                story_span = int(float(tokens[5])) if len(tokens) >= 6 else (1 if l_type == "COLUMN" else 0)
                line_conns[line_id] = (l_type, pt_i, pt_j, story_span)

            elif current_section.startswith("AREA CONNECTIVITIES") and cmd == "AREA":
                if len(tokens) >= 5 and tokens[2].upper() == "FLOOR":
                    area_id = tokens[1]
                    n_pts = int(float(tokens[3]))
                    if len(tokens) >= 4 + n_pts:
                        floor_conns[area_id] = tokens[4 : 4 + n_pts]

            elif current_section.startswith("POINT ASSIGNS") and cmd == "POINTASSIGN":
                pt_id = tokens[1]
                st_name = tokens[2]
                kv = self._kv_pairs(tokens, 3)
                point_assigns.append((pt_id, st_name, kv))

            elif current_section.startswith("LINE ASSIGNS") and cmd == "LINEASSIGN":
                line_id = tokens[1]
                st_name = tokens[2]
                kv = self._kv_pairs(tokens, 3)
                line_assigns.append((line_id, st_name, kv))

            elif current_section.startswith("AREA ASSIGNS") and cmd == "AREAASSIGN":
                area_id = tokens[1]
                st_name = tokens[2]
                kv = self._kv_pairs(tokens, 3)
                area_assigns.append((area_id, st_name, kv))

            elif current_section.startswith("LOAD PATTERNS") and cmd == "LOADPATTERN":
                lp_name = tokens[1]
                kv = self._kv_pairs(tokens, 2)
                sw_raw = kv.get("SELFWEIGHT", kv.get("SELFWTMULT", "0.0"))
                load_patterns_selfwt[lp_name] = float(sw_raw)

            elif current_section.startswith("MASS SOURCE"):
                if cmd == "MASSSOURCE":
                    kv = self._kv_pairs(tokens, 2)
                    include_elem_mass = kv.get("INCLUDEELEMENTS", "YES").upper() == "YES"
                elif cmd == "MASSSOURCELOAD" and len(tokens) >= 4:
                    mass_source_mults[tokens[2]] = float(tokens[3])
                elif cmd == "MSLOAD" and len(tokens) >= 3:
                    mass_source_mults[tokens[1]] = float(tokens[2])

            elif (
                current_section.startswith("LINE OBJECT LOADS")
                or current_section.startswith("FRAME OBJECT LOADS")
            ) and cmd == "LINELOAD":
                line_id = tokens[1]
                st_name = tokens[2]
                kv = self._kv_pairs(tokens, 3)
                line_loads.append((line_id, st_name, kv))

            elif current_section.startswith("SHELL OBJECT LOADS") and cmd == "AREALOAD":
                area_id = tokens[1]
                st_name = tokens[2]
                kv = self._kv_pairs(tokens, 3)
                area_loads.append((area_id, st_name, kv))

            elif current_section.startswith("POINT OBJECT LOADS") and cmd == "POINTLOAD":
                pt_id = tokens[1]
                st_name = tokens[2]
                kv = self._kv_pairs(tokens, 3)
                point_loads.append((pt_id, st_name, kv))

            elif current_section.startswith("POINT OBJECT MASSES") and cmd == "POINTMASS":
                pt_id = tokens[1]
                st_name = tokens[2]
                kv = self._kv_pairs(tokens, 3)
                point_masses.append((pt_id, st_name, kv))

        # Completar cuantías por defecto si una sección de viga no especificó áreas de acero
        for sec in sections.values():
            if sec.sec_role == "Beam":
                if sec.top_area_m2 <= 0.0:
                    sec.top_area_m2 = 0.0075 * sec.area_m2
                if sec.bot_area_m2 <= 0.0:
                    sec.bot_area_m2 = 0.0055 * sec.area_m2

        if not mass_source_mults:
            for lp_name, sw in load_patterns_selfwt.items():
                if sw > 0.0 or lp_name.upper() == "DEAD":
                    mass_source_mults[lp_name] = 1.0

        # En práctica E.030 en ETABS se suele definir INCLUDEELEMENTS "No" con
        # INCLUDELOADS "Yes" y "Dead"=1 (donde "Dead" ya tiene SELFWEIGHT=1) para
        # no duplicar peso propio en ETABS. En ese caso la masa propia de los
        # elementos sí forma parte de la masa sísmica.
        has_selfwt_in_mass_loads = any(
            sw > 0.0 and mass_source_mults.get(lp_name, 0.0) > 0.0
            for lp_name, sw in load_patterns_selfwt.items()
        )
        include_elem_mass = include_elem_mass or has_selfwt_in_mass_loads

        # Construir secuencia de pisos desde la base hacia el techo
        stories_bottom_up = self._build_stories(raw_stories_top_down)
        stories_by_name = {s.name: s for s in stories_bottom_up}

        # Construir nodos 3D necesarios
        nodes: Dict[int, Node3D] = {}
        node_lookup: Dict[Tuple[str, str], int] = {}
        next_node_tag = 1

        def ensure_node(pt_id: str, st_name: str) -> int:
            nonlocal next_node_tag
            key = (pt_id, st_name)
            if key in node_lookup:
                return node_lookup[key]
            if pt_id not in plan_points:
                raise KeyError(f"Punto '{pt_id}' no definido en $ POINT COORDINATES.")
            if st_name not in stories_by_name:
                raise KeyError(f"Nivel '{st_name}' no definido en $ STORIES.")
            x_m, y_m, z_override = plan_points[pt_id]
            z_m = z_override if z_override is not None else stories_by_name[st_name].elev_m
            tag = next_node_tag
            next_node_tag += 1
            nodes[tag] = Node3D(
                tag=tag,
                point_id=pt_id,
                story_name=st_name,
                x_m=x_m,
                y_m=y_m,
                z_m=z_m,
            )
            node_lookup[key] = tag
            return tag

        # Aplicar asignaciones de apoyos y diafragmas
        for pt_id, st_name, kv in point_assigns:
            tag = ensure_node(pt_id, st_name)
            nd = nodes[tag]
            if "RESTRAINT" in kv:
                r_str = kv["RESTRAINT"].upper().split()
                nd.restraints = (
                    1 if "UX" in r_str else 0,
                    1 if "UY" in r_str else 0,
                    1 if "UZ" in r_str else 0,
                    1 if "RX" in r_str else 0,
                    1 if "RY" in r_str else 0,
                    1 if "RZ" in r_str else 0,
                )
            if "DIAPH" in kv and kv["DIAPH"].upper() not in ("NONE", "DISCONNECTED", ""):
                d_name = kv["DIAPH"]
                nd.diaphragm = d_name
                diaphragms.setdefault(d_name, DiaphragmDef(name=d_name, is_rigid=True))

        # Construir elementos frame (columnas y vigas) por nivel
        frames: Dict[int, FrameElement] = {}
        frame_lookup: Dict[Tuple[str, str], int] = {}
        next_elem_tag = 1

        for line_id, st_name, kv in line_assigns:
            if line_id not in line_conns:
                continue
            l_type, pt_i, pt_j, story_span = line_conns[line_id]
            sec_name = kv.get("SECTION", "")
            if not sec_name:
                continue

            st_obj = stories_by_name[st_name]
            if story_span > 0:
                lower_idx = max(0, st_obj.index_bottom_up - story_span)
                st_i_name = stories_bottom_up[lower_idx].name
            else:
                st_i_name = st_name
            st_j_name = st_name

            ni_tag = ensure_node(pt_i, st_i_name)
            nj_tag = ensure_node(pt_j, st_j_name)
            ni = nodes[ni_tag]
            nj = nodes[nj_tag]

            length_m = math.sqrt(
                (nj.x_m - ni.x_m) ** 2
                + (nj.y_m - ni.y_m) ** 2
                + (nj.z_m - ni.z_m) ** 2
            )
            if length_m <= 1e-6:
                continue

            etag = next_elem_tag
            next_elem_tag += 1
            ang_deg = float(kv.get("ANG", "0.0")) if "ANG" in kv else 0.0
            frames[etag] = FrameElement(
                tag=etag,
                line_id=line_id,
                story_name=st_name,
                elem_type=l_type,
                node_i_tag=ni_tag,
                node_j_tag=nj_tag,
                initial_section=sec_name,
                length_m=length_m,
                local_ang_deg=ang_deg,
            )
            frame_lookup[(line_id, st_name)] = etag

        # Asignar cargas distribuidas en elementos
        dist_load_scale = self.f_scale / self.l_scale  # N / m
        for line_id, st_name, kv in line_loads:
            fkey = (line_id, st_name)
            if fkey not in frame_lookup:
                continue
            lc = kv.get("LC", "DEAD")
            fval = float(kv.get("FVAL", "0.0")) * dist_load_scale
            fr = frames[frame_lookup[fkey]]
            fr.distributed_grav_loads_n_m[lc] = fr.distributed_grav_loads_n_m.get(lc, 0.0) + abs(fval)

        # Distribuir cargas de losas de piso ($ AREA CONNECTIVITIES FLOOR + $ SHELL OBJECT LOADS)
        if floor_conns and area_assigns:
            pressure_scale = self.f_scale / (self.l_scale ** 2)  # N / m^2
            floor_sec_by_key: Dict[Tuple[str, str], str] = {}
            for area_id, st_name, kv in area_assigns:
                if area_id in floor_conns and st_name in stories_by_name:
                    floor_sec_by_key[(area_id, st_name)] = kv.get("SECTION", "")

            def _polygon_area_m2(pt_ids: List[str]) -> float:
                coords = [plan_points[p][:2] for p in pt_ids if p in plan_points]
                if len(coords) < 3:
                    return 0.0
                acc = 0.0
                for idx_c in range(len(coords)):
                    x1, y1 = coords[idx_c]
                    x2, y2 = coords[(idx_c + 1) % len(coords)]
                    acc += x1 * y2 - x2 * y1
                return 0.5 * abs(acc)

            # Peso propio equivalente de losa por área (N/m^2)
            for (area_id, st_name), sp_name in floor_sec_by_key.items():
                pts = [p for p in floor_conns[area_id] if p in plan_points]
                poly_a = _polygon_area_m2(pts)
                if poly_a <= 0.0 or not pts:
                    continue
                sp = shell_props.get(sp_name, {})
                w_slab_n_m2 = 0.0
                ptype = sp.get("PROPTYPE", "").upper()
                if ptype == "SLAB":
                    thick_m = float(sp.get("SLABTHICKNESS", "0.0")) * self.l_scale
                    m_obj = materials.get(sp.get("MATERIAL", ""))
                    wt_m3 = m_obj.weight_n_m3 if m_obj else 2400.0 * GRAVITY_M_S2
                    w_slab_n_m2 = thick_m * wt_m3
                elif ptype == "DECK":
                    ts_m = float(sp.get("DECKSLABDEPTH", "0.0")) * self.l_scale
                    tr_m = float(sp.get("DECKRIBDEPTH", "0.0")) * self.l_scale
                    m_obj = materials.get(sp.get("CONCMATERIAL", ""))
                    wt_m3 = m_obj.weight_n_m3 if m_obj else 2400.0 * GRAVITY_M_S2
                    deck_u = float(sp.get("DECKUNITWEIGHT", "0.0")) * pressure_scale
                    w_slab_n_m2 = (ts_m + 0.5 * tr_m) * wt_m3 + deck_u

                if w_slab_n_m2 > 0.0:
                    for lp_name, sw in load_patterns_selfwt.items():
                        if sw > 0.0:
                            fz_each = -(w_slab_n_m2 * sw * poly_a) / len(pts)
                            for pid in pts:
                                ntag = ensure_node(pid, st_name)
                                nodes[ntag].point_loads_fz_n[lp_name] = (
                                    nodes[ntag].point_loads_fz_n.get(lp_name, 0.0) + fz_each
                                )

            # Sobrecargas uniformes AREALOAD sobre losas de piso
            for area_id, st_name, kv in area_loads:
                if (area_id, st_name) not in floor_sec_by_key:
                    continue
                pts = [p for p in floor_conns[area_id] if p in plan_points]
                poly_a = _polygon_area_m2(pts)
                if poly_a <= 0.0 or not pts:
                    continue
                lc = kv.get("LC", "DEAD")
                q_n_m2 = abs(float(kv.get("FVAL", "0.0"))) * pressure_scale
                fz_each = -(q_n_m2 * poly_a) / len(pts)
                for pid in pts:
                    ntag = ensure_node(pid, st_name)
                    nodes[ntag].point_loads_fz_n[lc] = (
                        nodes[ntag].point_loads_fz_n.get(lc, 0.0) + fz_each
                    )

        # Cargas puntuales y masas adicionales
        mass_scale = self.f_scale / self.l_scale  # (F * s^2 / L) -> kg cuando F en N y L en m
        for pt_id, st_name, kv in point_loads:
            tag = ensure_node(pt_id, st_name)
            lc = kv.get("LC", "DEAD")
            fz = float(kv.get("FZ", "0.0")) * self.f_scale
            nodes[tag].point_loads_fz_n[lc] = nodes[tag].point_loads_fz_n.get(lc, 0.0) + fz

        for pt_id, st_name, kv in point_masses:
            tag = ensure_node(pt_id, st_name)
            mx = float(kv.get("MX", "0.0")) * mass_scale
            my = float(kv.get("MY", "0.0")) * mass_scale
            nodes[tag].extra_mass_kg += 0.5 * (mx + my) if (mx > 0 and my > 0) else max(mx, my)

        return E2KModel(
            source_path=str(path.resolve()),
            force_unit_raw=self.force_unit,
            length_unit_raw=self.length_unit,
            stories_bottom_up=stories_bottom_up,
            stories_by_name=stories_by_name,
            diaphragms=diaphragms,
            materials=materials,
            rebar_defs=rebar_defs,
            sections=sections,
            nodes=nodes,
            node_lookup=node_lookup,
            frames=frames,
            frame_lookup=frame_lookup,
            load_patterns_selfwt=load_patterns_selfwt,
            mass_source_load_mults=mass_source_mults,
            include_element_mass=include_elem_mass,
        )

    def _build_stories(
        self, raw_stories_top_down: List[Tuple[str, Dict[str, str]]]
    ) -> List[StoryDef]:
        if not raw_stories_top_down:
            return [
                StoryDef(name="BASE", height_m=0.0, elev_m=0.0, index_bottom_up=0),
                StoryDef(name="STORY1", height_m=3.5, elev_m=3.5, index_bottom_up=1),
            ]

        # ETABS lista desde el techo hasta BASE
        bottom_up_raw = list(reversed(raw_stories_top_down))
        stories: List[StoryDef] = []
        current_elev = 0.0

        for idx, (st_name, kv) in enumerate(bottom_up_raw):
            h_m = float(kv.get("HEIGHT", "0.0")) * self.l_scale
            if "ELEV" in kv:
                current_elev = float(kv["ELEV"]) * self.l_scale
            else:
                current_elev += h_m
            stories.append(
                StoryDef(
                    name=st_name,
                    height_m=h_m,
                    elev_m=current_elev,
                    index_bottom_up=idx,
                )
            )
        return stories


def parse_e2k_file(file_path: str | Path) -> E2KModel:
    """Función auxiliar directa para importar un archivo `.e2k`."""
    return E2KParser().parse(file_path)
