"""Generador de modelos semilla .e2k de pórticos 3D de 4x4 ejes (2, 3 y 4 pisos)
y selector de semillas pseudoaleatorias óptimas (criterio Maximin de cobertura).

Cumple estrictamente los límites mínimos reglamentarios (Norma E.060):
- Columnas variables (`VAR-C_...`): dimensión mínima 25 x 25 cm (0.25 x 0.25 m).
- Vigas variables (`VAR-V_...`): peralte mínimo 20 cm (0.20 m, con base >= 0.25 m).

Topología en planta (4 ejes en X x 4 ejes en Y = 3 vanos x 3 vanos):
- Ejes X (A, B, C, D): 0.00, 4.20, 8.40, 12.60 m (3 vanos de 4.20 m)
- Ejes Y (1, 2, 3, 4): 0.00, 3.80, 7.60, 11.40 m (3 vanos de 3.80 m)
- 16 columnas por piso divididas en:
    * 12 Columnas Perimetrales/Esquineras (variable en VAR_C por piso)
    *  4 Columnas Centrales (variable en VAR_C por piso)
- 24 vigas por piso divididas en:
    *  6 Vigas Exteriores Dirección X (variable en VAR_V por piso)
    *  6 Vigas Interiores Dirección X (variable en VAR_V por piso)
    * 12 Vigas Transversales Dirección Y (sección fija de arriostre `V-TRANSV-FIJA_25X35`)
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Dict, List, Tuple
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.importer.e2k_parser import parse_e2k_file
from src.importer.section_catalog import SectionCatalog


# Catálogo de 12 secciones de columnas variables (mínimo reglamentario: 25x25 cm)
VAR_C_SPECS = [
    # (nombre, mat, B_m, D_m, n_bars, bar_size, tie_size, tie_sp_m)
    ("VAR-C_25X25-V1", "CONC210", 0.25, 0.25, 4, "#5", "#3", 0.10),
    ("VAR-C_25X30-V1", "CONC210", 0.25, 0.30, 6, "#5", "#3", 0.10),
    ("VAR-C_30X30-V1", "CONC210", 0.30, 0.30, 8, "#5", "#4", 0.10),
    ("VAR-C_30X35-V1", "CONC210", 0.30, 0.35, 8, "#5", "#4", 0.10),
    ("VAR-C_30X40-V1", "CONC210", 0.30, 0.40, 8, "#6", "#4", 0.10),
    ("VAR-C_35X35-V1", "CONC210", 0.35, 0.35, 8, "#6", "#4", 0.10),
    ("VAR-C_35X45-V1", "CONC280", 0.35, 0.45, 10, "#6", "#4", 0.09),
    ("VAR-C_40X40-V1", "CONC280", 0.40, 0.40, 8, "#6", "#4", 0.09),
    ("VAR-C_40X45-V2", "CONC280", 0.40, 0.45, 12, "#6", "#4", 0.09),
    ("VAR-C_45X45-V1", "CONC280", 0.45, 0.45, 12, "#6", "#4", 0.08),
    ("VAR-C_45X50-V2", "CONC280", 0.45, 0.50, 10, "#8", "#4", 0.08),
    ("VAR-C_50X50-V2", "CONC280", 0.50, 0.50, 12, "#8", "#4", 0.08),
]

# Catálogo de 12 secciones de vigas variables (peralte mínimo reglamentario: 20 cm)
VAR_V_SPECS = [
    # (nombre, mat, B_m, D_m, As_top_m2, As_bot_m2)
    ("VAR-V_25X20-V1", "CONC210", 0.25, 0.20, 0.000398, 0.000258),
    ("VAR-V_25X25-V1", "CONC210", 0.25, 0.25, 0.000483, 0.000327),
    ("VAR-V_25X30-V1", "CONC210", 0.25, 0.30, 0.000568, 0.000398),
    ("VAR-V_25X35-V1", "CONC210", 0.25, 0.35, 0.000681, 0.000483),
    ("VAR-V_25X40-V1", "CONC210", 0.25, 0.40, 0.000796, 0.000568),
    ("VAR-V_25X40-V2", "CONC210", 0.25, 0.40, 0.000965, 0.000681),
    ("VAR-V_25X45-V1", "CONC210", 0.25, 0.45, 0.000852, 0.000597),
    ("VAR-V_25X50-V1", "CONC280", 0.25, 0.50, 0.001020, 0.000767),
    ("VAR-V_30X45-V1", "CONC280", 0.30, 0.45, 0.001136, 0.000796),
    ("VAR-V_30X50-V1", "CONC280", 0.30, 0.50, 0.001275, 0.000852),
    ("VAR-V_30X55-V2", "CONC280", 0.30, 0.55, 0.001530, 0.001020),
    ("VAR-V_30X60-V2", "CONC280", 0.30, 0.60, 0.001785, 0.001275),
]


# Semillas estructurales iniciales (predimensionamiento base coherente por nivel)
# Cada tupla por piso (de Piso 1 hacia arriba):
#   (sec_col_perim, sec_col_central, sec_viga_x_ext, sec_viga_x_int)
# Nota: Se eligen etiquetas iniciales distintas entre grupos/pisos para que tanto
# `grouping_mode="section"` como `grouping_mode="story_section"` identifiquen las
# 4 variables por nivel automáticamente.
INITIAL_SEEDS_BY_STORIES: Dict[int, List[Tuple[str, str, str, str]]] = {
    2: [
        ("VAR-C_35X35-V1", "VAR-C_40X40-V1", "VAR-V_25X40-V1", "VAR-V_25X45-V1"),  # Story 1
        ("VAR-C_30X30-V1", "VAR-C_30X35-V1", "VAR-V_25X30-V1", "VAR-V_25X35-V1"),  # Story 2
    ],
    3: [
        ("VAR-C_40X40-V1", "VAR-C_45X45-V1", "VAR-V_25X45-V1", "VAR-V_25X50-V1"),  # Story 1
        ("VAR-C_35X35-V1", "VAR-C_35X45-V1", "VAR-V_25X40-V1", "VAR-V_25X40-V2"),  # Story 2
        ("VAR-C_30X30-V1", "VAR-C_30X35-V1", "VAR-V_25X30-V1", "VAR-V_25X35-V1"),  # Story 3
    ],
    4: [
        ("VAR-C_40X45-V2", "VAR-C_45X50-V2", "VAR-V_30X45-V1", "VAR-V_30X50-V1"),  # Story 1
        ("VAR-C_40X40-V1", "VAR-C_45X45-V1", "VAR-V_25X45-V1", "VAR-V_25X50-V1"),  # Story 2
        ("VAR-C_35X35-V1", "VAR-C_35X45-V1", "VAR-V_25X40-V1", "VAR-V_25X40-V2"),  # Story 3
        ("VAR-C_30X30-V1", "VAR-C_30X35-V1", "VAR-V_25X30-V1", "VAR-V_25X35-V1"),  # Story 4
    ],
}


REBAR_AREAS_M2: Dict[str, float] = {
    "#3": 0.000071,
    "#4": 0.000129,
    "#5": 0.000199,
    "#6": 0.000284,
    "#8": 0.000510,
}

COLUMN_PATTERNS_BY_NBARS: Dict[int, Tuple[str, int, int]] = {
    4: ("R-2-2", 2, 2),
    6: ("R-3-2", 3, 2),
    8: ("R-3-3", 3, 3),
    10: ("R-4-3", 4, 3),
    12: ("R-4-4", 4, 4),
}


def build_4x4_e2k_text(n_stories: int) -> str:
    if n_stories not in INITIAL_SEEDS_BY_STORIES:
        raise ValueError(f"n_stories soportados: 2, 3, 4 (recibido {n_stories}).")

    model_title = f"portico_3d_4x4_{n_stories}pisos"
    x_coords = [0.0, 4.2, 8.4, 12.6]
    y_coords = [0.0, 3.8, 7.6, 11.4]

    lines: List[str] = []
    lines.append(f"$ File {model_title}.e2k saved 2026-10-31")
    lines.append(" ")
    lines.append("$ PROGRAM INFORMATION")
    lines.append('  PROGRAM  "ETABS"  VERSION "22.4.0"  ')
    lines.append("")
    lines.append("$ CONTROLS")
    lines.append('  UNITS  "TONF"  "M"  "C"  ')
    lines.append(f'  TITLE2  "{model_title}"  ')
    lines.append("  PREFERENCE  MERGETOL 0.00254")
    lines.append('  RLLF  METHOD "ASCE7-10"  USEDEFAULTMIN "YES"  ')
    lines.append("")

    # Stories from top down to BASE
    lines.append("$ STORIES - IN SEQUENCE FROM TOP")
    for s in range(n_stories, 0, -1):
        h = 3.4 if s == 1 else 3.1
        lines.append(f'  STORY "STORY{s}"  HEIGHT {h} ')
    lines.append('  STORY "BASE"  ELEV 0 ')
    lines.append("")

    # Grids for ETABS GUI visualization
    lines.append("$ GRIDS")
    lines.append('  GRIDSYSTEM "G1"  TYPE "CARTESIAN"  BUBBLESIZE 0.6 ')
    for idx_x, xv in enumerate(x_coords):
        lbl = chr(ord("A") + idx_x)
        lines.append(
            f'  GRID "G1"  LABEL "{lbl}"  DIR "X"  COORD {xv:g} VISIBLE "Yes"  BUBBLELOC "End"  '
        )
    for idx_y, yv in enumerate(y_coords):
        lbl = str(idx_y + 1)
        lines.append(
            f'  GRID "G1"  LABEL "{lbl}"  DIR "Y"  COORD {yv:g} VISIBLE "Yes"  BUBBLELOC "Start"  '
        )
    lines.append("")

    lines.append("$ DIAPHRAGM NAMES")
    for s in range(1, n_stories + 1):
        lines.append(f'  DIAPHRAGM "D{s}"    TYPE RIGID')
    lines.append("")

    lines.append("$ MATERIAL PROPERTIES")
    lines.append(
        '  MATERIAL  "CONC210"    TYPE "Concrete"    GRADE "f\'c 3000 psi"    WEIGHTPERVOLUME 2.4'
    )
    lines.append(
        '  MATERIAL  "CONC210"    SYMTYPE "Isotropic"  E 2173706.5  U 0.2  A 9.900000077323056E-06'
    )
    lines.append('  MATERIAL  "CONC210"    FC 2100')
    lines.append('  MATERIAL  "CONC210"  TIMEDEPCONCCODE "CEBFIP90"  ')
    lines.append(
        '  MATERIAL  "CONC210"  HYSTYPE "Concrete"  ENERGYDEGFACT 0 SSTYPE "Mander"  '
        "STRAINATFC 0.00192183 STRAINATULTIMATE 0.005 FINALSLOPE -0.1 IOTENSION 0.01 "
        "LSTENSION 0.02 CPTENSION 0.05 IOCOMPRESSION 0.003 LSCOMPRESSION 0.006 CPCOMPRESSION 0.015 "
    )
    lines.append(
        '  MATERIAL  "CONC280"    TYPE "Concrete"    GRADE "f\'c 4000 psi"    WEIGHTPERVOLUME 2.4'
    )
    lines.append(
        '  MATERIAL  "CONC280"    SYMTYPE "Isotropic"  E 2509980.1  U 0.2  A 9.900000077323056E-06'
    )
    lines.append('  MATERIAL  "CONC280"    FC 2800')
    lines.append('  MATERIAL  "CONC280"  TIMEDEPCONCCODE "CEBFIP90"  ')
    lines.append(
        '  MATERIAL  "CONC280"  HYSTYPE "Concrete"  ENERGYDEGFACT 0 SSTYPE "Mander"  '
        "STRAINATFC 0.00221914 STRAINATULTIMATE 0.005 FINALSLOPE -0.1 IOTENSION 0.01 "
        "LSTENSION 0.02 CPTENSION 0.05 IOCOMPRESSION 0.003 LSCOMPRESSION 0.006 CPCOMPRESSION 0.015 "
    )
    lines.append(
        '  MATERIAL  "A615Gr60"    TYPE "Rebar"    GRADE "Grade 60"    WEIGHTPERVOLUME 7.85'
    )
    lines.append(
        '  MATERIAL  "A615Gr60"    SYMTYPE "Uniaxial"  E 20000000  A 1.1699999868142184E-05'
    )
    lines.append('  MATERIAL  "A615Gr60"  FY 42000  FU 63000 FYE 46200  FUE 69300')
    lines.append(
        '  MATERIAL  "A615Gr60"  HYSTYPE "Kinematic"  SSTYPE "Simple"  '
        "STRAINATHARDENING 0.01 STRAINATULTIMATE 0.09 FINALSLOPE -0.1 IOTENSION 0.01 "
        "LSTENSION 0.02 CPTENSION 0.05 IOCOMPRESSION 0.005 LSCOMPRESSION 0.01 CPCOMPRESSION 0.02 "
    )
    lines.append("")

    lines.append("$ REBAR DEFINITIONS")
    lines.append('  REBARDEFINITION  "#2"  AREA  3.2258E-05 DIA  0.00635 ')
    lines.append('  REBARDEFINITION  "#3"  AREA  0.000071 DIA  0.009525 ')
    lines.append('  REBARDEFINITION  "#4"  AREA  0.000129 DIA  0.0127 ')
    lines.append('  REBARDEFINITION  "#5"  AREA  0.000199 DIA  0.015875 ')
    lines.append('  REBARDEFINITION  "#6"  AREA  0.000284 DIA  0.01905 ')
    lines.append('  REBARDEFINITION  "#7"  AREA  0.000387 DIA  0.022225 ')
    lines.append('  REBARDEFINITION  "#8"  AREA  0.000510 DIA  0.0254 ')
    lines.append('  REBARDEFINITION  "#9"  AREA  0.00064516 DIA  0.0286512 ')
    lines.append('  REBARDEFINITION  "#10"  AREA  0.0008193532 DIA  0.032258 ')
    lines.append('  REBARDEFINITION  "#11"  AREA  0.0010064496 DIA  0.035814 ')
    lines.append('  REBARDEFINITION  "#14"  AREA  0.00145161 DIA  0.0430022 ')
    lines.append('  REBARDEFINITION  "#18"  AREA  0.00258064 DIA  0.0573278 ')
    lines.append("")

    lines.append("$ FRAME SECTIONS")
    for s_name, mat, b_m, d_m, *_ in VAR_C_SPECS:
        lines.append(
            f'  FRAMESECTION  "{s_name}"  MATERIAL "{mat}"  SHAPE "Concrete Rectangular"  D {d_m:g} B {b_m:g} '
        )
    for s_name, mat, b_m, d_m, *_ in VAR_V_SPECS:
        lines.append(
            f'  FRAMESECTION  "{s_name}"  MATERIAL "{mat}"  SHAPE "Concrete Rectangular"  D {d_m:g} B {b_m:g} '
        )
    lines.append(
        '  FRAMESECTION  "V-TRANSV-FIJA_25X35"  MATERIAL "CONC210"  SHAPE "Concrete Rectangular"  D 0.35 B 0.25 '
    )
    lines.append("")

    lines.append("$ CONCRETE SECTIONS")
    for s_name, _, _, _, n_bars, bar_sz, tie_sz, tie_sp in VAR_C_SPECS:
        pat, n3, n2 = COLUMN_PATTERNS_BY_NBARS[n_bars]
        bar_area = REBAR_AREAS_M2[bar_sz]
        tie_area = REBAR_AREAS_M2[tie_sz]
        corner_clause = f"CORNERBARAREA {bar_area:.6f} " if pat != "R-2-2" else ""
        lines.append(
            f'  CONCRETESECTION  "{s_name}"  LONGBARMATERIAL "A615Gr60"  CONFINEBARMATERIAL "A615Gr60"  '
            f'TYPE "Column"  PATTERN "{pat}"  TRANSREINF "TIES"  DESIGNCHECK "CHECK"  COVER 0.04 '
            f"LONGBARAREA {bar_area:.6f} {corner_clause}CONFINEBARAREA {tie_area:.6f} CONFINEBARSPACING {tie_sp:g} "
            f"NUMCONFINEBARS3 {max(2, n3)} NUMCONFINEBARS2 {max(2, n2)} "
        )
    for s_name, _, _, _, as_top, as_bot in VAR_V_SPECS:
        lines.append(
            f'  CONCRETESECTION  "{s_name}"  LONGBARMATERIAL "A615Gr60"  CONFINEBARMATERIAL "A615Gr60"  '
            f'TYPE "Beam"  COVERTOP 0.04 COVERBOTTOM 0.04 '
            f"ATI {as_top:.6f} ABI {as_bot:.6f} ATJ {as_top:.6f} ABJ {as_bot:.6f} "
        )
    lines.append(
        '  CONCRETESECTION  "V-TRANSV-FIJA_25X35"  LONGBARMATERIAL "A615Gr60"  CONFINEBARMATERIAL "A615Gr60"  '
        'TYPE "Beam"  COVERTOP 0.04 COVERBOTTOM 0.04 ATI 0.000681 ABI 0.000483 ATJ 0.000681 ABJ 0.000483 '
    )
    lines.append("")

    # 16 puntos en planta (4 x 4 ejes)
    lines.append("$ POINT COORDINATES")
    pt_grid: Dict[Tuple[int, int], int] = {}
    pt_counter = 1
    for jy, yv in enumerate(y_coords):
        for ix, xv in enumerate(x_coords):
            pt_grid[(ix, jy)] = pt_counter
            lines.append(f'  POINT "{pt_counter}"  {xv:g} {yv:g} ')
            pt_counter += 1
    lines.append("")

    # Conectividades de líneas: 16 columnas + 12 vigas X + 12 vigas Y
    lines.append("$ LINE CONNECTIVITIES")
    central_col_ids: List[str] = []
    perim_col_ids: List[str] = []

    for jy in range(4):
        for ix in range(4):
            pid = pt_grid[(ix, jy)]
            cid = f"C{pid}"
            lines.append(f'  LINE  "{cid}"  COLUMN  "{pid}"  "{pid}"  1')
            if ix in (1, 2) and jy in (1, 2):
                central_col_ids.append(cid)
            else:
                perim_col_ids.append(cid)

    ext_bx_ids: List[str] = []
    int_bx_ids: List[str] = []
    bx_counter = 1
    for jy in range(4):
        for ix in range(3):
            p1 = pt_grid[(ix, jy)]
            p2 = pt_grid[(ix + 1, jy)]
            bid = f"BX{bx_counter}"
            bx_counter += 1
            lines.append(f'  LINE  "{bid}"  BEAM  "{p1}"  "{p2}"  0')
            if jy in (0, 3):
                ext_bx_ids.append(bid)
            else:
                int_bx_ids.append(bid)

    ext_by_ids: List[str] = []
    int_by_ids: List[str] = []
    by_counter = 1
    for ix in range(4):
        for jy in range(3):
            p1 = pt_grid[(ix, jy)]
            p2 = pt_grid[(ix, jy + 1)]
            bid = f"BY{by_counter}"
            by_counter += 1
            lines.append(f'  LINE  "{bid}"  BEAM  "{p1}"  "{p2}"  0')
            if ix in (0, 3):
                ext_by_ids.append(bid)
            else:
                int_by_ids.append(bid)
    lines.append("")

    # Asignaciones de apoyos en BASE y diafragmas rígidos por nivel
    lines.append("$ POINT ASSIGNS")
    for pid in range(1, 17):
        lines.append(
            f'  POINTASSIGN  "{pid}"  "BASE"  RESTRAINT "UX UY UZ RX RY RZ"  DIAPH "DISCONNECTED"  '
        )
    for s in range(1, n_stories + 1):
        for pid in range(1, 17):
            lines.append(f'  POINTASSIGN  "{pid}"  "STORY{s}"  DIAPH "D{s}"  ')
    lines.append("")

    # Asignación de secciones por nivel
    lines.append("$ LINE ASSIGNS")
    story_seeds = INITIAL_SEEDS_BY_STORIES[n_stories]
    for s in range(1, n_stories + 1):
        sec_cp, sec_cc, sec_vxe, sec_vxi = story_seeds[s - 1]
        for cid in perim_col_ids:
            lines.append(
                f'  LINEASSIGN  "{cid}"  "STORY{s}"  SECTION "{sec_cp}"  '
                'CARDINALPT 5  MINNUMSTA 3 AUTOMESH "YES"  MESHATINTERSECTIONS "YES"  '
            )
        for cid in central_col_ids:
            lines.append(
                f'  LINEASSIGN  "{cid}"  "STORY{s}"  SECTION "{sec_cc}"  '
                'CARDINALPT 5  MINNUMSTA 3 AUTOMESH "YES"  MESHATINTERSECTIONS "YES"  '
            )
        for bid in ext_bx_ids:
            lines.append(
                f'  LINEASSIGN  "{bid}"  "STORY{s}"  SECTION "{sec_vxe}"  '
                'CARDINALPT 8  MAXSTASPC 0.6096 AUTOMESH "YES"  MESHATINTERSECTIONS "YES"  '
            )
        for bid in int_bx_ids:
            lines.append(
                f'  LINEASSIGN  "{bid}"  "STORY{s}"  SECTION "{sec_vxi}"  '
                'CARDINALPT 8  MAXSTASPC 0.6096 AUTOMESH "YES"  MESHATINTERSECTIONS "YES"  '
            )
        for bid in ext_by_ids + int_by_ids:
            lines.append(
                f'  LINEASSIGN  "{bid}"  "STORY{s}"  SECTION "V-TRANSV-FIJA_25X35"  '
                'CARDINALPT 8  MAXSTASPC 0.6096 AUTOMESH "YES"  MESHATINTERSECTIONS "YES"  '
            )
    lines.append("")

    # Patrones de carga y cargas distribuidas en vigas ($ FRAME OBJECT LOADS)
    lines.append("$ LOAD PATTERNS")
    lines.append('  LOADPATTERN "DEAD"  TYPE  "Dead"  SELFWEIGHT  1')
    lines.append('  LOADPATTERN "LIVE"  TYPE  "Live"  SELFWEIGHT  0')
    lines.append("")
    lines.append("$ POINT OBJECT LOADS")
    lines.append("")
    lines.append("$ FRAME OBJECT LOADS")
    for s in range(1, n_stories + 1):
        is_roof = s == n_stories
        dead_int_x = 1.30 if is_roof else 1.75
        live_int_x = 0.35 if is_roof else 0.70
        dead_ext_x = 0.70 if is_roof else 1.05
        live_ext_x = 0.18 if is_roof else 0.35
        dead_y = 0.25 if is_roof else 0.45

        for bid in int_bx_ids:
            lines.append(
                f'  LINELOAD  "{bid}"  "STORY{s}"  TYPE "UNIFF"  DIR "GRAV"  LC "DEAD"  FVAL {dead_int_x:g}'
            )
            lines.append(
                f'  LINELOAD  "{bid}"  "STORY{s}"  TYPE "UNIFF"  DIR "GRAV"  LC "LIVE"  FVAL {live_int_x:g}'
            )
        for bid in ext_bx_ids:
            lines.append(
                f'  LINELOAD  "{bid}"  "STORY{s}"  TYPE "UNIFF"  DIR "GRAV"  LC "DEAD"  FVAL {dead_ext_x:g}'
            )
            lines.append(
                f'  LINELOAD  "{bid}"  "STORY{s}"  TYPE "UNIFF"  DIR "GRAV"  LC "LIVE"  FVAL {live_ext_x:g}'
            )
        for bid in ext_by_ids + int_by_ids:
            lines.append(
                f'  LINELOAD  "{bid}"  "STORY{s}"  TYPE "UNIFF"  DIR "GRAV"  LC "DEAD"  FVAL {dead_y:g}'
            )
    lines.append("")
    lines.append("$ SHELL OBJECT LOADS")
    lines.append("")
    lines.append("$ ANALYSIS OPTIONS")
    lines.append('  ACTIVEDOF "UX UY UZ RX RY RZ"  ')
    lines.append('  MODELHINGESINLINKS "Yes"  HINGEDAMPINGOPTION "KT"  ')
    lines.append('  PDELTA  METHOD "NONE"  ')
    lines.append(
        '  AUTOMESHOPTIONS  MESHTYPE  "GENERAL"  FLOORMESHMAXSIZE  1.2192 WALLMESHMAXSIZE  1.2192 '
    )
    lines.append("")
    lines.append("$ MASS SOURCE")
    lines.append(
        '  MASSSOURCE  "MsSrc1"    INCLUDEELEMENTS "No"    INCLUDEADDEDMASS "No"    '
        'INCLUDELOADS "Yes"    INCLUDEMOVE "No"    INCLUDELATERALMASS "Yes"    '
        'INCLUDEVERTICALMASS "No"    LUMPATSTORIES "Yes"    ISDEFAULT "Yes"  '
    )
    lines.append('  MASSSOURCELOAD  "MsSrc1"  "DEAD"  1 ')
    lines.append('  MASSSOURCELOAD  "MsSrc1"  "LIVE"  0.25 ')
    lines.append("")
    lines.append("$ LOAD CASES")
    lines.append('  LOADCASE "Modal"  TYPE  "Modal - Eigen"  INITCOND  "PRESET"  ')
    lines.append(
        '  LOADCASE "Modal"  MAXMODES  12 MINMODES  1 EIGENSHIFTFREQ  0 EIGENCUTOFF  0 EIGENTOL  1E-09 '
    )
    lines.append('  LOADCASE "DEAD"  TYPE  "Linear Static"  INITCOND  "PRESET"  ')
    lines.append('  LOADCASE "DEAD"  LOADPAT  "DEAD"  SF  1 ')
    lines.append('  LOADCASE "LIVE"  TYPE  "Linear Static"  INITCOND  "PRESET"  ')
    lines.append('  LOADCASE "LIVE"  LOADPAT  "LIVE"  SF  1 ')
    lines.append("")
    lines.append("$ CONCRETE DESIGN PREFERENCES")
    lines.append(
        '  CONCRETEPREFERENCE  CODE "ACI 318-19" THDESIGN "EVERYSTEP-ALL"    '
        'CONSIDERMINECCENTRICITY "YES"    DESIGNFORBCCR "YES"  '
    )
    lines.append("")
    lines.append("$ DIMENSION LINES")
    lines.append("  DIMLINE DEFAULTSYSTEM G1")
    lines.append("")
    lines.append("$ PROJECT INFORMATION")
    lines.append(f'  PROJECTINFO    MODELNAME "{model_title}"  ')
    lines.append("")
    lines.append("  END")
    lines.append("$ END OF MODEL FILE")
    lines.append("")
    return "\n".join(lines)


def find_optimal_space_filling_seeds(
    catalog: SectionCatalog,
    n_initial: int,
    top_k: int = 5,
    n_candidates: int = 2000,
) -> List[int]:
    """Busca semillas pseudoaleatorias que maximicen la dispersión inicial Maximin
    y la cobertura uniforme de los catálogos VAR en R^n."""
    low, high = catalog.bounds_int
    span = np.maximum(1.0, (high - low).astype(float))
    scored_seeds: List[Tuple[float, int]] = []

    for cand_seed in range(10001, 10001 + n_candidates):
        rng = np.random.default_rng(cand_seed)
        X = catalog.sample_random(n_initial, rng).astype(float)
        X_unit = (X - low) / span

        # Distancia mínima entre pares (criterio Maximin en hipercubo unidad)
        diffs = X_unit[:, None, :] - X_unit[None, :, :]
        dists = np.linalg.norm(diffs, axis=2)
        np.fill_diagonal(dists, np.inf)
        min_pair_dist = float(np.min(dists))

        # Cobertura marginal de extremos y centro (penalizar sesgo de media respecto a 0.5)
        mean_bias = float(np.mean(np.abs(np.mean(X_unit, axis=0) - 0.5)))
        std_spread = float(np.mean(np.std(X_unit, axis=0)))
        score = min_pair_dist + 0.5 * std_spread - 0.4 * mean_bias
        scored_seeds.append((score, cand_seed))

    scored_seeds.sort(key=lambda item: item[0], reverse=True)
    return [seed for _, seed in scored_seeds[:top_k]]


def generate_all() -> None:
    e2k_dir = ROOT_DIR / "data" / "e2k"
    cfg_dir = ROOT_DIR / "config"
    e2k_dir.mkdir(parents=True, exist_ok=True)
    cfg_dir.mkdir(parents=True, exist_ok=True)

    budgets_by_stories = {
        2: (12, 40),
        3: (14, 50),
        4: (16, 60),
    }

    for n_st in (2, 3, 4):
        e2k_name = f"portico_3d_4x4_{n_stories_label(n_st)}.e2k"
        e2k_path = e2k_dir / e2k_name
        with e2k_path.open("w", encoding="ascii", newline="\r\n") as fh:
            fh.write(build_4x4_e2k_text(n_st))

        model = parse_e2k_file(e2k_path)
        catalog = SectionCatalog(model, grouping_mode="section")
        n_init, max_b = budgets_by_stories[n_st]
        opt_seeds = find_optimal_space_filling_seeds(catalog, n_init, top_k=10)

        cfg = {
            "experiment_name": f"ensayo_4x4_{n_st}pisos",
            "e2k_path": f"data/e2k/{e2k_name}",
            "grouping_mode": "section",
            "pushover": {
                "direction": "BOTH",
                "amplifier_x": 0.15,
                "amplifier_y": 0.15,
                "demand_reference": "weight",
                "enforce_min_base_shear": True,
                "shear_capacity_metric": "v_y",
                "height_exponent_k": 0.0,
                "target_drift_ratio": 0.060,
                "num_steps_m": 80,
                "pdelta": True,
            },
            "budget": {
                "n_initial": n_init,
                "max_evaluations": max_b,
                "periodic_random_interval": 5,
            },
            "surrogate": {
                "train_fraction": 0.70,
                "n_estimators": 80,
                "max_depth": 12,
                "min_samples_split": 2,
                "min_samples_leaf": 1,
            },
            "nsga2_surrogate": {
                "pop_size": 80,
                "n_generations": 40,
                "crossover_prob": 0.90,
                "mutation_prob": 0.18,
            },
            "geometry": {
                "convexity_tol": 1e-3,
                "inverse_candidates_extra": 400,
            },
            "random_seed": opt_seeds[0],
            "recommended_optimal_seeds_10": opt_seeds,
        }

        cfg_path = cfg_dir / f"exp_4x4_{n_st}pisos.json"
        cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"[OK] {e2k_name}: pisos={n_st}, nodos={len(model.nodes)}, frames={len(model.frames)}, "
            f"dim R^n={catalog.dimension}, universo={catalog.universe_size:,}, "
            f"semilla_optima_1={opt_seeds[0]}"
        )


def n_stories_label(n_st: int) -> str:
    return f"{n_st}pisos"


if __name__ == "__main__":
    generate_all()
