"""Ejecutor de la función compleja F: R^n -> R^m (Análisis Estático No Lineal Pushover).

Características principales:
1. Construye el modelo estructural en OpenSeesPy para el vector x in R^n.
2. Ejecuta el estado gravitacional inicial y fija las cargas permanentes.
3. Calcula el patrón de cargas laterales dependiente de x in R^n, normalizado por
   la masa sísmica del modelo y escalado por el amplificador normativo ingresado
   por el cliente, respetando los diafragmas rígidos establecidos en ETABS.
4. Graba los `recorders` nativos de OpenSeesPy en cada uno de los `m` estados
   para obtener el vector de salida en R^m (desplazamiento de control y reacciones
   basales) y deriva la curva de capacidad y la ductilidad global mu(x).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile
import time
from typing import Dict, Optional, Sequence
import numpy as np
import openseespy.opensees as ops

from ..importer.e2k_parser import E2KModel
from ..importer.section_catalog import SectionCatalog
from ..importer.opensees_builder import OpenSeesModelBuilder
from .capacity_curve import BilinearCapacityResult, idealize_capacity_curve


@dataclass
class PushoverConfig:
    direction: str = "X"
    normative_amplifier: float = 1.25
    height_exponent_k: float = 0.0  # 0.0 = normalizado puramente por masa (por defecto)
    target_drift_ratio: float = 0.065
    num_steps_m: int = 80
    pdelta: bool = True
    keep_recorder_files: bool = False
    recorder_output_dir: Optional[str] = None


@dataclass
class PushoverResult:
    is_valid: bool
    status: str
    mass_ton: float
    ductility_mu: float
    f1_mass_ton: float
    f2_neg_ductility: float
    states_disp_m: np.ndarray       # Vector en R^m (desplazamientos de techo grabados)
    states_base_shear_kn: np.ndarray  # Vector en R^m (cortante basal grabado)
    lateral_load_pattern_n: Dict[int, float]
    bilinear: BilinearCapacityResult
    converged_steps: int
    total_steps_m: int
    elapsed_sec: float


class PushoverRunner:
    """Evalúa F: R^n -> R^m mediante Pushover con recorders en OpenSeesPy."""

    def __init__(
        self,
        model: E2KModel,
        catalog: SectionCatalog,
        config: Optional[PushoverConfig] = None,
    ) -> None:
        self.model = model
        self.catalog = catalog
        self.config = config or PushoverConfig()
        self.builder = OpenSeesModelBuilder(
            model=model,
            catalog=catalog,
            pdelta=self.config.pdelta,
            elem_formulation="dispBeamColumn",
            n_integration_pts=5,
        )

    def evaluate(
        self,
        x: Sequence[float] | np.ndarray,
        eval_id: Optional[str] = None,
    ) -> PushoverResult:
        t0 = time.perf_counter()
        x_int = self.catalog.sanitize_vector(x)
        info = self.builder.build(x_int)

        # Masa sísmica leída directamente de OpenSeesPy
        total_mass_kg = sum(float(ops.nodeMass(t, 1)) for t in ops.getNodeTags())
        mass_ton = total_mass_kg / 1000.0

        # 1. Análisis Gravitacional Estático
        ops.timeSeries("Linear", 1)
        ops.pattern("Plain", 1, 1)

        for etag, (wy, wz, wx) in info.element_gravity_wx_wy_wz.items():
            if abs(wy) > 0.0 or abs(wz) > 0.0:
                ops.eleLoad("-ele", etag, "-type", "-beamUniform", wy, wz, wx)

        for ntag, fz in info.nodal_gravity_fz_n.items():
            if abs(fz) > 0.0:
                ops.load(ntag, 0.0, 0.0, fz, 0.0, 0.0, 0.0)

        ops.constraints("Transformation")
        ops.numberer("RCM")
        ops.system("BandGeneral")
        ops.test("NormDispIncr", 1.0e-6, 40)
        ops.algorithm("Newton")
        ops.integrator("LoadControl", 0.20)
        ops.analysis("Static")

        grav_ok = ops.analyze(5)
        if grav_ok != 0:
            ops.algorithm("ModifiedNewton")
            grav_ok = ops.analyze(5)

        if grav_ok != 0:
            ops.wipe()
            elapsed = time.perf_counter() - t0
            empty_vec = np.zeros(0, dtype=float)
            return PushoverResult(
                is_valid=False,
                status="gravity_non_convergence",
                mass_ton=mass_ton,
                ductility_mu=0.0,
                f1_mass_ton=mass_ton,
                f2_neg_ductility=0.0,
                states_disp_m=empty_vec,
                states_base_shear_kn=empty_vec,
                lateral_load_pattern_n={},
                bilinear=idealize_capacity_curve(empty_vec, empty_vec),
                converged_steps=0,
                total_steps_m=self.config.num_steps_m,
                elapsed_sec=elapsed,
            )

        ops.loadConst("-time", 0.0)
        push_dof = 1 if self.config.direction.upper() == "X" else 2
        disp_after_grav = float(ops.nodeDisp(info.roof_control_node, push_dof))

        # 2. Vector de cargas laterales dependiente de x in R^n:
        # Normalizado por masa sísmica * amplificador normativo ingresado por el cliente,
        # aplicado sobre los maestros de diafragmas rígidos (o nodos libres si no tienen diafragma).
        base_elev = self.model.base_story.elev_m
        k_exp = self.config.height_exponent_k
        amp = self.config.normative_amplifier

        raw_weights: Dict[int, float] = {}
        for st in self.model.stories_bottom_up:
            if st.index_bottom_up == 0:
                continue
            h_rel = max(0.01, st.elev_m - base_elev)
            h_factor = (h_rel ** k_exp) if k_exp > 0.0 else 1.0

            if st.name in info.story_master_nodes:
                m_story = info.story_masses_kg.get(st.name, 0.0)
                if m_story > 0.0:
                    m_tag = info.story_master_nodes[st.name]
                    raw_weights[m_tag] = raw_weights.get(m_tag, 0.0) + m_story * h_factor
                # Nodos libres en ese piso que NO pertenezcan al diafragma rígido
                for ntag, nd in self.model.nodes.items():
                    if nd.story_name == st.name and nd.diaphragm is None:
                        mn = info.nodal_masses_kg.get(ntag, 0.0)
                        if mn > 0.0:
                            raw_weights[ntag] = raw_weights.get(ntag, 0.0) + mn * h_factor
            else:
                for ntag, nd in self.model.nodes.items():
                    if nd.story_name == st.name:
                        mn = info.nodal_masses_kg.get(ntag, 0.0)
                        if mn > 0.0:
                            raw_weights[ntag] = raw_weights.get(ntag, 0.0) + mn * h_factor

        sum_weights = sum(raw_weights.values())
        lateral_pattern: Dict[int, float] = {}
        ops.timeSeries("Linear", 2)
        ops.pattern("Plain", 2, 2)

        for ntag, w_val in raw_weights.items():
            # Vector normalizado por masa fuera del amplificador normativo
            p_lat = amp * (w_val / max(sum_weights, 1.0e-12))
            lateral_pattern[ntag] = p_lat
            if push_dof == 1:
                ops.load(ntag, p_lat, 0.0, 0.0, 0.0, 0.0, 0.0)
            else:
                ops.load(ntag, 0.0, p_lat, 0.0, 0.0, 0.0, 0.0)

        # 3. Configurar Recorders de OpenSeesPy para grabar los m estados de salida
        temp_ctx = None
        if self.config.keep_recorder_files and self.config.recorder_output_dir:
            rec_dir = Path(self.config.recorder_output_dir)
            rec_dir.mkdir(parents=True, exist_ok=True)
            tag_suffix = eval_id or f"eval_{int(time.time() * 1000)}"
        else:
            temp_ctx = tempfile.TemporaryDirectory(prefix="ops_rec_")
            rec_dir = Path(temp_ctx.name)
            tag_suffix = "run"

        disp_rec_path = rec_dir / f"roof_disp_{tag_suffix}.txt"
        react_rec_path = rec_dir / f"base_react_{tag_suffix}.txt"

        ops.recorder(
            "Node",
            "-file",
            str(disp_rec_path),
            "-node",
            info.roof_control_node,
            "-dof",
            push_dof,
            "disp",
        )
        ops.recorder(
            "Node",
            "-file",
            str(react_rec_path),
            "-node",
            *info.base_node_tags,
            "-dof",
            push_dof,
            "reaction",
        )

        # 4. Ejecutar los m estados incrementales con Control de Desplazamiento
        m_steps = max(10, int(self.config.num_steps_m))
        target_disp = self.config.target_drift_ratio * self.model.total_height_m
        d_incr = target_disp / m_steps

        ops.wipeAnalysis()
        ops.constraints("Transformation")
        ops.numberer("RCM")
        ops.system("BandGeneral")
        ops.test("NormDispIncr", 1.0e-6, 40)
        ops.algorithm("Newton")
        ops.integrator("DisplacementControl", info.roof_control_node, push_dof, d_incr)
        ops.analysis("Static")

        converged_steps = 0
        for _ in range(m_steps):
            ok = ops.analyze(1)
            if ok != 0:
                ok = self._fallback_step(info.roof_control_node, push_dof, d_incr)
            if ok != 0:
                break
            ops.reactions()
            converged_steps += 1
            # Si el cortante basal ya cayó por debajo del 50% de su pico, detener sin desperdiciar pasos
            if converged_steps >= 10:
                curr_vb = -sum(
                    float(ops.nodeReaction(btag, push_dof)) for btag in info.base_node_tags
                )
                if curr_vb < 0.0:
                    break

        # Cerrar recorders para volcar buffers a disco y leer R^m
        ops.remove("recorders")
        ops.wipe()

        states_disp, states_vb_kn = self._read_recorders(
            disp_rec_path, react_rec_path, disp_after_grav
        )

        if temp_ctx is not None:
            temp_ctx.cleanup()

        bilinear = idealize_capacity_curve(states_disp, states_vb_kn)
        elapsed = time.perf_counter() - t0

        is_valid = bool(bilinear.is_valid and converged_steps >= max(8, m_steps // 5))
        mu_val = bilinear.ductility_mu if is_valid else 0.0

        return PushoverResult(
            is_valid=is_valid,
            status=bilinear.status if is_valid else f"incomplete_{bilinear.status}",
            mass_ton=mass_ton,
            ductility_mu=mu_val,
            f1_mass_ton=mass_ton,
            f2_neg_ductility=-mu_val if is_valid else 0.0,
            states_disp_m=states_disp,
            states_base_shear_kn=states_vb_kn,
            lateral_load_pattern_n=lateral_pattern,
            bilinear=bilinear,
            converged_steps=converged_steps,
            total_steps_m=m_steps,
            elapsed_sec=elapsed,
        )

    @staticmethod
    def _fallback_step(control_node: int, push_dof: int, d_incr: float) -> int:
        """Estrategia escalonada de convergencia numérica para estados altamente inelásticos."""
        for algo, tol in (
            ("NewtonLineSearch", 1.0e-5),
            ("KrylovNewton", 1.0e-5),
            ("ModifiedNewton", 5.0e-5),
        ):
            ops.test("NormDispIncr", tol, 80)
            ops.algorithm(algo)
            ops.integrator("DisplacementControl", control_node, push_dof, d_incr)
            if ops.analyze(1) == 0:
                ops.test("NormDispIncr", 1.0e-6, 40)
                ops.algorithm("Newton")
                ops.integrator("DisplacementControl", control_node, push_dof, d_incr)
                return 0

        # Subdivisión temporal en 4 sub-incrementos
        sub_d = d_incr / 4.0
        ops.test("NormDispIncr", 5.0e-5, 80)
        ops.algorithm("KrylovNewton")
        ops.integrator("DisplacementControl", control_node, push_dof, sub_d)
        sub_ok = 0
        for _ in range(4):
            sub_ok = ops.analyze(1)
            if sub_ok != 0:
                break
        ops.test("NormDispIncr", 1.0e-6, 40)
        ops.algorithm("Newton")
        ops.integrator("DisplacementControl", control_node, push_dof, d_incr)
        return sub_ok

    @staticmethod
    def _read_recorders(
        disp_path: Path,
        react_path: Path,
        disp_offset: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        if not disp_path.exists() or not react_path.exists():
            return np.zeros(0, dtype=float), np.zeros(0, dtype=float)

        disp_raw = np.loadtxt(disp_path, ndmin=1)
        react_raw = np.loadtxt(react_path, ndmin=2)

        if disp_raw.size == 0 or react_raw.size == 0:
            return np.zeros(0, dtype=float), np.zeros(0, dtype=float)

        disp_vec = np.asarray(disp_raw, dtype=float).ravel() - disp_offset
        # Cortante basal V_b (en kN) = - suma de reacciones horizontales en la base (en N) / 1000
        n_rows = min(disp_vec.size, react_raw.shape[0])
        disp_vec = disp_vec[:n_rows]
        vb_kn = -np.sum(react_raw[:n_rows, :], axis=1) / 1000.0
        return disp_vec, vb_kn
