"""Ejecutor de la función compleja F: R^n -> R^m (Análisis Estático No Lineal Pushover).

Características principales:
1. Construye el modelo estructural en OpenSeesPy para el vector x in R^n.
2. Ejecuta el estado gravitacional inicial verificando que el factor acumulado
   sea exactamente 1.0 y que las reacciones verticales equilibren la carga total
   antes de fijar `loadConst`.
3. Soporta evaluación unidireccional (`"X"` o `"Y"`) o bidireccional (`"BOTH"`),
   aplicando amplificadores independientes `amplifier_x` y `amplifier_y`.
4. Distingue explícitamente causas de terminación (`strength_drop_20pct` o `strength_drop_15pct`,
   `story_drift_limit`, `target_drift_cap`, `premature_numerical_failure`,
   `gravity_non_convergence`, `elastic_or_unidentified_yield`,
   `story_drift_limit_before_yield`) y rechaza trayectorias truncadas prematuramente.
   El estado último es el primero que ocurra entre la caída configurada de `V_max` y el
   límite de deriva de entrepiso del eje empujado (`story_drift_limit_x/y`, opcional).
   En todos los casos reporta el perfil de deriva de entrepiso en el estado último.
5. Mantiene `f2_neg_ductility = -mu` puramente físico para diseños numéricamente
   convergidos y reporta por separado `constraint_violation` cuando se activa la
   verificación de cortante basal mínima (`enforce_min_base_shear = True`).
6. Permite promedio X/Y en perfiles nuevos. Si algún eje termina en el tope sin
   caída prescrita, marca `has_censored_axis`; el promedio no prueba capacidad última.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import tempfile
import time
from typing import Dict, List, Optional, Sequence
import numpy as np
import openseespy.opensees as ops

from ..importer.e2k_parser import E2KModel, GRAVITY_M_S2
from ..importer.opensees_builder import OpenSeesModelBuilder
from ..importer.section_catalog import SectionCatalog
from .capacity_curve import BilinearCapacityResult, idealize_capacity_curve


@dataclass
class PushoverConfig:
    direction: str = "X"                      # "X", "Y" o "BOTH"
    ductility_aggregation: str = "minimum"     # "mean" para los nuevos casos Orejón; legacy explícito
    capacity_idealization: str = "elastoplastic"
    ultimate_drop_ratio: float = .80
    n_integration_pts: int = 5
    fiber_mesh_scale: int = 1
    normative_amplifier: float = 1.25         # Escalado legacy / unidireccional por defecto
    amplifier_x: Optional[float] = None       # Amplificador normativo dirección X
    amplifier_y: Optional[float] = None       # Amplificador normativo dirección Y
    demand_reference: str = "legacy_unit_n"   # "weight" | "modal_1g" | "legacy_unit_n"
    enforce_min_base_shear: bool = False      # Exigir V_cap >= V_norma(x) en cada dirección evaluada
    shear_capacity_metric: str = "v_y"        # "v_y" (fluencia bilineal) o "v_max" (resistencia máxima)
    modal_unit_shear_ratio_x: float = 1.0     # V_modal_1g_X(x0) / P(x0) cuando demand_reference == "modal_1g"
    modal_unit_shear_ratio_y: float = 1.0     # V_modal_1g_Y(x0) / P(x0) cuando demand_reference == "modal_1g"
    height_exponent_k: float = 0.0            # 0.0 = normalizado puramente por masa
    target_drift_ratio: float = 0.065
    num_steps_m: int = 80
    pdelta: bool = True
    accept_capped_ductility: bool = True      # Si True, admite curvas inelásticas que alcanzan target_drift_ratio sin caer 20%
    # Criterio B: límite de deriva de entrepiso (razón adimensional, p. ej. 0.02 = 2 %) como estado último,
    # definido POR EJE porque depende del sistema estructural de cada dirección. None = criterio desactivado.
    story_drift_limit_x: Optional[float] = None
    story_drift_limit_y: Optional[float] = None
    keep_recorder_files: bool = False
    recorder_output_dir: Optional[str] = None
    extension_steps: int = 0
    max_roof_drift_ratio: Optional[float] = None

    def __post_init__(self):
        if self.ductility_aggregation not in ("minimum", "mean"):
            raise ValueError("ductility_aggregation debe ser minimum o mean.")
        if self.capacity_idealization not in ("elastoplastic", "bilinear_endpoint"):
            raise ValueError("capacity_idealization inválida.")
        if not 0. < self.ultimate_drop_ratio < 1.:
            raise ValueError("ultimate_drop_ratio debe estar entre 0 y 1.")
        if self.n_integration_pts not in range(2, 11):
            raise ValueError("Lobatto admite de 2 a 10 puntos en este flujo.")
        if int(self.fiber_mesh_scale) != self.fiber_mesh_scale or self.fiber_mesh_scale < 1:
            raise ValueError("fiber_mesh_scale debe ser entero >= 1.")
        if type(self.extension_steps) is not int or self.extension_steps < 0:
            raise ValueError("extension_steps debe ser un entero no negativo.")
        if bool(self.extension_steps) != (self.max_roof_drift_ratio is not None):
            raise ValueError("Configurar juntos extension_steps y max_roof_drift_ratio.")
        if self.extension_steps and (
            not np.isfinite(self.target_drift_ratio) or self.target_drift_ratio <= 0
            or not np.isfinite(self.max_roof_drift_ratio)
            or self.max_roof_drift_ratio <= self.target_drift_ratio
        ):
            raise ValueError("El tope de resguardo debe superar el primer tramo, con valores positivos finitos.")

    def story_drift_limit(self, dir_code: str) -> Optional[float]:
        lim = self.story_drift_limit_x if dir_code.upper() == "X" else self.story_drift_limit_y
        if lim is None:
            return None
        lim_f = float(lim)
        if not np.isfinite(lim_f) or lim_f <= 0.0:
            raise ValueError(f"El límite de deriva de entrepiso del eje {dir_code} debe ser > 0 (recibido {lim}).")
        return lim_f

    @property
    def eff_amplifier_x(self) -> float:
        return float(self.amplifier_x) if self.amplifier_x is not None else float(self.normative_amplifier)

    @property
    def eff_amplifier_y(self) -> float:
        return float(self.amplifier_y) if self.amplifier_y is not None else float(self.normative_amplifier)


@dataclass
class PushoverResult:
    is_valid: bool
    status: str
    mass_ton: float
    ductility_mu: float
    f1_mass_ton: float
    f2_neg_ductility: float
    states_disp_m: np.ndarray         # Vector en R^m (desplazamientos techo dirección gobernante)
    states_base_shear_kn: np.ndarray  # Vector en R^m (cortante basal dirección gobernante)
    lateral_load_pattern_n: Dict[int, float]
    bilinear: BilinearCapacityResult
    converged_steps: int
    total_steps_m: int
    elapsed_sec: float
    termination_cause: str = "unknown"
    limit_state_reached: bool = False
    gravity_load_factor: float = 1.0
    converged_numerically: bool = True
    meets_normative_shear: Optional[bool] = None
    shear_capacity_ratio_min: float = 1.0
    constraint_violation: float = 0.0
    governing_direction: str = "X"
    ductility_mu_x: float = 0.0
    ductility_mu_y: float = 0.0
    v_y_x_kn: float = 0.0
    v_max_x_kn: float = 0.0
    v_y_y_kn: float = 0.0
    v_max_y_kn: float = 0.0
    demand_shear_x_kn: float = 0.0
    demand_shear_y_kn: float = 0.0
    states_disp_x_m: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=float))
    states_base_shear_x_kn: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=float))
    states_disp_y_m: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=float))
    states_base_shear_y_kn: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=float))
    # Diagnóstico A / criterio B: deriva de entrepiso medida en el nodo maestro de cada diafragma,
    # en la dirección empujada y evaluada en el estado último Delta_u realmente usado para mu.
    story_drift_limit_x: Optional[float] = None
    story_drift_limit_y: Optional[float] = None
    story_drift_limit_reached: bool = False
    max_story_drift_ratio: float = 0.0        # Dirección gobernante, en Delta_u
    max_story_drift_story: str = ""           # Piso donde ocurre la deriva máxima
    story_drift_localization: float = 0.0     # deriva máx. de entrepiso / deriva global de techo (>= 1; 1 = uniforme)
    story_drift_profile: List[float] = field(default_factory=list)
    max_story_drift_x: float = 0.0
    max_story_drift_y: float = 0.0
    direction_diagnostics: Dict[str, dict] = field(default_factory=dict)
    states_story_drift_x: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    states_story_drift_y: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    ductility_aggregation: str = "minimum"
    has_censored_axis: bool = False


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
            n_integration_pts=self.config.n_integration_pts,
            fiber_mesh_scale=self.config.fiber_mesh_scale,
        )

    def _compute_demand_shear_n(
        self,
        total_mass_kg: float,
        amp_val: float,
        modal_ratio: float,
    ) -> float:
        ref_mode = self.config.demand_reference.lower().strip()
        weight_n = total_mass_kg * GRAVITY_M_S2
        if ref_mode == "weight":
            return amp_val * weight_n
        if ref_mode == "modal_1g":
            return amp_val * modal_ratio * weight_n
        return amp_val

    def _capacity_value_kn(self, bil: BilinearCapacityResult) -> float:
        if self.config.shear_capacity_metric.lower().strip() == "v_max":
            return bil.v_max_kn
        return bil.v_y_kn

    def _run_controlled_gravity(
        self,
        expected_vertical_load_n: float,
        base_node_tags: Sequence[int],
    ) -> tuple[bool, float]:
        """Ejecuta carga gravitacional hasta factor exacto 1.0 y verifica equilibrio vertical."""
        ops.constraints("Transformation")
        ops.numberer("RCM")
        ops.system("BandGeneral")
        ops.test("NormDispIncr", 1.0e-6, 40)
        ops.algorithm("Newton")
        ops.integrator("LoadControl", 0.20)
        ops.analysis("Static")

        grav_ok = ops.analyze(5)
        curr_lf = float(ops.getTime())

        if grav_ok != 0 or abs(curr_lf - 1.0) > 1.0e-6:
            # Completar únicamente la fracción pendiente (1.0 - curr_lf) sin sobrecargar
            for algo, tol in (
                ("NewtonLineSearch", 1.0e-6),
                ("KrylovNewton", 1.0e-5),
                ("ModifiedNewton", 5.0e-5),
            ):
                curr_lf = float(ops.getTime())
                rem_lf = 1.0 - curr_lf
                if abs(rem_lf) <= 1.0e-6:
                    grav_ok = 0
                    break
                if rem_lf < -1.0e-5:
                    grav_ok = -1
                    break
                n_rem = max(1, int(round(rem_lf / 0.10)))
                d_rem = rem_lf / n_rem
                ops.test("NormDispIncr", tol, 80)
                ops.algorithm(algo)
                ops.integrator("LoadControl", d_rem)
                grav_ok = ops.analyze(n_rem)
                curr_lf = float(ops.getTime())
                if grav_ok == 0 and abs(curr_lf - 1.0) <= 1.0e-5:
                    break

        curr_lf = float(ops.getTime())
        if grav_ok != 0 or abs(curr_lf - 1.0) > 1.0e-5:
            return False, curr_lf

        # Verificar equilibrio vertical en la base antes de congelar con loadConst
        ops.reactions()
        sum_rz_base = sum(float(ops.nodeReaction(btag, 3)) for btag in base_node_tags)
        if expected_vertical_load_n > 1.0:
            rel_err = abs(sum_rz_base - expected_vertical_load_n) / expected_vertical_load_n
            if rel_err > 0.01:
                return False, curr_lf

        return True, curr_lf

    def _evaluate_single_dir(
        self,
        x_int: np.ndarray,
        dir_code: str,
        amp_val: float,
        modal_ratio: float,
        eval_id: Optional[str] = None,
        add_dir_suffix: bool = False,
    ) -> tuple[PushoverResult, float]:
        t0 = time.perf_counter()
        info = self.builder.build(x_int)

        total_mass_kg = sum(float(ops.nodeMass(t, 1)) for t in ops.getNodeTags())
        mass_ton = total_mass_kg / 1000.0
        demand_shear_n = self._compute_demand_shear_n(total_mass_kg, amp_val, modal_ratio)
        demand_shear_kn = demand_shear_n / 1000.0

        # 1. Análisis Gravitacional Estático Controlado (H03)
        ops.timeSeries("Linear", 1)
        ops.pattern("Plain", 1, 1)

        expected_vert_n = 0.0
        for etag, (wy, wz, wx) in info.element_gravity_wx_wy_wz.items():
            if abs(wy) > 0.0 or abs(wz) > 0.0:
                ops.eleLoad("-ele", etag, "-type", "-beamUniform", wy, wz, wx)
                expected_vert_n += (-wy) * self.model.frames[etag].length_m

        for ntag, fz in info.nodal_gravity_fz_n.items():
            if abs(fz) > 0.0:
                ops.load(ntag, 0.0, 0.0, fz, 0.0, 0.0, 0.0)
                expected_vert_n += (-fz)

        m_steps = max(10, int(self.config.num_steps_m))
        grav_valid, grav_lf = self._run_controlled_gravity(expected_vert_n, info.base_node_tags)

        if not grav_valid:
            ops.wipe()
            elapsed = time.perf_counter() - t0
            empty_vec = np.zeros(0, dtype=float)
            res_fail = PushoverResult(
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
                total_steps_m=m_steps,
                elapsed_sec=elapsed,
                termination_cause="gravity_non_convergence",
                limit_state_reached=False,
                gravity_load_factor=grav_lf,
                converged_numerically=False,
                meets_normative_shear=False if self.config.enforce_min_base_shear else None,
                shear_capacity_ratio_min=0.0,
                constraint_violation=1.0 if self.config.enforce_min_base_shear else 0.0,
                governing_direction=dir_code,
            )
            return res_fail, demand_shear_kn

        ops.loadConst("-time", 0.0)
        push_dof = 1 if dir_code == "X" else 2
        disp_after_grav = float(ops.nodeDisp(info.roof_control_node, push_dof))

        # 1b. Nodos maestros de piso para la deriva de entrepiso (diagnóstico A y criterio B)
        stories_up = [s for s in self.model.stories_bottom_up if s.index_bottom_up > 0]
        story_names = [s.name for s in stories_up]
        story_tags = [info.story_master_nodes.get(n) for n in story_names]
        drift_available = bool(stories_up) and all(t is not None for t in story_tags)
        story_heights = np.zeros(0, dtype=float)
        if drift_available:
            hs: List[float] = []
            prev_elev = self.model.base_story.elev_m
            for s in stories_up:
                hs.append(max(1.0e-6, s.elev_m - prev_elev))
                prev_elev = s.elev_m
            story_heights = np.asarray(hs, dtype=float)
        drift_limit = self.config.story_drift_limit(dir_code)
        if drift_limit is not None and not drift_available:
            ops.wipe()
            raise RuntimeError(
                f"Se configuró un límite de deriva de entrepiso para el eje {dir_code}, pero el modelo "
                "no tiene un nodo maestro de diafragma en cada piso para medirla."
            )
        story_off = (
            np.array([float(ops.nodeDisp(t, push_dof)) for t in story_tags], dtype=float)
            if drift_available
            else np.zeros(0, dtype=float)
        )

        # 2. Vector de cargas laterales dependiente de x in R^n
        base_elev = self.model.base_story.elev_m
        k_exp = self.config.height_exponent_k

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
            p_lat = demand_shear_n * (w_val / max(sum_weights, 1.0e-12))
            lateral_pattern[ntag] = p_lat
            if push_dof == 1:
                ops.load(ntag, p_lat, 0.0, 0.0, 0.0, 0.0, 0.0)
            else:
                ops.load(ntag, 0.0, p_lat, 0.0, 0.0, 0.0, 0.0)

        # 3. Configurar Recorders de OpenSeesPy
        temp_ctx = None
        if self.config.keep_recorder_files and self.config.recorder_output_dir:
            rec_dir = Path(self.config.recorder_output_dir)
            rec_dir.mkdir(parents=True, exist_ok=True)
            base_tag = eval_id or f"eval_{int(time.time() * 1000)}"
            tag_suffix = f"{base_tag}_{dir_code}" if add_dir_suffix else base_tag
        else:
            temp_ctx = tempfile.TemporaryDirectory(prefix="ops_rec_")
            rec_dir = Path(temp_ctx.name)
            tag_suffix = f"run_{dir_code}"

        disp_rec_path = rec_dir / f"roof_disp_{tag_suffix}.txt"
        react_rec_path = rec_dir / f"base_react_{tag_suffix}.txt"
        story_rec_path = rec_dir / f"story_disp_{tag_suffix}.txt"
        extension_steps = self.config.extension_steps
        precision_args = ("-precision", 15) if extension_steps else ()

        if drift_available:
            ops.recorder(
                "Node",
                "-file",
                str(story_rec_path),
                *precision_args,
                "-node",
                *story_tags,
                "-dof",
                push_dof,
                "disp",
            )
        ops.recorder(
            "Node",
            "-file",
            str(disp_rec_path),
            *precision_args,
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
            *precision_args,
            "-node",
            *info.base_node_tags,
            "-dof",
            push_dof,
            "reaction",
        )

        # 4. Ejecutar los m estados incrementales con Control de Desplazamiento
        target_disp = self.config.target_drift_ratio * self.model.total_height_m
        d_incr = target_disp / m_steps
        planned_steps = m_steps
        if extension_steps:
            max_disp = self.config.max_roof_drift_ratio * self.model.total_height_m
            m_steps = int(np.floor(max_disp / d_incr + 1e-10))
            target_disp = m_steps * d_incr

        ops.wipeAnalysis()
        ops.constraints("Transformation")
        ops.numberer("RCM")
        ops.system("BandGeneral")
        ops.test("NormDispIncr", 1.0e-6, 40)
        ops.algorithm("Newton")
        ops.integrator("DisplacementControl", info.roof_control_node, push_dof, d_incr)
        ops.analysis("Static")

        converged_steps = 0
        solver_aborted = False
        peak_vb = 0.0
        online_drop = False
        extensions_used = 0

        def observe_resistance():
            nonlocal peak_vb, online_drop
            ops.reactions()
            shear = -sum(float(ops.nodeReaction(tag, push_dof)) for tag in info.base_node_tags)
            peak_vb = max(peak_vb, shear)
            online_drop = peak_vb > 1.0 and shear <= self.config.ultimate_drop_ratio * peak_vb
            return online_drop

        while converged_steps < planned_steps:
            ok = ops.analyze(1)
            if ok != 0:
                if extension_steps:
                    ok = self._fallback_step(info.roof_control_node, push_dof, d_incr, observe_resistance)
                else:
                    ok = self._fallback_step(info.roof_control_node, push_dof, d_incr)
            if ok != 0:
                solver_aborted = True
                break
            converged_steps += 1
            if extension_steps:
                if online_drop or observe_resistance():
                    break
            else:
                ops.reactions()
            # Criterio B: detener el análisis al alcanzar la deriva de entrepiso límite del eje
            if drift_limit is not None:
                u_now = np.array(
                    [float(ops.nodeDisp(t, push_dof)) for t in story_tags], dtype=float
                ) - story_off
                if float(self._story_drift_matrix(u_now.reshape(1, -1), story_heights).max()) >= drift_limit:
                    break
            if converged_steps >= 10:
                curr_vb = -sum(
                    float(ops.nodeReaction(btag, push_dof)) for btag in info.base_node_tags
                )
                if curr_vb < 0.0:
                    break
            if extension_steps and converged_steps == planned_steps < m_steps:
                planned_steps = min(planned_steps + extension_steps, m_steps)
                extensions_used += 1

        ops.remove("recorders")
        ops.wipe()

        states_disp, states_vb_kn = self._read_recorders(
            disp_rec_path, react_rec_path, disp_after_grav
        )
        story_u = np.zeros((0, 0), dtype=float)
        if drift_available and story_rec_path.exists():
            raw_story = np.loadtxt(story_rec_path, ndmin=2)
            n_rows = min(raw_story.shape[0], states_disp.size)
            if raw_story.shape[1] == len(story_tags) and n_rows > 0:
                story_u = raw_story[:n_rows, :] - story_off.reshape(1, -1)
                states_disp = states_disp[:n_rows]
                states_vb_kn = states_vb_kn[:n_rows]
        if temp_ctx is not None:
            temp_ctx.cleanup()

        # Criterio B: truncar la curva exactamente en la deriva de entrepiso límite (interpolación lineal)
        theta = (
            self._story_drift_matrix(story_u, story_heights)
            if story_u.size > 0
            else np.zeros((0, 0), dtype=float)
        )
        drift_hit = False
        if drift_limit is not None and theta.shape[0] > 0:
            t_max = theta.max(axis=1)
            hit_idx = np.flatnonzero(t_max >= drift_limit)
            if hit_idx.size > 0:
                k = int(hit_idx[0])
                drift_hit = True
                if k == 0:
                    prev_tmax, prev_d, prev_v = 0.0, 0.0, 0.0
                    prev_th = np.zeros(theta.shape[1], dtype=float)
                else:
                    prev_tmax = float(t_max[k - 1])
                    prev_d, prev_v = float(states_disp[k - 1]), float(states_vb_kn[k - 1])
                    prev_th = theta[k - 1]
                # Interpolar cada deriva firmada: el piso crítico puede cambiar
                # entre estados. Interpolar max(abs(theta)) no localiza el cruce.
                prev_u = story_u[k - 1] if k else np.zeros(story_u.shape[1])
                s_frac = self._first_drift_crossing_fraction(
                    prev_u, story_u[k], story_heights, drift_limit
                )
                d_new = prev_d + s_frac * (float(states_disp[k]) - prev_d)
                v_new = prev_v + s_frac * (float(states_vb_kn[k]) - prev_v)
                u_new = prev_u + s_frac * (story_u[k] - prev_u)
                th_new = self._story_drift_matrix(u_new, story_heights)[0]
                states_disp = np.append(states_disp[:k], d_new)
                states_vb_kn = np.append(states_vb_kn[:k], v_new)
                story_u = np.vstack([story_u[:k], u_new.reshape(1, -1)])
                theta = np.vstack([theta[:k], th_new.reshape(1, -1)])

        bilinear = idealize_capacity_curve(states_disp, states_vb_kn,
            ultimate_drop_ratio=self.config.ultimate_drop_ratio,
            idealization=self.config.capacity_idealization)

        # Diagnóstico A: perfil de deriva de entrepiso en el estado último Delta_u realmente usado para mu
        drift_profile: List[float] = []
        max_drift = 0.0
        max_drift_story = ""
        localization = 0.0
        if theta.shape[0] > 0 and states_disp.size > 0:
            d_axis = np.maximum.accumulate(np.asarray(states_disp, dtype=float))
            d_u = float(bilinear.delta_u_m) if bilinear.delta_u_m > 0.0 else float(d_axis[-1])
            d_u = min(d_u, float(d_axis[-1]))
            drift_profile = [
                float(np.interp(d_u, d_axis, theta[:, i])) for i in range(theta.shape[1])
            ]
            i_max = int(np.argmax(drift_profile))
            max_drift = float(drift_profile[i_max])
            max_drift_story = story_names[i_max]
            roof_drift = d_u / float(np.sum(story_heights))
            localization = max_drift / roof_drift if roof_drift > 1.0e-12 else 0.0
        elapsed = time.perf_counter() - t0

        reached_target_disp = bool(
            not solver_aborted
            and converged_steps == m_steps
            and states_disp.size > 0
            and float(states_disp[-1]) >= 0.98 * target_disp
        )

        # Clasificación rigurosa de terminación y validez numérica (H01 + H02 + criterio B)
        if not bilinear.is_valid:
            conv_num = False
            if drift_hit:
                # El límite de deriva de entrepiso se alcanzó sin fluencia identificable previa
                term_cause = "story_drift_limit_before_yield"
            elif solver_aborted and converged_steps < m_steps:
                term_cause = "premature_numerical_failure"
            else:
                term_cause = bilinear.status
            base_status = f"incomplete_{term_cause}"
        elif bilinear.limit_state_reached:
            # La caída del 20% ocurrió antes de alcanzar el límite de deriva (si existe)
            conv_num = True
            drop_pct = int(round(100*(1-self.config.ultimate_drop_ratio)))
            term_cause = f"strength_drop_{drop_pct}pct"
            base_status = f"ok_drop_{drop_pct}pct"
        elif drift_hit:
            conv_num = True
            term_cause = "story_drift_limit"
            base_status = "ok_at_story_drift_limit"
        elif reached_target_disp:
            term_cause = "target_drift_cap"
            if self.config.accept_capped_ductility:
                conv_num = True
                base_status = "ok_at_displacement_cap"
            else:
                conv_num = False
                base_status = "censored_at_target_drift"
        else:
            # Se interrumpió antes de alcanzar el desplazamiento objetivo y sin caída del 20%
            conv_num = False
            term_cause = "premature_numerical_failure"
            base_status = "incomplete_premature_numerical_failure"

        mu_val = bilinear.ductility_mu if conv_num else 0.0
        f2_val = -mu_val if conv_num else 0.0

        cap_kn = self._capacity_value_kn(bilinear) if conv_num else 0.0
        ratio_shear = (cap_kn / max(demand_shear_kn, 1.0e-9)) if demand_shear_kn > 0.0 else 1.0

        if self.config.enforce_min_base_shear:
            meets_shear: Optional[bool] = bool(conv_num and ratio_shear >= 1.0)
            c_viol = max(0.0, 1.0 - ratio_shear) if conv_num else 1.0
        else:
            meets_shear = None
            c_viol = 0.0

        is_valid = bool(conv_num and (meets_shear is not False))
        if not conv_num:
            status = base_status
        elif meets_shear is False:
            status = "insufficient_base_shear"
        else:
            status = base_status

        res = PushoverResult(
            is_valid=is_valid,
            status=status,
            mass_ton=mass_ton,
            ductility_mu=mu_val,
            f1_mass_ton=mass_ton,
            f2_neg_ductility=f2_val,
            states_disp_m=states_disp,
            states_base_shear_kn=states_vb_kn,
            lateral_load_pattern_n=lateral_pattern,
            bilinear=bilinear,
            converged_steps=converged_steps,
            total_steps_m=m_steps,
            elapsed_sec=elapsed,
            termination_cause=term_cause,
            limit_state_reached=bilinear.limit_state_reached,
            gravity_load_factor=grav_lf,
            converged_numerically=conv_num,
            meets_normative_shear=meets_shear,
            shear_capacity_ratio_min=ratio_shear,
            constraint_violation=c_viol,
            governing_direction=dir_code,
            ductility_mu_x=mu_val if dir_code == "X" else 0.0,
            ductility_mu_y=mu_val if dir_code == "Y" else 0.0,
            v_y_x_kn=bilinear.v_y_kn if dir_code == "X" else 0.0,
            v_max_x_kn=bilinear.v_max_kn if dir_code == "X" else 0.0,
            v_y_y_kn=bilinear.v_y_kn if dir_code == "Y" else 0.0,
            v_max_y_kn=bilinear.v_max_kn if dir_code == "Y" else 0.0,
            demand_shear_x_kn=demand_shear_kn if dir_code == "X" else 0.0,
            demand_shear_y_kn=demand_shear_kn if dir_code == "Y" else 0.0,
            states_disp_x_m=states_disp if dir_code == "X" else np.zeros(0, dtype=float),
            states_base_shear_x_kn=states_vb_kn if dir_code == "X" else np.zeros(0, dtype=float),
            states_disp_y_m=states_disp if dir_code == "Y" else np.zeros(0, dtype=float),
            states_base_shear_y_kn=states_vb_kn if dir_code == "Y" else np.zeros(0, dtype=float),
            story_drift_limit_x=drift_limit if dir_code == "X" else None,
            story_drift_limit_y=drift_limit if dir_code == "Y" else None,
            story_drift_limit_reached=bool(
                drift_hit and conv_num and not bilinear.limit_state_reached
            ),
            max_story_drift_ratio=max_drift,
            max_story_drift_story=max_drift_story,
            story_drift_localization=localization,
            story_drift_profile=drift_profile,
            max_story_drift_x=max_drift if dir_code == "X" else 0.0,
            max_story_drift_y=max_drift if dir_code == "Y" else 0.0,
            direction_diagnostics={dir_code: {
                "status": status, "termination_cause": term_cause,
                "limit_state_reached": bilinear.limit_state_reached,
                "story_drift_limit_reached": bool(drift_hit and conv_num and not bilinear.limit_state_reached),
                "mu": mu_val, "delta_y_m": bilinear.delta_y_m,
                "delta_u_m": bilinear.delta_u_m, "max_story_drift_ratio": max_drift,
                "story_drift_profile": drift_profile,
                "endpoint_censored": bool(not bilinear.limit_state_reached and reached_target_disp),
                **({
                    "extension_chunks": extensions_used,
                    "online_strength_drop": online_drop,
                    "nominal_increment_m": d_incr,
                    "roof_guard_m": target_disp,
                } if extension_steps else {}),
                "bilinear_area_residual_rel": bilinear.area_residual_rel,
                "bilinear_idealization": self.config.capacity_idealization,
            }},
            states_story_drift_x=theta if dir_code == "X" else np.zeros((0, 0)),
            states_story_drift_y=theta if dir_code == "Y" else np.zeros((0, 0)),
            has_censored_axis=bool(not bilinear.limit_state_reached and reached_target_disp),
        )
        return res, demand_shear_kn

    def evaluate(
        self,
        x: Sequence[float] | np.ndarray,
        eval_id: Optional[str] = None,
    ) -> PushoverResult:
        x_int = self.catalog.sanitize_vector(x)
        dir_mode = self.config.direction.upper().strip()

        if dir_mode == "X":
            res_x, _ = self._evaluate_single_dir(
                x_int,
                "X",
                self.config.eff_amplifier_x,
                self.config.modal_unit_shear_ratio_x,
                eval_id=eval_id,
                add_dir_suffix=False,
            )
            return res_x

        if dir_mode == "Y":
            res_y, _ = self._evaluate_single_dir(
                x_int,
                "Y",
                self.config.eff_amplifier_y,
                self.config.modal_unit_shear_ratio_y,
                eval_id=eval_id,
                add_dir_suffix=False,
            )
            return res_y

        # Modo bidireccional ("BOTH"): evalúa X e Y con sus respectivos amplificadores,
        # Agrega ambos ejes según perfil; la curva/diagnóstico escalar sigue siendo
        # la del eje de menor ductilidad, no una curva ficticia del promedio.
        res_x, dem_x_kn = self._evaluate_single_dir(
            x_int,
            "X",
            self.config.eff_amplifier_x,
            self.config.modal_unit_shear_ratio_x,
            eval_id=eval_id,
            add_dir_suffix=True,
        )
        res_y, dem_y_kn = self._evaluate_single_dir(
            x_int,
            "Y",
            self.config.eff_amplifier_y,
            self.config.modal_unit_shear_ratio_y,
            eval_id=eval_id,
            add_dir_suffix=True,
        )

        total_elapsed = res_x.elapsed_sec + res_y.elapsed_sec
        conv_both = bool(res_x.converged_numerically and res_y.converged_numerically)
        ratio_min = min(res_x.shear_capacity_ratio_min, res_y.shear_capacity_ratio_min)

        if conv_both:
            if res_x.ductility_mu <= res_y.ductility_mu:
                gov_dir = "X"
                gov_res = res_x
            else:
                gov_dir = "Y"
                gov_res = res_y
            mu_crit = ((res_x.ductility_mu+res_y.ductility_mu)/2
                       if self.config.ductility_aggregation == "mean"
                       else min(res_x.ductility_mu, res_y.ductility_mu))
            f2_val = -mu_crit
            term_cause = gov_res.termination_cause
        else:
            gov_dir = "X" if not res_x.converged_numerically else "Y"
            gov_res = res_x if gov_dir == "X" else res_y
            mu_crit = 0.0
            f2_val = 0.0
            term_cause = f"{gov_dir}_{gov_res.termination_cause}"

        if self.config.enforce_min_base_shear:
            meets_both: Optional[bool] = bool(conv_both and ratio_min >= 1.0)
            c_viol = max(0.0, 1.0 - ratio_min) if conv_both else 1.0
        else:
            meets_both = None
            c_viol = 0.0

        is_valid = bool(conv_both and (meets_both is not False))
        if not conv_both:
            status = f"incomplete_{gov_dir}_{gov_res.termination_cause}"
        elif meets_both is False:
            status = "insufficient_base_shear"
        else:
            status = gov_res.status
            if self.config.ductility_aggregation == "mean" and (res_x.has_censored_axis or res_y.has_censored_axis):
                status = "ok_mean_with_censored_axis"

        return PushoverResult(
            is_valid=is_valid,
            status=status,
            mass_ton=res_x.mass_ton,
            ductility_mu=mu_crit,
            f1_mass_ton=res_x.mass_ton,
            f2_neg_ductility=f2_val,
            states_disp_m=gov_res.states_disp_m,
            states_base_shear_kn=gov_res.states_base_shear_kn,
            lateral_load_pattern_n=gov_res.lateral_load_pattern_n,
            bilinear=gov_res.bilinear,
            converged_steps=min(res_x.converged_steps, res_y.converged_steps),
            total_steps_m=res_x.total_steps_m,
            elapsed_sec=total_elapsed,
            termination_cause=term_cause,
            limit_state_reached=(res_x.limit_state_reached and res_y.limit_state_reached
                                 if self.config.ductility_aggregation == "mean" else gov_res.limit_state_reached),
            gravity_load_factor=min(res_x.gravity_load_factor, res_y.gravity_load_factor),
            converged_numerically=conv_both,
            meets_normative_shear=meets_both,
            shear_capacity_ratio_min=ratio_min,
            constraint_violation=c_viol,
            governing_direction=gov_dir,
            ductility_mu_x=res_x.ductility_mu,
            ductility_mu_y=res_y.ductility_mu,
            v_y_x_kn=res_x.bilinear.v_y_kn,
            v_max_x_kn=res_x.bilinear.v_max_kn,
            v_y_y_kn=res_y.bilinear.v_y_kn,
            v_max_y_kn=res_y.bilinear.v_max_kn,
            demand_shear_x_kn=dem_x_kn,
            demand_shear_y_kn=dem_y_kn,
            states_disp_x_m=res_x.states_disp_m,
            states_base_shear_x_kn=res_x.states_base_shear_kn,
            states_disp_y_m=res_y.states_disp_m,
            states_base_shear_y_kn=res_y.states_base_shear_kn,
            story_drift_limit_x=res_x.story_drift_limit_x,
            story_drift_limit_y=res_y.story_drift_limit_y,
            story_drift_limit_reached=gov_res.story_drift_limit_reached,
            max_story_drift_ratio=gov_res.max_story_drift_ratio,
            max_story_drift_story=gov_res.max_story_drift_story,
            story_drift_localization=gov_res.story_drift_localization,
            story_drift_profile=gov_res.story_drift_profile,
            max_story_drift_x=res_x.max_story_drift_ratio,
            max_story_drift_y=res_y.max_story_drift_ratio,
            direction_diagnostics={**res_x.direction_diagnostics, **res_y.direction_diagnostics},
            states_story_drift_x=res_x.states_story_drift_x,
            states_story_drift_y=res_y.states_story_drift_y,
            ductility_aggregation=self.config.ductility_aggregation,
            has_censored_axis=res_x.has_censored_axis or res_y.has_censored_axis,
        )

    @staticmethod
    def _first_drift_crossing_fraction(prev_u, next_u, heights, limit) -> float:
        """Primer cruce de |du_i|/h_i bajo interpolación lineal de desplazamientos."""
        signed = []
        for u in (prev_u, next_u):
            u = np.asarray(u, dtype=float)
            signed.append(np.diff(np.r_[0.0, u]) / heights)
        a, b = signed
        crossing = np.abs(b) >= limit
        if not np.any(crossing):
            raise ValueError("El estado siguiente no alcanza el límite de deriva.")
        if np.any(np.abs(a) >= limit):
            return 0.0
        target = np.sign(b[crossing]) * limit
        return float(np.min((target - a[crossing]) / (b[crossing] - a[crossing])))

    @staticmethod
    def _story_drift_matrix(u: np.ndarray, heights: np.ndarray) -> np.ndarray:
        """Deriva de entrepiso |u_i - u_{i-1}| / h_i por paso (filas) y piso (columnas); base fija."""
        u2 = np.atleast_2d(np.asarray(u, dtype=float))
        prev = np.concatenate([np.zeros((u2.shape[0], 1), dtype=float), u2[:, :-1]], axis=1)
        return np.abs(u2 - prev) / np.asarray(heights, dtype=float).reshape(1, -1)

    @staticmethod
    def _fallback_step(control_node: int, push_dof: int, d_incr: float, after_substep=None) -> int:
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

        sub_d = d_incr / 4.0
        ops.test("NormDispIncr", 5.0e-5, 80)
        ops.algorithm("KrylovNewton")
        ops.integrator("DisplacementControl", control_node, push_dof, sub_d)
        sub_ok = 0
        for _ in range(4):
            sub_ok = ops.analyze(1)
            if sub_ok != 0:
                break
            if after_substep is not None and after_substep():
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
        n_rows = min(disp_vec.size, react_raw.shape[0])
        disp_vec = disp_vec[:n_rows]
        vb_kn = -np.sum(react_raw[:n_rows, :], axis=1) / 1000.0
        return disp_vec, vb_kn
