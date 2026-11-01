"""Ejecutor de la función compleja F: R^n -> R^m (Análisis Estático No Lineal Pushover).

Características principales:
1. Construye el modelo estructural en OpenSeesPy para el vector x in R^n.
2. Ejecuta el estado gravitacional inicial verificando que el factor acumulado
   sea exactamente 1.0 y que las reacciones verticales equilibren la carga total
   antes de fijar `loadConst`.
3. Soporta evaluación unidireccional (`"X"` o `"Y"`) o bidireccional (`"BOTH"`),
   aplicando amplificadores independientes `amplifier_x` y `amplifier_y`.
4. Distingue explícitamente causas de terminación (`strength_drop_20pct`,
   `target_drift_cap`, `premature_numerical_failure`, `gravity_non_convergence`,
   `elastic_or_unidentified_yield`) y rechaza trayectorias truncadas prematuramente.
5. Mantiene `f2_neg_ductility = -mu` puramente físico para diseños numéricamente
   convergidos y reporta por separado `constraint_violation` cuando se activa la
   verificación de cortante basal mínima (`enforce_min_base_shear = True`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import tempfile
import time
from typing import Dict, Optional, Sequence
import numpy as np
import openseespy.opensees as ops

from ..importer.e2k_parser import E2KModel, GRAVITY_M_S2
from ..importer.opensees_builder import OpenSeesModelBuilder
from ..importer.section_catalog import SectionCatalog
from .capacity_curve import BilinearCapacityResult, idealize_capacity_curve


@dataclass
class PushoverConfig:
    direction: str = "X"                      # "X", "Y" o "BOTH"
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
    keep_recorder_files: bool = False
    recorder_output_dir: Optional[str] = None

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
        solver_aborted = False
        for _ in range(m_steps):
            ok = ops.analyze(1)
            if ok != 0:
                ok = self._fallback_step(info.roof_control_node, push_dof, d_incr)
            if ok != 0:
                solver_aborted = True
                break
            ops.reactions()
            converged_steps += 1
            if converged_steps >= 10:
                curr_vb = -sum(
                    float(ops.nodeReaction(btag, push_dof)) for btag in info.base_node_tags
                )
                if curr_vb < 0.0:
                    break

        ops.remove("recorders")
        ops.wipe()

        states_disp, states_vb_kn = self._read_recorders(
            disp_rec_path, react_rec_path, disp_after_grav
        )
        if temp_ctx is not None:
            temp_ctx.cleanup()

        bilinear = idealize_capacity_curve(states_disp, states_vb_kn)
        elapsed = time.perf_counter() - t0

        reached_target_disp = bool(
            not solver_aborted
            and converged_steps == m_steps
            and states_disp.size > 0
            and float(states_disp[-1]) >= 0.98 * target_disp
        )

        # Clasificación rigurosa de terminación y validez numérica (H01 + H02)
        if not bilinear.is_valid:
            conv_num = False
            term_cause = (
                "premature_numerical_failure"
                if solver_aborted and converged_steps < m_steps
                else bilinear.status
            )
            base_status = f"incomplete_{term_cause}"
        elif bilinear.limit_state_reached:
            conv_num = True
            term_cause = "strength_drop_20pct"
            base_status = "ok_drop_20pct"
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
        # adopta min(mu_x, mu_y) y verifica resistencia basal normativa en ambas direcciones.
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
            mu_crit = min(res_x.ductility_mu, res_y.ductility_mu)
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
            limit_state_reached=bool(res_x.limit_state_reached and res_y.limit_state_reached),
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
        n_rows = min(disp_vec.size, react_raw.shape[0])
        disp_vec = disp_vec[:n_rows]
        vb_kn = -np.sum(react_raw[:n_rows, :], axis=1) / 1000.0
        return disp_vec, vb_kn
