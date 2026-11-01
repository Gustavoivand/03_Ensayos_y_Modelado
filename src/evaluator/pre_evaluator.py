"""Módulo de Pre-Evaluación Estructural del Modelo Semilla (.e2k sin iterar).

Ejecuta una única evaluación estática, modal y Pushover bidireccional (X e Y)
con `amplificador = 1.0` sobre la configuración inicial `x_0` definida en el
archivo `.e2k`, sin atarse a ninguna norma sísmica específica.

Entrega en una sola tabla y archivo JSON:
1. Peso sísmico total `P` (en `tonf` y `kN`) y distribución por nivel.
2. Periodos fundamentales traslacionales `T_x` y `T_y`, porcentajes de masa
   participativa y cortantes basales modales unitarias (`amplificador = 1`,
   análogo a combinaciones modales unitarias `DEVX`/`DEVY` en ETABS).
3. Cortantes basales estáticas unitarias (`amplificador = 1` -> `V_ref = P`).
4. Curva de capacidad Pushover inicial en X y en Y (`V_y`, `V_max`, `Delta_y`,
   `Delta_u` y ductilidad `mu_x`, `mu_y`, `min(mu_x, mu_y)`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional
import openseespy.opensees as ops

from ..importer.e2k_parser import E2KModel, GRAVITY_M_S2
from ..importer.opensees_builder import OpenSeesModelBuilder
from ..importer.section_catalog import SectionCatalog
from .pushover_runner import PushoverConfig, PushoverRunner


@dataclass
class StoryWeightInfo:
    story_name: str
    elev_m: float
    mass_ton: float
    weight_tonf: float
    weight_kn: float
    lateral_pattern_share: float


@dataclass
class ModalModeInfo:
    mode_number: int
    period_s: float
    frequency_hz: float
    ux_mass_ratio: float
    uy_mass_ratio: float
    eff_mass_x_ton: float
    eff_mass_y_ton: float
    unit_1g_shear_x_tonf: float
    unit_1g_shear_y_tonf: float
    unit_1g_shear_x_kn: float
    unit_1g_shear_y_kn: float
    dominant_motion: str


@dataclass
class DirectionCapacitySummary:
    direction: str
    unit_amplifier_used: float
    static_unit_shear_tonf: float
    static_unit_shear_kn: float
    modal_fundamental_mode: int
    period_t_s: float
    modal_mass_ratio: float
    modal_unit_1g_shear_tonf: float
    modal_unit_1g_shear_kn: float
    modal_unit_1ms2_shear_tonf: float
    modal_unit_1ms2_shear_kn: float
    pushover_status: str
    pushover_is_valid: bool
    v_y_tonf: float
    v_y_kn: float
    v_max_tonf: float
    v_max_kn: float
    vy_over_weight: float
    vmax_over_weight: float
    delta_y_m: float
    delta_u_m: float
    ductility_mu: float
    converged_steps: int


@dataclass
class PreEvaluationSummary:
    e2k_path: str
    total_height_m: float
    n_stories: int
    dimension_n: int
    initial_sections_by_group: Dict[str, str]
    seismic_mass_ton: float
    seismic_weight_tonf: float
    seismic_weight_kn: float
    height_exponent_k: float
    stories: List[StoryWeightInfo]
    modes: List[ModalModeInfo]
    direction_x: DirectionCapacitySummary
    direction_y: DirectionCapacitySummary
    critical_ductility_mu_min: float


class ModelPreEvaluator:
    """Evalúa el modelo inicial `x_0` sin iterar para calibrar `amplifier_x` y `amplifier_y`."""

    def __init__(
        self,
        model: E2KModel,
        catalog: SectionCatalog,
        height_exponent_k: float = 0.0,
        target_drift_ratio: float = 0.060,
        num_steps_m: int = 80,
        pdelta: bool = True,
    ) -> None:
        self.model = model
        self.catalog = catalog
        self.height_exponent_k = height_exponent_k
        self.target_drift_ratio = target_drift_ratio
        self.num_steps_m = num_steps_m
        self.pdelta = pdelta
        self.builder = OpenSeesModelBuilder(
            model=model,
            catalog=catalog,
            pdelta=pdelta,
            elem_formulation="dispBeamColumn",
            n_integration_pts=5,
        )

    def compute_modal_properties(self, x_vec) -> tuple[float, List[StoryWeightInfo], List[ModalModeInfo]]:
        """Construye el dominio elástico inicial en OpenSeesPy y extrae modos, periodos y masas efectivas."""
        info = self.builder.build(x_vec)
        total_mass_kg = sum(float(ops.nodeMass(t, 1)) for t in ops.getNodeTags())
        total_mass_ton = total_mass_kg / 1000.0

        # Desglose por nivel y participación en el patrón estático lateral
        base_elev = self.model.base_story.elev_m
        raw_story_w: List[tuple[str, float, float, float]] = []
        sum_mh = 0.0
        for st in self.model.stories_bottom_up:
            if st.index_bottom_up == 0:
                continue
            m_kg = info.story_masses_kg.get(st.name, 0.0)
            h_rel = max(0.01, st.elev_m - base_elev)
            h_fac = (h_rel ** self.height_exponent_k) if self.height_exponent_k > 0.0 else 1.0
            mh = m_kg * h_fac
            sum_mh += mh
            raw_story_w.append((st.name, st.elev_m, m_kg, mh))

        stories_info: List[StoryWeightInfo] = []
        for st_name, elev_m, m_kg, mh in raw_story_w:
            m_ton = m_kg / 1000.0
            w_kn = (m_kg * GRAVITY_M_S2) / 1000.0
            w_tonf = m_ton  # 1000 kg * g = 1.0 tonf exacto
            share = mh / max(sum_mh, 1.0e-12)
            stories_info.append(
                StoryWeightInfo(
                    story_name=st_name,
                    elev_m=elev_m,
                    mass_ton=m_ton,
                    weight_tonf=w_tonf,
                    weight_kn=w_kn,
                    lateral_pattern_share=share,
                )
            )

        # Eigenvalue modal en OpenSeesPy respetando restricciones de diafragma rígido
        ops.constraints("Transformation")
        ops.numberer("RCM")
        ops.system("BandGeneral")

        n_stories_free = max(1, len(self.model.stories_bottom_up) - 1)
        n_modes = min(12, 3 * n_stories_free)
        try:
            eigenvalues = ops.eigen(n_modes)
        except Exception:
            eigenvalues = ops.eigen("-fullGenLapack", n_modes)

        modes_info: List[ModalModeInfo] = []
        for idx_m, lam in enumerate(eigenvalues, start=1):
            if lam is None or lam <= 1.0e-12:
                continue
            omega = math.sqrt(float(lam))
            period_s = (2.0 * math.pi) / omega
            freq_hz = 1.0 / period_s

            L_x = 0.0
            L_y = 0.0
            M_gen = 0.0
            for ntag, mn in info.nodal_masses_kg.items():
                if mn <= 0.0:
                    continue
                ux = float(ops.nodeEigenvector(ntag, idx_m, 1))
                uy = float(ops.nodeEigenvector(ntag, idx_m, 2))
                uz = float(ops.nodeEigenvector(ntag, idx_m, 3))
                rx = float(ops.nodeEigenvector(ntag, idx_m, 4))
                ry = float(ops.nodeEigenvector(ntag, idx_m, 5))
                rz = float(ops.nodeEigenvector(ntag, idx_m, 6))
                rot_m = 1.0e-6 * mn
                L_x += mn * ux
                L_y += mn * uy
                M_gen += mn * (ux * ux + uy * uy + uz * uz) + rot_m * (rx * rx + ry * ry + rz * rz)

            eff_x_kg = (L_x * L_x / M_gen) if M_gen > 1.0e-15 else 0.0
            eff_y_kg = (L_y * L_y / M_gen) if M_gen > 1.0e-15 else 0.0
            ux_rat = eff_x_kg / max(total_mass_kg, 1.0e-12)
            uy_rat = eff_y_kg / max(total_mass_kg, 1.0e-12)

            if ux_rat >= uy_rat and ux_rat >= 0.10:
                dom = "Traslacional X"
            elif uy_rat > ux_rat and uy_rat >= 0.10:
                dom = "Traslacional Y"
            else:
                dom = "Torsional RZ"

            eff_x_ton = eff_x_kg / 1000.0
            eff_y_ton = eff_y_kg / 1000.0
            modes_info.append(
                ModalModeInfo(
                    mode_number=idx_m,
                    period_s=period_s,
                    frequency_hz=freq_hz,
                    ux_mass_ratio=ux_rat,
                    uy_mass_ratio=uy_rat,
                    eff_mass_x_ton=eff_x_ton,
                    eff_mass_y_ton=eff_y_ton,
                    unit_1g_shear_x_tonf=eff_x_ton,
                    unit_1g_shear_y_tonf=eff_y_ton,
                    unit_1g_shear_x_kn=(eff_x_kg * GRAVITY_M_S2) / 1000.0,
                    unit_1g_shear_y_kn=(eff_y_kg * GRAVITY_M_S2) / 1000.0,
                    dominant_motion=dom,
                )
            )

        ops.wipe()
        return total_mass_ton, stories_info, modes_info

    def evaluate_seed_model(self) -> PreEvaluationSummary:
        """Ejecuta la pre-evaluación completa sobre `x_0` con amplificador = 1 en X e Y."""
        x0 = self.catalog.get_initial_vector()
        init_secs = {
            v.group_id: v.catalog_names[int(x0[v.index])]
            for v in self.catalog.variables
        }

        mass_ton, stories_info, modes_info = self.compute_modal_properties(x0)
        weight_tonf = mass_ton
        weight_kn = mass_ton * GRAVITY_M_S2

        # Identificar modo fundamental traslacional en X y en Y (mayor masa efectiva)
        if modes_info:
            best_mx = max(modes_info, key=lambda m: m.ux_mass_ratio)
            best_my = max(modes_info, key=lambda m: m.uy_mass_ratio)
        else:
            dummy = ModalModeInfo(1, 0.0, 0.0, 1.0, 1.0, mass_ton, mass_ton, weight_tonf, weight_tonf, weight_kn, weight_kn, "N/A")
            best_mx, best_my = dummy, dummy

        # Pushover unidireccional en X con amplificador = 1.0
        cfg_x = PushoverConfig(
            direction="X",
            normative_amplifier=1.0,
            amplifier_x=1.0,
            amplifier_y=1.0,
            demand_reference="weight",
            enforce_min_base_shear=False,
            height_exponent_k=self.height_exponent_k,
            target_drift_ratio=self.target_drift_ratio,
            num_steps_m=self.num_steps_m,
            pdelta=self.pdelta,
        )
        res_x = PushoverRunner(self.model, self.catalog, cfg_x).evaluate(x0, eval_id="preeval_X")

        # Pushover unidireccional en Y con amplificador = 1.0
        cfg_y = PushoverConfig(
            direction="Y",
            normative_amplifier=1.0,
            amplifier_x=1.0,
            amplifier_y=1.0,
            demand_reference="weight",
            enforce_min_base_shear=False,
            height_exponent_k=self.height_exponent_k,
            target_drift_ratio=self.target_drift_ratio,
            num_steps_m=self.num_steps_m,
            pdelta=self.pdelta,
        )
        res_y = PushoverRunner(self.model, self.catalog, cfg_y).evaluate(x0, eval_id="preeval_Y")

        vy_x_tonf = res_x.bilinear.v_y_kn / GRAVITY_M_S2
        vmax_x_tonf = res_x.bilinear.v_max_kn / GRAVITY_M_S2
        vy_y_tonf = res_y.bilinear.v_y_kn / GRAVITY_M_S2
        vmax_y_tonf = res_y.bilinear.v_max_kn / GRAVITY_M_S2

        dir_x = DirectionCapacitySummary(
            direction="X",
            unit_amplifier_used=1.0,
            static_unit_shear_tonf=weight_tonf,
            static_unit_shear_kn=weight_kn,
            modal_fundamental_mode=best_mx.mode_number,
            period_t_s=best_mx.period_s,
            modal_mass_ratio=best_mx.ux_mass_ratio,
            modal_unit_1g_shear_tonf=best_mx.unit_1g_shear_x_tonf,
            modal_unit_1g_shear_kn=best_mx.unit_1g_shear_x_kn,
            modal_unit_1ms2_shear_tonf=best_mx.unit_1g_shear_x_tonf / GRAVITY_M_S2,
            modal_unit_1ms2_shear_kn=best_mx.eff_mass_x_ton,
            pushover_status=res_x.status,
            pushover_is_valid=res_x.is_valid,
            v_y_tonf=vy_x_tonf,
            v_y_kn=res_x.bilinear.v_y_kn,
            v_max_tonf=vmax_x_tonf,
            v_max_kn=res_x.bilinear.v_max_kn,
            vy_over_weight=res_x.bilinear.v_y_kn / max(weight_kn, 1.0e-9),
            vmax_over_weight=res_x.bilinear.v_max_kn / max(weight_kn, 1.0e-9),
            delta_y_m=res_x.bilinear.delta_y_m,
            delta_u_m=res_x.bilinear.delta_u_m,
            ductility_mu=res_x.ductility_mu,
            converged_steps=res_x.converged_steps,
        )

        dir_y = DirectionCapacitySummary(
            direction="Y",
            unit_amplifier_used=1.0,
            static_unit_shear_tonf=weight_tonf,
            static_unit_shear_kn=weight_kn,
            modal_fundamental_mode=best_my.mode_number,
            period_t_s=best_my.period_s,
            modal_mass_ratio=best_my.uy_mass_ratio,
            modal_unit_1g_shear_tonf=best_my.unit_1g_shear_y_tonf,
            modal_unit_1g_shear_kn=best_my.unit_1g_shear_y_kn,
            modal_unit_1ms2_shear_tonf=best_my.unit_1g_shear_y_tonf / GRAVITY_M_S2,
            modal_unit_1ms2_shear_kn=best_my.eff_mass_y_ton,
            pushover_status=res_y.status,
            pushover_is_valid=res_y.is_valid,
            v_y_tonf=vy_y_tonf,
            v_y_kn=res_y.bilinear.v_y_kn,
            v_max_tonf=vmax_y_tonf,
            v_max_kn=res_y.bilinear.v_max_kn,
            vy_over_weight=res_y.bilinear.v_y_kn / max(weight_kn, 1.0e-9),
            vmax_over_weight=res_y.bilinear.v_max_kn / max(weight_kn, 1.0e-9),
            delta_y_m=res_y.bilinear.delta_y_m,
            delta_u_m=res_y.bilinear.delta_u_m,
            ductility_mu=res_y.ductility_mu,
            converged_steps=res_y.converged_steps,
        )

        mu_min = min(res_x.ductility_mu, res_y.ductility_mu) if (res_x.is_valid and res_y.is_valid) else 0.0

        return PreEvaluationSummary(
            e2k_path=self.model.source_path,
            total_height_m=self.model.total_height_m,
            n_stories=max(1, len(self.model.stories_bottom_up) - 1),
            dimension_n=self.catalog.dimension,
            initial_sections_by_group=init_secs,
            seismic_mass_ton=mass_ton,
            seismic_weight_tonf=weight_tonf,
            seismic_weight_kn=weight_kn,
            height_exponent_k=self.height_exponent_k,
            stories=stories_info,
            modes=modes_info,
            direction_x=dir_x,
            direction_y=dir_y,
            critical_ductility_mu_min=mu_min,
        )

    @staticmethod
    def save_json(summary: PreEvaluationSummary, out_path: str | Path) -> Path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(asdict(summary), indent=2, ensure_ascii=False), encoding="utf-8")
        return p


def format_pre_evaluation_report(s: PreEvaluationSummary) -> str:
    """Construye una tabla consolidada legible en consola con todas las métricas de pre-evaluación."""
    lines: List[str] = []
    sep = "=" * 90
    lines.append(sep)
    lines.append("PRE-EVALUACION DEL MODELO SEMILLA (.e2k SIN ITERAR | AMPLIFICADOR = 1.0 EN X E Y)")
    lines.append(sep)
    lines.append(f"Archivo .e2k         : {s.e2k_path}")
    lines.append(f"Niveles / Altura H   : {s.n_stories} niveles | H_total = {s.total_height_m:.2f} m")
    lines.append(f"Variables VAR (R^n)  : n = {s.dimension_n}")
    lines.append(
        f"Peso Sismico Total P : {s.seismic_weight_tonf:.3f} tonf  ({s.seismic_weight_kn:.2f} kN)  "
        f"[Masa M = {s.seismic_mass_ton:.3f} ton]"
    )
    lines.append("-" * 90)
    lines.append("1) DISTRIBUCION DE PESO SISMICO Y PATRON LATERAL NORMALIZADO POR NIVEL (amp = 1.0)")
    lines.append(f"  {'Nivel':<12} | {'Elev [m]':>9} | {'Masa [ton]':>11} | {'Peso P_i [tonf]':>15} | {'Peso P_i [kN]':>13} | {'Factor w_i':>10}")
    lines.append("  " + "-" * 84)
    for st in s.stories:
        lines.append(
            f"  {st.story_name:<12} | {st.elev_m:>9.2f} | {st.mass_ton:>11.3f} | "
            f"{st.weight_tonf:>15.3f} | {st.weight_kn:>13.2f} | {st.lateral_pattern_share:>10.4f}"
        )

    lines.append("-" * 90)
    lines.append("2) ANALISIS MODAL (EIGEN) Y CORTANTES MODALES UNITARIAS (estilo DEVX/DEVY)")
    lines.append(
        f"  {'Modo':>4} | {'T [s]':>8} | {'%Masa UX':>9} | {'%Masa UY':>9} | "
        f"{'V_mod_X (1g) [tonf]':>19} | {'V_mod_Y (1g) [tonf]':>19} | {'Movimiento':<15}"
    )
    lines.append("  " + "-" * 86)
    for m in s.modes[:6]:
        lines.append(
            f"  {m.mode_number:>4d} | {m.period_s:>8.4f} | {100.0*m.ux_mass_ratio:>8.2f}% | "
            f"{100.0*m.uy_mass_ratio:>8.2f}% | {m.unit_1g_shear_x_tonf:>19.3f} | "
            f"{m.unit_1g_shear_y_tonf:>19.3f} | {m.dominant_motion:<15}"
        )

    lines.append("-" * 90)
    lines.append("3) RESUMEN CONSOLIDADO POR DIRECCION (AMPLIFICADOR = 1.0 EN AMBAS DIRECCIONES)")
    dx, dy = s.direction_x, s.direction_y
    lines.append(f"  {'Metrica':<44} | {'Direccion X':>20} | {'Direccion Y':>20}")
    lines.append("  " + "-" * 88)
    lines.append(
        f"  {'Periodo fundamental traslacional T [s]':<44} | "
        f"{dx.period_t_s:>13.4f} (M{dx.modal_fundamental_mode}) | {dy.period_t_s:>13.4f} (M{dy.modal_fundamental_mode})"
    )
    lines.append(
        f"  {'Masa participativa modo fundamental [%]':<44} | "
        f"{100.0*dx.modal_mass_ratio:>19.2f}% | {100.0*dy.modal_mass_ratio:>19.2f}%"
    )
    lines.append(
        f"  {'Cortante estatica unitaria (amp=1) [tonf]':<44} | "
        f"{dx.static_unit_shear_tonf:>20.3f} | {dy.static_unit_shear_tonf:>20.3f}"
    )
    lines.append(
        f"  {'Cortante estatica unitaria (amp=1) [kN]':<44} | "
        f"{dx.static_unit_shear_kn:>20.2f} | {dy.static_unit_shear_kn:>20.2f}"
    )
    lines.append(
        f"  {'Cortante modal unitaria (Sa=1g) [tonf]':<44} | "
        f"{dx.modal_unit_1g_shear_tonf:>20.3f} | {dy.modal_unit_1g_shear_tonf:>20.3f}"
    )
    lines.append(
        f"  {'Cortante modal unitaria (Sa=1 m/s2) [tonf]':<44} | "
        f"{dx.modal_unit_1ms2_shear_tonf:>20.3f} | {dy.modal_unit_1ms2_shear_tonf:>20.3f}"
    )
    lines.append(
        f"  {'Capacidad Pushover de fluencia V_y [tonf]':<44} | "
        f"{dx.v_y_tonf:>20.3f} | {dy.v_y_tonf:>20.3f}"
    )
    lines.append(
        f"  {'Capacidad Pushover maxima V_max [tonf]':<44} | "
        f"{dx.v_max_tonf:>20.3f} | {dy.v_max_tonf:>20.3f}"
    )
    lines.append(
        f"  {'Coeficiente resistente V_y / P [-]':<44} | "
        f"{dx.vy_over_weight:>20.4f} | {dy.vy_over_weight:>20.4f}"
    )
    lines.append(
        f"  {'Desplazamiento fluencia / ultimo [cm]':<44} | "
        f"{100*dx.delta_y_m:>7.2f} / {100*dx.delta_u_m:>7.2f} | {100*dy.delta_y_m:>7.2f} / {100*dy.delta_u_m:>7.2f}"
    )
    lines.append(
        f"  {'Ductilidad global mu = Delta_u / Delta_y':<44} | "
        f"{dx.ductility_mu:>20.3f} | {dy.ductility_mu:>20.3f}"
    )
    lines.append("  " + "-" * 88)
    lines.append(f"  Ductilidad critica inicial min(mu_x, mu_y) = {s.critical_ductility_mu_min:.3f}")
    lines.append("-" * 90)
    lines.append("4) COMO CONFIGURAR TUS AMPLIFICADORES EN EL JSON (SIN ATARTE A NINGUNA NORMA)")
    lines.append("   Calcula con tu norma (ej. E.030 ZUCS/R, ASCE 7, EC8) tus cortantes estaticas V_norma_X y V_norma_Y:")
    lines.append(
        f'   - Modo por defecto ("demand_reference": "weight", V_ref = P = {s.seismic_weight_tonf:.3f} tonf):'
    )
    lines.append(
        f"       amplifier_x = V_norma_X [tonf] / {s.seismic_weight_tonf:.3f}   (equivale directo a tu coef. basal Cs_x, ej. Z*U*Cx*S/Rx)"
    )
    lines.append(
        f"       amplifier_y = V_norma_Y [tonf] / {s.seismic_weight_tonf:.3f}   (equivale directo a tu coef. basal Cs_y, ej. Z*U*Cy*S/Ry)"
    )
    lines.append(
        '   - Modo modal unitario ("demand_reference": "modal_1g", estilo DEVX/DEVY):'
    )
    lines.append(
        f"       amplifier_x = V_norma_X [tonf] / {dx.modal_unit_1g_shear_tonf:.3f}"
    )
    lines.append(
        f"       amplifier_y = V_norma_Y [tonf] / {dy.modal_unit_1g_shear_tonf:.3f}"
    )
    lines.append(sep)
    return "\n".join(lines)
