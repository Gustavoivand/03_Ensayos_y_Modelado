"""Procesamiento de la curva de capacidad Pushover e idealización bilineal.

A partir de los estados registrados (Delta, V_b) en R^{m x 2}, construye la
representación bilineal por equivalencia de energías (áreas iguales bajo la
curva real y la idealización elastoplástica hasta Delta_u) y obtiene la
ductilidad global mu(x) = Delta_u(x) / Delta_y(x).

Distingue explícitamente:
- Curvas puramente elásticas o sin fluencia identificable (`is_valid = False`,
  `status = "elastic_or_unidentified_yield"`, `ductility_mu = 1.0`).
- Curvas que alcanzan el estado último por degradación del 20% post-pico
  (`limit_state_reached = True`, `status = "ok_drop_20pct"`).
- Curvas inelásticas que alcanzan el tope de desplazamiento prescrito sin caer
  al 80% de `V_max` (`limit_state_reached = False`, `status = "ok_at_displacement_cap"`).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class BilinearCapacityResult:
    is_valid: bool
    status: str
    ductility_mu: float
    delta_y_m: float
    delta_u_m: float
    v_max_kn: float
    v_y_kn: float
    k_initial_kn_m: float
    energy_kn_m: float
    limit_state_reached: bool = False
    post_peak_end_ratio: float = 1.0
    area_residual_rel: float = 0.0


def _first_ascending_crossing(d: np.ndarray, v: np.ndarray, v_target: float) -> float:
    """Interpola el primer desplazamiento positivo donde `v` alcanza `v_target`."""
    for k in range(1, d.size):
        if v[k] >= v_target:
            v0, v1 = float(v[k - 1]), float(v[k])
            d0, d1 = float(d[k - 1]), float(d[k])
            if abs(v1 - v0) > 1.0e-12:
                alpha = (v_target - v0) / (v1 - v0)
                return float(d0 + np.clip(alpha, 0.0, 1.0) * (d1 - d0))
            return d1
    return 0.0


def idealize_capacity_curve(
    disp_m: np.ndarray,
    base_shear_kn: np.ndarray,
    ultimate_drop_ratio: float = 0.80,
    min_stiffness_ratio: float = 1.05,
    min_plastic_energy_ratio: float = 1.025,
) -> BilinearCapacityResult:
    """Idealiza bilinealmente la curva de capacidad `(Delta, V_b)` por igualdad de áreas.

    Criterios:
    1. Desplazamiento último `Delta_u`: primer desplazamiento post-pico donde el
       cortante basal cae a `ultimate_drop_ratio * V_max` (`limit_state_reached = True`),
       o el último estado convergente suministrado (`limit_state_reached = False`).
    2. Verificación previa de no linealidad real: exige degradación de rigidez secante
       (`K_60 / (V_max / Delta_u) > min_stiffness_ratio`) y exceso de energía disipada
       sobre el triángulo secante (`A_real / (0.5 * V_max * Delta_u) > min_plastic_energy_ratio`).
       Una respuesta lineal elástica devuelve `is_valid = False` y `ductility_mu = 1.0`.
    3. Rigidez efectiva secante `K_e` en `0.60 * V_y` ajustada sin pisos artificiales
       para igualar exactamente la energía hasta `Delta_u`, verificando residuo de área.
    """
    d_raw = np.asarray(disp_m, dtype=float).ravel()
    v_raw = np.asarray(base_shear_kn, dtype=float).ravel()

    if d_raw.size < 4 or v_raw.size != d_raw.size:
        return BilinearCapacityResult(
            is_valid=False,
            status="insufficient_points",
            ductility_mu=0.0,
            delta_y_m=0.0,
            delta_u_m=0.0,
            v_max_kn=0.0,
            v_y_kn=0.0,
            k_initial_kn_m=0.0,
            energy_kn_m=0.0,
        )

    # Asegurar origen en (0, 0) y desplazamientos estrictamente crecientes
    d_shifted = d_raw - d_raw[0] if d_raw[0] < 0.0 else d_raw
    d = np.concatenate(([0.0], d_shifted))
    v = np.concatenate(([0.0], v_raw))

    keep = [0]
    for i in range(1, d.size):
        if d[i] > d[keep[-1]] + 1.0e-8 and np.isfinite(v[i]):
            keep.append(i)

    d = d[keep]
    v = np.maximum(0.0, v[keep])

    if d.size < 4 or float(np.max(v)) <= 1.0e-3:
        return BilinearCapacityResult(
            is_valid=False,
            status="zero_or_degenerate_capacity",
            ductility_mu=0.0,
            delta_y_m=0.0,
            delta_u_m=0.0,
            v_max_kn=0.0,
            v_y_kn=0.0,
            k_initial_kn_m=0.0,
            energy_kn_m=0.0,
        )

    idx_peak = int(np.argmax(v))
    v_max = float(v[idx_peak])

    # 1. Identificar desplazamiento último Delta_u (cruce real con 0.80 * V_max post-pico)
    v_thresh = ultimate_drop_ratio * v_max
    delta_u = float(d[-1])
    limit_state_reached = False

    for j in range(idx_peak + 1, d.size):
        if v[j] <= v_thresh:
            v_prev, v_curr = float(v[j - 1]), float(v[j])
            d_prev, d_curr = float(d[j - 1]), float(d[j])
            if abs(v_prev - v_curr) > 1.0e-9:
                frac = (v_prev - v_thresh) / (v_prev - v_curr)
                delta_u = float(d_prev + np.clip(frac, 0.0, 1.0) * (d_curr - d_prev))
            else:
                delta_u = d_curr
            limit_state_reached = True
            break

    # Recortar curva real exactamente hasta Delta_u para integrar área real A_real
    mask_u = d < delta_u - 1.0e-9
    d_trunc = np.append(d[mask_u], delta_u)
    v_at_du = float(np.interp(delta_u, d, v))
    v_trunc = np.append(v[mask_u], v_at_du)
    post_peak_end_ratio = v_at_du / max(v_max, 1.0e-12)

    area_real = float(np.trapezoid(v_trunc, d_trunc))
    if area_real <= 1.0e-9 or delta_u <= 1.0e-6:
        return BilinearCapacityResult(
            is_valid=False,
            status="invalid_area",
            ductility_mu=0.0,
            delta_y_m=0.0,
            delta_u_m=delta_u,
            v_max_kn=v_max,
            v_y_kn=0.0,
            k_initial_kn_m=0.0,
            energy_kn_m=0.0,
            limit_state_reached=limit_state_reached,
            post_peak_end_ratio=post_peak_end_ratio,
        )

    # 2. Detección explícita de respuesta elástica o sin fluencia identificable (H01)
    k_sec_peak_u = v_max / delta_u
    d_60_peak = _first_ascending_crossing(d_trunc, v_trunc, 0.60 * v_max)
    k_init_tangent = float(v_trunc[1] / max(d_trunc[1], 1.0e-9))
    k_60_peak = (0.60 * v_max / d_60_peak) if d_60_peak > 1.0e-8 else k_init_tangent

    area_linear_triangle = 0.5 * v_max * delta_u
    plastic_energy_ratio = area_real / max(area_linear_triangle, 1.0e-12)

    if (
        k_60_peak <= min_stiffness_ratio * k_sec_peak_u
        or plastic_energy_ratio <= min_plastic_energy_ratio
    ):
        return BilinearCapacityResult(
            is_valid=False,
            status="elastic_or_unidentified_yield",
            ductility_mu=1.0,
            delta_y_m=delta_u,
            delta_u_m=delta_u,
            v_max_kn=v_max,
            v_y_kn=v_max,
            k_initial_kn_m=k_60_peak,
            energy_kn_m=area_real,
            limit_state_reached=limit_state_reached,
            post_peak_end_ratio=post_peak_end_ratio,
            area_residual_rel=0.0,
        )

    # 3. Ajuste iterativo FEMA-356 por igualdad de energías (sin pisos artificiales sobre K_eff)
    v_y = 0.90 * v_max
    k_eff = k_60_peak

    for _ in range(25):
        v_60 = 0.60 * v_y
        d_60 = _first_ascending_crossing(d_trunc, v_trunc, v_60)
        k_eff = (v_60 / d_60) if d_60 > 1.0e-8 else k_init_tangent

        if k_eff <= 1.001 * (v_y / delta_u):
            break

        disc = (k_eff * delta_u) ** 2 - 2.0 * k_eff * area_real
        if disc >= 0.0:
            v_y_new = k_eff * delta_u - float(np.sqrt(disc))
        else:
            v_y_new = 2.0 * area_real / delta_u

        v_y_new = float(np.clip(v_y_new, 0.50 * v_max, 1.05 * v_max))
        if abs(v_y_new - v_y) < 1.0e-6 * v_max:
            v_y = v_y_new
            break
        v_y = 0.5 * (v_y + v_y_new)

    # Desplazamiento de fluencia por equivalencia de áreas y verificación de consistencia
    delta_y = float(2.0 * (delta_u - area_real / max(v_y, 1.0e-9)))
    area_bil = v_y * delta_u - 0.5 * v_y * max(delta_y, 0.0)
    area_res_rel = abs(area_bil - area_real) / max(area_real, 1.0e-12)

    if (
        delta_y <= 1.0e-6
        or delta_u <= 1.02 * delta_y
        or area_res_rel > 0.02
    ):
        return BilinearCapacityResult(
            is_valid=False,
            status="elastic_or_unidentified_yield",
            ductility_mu=1.0,
            delta_y_m=max(delta_y, 0.0),
            delta_u_m=delta_u,
            v_max_kn=v_max,
            v_y_kn=v_y,
            k_initial_kn_m=v_y / max(delta_y, 1.0e-6),
            energy_kn_m=area_real,
            limit_state_reached=limit_state_reached,
            post_peak_end_ratio=post_peak_end_ratio,
            area_residual_rel=area_res_rel,
        )

    mu = float(delta_u / delta_y)
    status_str = "ok_drop_20pct" if limit_state_reached else "ok_at_displacement_cap"

    return BilinearCapacityResult(
        is_valid=True,
        status=status_str,
        ductility_mu=mu,
        delta_y_m=delta_y,
        delta_u_m=delta_u,
        v_max_kn=v_max,
        v_y_kn=v_y,
        k_initial_kn_m=v_y / delta_y,
        energy_kn_m=area_real,
        limit_state_reached=limit_state_reached,
        post_peak_end_ratio=post_peak_end_ratio,
        area_residual_rel=area_res_rel,
    )
