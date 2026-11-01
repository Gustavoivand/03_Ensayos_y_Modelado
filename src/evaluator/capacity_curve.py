"""Procesamiento de la curva de capacidad Pushover e idealización bilineal.

A partir de los estados registrados (Delta, V_b) en R^{m x 2}, construye la
representación bilineal por equivalencia de energías (áreas iguales bajo la
curva real y la idealización elastoplástica hasta Delta_u) y obtiene la
ductilidad global mu(x) = Delta_u(x) / Delta_y(x).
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


def idealize_capacity_curve(
    disp_m: np.ndarray,
    base_shear_kn: np.ndarray,
    ultimate_drop_ratio: float = 0.80,
) -> BilinearCapacityResult:
    """Idealiza bilinealmente la curva de capacidad (Delta, V_b) por igualdad de áreas.

    Criterios:
    1. Desplazamiento último `Delta_u`: primer desplazamiento post-pico donde el
       cortante basal cae al `ultimate_drop_ratio * V_max` (típicamente 0.80 V_max),
       o el último estado convergente si la degradación no alcanza el 20%.
    2. Rigidez efectiva secante `K_e`: secante de la curva real al `0.60 * V_y`
       ajustada iterativamente para igualar la energía disipada hasta `Delta_u`.
    3. Ductilidad global: `mu = Delta_u / Delta_y`.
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
    d = np.concatenate(([0.0], d_raw - d_raw[0] if d_raw[0] < 0 else d_raw))
    v = np.concatenate(([0.0], v_raw))

    keep = [0]
    for i in range(1, d.size):
        if d[i] > d[keep[-1]] + 1e-8 and np.isfinite(v[i]):
            keep.append(i)

    d = d[keep]
    v = np.maximum(0.0, v[keep])

    if d.size < 4 or np.max(v) <= 1.0e-3:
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

    # 1. Identificar desplazamiento último Delta_u (caída al 80% de V_max post-pico)
    v_thresh = ultimate_drop_ratio * v_max
    delta_u = float(d[-1])
    idx_u = d.size - 1

    for j in range(idx_peak + 1, d.size):
        if v[j] <= v_thresh:
            # Interpolación lineal exacta del cruce con 0.80 * V_max
            v_prev, v_curr = v[j - 1], v[j]
            d_prev, d_curr = d[j - 1], d[j]
            if abs(v_prev - v_curr) > 1e-9:
                frac = (v_prev - v_thresh) / (v_prev - v_curr)
                delta_u = float(d_prev + np.clip(frac, 0.0, 1.0) * (d_curr - d_prev))
            else:
                delta_u = float(d_curr)
            idx_u = j
            break

    # Recortar curva real exactamente hasta Delta_u para integrar área real A_real
    mask_u = d < delta_u - 1e-9
    d_trunc = np.append(d[mask_u], delta_u)
    v_at_du = float(np.interp(delta_u, d, v))
    v_trunc = np.append(v[mask_u], v_at_du)

    area_real = float(np.trapezoid(v_trunc, d_trunc))
    if area_real <= 1e-9 or delta_u <= 1e-6:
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
        )

    # 2. Ajuste iterativo FEMA-356 / equilibrio de energías:
    # Área bilineal elastoplástica perfecta: A_bil = V_y * Delta_u - 0.5 * V_y * Delta_y
    # con rigidez efectiva K_e leída como secante en 0.60 * V_y.
    v_y = 0.90 * v_max
    k_init_tangent = float(v_trunc[1] / max(d_trunc[1], 1e-9))

    for _ in range(15):
        v_60 = 0.60 * v_y
        # Buscar primer cruce ascendente con 0.60 * V_y
        d_60 = 0.0
        for k in range(1, d_trunc.size):
            if v_trunc[k] >= v_60:
                v0, v1 = v_trunc[k - 1], v_trunc[k]
                d0, d1 = d_trunc[k - 1], d_trunc[k]
                alpha = (v_60 - v0) / max(v1 - v0, 1e-9)
                d_60 = float(d0 + np.clip(alpha, 0.0, 1.0) * (d1 - d0))
                break
        k_eff = (v_60 / d_60) if d_60 > 1e-8 else k_init_tangent
        k_eff = max(k_eff, v_max / delta_u * 1.05)

        # Igualar áreas: A_real = V_y * Delta_u - V_y^2 / (2 * K_eff)
        # => V_y^2 - (2 * K_eff * Delta_u) * V_y + 2 * K_eff * A_real = 0
        disc = (k_eff * delta_u) ** 2 - 2.0 * k_eff * area_real
        if disc >= 0.0:
            v_y_new = k_eff * delta_u - np.sqrt(disc)
        else:
            v_y_new = 2.0 * area_real / delta_u
        v_y_new = float(np.clip(v_y_new, 0.50 * v_max, 1.05 * v_max))
        if abs(v_y_new - v_y) < 1e-5 * v_max:
            v_y = v_y_new
            break
        v_y = 0.5 * (v_y + v_y_new)

    # Calcular Delta_y final consistente con igualdad de áreas
    delta_y = float(2.0 * (delta_u - area_real / max(v_y, 1e-9)))
    if delta_y <= 1e-6 or delta_y >= delta_u:
        # Respaldo geométrico por rigidez secante al 60% de V_max
        v_60 = 0.60 * v_max
        d_60 = float(np.interp(v_60, v_trunc[: idx_peak + 1], d_trunc[: idx_peak + 1]))
        k_eff = v_60 / max(d_60, 1e-6)
        delta_y = v_y / max(k_eff, 1e-6)

    if delta_y <= 1e-6 or delta_u <= delta_y:
        return BilinearCapacityResult(
            is_valid=False,
            status="elastic_only_or_non_yielding",
            ductility_mu=1.0,
            delta_y_m=max(delta_y, 0.0),
            delta_u_m=delta_u,
            v_max_kn=v_max,
            v_y_kn=v_y,
            k_initial_kn_m=v_y / max(delta_y, 1e-6),
            energy_kn_m=area_real,
        )

    mu = float(delta_u / delta_y)
    return BilinearCapacityResult(
        is_valid=True,
        status="ok" if idx_u > idx_peak else "ok_target_reached",
        ductility_mu=mu,
        delta_y_m=delta_y,
        delta_u_m=delta_u,
        v_max_kn=v_max,
        v_y_kn=v_y,
        k_initial_kn_m=v_y / delta_y,
        energy_kn_m=area_real,
    )
