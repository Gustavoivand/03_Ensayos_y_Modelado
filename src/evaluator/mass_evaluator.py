"""Evaluador de la función sencilla (barata): Masa sísmica del modelo en OpenSeesPy.

Permite obtener la masa del modelo directamente desde el dominio de OpenSeesPy
(`ops.nodeMass`) sin ejecutar ningún análisis estructural no lineal, así como
evaluar lotes vectorizados con equivalencia exacta respecto a `ops.nodeMass`.
"""

from __future__ import annotations

from typing import Dict, Sequence
import numpy as np
import openseespy.opensees as ops

from ..importer.e2k_parser import E2KModel, GRAVITY_M_S2
from ..importer.section_catalog import SectionCatalog
from ..importer.opensees_builder import OpenSeesModelBuilder


class MassEvaluator:
    """Calcula la masa total sísmica M(x) en toneladas (1000 kg) y kilogramos."""

    def __init__(
        self,
        model: E2KModel,
        catalog: SectionCatalog,
        builder: OpenSeesModelBuilder,
    ) -> None:
        self.model = model
        self.catalog = catalog
        self.builder = builder

        # Precomputar pesos lineales tributarios a nodos libres sobre la base
        # para garantizar equivalencia exacta (< 1e-12) con `ops.nodeMass` en lotes grandes.
        self._base_fixed_mass_kg = 0.0
        self._free_node_flags: Dict[int, bool] = {}

        for tag, nd in self.model.nodes.items():
            is_free = not any(r == 1 for r in nd.restraints[:2])
            self._free_node_flags[tag] = is_free
            if is_free:
                self._base_fixed_mass_kg += nd.extra_mass_kg
                for lc, fz in nd.point_loads_fz_n.items():
                    if fz < 0.0 and lc in self.model.mass_source_load_mults:
                        self._base_fixed_mass_kg += (
                            abs(fz) * self.model.mass_source_load_mults[lc] / GRAVITY_M_S2
                        )

        # Contribución de elementos fijos y cargas distribuidas independientes de secciones VAR
        self._var_option_mass_kg: list[np.ndarray] = []

        for etag in self.catalog.fixed_frame_tags:
            fr = self.model.frames[etag]
            sec = self.model.sections[fr.initial_section]
            mat = self.model.materials[sec.material_name]
            m_self = (
                mat.rho_kg_m3 * sec.area_m2 * fr.length_m
                if self.model.include_element_mass
                else 0.0
            )
            m_loads = self._frame_load_mass_kg(fr)
            m_tot = m_self + m_loads
            if self._free_node_flags[fr.node_i_tag]:
                self._base_fixed_mass_kg += 0.5 * m_tot
            if self._free_node_flags[fr.node_j_tag]:
                self._base_fixed_mass_kg += 0.5 * m_tot

        for var in self.catalog.variables:
            # Las cargas muertas/vivas externas en estos frames suman a la base fija
            for etag in var.frame_tags:
                fr = self.model.frames[etag]
                m_loads = self._frame_load_mass_kg(fr)
                if self._free_node_flags[fr.node_i_tag]:
                    self._base_fixed_mass_kg += 0.5 * m_loads
                if self._free_node_flags[fr.node_j_tag]:
                    self._base_fixed_mass_kg += 0.5 * m_loads

            opt_masses = np.zeros(var.n_options, dtype=float)
            for opt_idx, sec_name in enumerate(var.catalog_names):
                if not self.model.include_element_mass:
                    continue
                sec = self.model.sections[sec_name]
                mat = self.model.materials[sec.material_name]
                acc = 0.0
                for etag in var.frame_tags:
                    fr = self.model.frames[etag]
                    m_self = mat.rho_kg_m3 * sec.area_m2 * fr.length_m
                    if self._free_node_flags[fr.node_i_tag]:
                        acc += 0.5 * m_self
                    if self._free_node_flags[fr.node_j_tag]:
                        acc += 0.5 * m_self
                opt_masses[opt_idx] = acc
            self._var_option_mass_kg.append(opt_masses)

    def _frame_load_mass_kg(self, fr) -> float:
        m_loads = 0.0
        for lc, w_val in fr.distributed_grav_loads_n_m.items():
            if lc in self.model.mass_source_load_mults:
                m_loads += (
                    w_val * self.model.mass_source_load_mults[lc] * fr.length_m
                ) / GRAVITY_M_S2
        return m_loads

    def evaluate_opensees_ton(self, x: Sequence[float] | np.ndarray) -> float:
        """Construye el modelo en OpenSeesPy (sin análisis) y extrae la masa total
        directamente mediante `ops.nodeMass` en toneladas métricas (1000 kg)."""
        self.builder.build(x)
        total_kg = 0.0
        for tag in ops.getNodeTags():
            total_kg += float(ops.nodeMass(tag, 1))
        ops.wipe()
        return total_kg / 1000.0

    def evaluate_fast_ton(self, x: Sequence[float] | np.ndarray) -> float:
        """Evaluación algebraica directa idéntica a `ops.nodeMass` en toneladas."""
        x_int = self.catalog.sanitize_vector(x)
        tot_kg = self._base_fixed_mass_kg
        for i, opt_idx in enumerate(x_int):
            tot_kg += float(self._var_option_mass_kg[i][int(opt_idx)])
        return tot_kg / 1000.0

    def evaluate_batch_ton(self, X: np.ndarray) -> np.ndarray:
        """Evaluación vectorizada en NumPy para poblaciones de candidatos en R^n."""
        X_arr = np.atleast_2d(X)
        low, high = self.catalog.bounds_int
        X_int = np.clip(np.rint(X_arr).astype(int), low, high)
        out = np.full(X_int.shape[0], self._base_fixed_mass_kg, dtype=float)
        for j in range(X_int.shape[1]):
            out += self._var_option_mass_kg[j][X_int[:, j]]
        return out / 1000.0
