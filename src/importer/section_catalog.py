"""Catálogo de secciones y parametrización del espacio de entrada R^n.

Separa las secciones importadas del archivo .e2k en:
- Secciones fijas (sin prefijo VAR).
- Universo VAR_C (columnas variables, ej. VAR-C_30X30-V1).
- Universo VAR_V (vigas variables, ej. VAR-V_25X45-V2).

Construye el vector de variables de entrada x in R^n soportando agrupación por
etiqueta de sección original ("section"), por nivel+sección ("story_section")
o independiente elemento por elemento ("frame").
"""

from __future__ import annotations

from dataclasses import dataclass
import itertools
from typing import Dict, List, Sequence, Tuple
import numpy as np

from .e2k_parser import E2KModel, SectionDef


def is_var_section(section_name: str) -> bool:
    """Determina si el nombre de la sección pertenece al conjunto variable VAR."""
    return section_name.strip().upper().startswith("VAR")


@dataclass
class VariableGroup:
    index: int
    group_id: str
    role: str  # "Column" -> universo VAR_C, "Beam" -> universo VAR_V
    frame_tags: List[int]
    initial_section: str
    catalog_names: List[str]

    @property
    def n_options(self) -> int:
        return len(self.catalog_names)


class SectionCatalog:
    """Gestiona los universos VAR_C y VAR_V y decodifica x in R^n."""

    def __init__(self, model: E2KModel, grouping_mode: str = "section") -> None:
        self.model = model
        self.grouping_mode = grouping_mode.lower().strip()
        if self.grouping_mode not in ("section", "story_section", "frame"):
            raise ValueError(
                f"grouping_mode inválido '{grouping_mode}'. Use 'section', 'story_section' o 'frame'."
            )

        self.fixed_sections: Dict[str, SectionDef] = {}
        var_c_list: List[SectionDef] = []
        var_v_list: List[SectionDef] = []

        for name, sec in model.sections.items():
            if is_var_section(name):
                up = name.upper()
                if sec.sec_role == "Beam" or "VAR-V" in up or "VAR_V" in up:
                    var_v_list.append(sec)
                else:
                    var_c_list.append(sec)
            else:
                self.fixed_sections[name] = sec

        # Ordenar físicamente por área bruta, peralte, cuantía de acero y nombre
        var_c_list.sort(
            key=lambda s: (
                round(s.area_m2, 6),
                round(s.depth_m, 4),
                round(s.num_bars * s.bar_area_m2, 7),
                s.name,
            )
        )
        var_v_list.sort(
            key=lambda s: (
                round(s.area_m2, 6),
                round(s.depth_m, 4),
                round(s.top_area_m2 + s.bot_area_m2, 7),
                s.name,
            )
        )

        self.var_c_names: List[str] = [s.name for s in var_c_list]
        self.var_v_names: List[str] = [s.name for s in var_v_list]

        self.variables: List[VariableGroup] = []
        self.fixed_frame_tags: List[int] = []
        self._build_variable_groups()

    def _build_variable_groups(self) -> None:
        grouped_frames: Dict[str, Tuple[str, str, List[int]]] = {}

        for etag in sorted(self.model.frames.keys()):
            fr = self.model.frames[etag]
            sec_name = fr.initial_section
            if not is_var_section(sec_name):
                self.fixed_frame_tags.append(etag)
                continue

            sec_obj = self.model.sections[sec_name]
            role = (
                "Beam"
                if (sec_obj.sec_role == "Beam" or fr.elem_type.upper() == "BEAM")
                else "Column"
            )

            if self.grouping_mode == "section":
                gid = f"SEC::{sec_name}"
            elif self.grouping_mode == "story_section":
                gid = f"{fr.story_name}::{sec_name}"
            else:  # "frame"
                gid = f"FRAME::{fr.tag}_{fr.story_name}_{fr.line_id}"

            if gid not in grouped_frames:
                grouped_frames[gid] = (role, sec_name, [])
            grouped_frames[gid][2].append(etag)

        for idx, (gid, (role, init_sec, ftags)) in enumerate(grouped_frames.items()):
            cat_names = self.var_v_names if role == "Beam" else self.var_c_names
            if not cat_names:
                raise RuntimeError(
                    f"El grupo '{gid}' requiere secciones del universo {'VAR_V' if role == 'Beam' else 'VAR_C'}, pero está vacío."
                )
            self.variables.append(
                VariableGroup(
                    index=idx,
                    group_id=gid,
                    role=role,
                    frame_tags=ftags,
                    initial_section=init_sec,
                    catalog_names=cat_names,
                )
            )

    @property
    def dimension(self) -> int:
        """Dimensión n del espacio de variables de decisión R^n."""
        return len(self.variables)

    @property
    def bounds_int(self) -> Tuple[np.ndarray, np.ndarray]:
        """Límites inferiores y superiores enteros [0, K_i - 1] para cada coordenada."""
        low = np.zeros(self.dimension, dtype=int)
        high = np.array([v.n_options - 1 for v in self.variables], dtype=int)
        return low, high

    @property
    def universe_size(self) -> int:
        """Cardinalidad total del universo combinatorio de configuraciones VAR."""
        total = 1
        for v in self.variables:
            total *= v.n_options
        return total

    def sanitize_vector(self, x: Sequence[float] | np.ndarray) -> np.ndarray:
        """Redondea y acota un vector en R^n a índices enteros válidos del catálogo VAR."""
        arr = np.asarray(x, dtype=float).ravel()
        if arr.size != self.dimension:
            raise ValueError(
                f"Se esperaba vector de dimensión {self.dimension}, se recibió {arr.size}."
            )
        low, high = self.bounds_int
        rounded = np.rint(arr).astype(int)
        return np.clip(rounded, low, high)

    def vector_key(self, x: Sequence[float] | np.ndarray) -> Tuple[int, ...]:
        """Clave inmutable (hashable) para caché y control de duplicados."""
        return tuple(int(v) for v in self.sanitize_vector(x))

    def get_initial_vector(self) -> np.ndarray:
        """Retorna el vector x_0 correspondiente a las secciones iniciales del .e2k."""
        x0 = np.zeros(self.dimension, dtype=int)
        for var in self.variables:
            if var.initial_section in var.catalog_names:
                x0[var.index] = var.catalog_names.index(var.initial_section)
            else:
                x0[var.index] = 0
        return x0

    def decode_frame_sections(self, x: Sequence[float] | np.ndarray) -> Dict[int, str]:
        """Traduce un vector x in R^n al diccionario completo {frame_tag: section_name}."""
        x_int = self.sanitize_vector(x)
        assignment: Dict[int, str] = {}

        for etag in self.fixed_frame_tags:
            assignment[etag] = self.model.frames[etag].initial_section

        for var in self.variables:
            chosen_idx = int(x_int[var.index])
            chosen_sec = var.catalog_names[chosen_idx]
            for etag in var.frame_tags:
                assignment[etag] = chosen_sec

        return assignment

    def encode_physical_features(self, X: np.ndarray) -> np.ndarray:
        """Codifica una matriz de diseños (N, n) con descriptores continuos normalizados
        además del índice ordinal, o devuelve la representación numérica en R^n.

        Por consistencia directa con f: R^n -> R^m, mantenemos las n coordenadas
        escaladas o enteras según se solicite; esta función entrega descriptores
        físicos enriquecidos (área y cuantía por variable) si se desea analizar.
        """
        X_arr = np.atleast_2d(X)
        N = X_arr.shape[0]
        feats = np.zeros((N, self.dimension * 3), dtype=float)
        for row_i in range(N):
            x_int = self.sanitize_vector(X_arr[row_i])
            for var in self.variables:
                sec = self.model.sections[var.catalog_names[int(x_int[var.index])]]
                steel_a = (
                    sec.top_area_m2 + sec.bot_area_m2
                    if var.role == "Beam"
                    else sec.num_bars * sec.bar_area_m2
                )
                base_col = var.index * 3
                feats[row_i, base_col] = float(x_int[var.index])
                feats[row_i, base_col + 1] = sec.area_m2
                feats[row_i, base_col + 2] = steel_a
        return feats

    def sample_random(
        self,
        n_samples: int,
        rng: np.random.Generator,
        exclude_keys: set[Tuple[int, ...]] | None = None,
    ) -> np.ndarray:
        """Muestrea configuraciones aleatorias uniformes sin repetición dentro del universo VAR."""
        exclude = set() if exclude_keys is None else set(exclude_keys)
        low, high = self.bounds_int
        samples: List[np.ndarray] = []
        max_attempts = max(1000, n_samples * 100)
        attempts = 0

        while len(samples) < n_samples and attempts < max_attempts:
            attempts += 1
            cand = np.array(
                [rng.integers(low[i], high[i] + 1) for i in range(self.dimension)],
                dtype=int,
            )
            key = tuple(int(v) for v in cand)
            if key not in exclude:
                exclude.add(key)
                samples.append(cand)

        if len(samples) < n_samples and self.universe_size <= 50_000:
            ranges = [range(int(low[i]), int(high[i]) + 1) for i in range(self.dimension)]
            rem = [pt for pt in itertools.product(*ranges) if pt not in exclude]
            if rem:
                perm = rng.permutation(len(rem))
                need = n_samples - len(samples)
                for idx_p in perm[:need]:
                    pt = rem[int(idx_p)]
                    exclude.add(pt)
                    samples.append(np.array(pt, dtype=int))

        if len(samples) < n_samples:
            raise RuntimeError(
                f"No fue posible generar {n_samples} diseños únicos (generados: {len(samples)})."
            )
        return np.vstack(samples)
