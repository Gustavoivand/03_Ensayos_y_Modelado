"""Módulo de optimización multiobjetivo, geometría de Pareto y métricas desde cero."""

from .pareto import (
    dominates,
    non_dominated_indices,
    non_dominated_filter,
    normalize_objectives,
)
from .nsga2 import NSGA2Config, NSGA2Optimizer, NSGA2Result
from .geometry import (
    ParetoGeometryAnalysis,
    analyze_pareto_geometry_and_select,
    lower_convex_hull_indices,
    point_to_segment_distance,
)
from .metrics import hypervolume_2d, igd, igd_plus

__all__ = [
    "dominates",
    "non_dominated_indices",
    "non_dominated_filter",
    "normalize_objectives",
    "NSGA2Config",
    "NSGA2Optimizer",
    "NSGA2Result",
    "ParetoGeometryAnalysis",
    "analyze_pareto_geometry_and_select",
    "lower_convex_hull_indices",
    "point_to_segment_distance",
    "hypervolume_2d",
    "igd",
    "igd_plus",
]
