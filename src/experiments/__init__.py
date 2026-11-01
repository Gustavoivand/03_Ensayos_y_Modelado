"""Orquestación experimental y comparación controlada de los 3 métodos."""

from .runner import (
    BenchmarkRunner,
    ExperimentSummary,
    MethodRunData,
    compute_multiseed_common_reference_stats,
    compute_problem_fingerprint,
)

__all__ = [
    "BenchmarkRunner",
    "ExperimentSummary",
    "MethodRunData",
    "compute_multiseed_common_reference_stats",
    "compute_problem_fingerprint",
]
