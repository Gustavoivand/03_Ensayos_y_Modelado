"""Orquestador experimental de los 3 métodos bajo presupuesto limitado.

Compara en igualdad estricta de condiciones (misma muestra inicial n_0 >= 10,
mismo dominio de secciones VAR, mismo evaluador OpenSeesPy y mismo presupuesto B):
1. `Active_Pareto_Geometry` (Método Propuesto): Surrogate Random Forest (70% train /
   30% val) + NSGA-II con dominancia restringida de Deb (2002) + adquisición
   geométrica (Knee Point si es convexo; punto más alejado a la cuerda
   Knee-ConvexGap e inversión en R^n si no es convexo) + exploración periódica.
2. `Pure_Random_Search` (Control Aleatorio): Agregación 100% aleatoria uniforme fuera
   de las n_0 pruebas iniciales compartidas.
3. `Direct_NSGA2` (Metaheurística Directa): NSGA-II con dominancia restringida de Deb
   operando directamente contra OpenSeesPy con la misma población inicial n_0 y
   el mismo presupuesto B.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import csv
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
import time
from typing import Any, Dict, List, Optional, Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..evaluator.capacity_curve import BilinearCapacityResult
from ..evaluator.mass_evaluator import MassEvaluator
from ..evaluator.pre_evaluator import ModelPreEvaluator
from ..evaluator.pushover_runner import PushoverConfig, PushoverResult, PushoverRunner
from ..importer.e2k_parser import parse_e2k_file
from ..importer.section_catalog import SectionCatalog
from ..ml.random_forest import RandomForestRegressorScratch
from ..optimization.geometry import analyze_pareto_geometry_and_select
from ..optimization.metrics import hypervolume_2d, igd, igd_plus
from ..optimization.nsga2 import NSGA2Config, NSGA2Optimizer
from ..optimization.pareto import non_dominated_filter, normalize_objectives


EVALUATOR_SCHEMA_VERSION = "2.3.0"


def compute_sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def compute_code_fingerprint(base_dir: Path) -> str:
    src_dir = base_dir / "src"
    h = hashlib.sha256()
    if src_dir.exists():
        for py_file in sorted(src_dir.rglob("*.py")):
            rel = py_file.relative_to(base_dir).as_posix()
            h.update(rel.encode("utf-8"))
            h.update(b"\0")
            h.update(py_file.read_bytes())
            h.update(b"\0")
    return h.hexdigest()


def compute_problem_fingerprint(config: Dict[str, Any], base_dir: Path) -> Dict[str, str]:
    """Calcula huellas SHA-256 deterministas del modelo .e2k, código fuente y configuración."""
    e2k_rel = config.get("problem_source_path", config.get("e2k_path"))
    e2k_path = Path(e2k_rel) if Path(e2k_rel).is_absolute() else (base_dir / e2k_rel)
    e2k_sha = compute_sha256_file(e2k_path)
    code_sha = compute_code_fingerprint(base_dir)

    push_raw = config.get("pushover", {})
    amp_x = push_raw.get("amplifier_x")
    amp_y = push_raw.get("amplifier_y")
    default_ref = "weight" if (amp_x is not None or amp_y is not None) else "legacy_unit_n"

    canonical_payload = {
        "schema_version": EVALUATOR_SCHEMA_VERSION,
        "e2k_sha256": e2k_sha,
        "code_sha256": code_sha,
        "grouping_mode": str(config.get("grouping_mode", "section")).lower().strip(),
        "pushover": {
            "direction": str(push_raw.get("direction", "X")).upper().strip(),
            "ductility_aggregation": str(push_raw.get("ductility_aggregation", "minimum")),
            "capacity_idealization": str(push_raw.get("capacity_idealization", "elastoplastic")),
            "ultimate_drop_ratio": float(push_raw.get("ultimate_drop_ratio", .80)),
            "n_integration_pts": int(push_raw.get("n_integration_pts", 5)),
            "fiber_mesh_scale": int(push_raw.get("fiber_mesh_scale", 1)),
            "normative_amplifier": float(push_raw.get("normative_amplifier", 1.25)),
            "amplifier_x": float(amp_x) if amp_x is not None else None,
            "amplifier_y": float(amp_y) if amp_y is not None else None,
            "demand_reference": str(push_raw.get("demand_reference", default_ref)).lower().strip(),
            "enforce_min_base_shear": bool(push_raw.get("enforce_min_base_shear", False)),
            "shear_capacity_metric": str(push_raw.get("shear_capacity_metric", "v_y")).lower().strip(),
            "height_exponent_k": float(push_raw.get("height_exponent_k", 0.0)),
            "target_drift_ratio": float(push_raw.get("target_drift_ratio", 0.065)),
            "num_steps_m": int(push_raw.get("num_steps_m", 80)),
            "pdelta": bool(push_raw.get("pdelta", True)),
            "accept_capped_ductility": bool(push_raw.get("accept_capped_ductility", True)),
            "story_drift_limit_x": (
                float(push_raw["story_drift_limit_x"])
                if push_raw.get("story_drift_limit_x") is not None
                else None
            ),
            "story_drift_limit_y": (
                float(push_raw["story_drift_limit_y"])
                if push_raw.get("story_drift_limit_y") is not None
                else None
            ),
        },
        "budget": {
            "n_initial": int(config["budget"]["n_initial"]),
            "max_evaluations": int(config["budget"]["max_evaluations"]),
            "periodic_random_interval": int(config["budget"].get("periodic_random_interval", 5)),
        },
        "surrogate": config.get("surrogate", {}),
        "nsga2_surrogate": config.get("nsga2_surrogate", {}),
        "geometry": config.get("geometry", {}),
        "problem": config.get("problem", {}),
    }
    if "active_policies" in config:
        canonical_payload["active_policies"] = config["active_policies"]
    raw_bytes = json.dumps(canonical_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    prob_sha = hashlib.sha256(raw_bytes).hexdigest()
    return {
        "e2k_sha256": e2k_sha,
        "input_source_kind": "e2k" if "e2k_path" in config else "independent_problem_geometry_json",
        "input_source_sha256": e2k_sha,
        "code_sha256": code_sha,
        "problem_fingerprint_sha256": prob_sha,
    }


def collect_environment_versions() -> Dict[str, Any]:
    pkgs: Dict[str, str] = {}
    for pkg_name in ("openseespy", "numpy", "matplotlib"):
        try:
            pkgs[pkg_name] = version(pkg_name)
        except PackageNotFoundError:
            pkgs[pkg_name] = "unknown"
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": pkgs,
    }


@dataclass
class EvaluationRecord:
    eval_index: int
    method_name: str
    source_tag: str
    x_vector: List[int]
    decoded_sections: Dict[str, str]
    is_valid: bool
    status: str
    mass_ton: float
    ductility_mu: float
    f1_mass_ton: float
    f2_neg_ductility: float
    v_max_kn: float
    delta_y_m: float
    delta_u_m: float
    converged_steps: int
    opensees_time_sec: float
    overhead_time_sec: float
    termination_cause: str = "unknown"
    limit_state_reached: bool = False
    converged_numerically: bool = True
    governing_direction: str = "X"
    ductility_mu_x: float = 0.0
    ductility_mu_y: float = 0.0
    v_y_x_kn: float = 0.0
    v_y_y_kn: float = 0.0
    demand_shear_x_kn: float = 0.0
    demand_shear_y_kn: float = 0.0
    shear_capacity_ratio_min: float = 1.0
    constraint_violation: float = 0.0
    meets_normative_shear: Optional[bool] = None
    area_residual_rel: float = 0.0
    story_drift_limit_x: Optional[float] = None
    story_drift_limit_y: Optional[float] = None
    story_drift_limit_reached: bool = False
    max_story_drift_ratio: float = 0.0
    max_story_drift_story: str = ""
    story_drift_localization: float = 0.0
    max_story_drift_x: float = 0.0
    max_story_drift_y: float = 0.0
    story_drift_profile: List[float] = field(default_factory=list)
    direction_diagnostics: Dict[str, Any] = field(default_factory=dict)
    ductility_aggregation: str = "minimum"
    has_censored_axis: bool = False


@dataclass
class ActiveStepDiagnostic:
    eval_index: int
    acquisition_mode: str
    is_convex: Optional[bool]
    branch_selected: str
    delta_nonconvexity: float
    surrogate_n_train: int
    surrogate_n_val: int
    surrogate_train_rmse: float
    surrogate_val_rmse: float
    surrogate_val_r2: float
    predicted_f1_mass: float
    predicted_f2_neg_mu: float
    true_f1_mass: float
    true_f2_neg_mu: float
    inverse_dist_norm: float
    rf_time_sec: float
    nsga2_time_sec: float
    geometry_time_sec: float
    prospective_abs_err_mu: Optional[float] = None
    front_size_q: int = 0
    knee_point_raw: List[float] = field(default_factory=list)
    chord_start_raw: List[float] = field(default_factory=list)
    chord_end_raw: List[float] = field(default_factory=list)
    target_point_raw: List[float] = field(default_factory=list)


@dataclass
class MethodRunData:
    method_name: str
    records: List[EvaluationRecord]
    active_diagnostics: List[ActiveStepDiagnostic] = field(default_factory=list)
    total_opensees_sec: float = 0.0
    total_surrogate_sec: float = 0.0
    total_search_sec: float = 0.0
    total_geometry_sec: float = 0.0
    total_wall_sec: float = 0.0
    has_valid_front: bool = False
    pareto_X: List[List[int]] = field(default_factory=list)
    pareto_Y_raw: List[List[float]] = field(default_factory=list)
    hv_history_norm: List[float] = field(default_factory=list)
    hv_final_norm: float = 0.0
    hv_final_raw: float = 0.0
    igd_norm: Optional[float] = None
    igd_plus_norm: Optional[float] = None
    auc_hv_norm: float = 0.0
    n_valid_evals: int = 0
    n_failed_evals: int = 0


@dataclass
class ExperimentSummary:
    experiment_name: str
    config: Dict[str, Any]
    dimension_n: int
    universe_size: int
    var_c_catalog: List[str]
    var_v_catalog: List[str]
    variable_groups: List[Dict[str, Any]]
    common_norm_a: List[float]
    common_norm_b: List[float]
    ref_point_norm: List[float]
    ref_point_raw: List[float]
    methods: Dict[str, MethodRunData]
    output_dir: str
    provenance: Dict[str, Any] = field(default_factory=dict)


class BenchmarkRunner:
    """Ejecuta el ensayo comparativo completo entre los 3 métodos."""

    def __init__(self, config: Dict[str, Any], base_dir: str | Path, problem=None) -> None:
        self.config = config
        self.base_dir = Path(base_dir).resolve()

        e2k_rel = config.get("problem_source_path", config.get("e2k_path"))
        self.e2k_path = Path(e2k_rel) if Path(e2k_rel).is_absolute() else (self.base_dir / e2k_rel)
        self.model = parse_e2k_file(self.e2k_path) if problem is None else problem.initial_model
        self.catalog = (SectionCatalog(self.model, grouping_mode=config.get("grouping_mode", "section"))
                        if problem is None else problem.catalog)

        budget_cfg = config["budget"]
        self.n_initial = int(budget_cfg["n_initial"])
        self.max_evals = int(budget_cfg["max_evaluations"])
        self.periodic_random_interval = int(budget_cfg.get("periodic_random_interval", 5))

        if self.n_initial < 2:
            raise ValueError(
                f"El número de pruebas iniciales debe ser mínimo 2 (recibido: {self.n_initial})."
            )
        if self.max_evals <= self.n_initial:
            raise ValueError(
                f"El presupuesto total ({self.max_evals}) debe ser mayor que n_initial ({self.n_initial})."
            )

        push_cfg_raw = config.get("pushover", {})
        amp_x_raw = push_cfg_raw.get("amplifier_x")
        amp_y_raw = push_cfg_raw.get("amplifier_y")
        amp_x = float(amp_x_raw) if amp_x_raw is not None else None
        amp_y = float(amp_y_raw) if amp_y_raw is not None else None
        default_ref = (
            "weight" if (amp_x is not None or amp_y is not None) else "legacy_unit_n"
        )
        demand_ref = str(push_cfg_raw.get("demand_reference", default_ref))
        height_k = float(push_cfg_raw.get("height_exponent_k", 0.0))
        target_drift = float(push_cfg_raw.get("target_drift_ratio", 0.065))
        num_steps = int(push_cfg_raw.get("num_steps_m", 80))
        pdelta_flag = bool(push_cfg_raw.get("pdelta", True))

        modal_rat_x = 1.0
        modal_rat_y = 1.0
        if demand_ref.lower().strip() == "modal_1g":
            pre_ev = ModelPreEvaluator(
                model=self.model,
                catalog=self.catalog,
                height_exponent_k=height_k,
                target_drift_ratio=target_drift,
                num_steps_m=num_steps,
                pdelta=pdelta_flag,
            )
            _, _, modes_init = pre_ev.compute_modal_properties(
                self.catalog.get_initial_vector()
            )
            if modes_init:
                modal_rat_x = max(m.ux_mass_ratio for m in modes_init)
                modal_rat_y = max(m.uy_mass_ratio for m in modes_init)

        rec_out_raw = push_cfg_raw.get("recorder_output_dir")
        rec_out_str: Optional[str] = None
        if rec_out_raw is not None:
            rp = Path(rec_out_raw)
            rec_out_str = str(rp if rp.is_absolute() else (self.base_dir / rp))

        self.push_config = PushoverConfig(
            direction=str(push_cfg_raw.get("direction", "X")),
            ductility_aggregation=str(push_cfg_raw.get("ductility_aggregation", "minimum")),
            capacity_idealization=str(push_cfg_raw.get("capacity_idealization", "elastoplastic")),
            ultimate_drop_ratio=float(push_cfg_raw.get("ultimate_drop_ratio", .80)),
            n_integration_pts=int(push_cfg_raw.get("n_integration_pts", 5)),
            fiber_mesh_scale=int(push_cfg_raw.get("fiber_mesh_scale", 1)),
            normative_amplifier=float(push_cfg_raw.get("normative_amplifier", 1.25)),
            amplifier_x=amp_x,
            amplifier_y=amp_y,
            demand_reference=demand_ref,
            enforce_min_base_shear=bool(
                push_cfg_raw.get("enforce_min_base_shear", False)
            ),
            shear_capacity_metric=str(push_cfg_raw.get("shear_capacity_metric", "v_y")),
            modal_unit_shear_ratio_x=modal_rat_x,
            modal_unit_shear_ratio_y=modal_rat_y,
            height_exponent_k=height_k,
            target_drift_ratio=target_drift,
            num_steps_m=num_steps,
            pdelta=pdelta_flag,
            accept_capped_ductility=bool(
                push_cfg_raw.get("accept_capped_ductility", True)
            ),
            story_drift_limit_x=(
                float(push_cfg_raw["story_drift_limit_x"])
                if push_cfg_raw.get("story_drift_limit_x") is not None
                else None
            ),
            story_drift_limit_y=(
                float(push_cfg_raw["story_drift_limit_y"])
                if push_cfg_raw.get("story_drift_limit_y") is not None
                else None
            ),
            keep_recorder_files=bool(push_cfg_raw.get("keep_recorder_files", False)),
            recorder_output_dir=rec_out_str,
        )

        self.push_runner = (PushoverRunner(self.model, self.catalog, self.push_config)
                            if problem is None else problem.make_runner(self.push_config))
        self.mass_evaluator = (MassEvaluator(self.model, self.catalog, self.push_runner.builder)
                               if problem is None else problem.mass_evaluator)
        self._curves_store: Dict[str, Tuple[List[int], PushoverResult]] = {}

    def _evaluate_and_store(self, x_vec: np.ndarray, eval_id: str) -> PushoverResult:
        res = self.push_runner.evaluate(x_vec, eval_id=eval_id)
        x_clean = [int(v) for v in self.catalog.sanitize_vector(x_vec)]
        self._curves_store[eval_id] = (x_clean, res)
        return res

    def _initial_designs(self, rng):
        return self.catalog.sample_random(self.n_initial, rng)

    def _finalize_active_diagnostic(self, diagnostic):
        return diagnostic

    def _finalize_stage_time(self, method, stage, seconds):
        return seconds

    def _make_record(
        self,
        eval_idx: int,
        method_name: str,
        source_tag: str,
        x_vec: np.ndarray,
        res: PushoverResult,
        overhead_sec: float = 0.0,
    ) -> EvaluationRecord:
        x_clean = self.catalog.sanitize_vector(x_vec)
        sec_by_var = {
            var.group_id: var.catalog_names[int(x_clean[var.index])]
            for var in self.catalog.variables
        }
        return EvaluationRecord(
            eval_index=eval_idx,
            method_name=method_name,
            source_tag=source_tag,
            x_vector=[int(v) for v in x_clean],
            decoded_sections=sec_by_var,
            is_valid=res.is_valid,
            status=res.status,
            mass_ton=res.mass_ton,
            ductility_mu=res.ductility_mu,
            f1_mass_ton=res.f1_mass_ton,
            f2_neg_ductility=res.f2_neg_ductility,
            v_max_kn=res.bilinear.v_max_kn,
            delta_y_m=res.bilinear.delta_y_m,
            delta_u_m=res.bilinear.delta_u_m,
            converged_steps=res.converged_steps,
            opensees_time_sec=res.elapsed_sec,
            overhead_time_sec=overhead_sec,
            termination_cause=res.termination_cause,
            limit_state_reached=res.limit_state_reached,
            converged_numerically=res.converged_numerically,
            governing_direction=res.governing_direction,
            ductility_mu_x=res.ductility_mu_x,
            ductility_mu_y=res.ductility_mu_y,
            v_y_x_kn=res.v_y_x_kn,
            v_y_y_kn=res.v_y_y_kn,
            demand_shear_x_kn=res.demand_shear_x_kn,
            demand_shear_y_kn=res.demand_shear_y_kn,
            shear_capacity_ratio_min=res.shear_capacity_ratio_min,
            constraint_violation=res.constraint_violation,
            meets_normative_shear=res.meets_normative_shear,
            area_residual_rel=res.bilinear.area_residual_rel,
            story_drift_limit_x=res.story_drift_limit_x,
            story_drift_limit_y=res.story_drift_limit_y,
            story_drift_limit_reached=res.story_drift_limit_reached,
            max_story_drift_ratio=res.max_story_drift_ratio,
            max_story_drift_story=res.max_story_drift_story,
            story_drift_localization=res.story_drift_localization,
            max_story_drift_x=res.max_story_drift_x,
            max_story_drift_y=res.max_story_drift_y,
            story_drift_profile=[float(v) for v in res.story_drift_profile],
            direction_diagnostics=res.direction_diagnostics,
            ductility_aggregation=res.ductility_aggregation,
            has_censored_axis=res.has_censored_axis,
        )

    def run(
        self,
        output_subdir: Optional[str] = None,
        allow_overwrite: bool = False,
    ) -> ExperimentSummary:
        t_process_start = time.perf_counter()
        seed = int(self.config.get("random_seed", 20261031))
        master_rng = np.random.default_rng(seed)

        exp_name = self.config.get("experiment_name", "ensayo_tesis")
        out_dir = (
            self.base_dir / "data" / "results" / (output_subdir or exp_name)
        )
        if not allow_overwrite and (out_dir / "experiment_summary.json").exists():
            raise FileExistsError(
                f"El directorio de salida '{out_dir}' ya contiene una corrida previa. "
                "Usa `--output-subdir <nuevo_nombre>` para conservar la evidencia histórica "
                "o pasa `--overwrite` si deseas reemplazarla explícitamente."
            )
        out_dir.mkdir(parents=True, exist_ok=True)
        self._curves_store.clear()

        if self.push_config.keep_recorder_files and self.push_config.recorder_output_dir is None:
            self.push_config.recorder_output_dir = str(out_dir / "recorders")

        fingerprints = compute_problem_fingerprint(self.config, self.base_dir)

        print(f"=== Iniciando Experimento: {exp_name} ===")
        print(
            f"Dimensión R^n: n={self.catalog.dimension} | Universo VAR: {self.catalog.universe_size:,} combinaciones"
        )
        print(
            f"Muestra inicial común n_0={self.n_initial} | Presupuesto total B={self.max_evals}"
        )
        print(
            f"Pushover: dir={self.push_config.direction} | "
            f"amp_X={self.push_config.eff_amplifier_x:.4f}, amp_Y={self.push_config.eff_amplifier_y:.4f} | "
            f"ref={self.push_config.demand_reference} | enforce_Vmin={self.push_config.enforce_min_base_shear}"
        )
        lim_x = self.push_config.story_drift_limit_x
        lim_y = self.push_config.story_drift_limit_y
        print(
            "Criterio B (deriva de entrepiso límite): "
            f"X={'desactivado' if lim_x is None else f'{lim_x:.4f}'} | "
            f"Y={'desactivado' if lim_y is None else f'{lim_y:.4f}'}"
        )

        # 1. Generar y evaluar la muestra inicial común S_0 (exactamente igual para los 3 métodos)
        X_init = self._initial_designs(master_rng)
        init_results: List[PushoverResult] = []
        for idx in range(self.n_initial):
            r = self._evaluate_and_store(X_init[idx], eval_id=f"init_{idx+1}")
            init_results.append(r)
            print(
                f"  [Init {idx+1:02d}/{self.n_initial:02d}] x={list(X_init[idx])} -> "
                f"M={r.mass_ton:.2f}t, mu={r.ductility_mu:.3f}, "
                f"Vcap/Vreq={r.shear_capacity_ratio_min:.2f} ({r.status}, {r.elapsed_sec:.2f}s)"
            )

        methods_map = self._run_methods(X_init, init_results, seed)

        common_a, common_b, ref_norm, ref_raw = self._compute_comparative_metrics(
            methods_map
        )

        unique_all = {
            tuple(rec.x_vector)
            for m_d in methods_map.values()
            for rec in m_d.records
        }
        push_per_eval = 2 if self.push_config.direction.upper().strip() == "BOTH" else 1
        n_pushover_calls = len(self._curves_store) * push_per_eval
        process_wall_sec = time.perf_counter() - t_process_start

        provenance = {
            "schema_version": EVALUATOR_SCHEMA_VERSION,
            "seed": seed,
            **fingerprints,
            "environment": collect_environment_versions(),
            "unique_designs_evaluated_across_methods": len(unique_all),
            "total_evaluator_invocations": len(self._curves_store),
            "pushovers_per_invocation": push_per_eval,
            "total_pushover_analyses": n_pushover_calls,
            "process_wall_sec": process_wall_sec,
        }

        summary = ExperimentSummary(
            experiment_name=exp_name,
            config=self.config,
            dimension_n=self.catalog.dimension,
            universe_size=self.catalog.universe_size,
            var_c_catalog=self.catalog.var_c_names,
            var_v_catalog=self.catalog.var_v_names,
            variable_groups=[
                {
                    "index": v.index,
                    "group_id": v.group_id,
                    "role": v.role,
                    "n_frames": len(v.frame_tags),
                    "n_options": v.n_options,
                    "initial_section": v.initial_section,
                }
                for v in self.catalog.variables
            ],
            common_norm_a=common_a.tolist(),
            common_norm_b=common_b.tolist(),
            ref_point_norm=ref_norm.tolist(),
            ref_point_raw=ref_raw.tolist(),
            methods=methods_map,
            output_dir=str(out_dir),
            provenance=provenance,
        )

        self._export_artifacts_and_plots(summary, out_dir)
        return summary

    def _run_methods(self, X_init, init_results, seed):
        policies = self.config.get("active_policies")
        if policies is None:
            return {
                "Active_Pareto_Geometry": self._run_active_geometry_method(X_init, init_results, np.random.default_rng(seed + 101)),
                "Pure_Random_Search": self._run_pure_random_method(X_init, init_results, np.random.default_rng(seed + 202)),
                "Direct_NSGA2": self._run_direct_nsga2_method(X_init, init_results, np.random.default_rng(seed + 303)),
            }
        available = {
            "conditional_geometry": "Active_Pareto_Geometry",
            "gap_only": "Active_Gap_Only",
            "knee_only": "Active_Knee_Only",
            "random_front": "Active_Random_Front",
        }
        if not policies or len(set(policies)) != len(policies) or any(p not in available for p in policies):
            raise ValueError("active_policies debe contener políticas válidas distintas.")
        methods = {}
        try:
            for policy in policies:
                self._active_method_name = available[policy]
                self._active_policy = policy
                # Flujo de selección separado: elegir un objetivo aleatorio no
                # consume sorteos destinados a entrenar RF o a la búsqueda inversa.
                self._target_rng = np.random.default_rng(seed + 404)
                methods[self._active_method_name] = self._run_active_geometry_method(
                    X_init, init_results, np.random.default_rng(seed + 101))
        finally:
            for attr in ("_active_method_name", "_active_policy", "_target_rng"):
                if hasattr(self, attr):
                    delattr(self, attr)
        return methods

    def _run_active_geometry_method(
        self,
        X_init: np.ndarray,
        init_results: List[PushoverResult],
        rng: np.random.Generator,
    ) -> MethodRunData:
        method_name = getattr(self, "_active_method_name", "Active_Pareto_Geometry")
        eval_prefix = "m1" if method_name == "Active_Pareto_Geometry" else method_name
        print(f"\n--- Ejecutando Método 1: {method_name} ---")
        records: List[EvaluationRecord] = []
        diagnostics: List[ActiveStepDiagnostic] = []
        evaluated_keys = set()

        t_ops_total = 0.0
        t_rf_total = 0.0
        t_nsga_total = 0.0
        t_geom_total = 0.0

        for idx in range(self.n_initial):
            rec = self._make_record(
                idx + 1, method_name, "initial_random", X_init[idx], init_results[idx]
            )
            records.append(rec)
            evaluated_keys.add(self.catalog.vector_key(X_init[idx]))
            t_ops_total += init_results[idx].elapsed_sec

        surr_cfg = self.config.get("surrogate", {})
        nsga_cfg_raw = self.config.get("nsga2_surrogate", {})
        geom_cfg = self.config.get("geometry", {})
        geom_policy = getattr(self, "_active_policy", str(geom_cfg.get("policy", "conditional_geometry")))

        low_b, high_b = self.catalog.bounds_int
        nsga_opt = NSGA2Optimizer(
            low_b,
            high_b,
            NSGA2Config(
                pop_size=int(nsga_cfg_raw.get("pop_size", 60)),
                n_generations=int(nsga_cfg_raw.get("n_generations", 35)),
                crossover_prob=float(nsga_cfg_raw.get("crossover_prob", 0.90)),
                mutation_prob=float(nsga_cfg_raw.get("mutation_prob", 0.20)),
            ),
        )

        n_additional = self.max_evals - self.n_initial

        for step in range(1, n_additional + 1):
            if len(evaluated_keys) >= self.catalog.universe_size:
                break

            eval_idx = self.n_initial + step
            is_periodic_rand = (
                self.periodic_random_interval > 0
                and (step % self.periodic_random_interval == 0)
            )

            # Entrenar únicamente sobre respuestas físicas numéricamente convergidas (RMSE puro en ductilidad)
            conv_recs = [r for r in records if r.converged_numerically]

            if is_periodic_rand or len(conv_recs) < 4:
                t_g0 = time.perf_counter()
                x_next = self.catalog.sample_random(1, rng, exclude_keys=set(evaluated_keys))[0]
                t_geom_step = time.perf_counter() - t_g0
                t_geom_total += t_geom_step

                res = self._evaluate_and_store(x_next, eval_id=f"{eval_prefix}_{eval_idx}")
                t_ops_total += res.elapsed_sec
                evaluated_keys.add(self.catalog.vector_key(x_next))

                src_tag = "periodic_random_exploration"
                records.append(
                    self._make_record(eval_idx, method_name, src_tag, x_next, res, t_geom_step)
                )
                diagnostics.append(
                    ActiveStepDiagnostic(
                        eval_index=eval_idx,
                        acquisition_mode=src_tag,
                        is_convex=None,
                        branch_selected="periodic_random",
                        delta_nonconvexity=0.0,
                        surrogate_n_train=0,
                        surrogate_n_val=0,
                        surrogate_train_rmse=0.0,
                        surrogate_val_rmse=0.0,
                        surrogate_val_r2=0.0,
                        predicted_f1_mass=self.mass_evaluator.evaluate_fast_ton(x_next),
                        predicted_f2_neg_mu=0.0,
                        true_f1_mass=res.f1_mass_ton,
                        true_f2_neg_mu=res.f2_neg_ductility,
                        inverse_dist_norm=0.0,
                        rf_time_sec=0.0,
                        nsga2_time_sec=0.0,
                        geometry_time_sec=t_geom_step,
                    )
                )
                diagnostics[-1] = self._finalize_active_diagnostic(diagnostics[-1])
                print(
                    f"  [M1 {eval_idx:02d}/{self.max_evals:02d} | {src_tag}] "
                    f"x={list(x_next)} -> M={res.mass_ton:.2f}t, mu={res.ductility_mu:.3f} ({res.status})"
                )
                continue

            # a) Entrenar Random Forest de ductilidad física (70% train / 30% val)
            t_rf0 = time.perf_counter()
            X_conv = np.array([r.x_vector for r in conv_recs], dtype=float)
            y_f2_phys = np.array([r.f2_neg_ductility for r in conv_recs], dtype=float)

            rf_mu = RandomForestRegressorScratch(
                n_estimators=int(surr_cfg.get("n_estimators", 60)),
                max_depth=int(surr_cfg.get("max_depth", 10)),
                min_samples_split=int(surr_cfg.get("min_samples_split", 2)),
                min_samples_leaf=int(surr_cfg.get("min_samples_leaf", 1)),
                train_fraction=float(surr_cfg.get("train_fraction", 0.70)),
            )
            fit_metrics = rf_mu.fit_with_validation_split(X_conv, y_f2_phys, rng)

            # Sustituto separado para margen basal normativo cuando enforce_min_base_shear está activo
            rf_cv_model: Optional[RandomForestRegressorScratch] = None
            if self.push_config.enforce_min_base_shear and any(
                r.constraint_violation > 0.0 for r in conv_recs
            ):
                y_margin = np.array(
                    [1.0 - r.shear_capacity_ratio_min for r in conv_recs], dtype=float
                )
                rf_cv_model = RandomForestRegressorScratch(
                    n_estimators=max(30, int(surr_cfg.get("n_estimators", 60)) // 2),
                    max_depth=int(surr_cfg.get("max_depth", 10)),
                    min_samples_split=int(surr_cfg.get("min_samples_split", 2)),
                    min_samples_leaf=int(surr_cfg.get("min_samples_leaf", 1)),
                    train_fraction=float(surr_cfg.get("train_fraction", 0.70)),
                )
                rf_cv_model.fit_with_validation_split(X_conv, y_margin, rng)

            t_rf_step = time.perf_counter() - t_rf0
            t_rf_total += t_rf_step

            def eval_surrogate_biobj(X_cand: np.ndarray) -> np.ndarray:
                f1_mass = self.mass_evaluator.evaluate_batch_ton(X_cand)
                f2_hat = rf_mu.predict(X_cand)
                return np.column_stack([f1_mass, f2_hat])

            eval_cv_fn = None
            if rf_cv_model is not None:
                def eval_cv_surrogate(X_cand: np.ndarray) -> np.ndarray:
                    return np.maximum(0.0, rf_cv_model.predict(X_cand))
                eval_cv_fn = eval_cv_surrogate

            # b) Optimización biobjetivo NSGA-II con dominancia restringida de Deb (2002)
            t_ns0 = time.perf_counter()
            nsga_res = nsga_opt.optimize_batch_function(
                eval_surrogate_biobj,
                rng,
                initial_X=X_conv.astype(int),
                eval_cv_batch_fn=eval_cv_fn,
            )
            t_ns_step = time.perf_counter() - t_ns0
            t_nsga_total += t_ns_step

            # c) Análisis geométrico del frente estimado + Inversión R^n
            t_gm0 = time.perf_counter()
            geom_res = analyze_pareto_geometry_and_select(
                X_front=nsga_res.X_front,
                Y_front=nsga_res.Y_front,
                X_archive=nsga_res.X_archive,
                Y_archive=nsga_res.Y_archive,
                evaluated_keys=evaluated_keys,
                catalog=self.catalog,
                eval_surrogate_batch_fn=eval_surrogate_biobj,
                rng=rng,
                convexity_tol=float(geom_cfg.get("convexity_tol", 1.0e-3)),
                extra_inverse_samples=int(geom_cfg.get("inverse_candidates_extra", 300)),
                policy=geom_policy,
                cv_archive=nsga_res.cv_archive,
                eval_cv_batch_fn=eval_cv_fn,
                target_rng=getattr(self, "_target_rng", None),
            )
            t_gm_step = time.perf_counter() - t_gm0
            t_geom_total += t_gm_step

            x_next = geom_res.selected_x
            pred_f1_phys = float(geom_res.selected_pred_y_raw[0])
            pred_f2_raw = float(geom_res.selected_pred_y_raw[1])
            overhead = t_rf_step + t_ns_step + t_gm_step

            # d) Evaluar en OpenSeesPy para corregir al surrogate en la siguiente iteración
            res = self._evaluate_and_store(x_next, eval_id=f"{eval_prefix}_{eval_idx}")
            t_ops_total += res.elapsed_sec
            evaluated_keys.add(self.catalog.vector_key(x_next))

            prosp_err = (
                abs((-pred_f2_raw) - res.ductility_mu)
                if res.converged_numerically
                else None
            )

            records.append(
                self._make_record(
                    eval_idx,
                    method_name,
                    geom_res.branch_selected,
                    x_next,
                    res,
                    overhead,
                )
            )
            diagnostics.append(
                ActiveStepDiagnostic(
                    eval_index=eval_idx,
                    acquisition_mode="active_geometry",
                    is_convex=geom_res.is_convex,
                    branch_selected=geom_res.branch_selected,
                    delta_nonconvexity=geom_res.delta_nonconvexity,
                    surrogate_n_train=fit_metrics.n_train,
                    surrogate_n_val=fit_metrics.n_val,
                    surrogate_train_rmse=fit_metrics.train_rmse,
                    surrogate_val_rmse=fit_metrics.val_rmse,
                    surrogate_val_r2=fit_metrics.val_r2,
                    predicted_f1_mass=pred_f1_phys,
                    predicted_f2_neg_mu=pred_f2_raw,
                    true_f1_mass=res.f1_mass_ton,
                    true_f2_neg_mu=res.f2_neg_ductility,
                    inverse_dist_norm=geom_res.inverse_distance_norm,
                    rf_time_sec=t_rf_step,
                    nsga2_time_sec=t_ns_step,
                    geometry_time_sec=t_gm_step,
                    prospective_abs_err_mu=prosp_err,
                    front_size_q=int(geom_res.front_points_raw.shape[0]),
                    knee_point_raw=geom_res.knee_point_raw.tolist(),
                    chord_start_raw=geom_res.chord_start_raw.tolist(),
                    chord_end_raw=geom_res.chord_end_raw.tolist(),
                    target_point_raw=geom_res.target_point_raw.tolist(),
                )
            )
            diagnostics[-1] = self._finalize_active_diagnostic(diagnostics[-1])
            print(
                f"  [M1 {eval_idx:02d}/{self.max_evals:02d} | {geom_res.branch_selected} | "
                f"d_nc={geom_res.delta_nonconvexity:.4f} | RMSE_val={fit_metrics.val_rmse:.3f}] "
                f"x={list(x_next)} -> pred_mu={-pred_f2_raw:.3f}, "
                f"real_mu={res.ductility_mu:.3f}, M={res.mass_ton:.2f}t ({res.status})"
            )

        return MethodRunData(
            method_name=method_name,
            records=records,
            active_diagnostics=diagnostics,
            total_opensees_sec=t_ops_total,
            total_surrogate_sec=t_rf_total,
            total_search_sec=t_nsga_total,
            total_geometry_sec=t_geom_total,
            total_wall_sec=t_ops_total + t_rf_total + t_nsga_total + t_geom_total,
        )

    def _run_pure_random_method(
        self,
        X_init: np.ndarray,
        init_results: List[PushoverResult],
        rng: np.random.Generator,
    ) -> MethodRunData:
        method_name = "Pure_Random_Search"
        print(f"\n--- Ejecutando Método 2: {method_name} ---")
        records: List[EvaluationRecord] = []
        evaluated_keys = set()
        t_ops_total = 0.0
        t_search_total = 0.0

        for idx in range(self.n_initial):
            records.append(
                self._make_record(
                    idx + 1, method_name, "initial_random", X_init[idx], init_results[idx]
                )
            )
            evaluated_keys.add(self.catalog.vector_key(X_init[idx]))
            t_ops_total += init_results[idx].elapsed_sec

        n_additional = self.max_evals - self.n_initial
        for step in range(1, n_additional + 1):
            if len(evaluated_keys) >= self.catalog.universe_size:
                break
            eval_idx = self.n_initial + step
            t_s0 = time.perf_counter()
            x_next = self.catalog.sample_random(1, rng, exclude_keys=set(evaluated_keys))[0]
            dt_s = self._finalize_stage_time(method_name, f"sample_{eval_idx}", time.perf_counter() - t_s0)
            t_search_total += dt_s

            res = self._evaluate_and_store(x_next, eval_id=f"m2_{eval_idx}")
            t_ops_total += res.elapsed_sec
            evaluated_keys.add(self.catalog.vector_key(x_next))

            records.append(
                self._make_record(eval_idx, method_name, "uniform_random", x_next, res, dt_s)
            )
            print(
                f"  [M2 {eval_idx:02d}/{self.max_evals:02d} | uniform_random] "
                f"x={list(x_next)} -> M={res.mass_ton:.2f}t, mu={res.ductility_mu:.3f} ({res.status})"
            )

        return MethodRunData(
            method_name=method_name,
            records=records,
            total_opensees_sec=t_ops_total,
            total_search_sec=t_search_total,
            total_wall_sec=t_ops_total + t_search_total,
        )

    @staticmethod
    def _deb_objectives_and_cv(r: PushoverResult) -> Tuple[float, float, float]:
        """Retorna objetivos físicos `(M, -mu)` y violación `cv >= 0` para Deb (2002)."""
        if r.is_valid:
            return r.f1_mass_ton, r.f2_neg_ductility, 0.0
        if r.converged_numerically:
            return r.f1_mass_ton, r.f2_neg_ductility, max(1.0e-6, r.constraint_violation)
        return r.f1_mass_ton, 0.0, 10.0

    def _run_direct_nsga2_method(
        self,
        X_init: np.ndarray,
        init_results: List[PushoverResult],
        rng: np.random.Generator,
    ) -> MethodRunData:
        method_name = "Direct_NSGA2"
        print(f"\n--- Ejecutando Método 3: {method_name} ---")
        records: List[EvaluationRecord] = []
        evaluated_keys = set()
        t_ops_total = 0.0
        t_search_total = 0.0

        pop_size = self.n_initial
        X_pop = X_init.astype(int).copy()
        Y_pop = np.zeros((pop_size, 2), dtype=float)
        cv_pop = np.zeros(pop_size, dtype=float)

        for idx in range(self.n_initial):
            r = init_results[idx]
            records.append(
                self._make_record(idx + 1, method_name, "initial_pop", X_init[idx], r)
            )
            evaluated_keys.add(self.catalog.vector_key(X_init[idx]))
            t_ops_total += r.elapsed_sec
            Y_pop[idx, 0], Y_pop[idx, 1], cv_pop[idx] = self._deb_objectives_and_cv(r)

        low_b, high_b = self.catalog.bounds_int
        nsga_cfg_raw = self.config.get("nsga2_surrogate", {})
        nsga_direct = NSGA2Optimizer(
            low_b,
            high_b,
            NSGA2Config(
                pop_size=pop_size,
                n_generations=1,
                crossover_prob=float(nsga_cfg_raw.get("crossover_prob", 0.90)),
                mutation_prob=float(nsga_cfg_raw.get("mutation_prob", 0.20)),
            ),
        )

        budget_used = self.n_initial
        gen_num = 1

        while budget_used < self.max_evals and len(evaluated_keys) < self.catalog.universe_size:
            rem_budget = self.max_evals - budget_used
            n_children = min(pop_size, rem_budget)

            t_s0 = time.perf_counter()
            X_off = nsga_direct.generate_offspring(
                X_pop,
                Y_pop,
                n_children,
                rng,
                exclude_keys=evaluated_keys,
                cv_pop=cv_pop,
            )
            dt_gen = self._finalize_stage_time(method_name, f"offspring_{gen_num}", time.perf_counter() - t_s0)
            t_search_total += dt_gen

            actual_children = X_off.shape[0]
            if actual_children == 0:
                break

            Y_off = np.zeros((actual_children, 2), dtype=float)
            cv_off = np.zeros(actual_children, dtype=float)
            for c_i in range(actual_children):
                budget_used += 1
                x_child = X_off[c_i]
                evaluated_keys.add(self.catalog.vector_key(x_child))
                res = self._evaluate_and_store(x_child, eval_id=f"m3_{budget_used}")
                t_ops_total += res.elapsed_sec

                Y_off[c_i, 0], Y_off[c_i, 1], cv_off[c_i] = self._deb_objectives_and_cv(res)

                records.append(
                    self._make_record(
                        budget_used,
                        method_name,
                        f"nsga2_gen_{gen_num}",
                        x_child,
                        res,
                        dt_gen / actual_children,
                    )
                )
                print(
                    f"  [M3 {budget_used:02d}/{self.max_evals:02d} | nsga2_gen_{gen_num}] "
                    f"x={list(x_child)} -> M={res.mass_ton:.2f}t, mu={res.ductility_mu:.3f} ({res.status})"
                )

            t_sel0 = time.perf_counter()
            X_comb = np.vstack([X_pop, X_off])
            Y_comb = np.vstack([Y_pop, Y_off])
            cv_comb = np.concatenate([cv_pop, cv_off])
            X_pop, Y_pop, cv_pop = nsga_direct.environmental_selection_with_cv(
                X_comb, Y_comb, cv_comb, pop_size
            )
            t_search_total += self._finalize_stage_time(method_name, f"selection_{gen_num}", time.perf_counter() - t_sel0)
            gen_num += 1

        return MethodRunData(
            method_name=method_name,
            records=records,
            total_opensees_sec=t_ops_total,
            total_search_sec=t_search_total,
            total_wall_sec=t_ops_total + t_search_total,
        )

    def _compute_comparative_metrics(
        self, methods_map: Dict[str, MethodRunData]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        all_valid_Y: List[List[float]] = []
        all_valid_X: List[List[int]] = []

        for m_data in methods_map.values():
            for rec in m_data.records:
                if rec.is_valid:
                    all_valid_Y.append([rec.f1_mass_ton, rec.f2_neg_ductility])
                    all_valid_X.append(rec.x_vector)

        if not all_valid_Y:
            raise RuntimeError(
                "Ninguno de los 3 métodos produjo evaluaciones válidas que cumplan convergencia y "
                "cortante basal mínima. Verifica `amplifier_x` y `amplifier_y` ejecutando "
                "`python tests/pre_evaluate.py --config <tu_config.json>`."
            )

        Y_global = np.asarray(all_valid_Y, dtype=float)
        X_global = np.asarray(all_valid_X, dtype=int)

        bounds = self.config.get("reference_bounds")
        if bounds is None:
            a_common = np.min(Y_global, axis=0)
            b_common = np.max(Y_global, axis=0)
        else:
            a_common = np.array([bounds['f1_min'], bounds['f2_min']], dtype=float)
            b_common = np.array([bounds['f1_max'], bounds['f2_max']], dtype=float)
            if np.any(b_common <= a_common):
                raise ValueError('Caja fija HV degenerada.')
        span = np.maximum(1.0e-6, b_common - a_common)
        ref_raw = b_common + 0.10 * span
        ref_norm = np.array([1.10, 1.10], dtype=float)

        # Frente empírico combinado de referencia R_emp (unión no dominada de los métodos evaluados)
        _, Y_emp_ref_raw, _ = non_dominated_filter(X_global, Y_global)
        Y_emp_ref_norm, _, _ = normalize_objectives(
            Y_emp_ref_raw, bounds=(a_common, b_common)
        )

        for m_data in methods_map.values():
            m_data.n_valid_evals = sum(1 for r in m_data.records if r.is_valid)
            m_data.n_failed_evals = len(m_data.records) - m_data.n_valid_evals

            hv_hist: List[float] = []
            running_Y: List[List[float]] = []
            running_X: List[List[int]] = []

            for rec in m_data.records:
                if rec.is_valid:
                    running_Y.append([rec.f1_mass_ton, rec.f2_neg_ductility])
                    running_X.append(rec.x_vector)
                if running_Y:
                    Y_cur = np.asarray(running_Y, dtype=float)
                    Y_cur_norm, _, _ = normalize_objectives(
                        Y_cur, bounds=(a_common, b_common)
                    )
                    hv_hist.append(hypervolume_2d(Y_cur_norm, ref_norm))
                else:
                    hv_hist.append(0.0)

            m_data.hv_history_norm = hv_hist
            m_data.hv_final_norm = hv_hist[-1] if hv_hist else 0.0
            m_data.auc_hv_norm = float(np.mean(hv_hist)) if hv_hist else 0.0

            if running_Y:
                m_data.has_valid_front = True
                Y_all_m = np.asarray(running_Y, dtype=float)
                X_all_m = np.asarray(running_X, dtype=int)
                X_nd, Y_nd, _ = non_dominated_filter(X_all_m, Y_all_m)
                m_data.pareto_X = X_nd.tolist()
                m_data.pareto_Y_raw = Y_nd.tolist()
                m_data.hv_final_raw = hypervolume_2d(Y_nd, ref_raw)

                Y_nd_norm, _, _ = normalize_objectives(
                    Y_nd, bounds=(a_common, b_common)
                )
                m_data.igd_norm = igd(Y_nd_norm, Y_emp_ref_norm)
                m_data.igd_plus_norm = igd_plus(Y_nd_norm, Y_emp_ref_norm)
            else:
                # H05: distinguir explícitamente ausencia de frente válido (nunca 0.0)
                m_data.has_valid_front = False
                m_data.pareto_X = []
                m_data.pareto_Y_raw = []
                m_data.hv_final_raw = 0.0
                m_data.igd_norm = None
                m_data.igd_plus_norm = None

        return a_common, b_common, ref_norm, ref_raw

    @staticmethod
    def _atomic_write_text(target: Path, content: str) -> None:
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_text(content, encoding="utf-8")
        tmp.replace(target)

    def _export_capacity_curves_npz(self, out_dir: Path) -> Path:
        """Conserva todas las curvas Pushover `(Delta, V_b)` por invocación para auditoría (H07)."""
        arrays: Dict[str, np.ndarray] = {}
        manifest: Dict[str, Any] = {}
        for eval_id, (x_clean, res) in self._curves_store.items():
            arrays[f"{eval_id}__story_drift_x"] = res.states_story_drift_x
            arrays[f"{eval_id}__story_drift_y"] = res.states_story_drift_y
            arrays[f"{eval_id}__x"] = np.asarray(x_clean, dtype=int)
            arrays[f"{eval_id}__disp_gov_m"] = res.states_disp_m
            arrays[f"{eval_id}__vb_gov_kn"] = res.states_base_shear_kn
            if res.states_disp_x_m.size > 0:
                arrays[f"{eval_id}__disp_x_m"] = res.states_disp_x_m
                arrays[f"{eval_id}__vb_x_kn"] = res.states_base_shear_x_kn
            if res.states_disp_y_m.size > 0:
                arrays[f"{eval_id}__disp_y_m"] = res.states_disp_y_m
                arrays[f"{eval_id}__vb_y_kn"] = res.states_base_shear_y_kn
            manifest[eval_id] = {
                "x_vector": x_clean,
                "status": res.status,
                "termination_cause": res.termination_cause,
                "limit_state_reached": res.limit_state_reached,
                "governing_direction": res.governing_direction,
                "ductility_aggregation": res.ductility_aggregation,
                "has_censored_axis": res.has_censored_axis,
                "story_drift_limit_reached": res.story_drift_limit_reached,
                "max_story_drift_ratio": res.max_story_drift_ratio,
                "max_story_drift_story": res.max_story_drift_story,
                "story_drift_localization": res.story_drift_localization,
                "story_drift_profile": [float(v) for v in res.story_drift_profile],
                "direction_diagnostics": res.direction_diagnostics,
            }
        arrays["__manifest_json__"] = np.array(
            json.dumps(manifest, ensure_ascii=False)
        )
        npz_path = out_dir / "capacity_curves.npz"
        np.savez_compressed(npz_path, **arrays)
        return npz_path

    def _export_artifacts_and_plots(
        self, summary: ExperimentSummary, out_dir: Path
    ) -> None:
        # 1. Guardar archivo comprimido de curvas Pushover completas (H07)
        npz_path = self._export_capacity_curves_npz(out_dir)

        # 2. Guardar tabla consolidada CSV de todas las evaluaciones
        csv_path = out_dir / "evaluations_log.csv"
        csv_tmp = out_dir / "evaluations_log.csv.tmp"
        with csv_tmp.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "method",
                    "eval_index",
                    "source_tag",
                    "is_valid",
                    "status",
                    "termination_cause",
                    "limit_state_reached",
                    "meets_normative_shear",
                    "governing_direction",
                    "mass_ton",
                    "ductility_mu",
                    "ductility_mu_x",
                    "ductility_mu_y",
                    "ductility_aggregation",
                    "has_censored_axis",
                    "f1_mass_ton",
                    "f2_neg_ductility",
                    "v_y_x_kn",
                    "v_y_y_kn",
                    "demand_shear_x_kn",
                    "demand_shear_y_kn",
                    "shear_capacity_ratio_min",
                    "constraint_violation",
                    "v_max_kn",
                    "delta_y_m",
                    "delta_u_m",
                    "area_residual_rel",
                    "story_drift_limit_x",
                    "story_drift_limit_y",
                    "story_drift_limit_reached",
                    "max_story_drift_ratio",
                    "max_story_drift_story",
                    "story_drift_localization",
                    "max_story_drift_x",
                    "max_story_drift_y",
                    "opensees_time_sec",
                    "overhead_time_sec",
                    "x_vector",
                ]
            )
            for m_name, m_data in summary.methods.items():
                for rec in m_data.records:
                    writer.writerow(
                        [
                            m_name,
                            rec.eval_index,
                            rec.source_tag,
                            rec.is_valid,
                            rec.status,
                            rec.termination_cause,
                            rec.limit_state_reached,
                            "" if rec.meets_normative_shear is None else rec.meets_normative_shear,
                            rec.governing_direction,
                            f"{rec.mass_ton:.4f}",
                            f"{rec.ductility_mu:.4f}",
                            f"{rec.ductility_mu_x:.4f}",
                            f"{rec.ductility_mu_y:.4f}",
                            rec.ductility_aggregation,
                            rec.has_censored_axis,
                            f"{rec.f1_mass_ton:.4f}",
                            f"{rec.f2_neg_ductility:.4f}",
                            f"{rec.v_y_x_kn:.2f}",
                            f"{rec.v_y_y_kn:.2f}",
                            f"{rec.demand_shear_x_kn:.2f}",
                            f"{rec.demand_shear_y_kn:.2f}",
                            f"{rec.shear_capacity_ratio_min:.4f}",
                            f"{rec.constraint_violation:.4f}",
                            f"{rec.v_max_kn:.2f}",
                            f"{rec.delta_y_m:.5f}",
                            f"{rec.delta_u_m:.5f}",
                            f"{rec.area_residual_rel:.6f}",
                            "" if rec.story_drift_limit_x is None else f"{rec.story_drift_limit_x:.5f}",
                            "" if rec.story_drift_limit_y is None else f"{rec.story_drift_limit_y:.5f}",
                            rec.story_drift_limit_reached,
                            f"{rec.max_story_drift_ratio:.5f}",
                            rec.max_story_drift_story,
                            f"{rec.story_drift_localization:.4f}",
                            f"{rec.max_story_drift_x:.5f}",
                            f"{rec.max_story_drift_y:.5f}",
                            f"{rec.opensees_time_sec:.4f}",
                            f"{rec.overhead_time_sec:.4f}",
                            json.dumps(rec.x_vector),
                        ]
                    )
        csv_tmp.replace(csv_path)

        # 3. Gráfica comparativa de Frentes de Pareto Reales Verificados y Convergencia de HV
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5), dpi=160)

        palette = {
            "Active_Pareto_Geometry": ("#0B6E4F", "o", "Propuesto (Geometría Pareto + RF 70%)"),
            "Pure_Random_Search": ("#D95D39", "s", "Control 100% Aleatorio"),
            "Direct_NSGA2": ("#2B59C3", "^", "NSGA-II Directo (sin Surrogate)"),
            "Active_Gap_Only": ("#A23B72", "s", "Gap puro + RF"),
            "Active_Knee_Only": ("#D97706", "^", "Rodilla pura + RF"),
            "Active_Random_Front": ("#2B59C3", "D", "Aleatorio en frente + RF"),
        }

        ax0 = axes[0]
        for m_name, m_data in summary.methods.items():
            color, marker, label = palette[m_name]
            valid_pts = np.array(
                [[r.mass_ton, r.ductility_mu] for r in m_data.records if r.is_valid]
            )
            if valid_pts.size > 0:
                ax0.scatter(
                    valid_pts[:, 0],
                    valid_pts[:, 1],
                    color=color,
                    alpha=0.22,
                    s=26,
                )
            pf = np.array(m_data.pareto_Y_raw)
            if pf.size > 0:
                ax0.plot(
                    pf[:, 0],
                    -pf[:, 1],
                    color=color,
                    marker=marker,
                    linewidth=2.0,
                    markersize=6.5,
                    label=f"{label} (HV={m_data.hv_final_norm:.3f})",
                )

        ax0.set_title("Frentes de Pareto Reales Verificados en OpenSeesPy")
        ax0.set_xlabel("Masa Sísmica del Modelo $M(x)$ [ton] (Minimizar $\\leftarrow$)")
        ax0.set_ylabel("Ductilidad Global $\\mu(x) = \\Delta_u / \\Delta_y$ (Maximizar $\\uparrow$)")
        ax0.grid(True, linestyle="--", alpha=0.35)
        ax0.legend(loc="best", fontsize=8.5)

        ax1 = axes[1]
        for m_name, m_data in summary.methods.items():
            color, marker, label = palette[m_name]
            eval_axis = np.arange(1, len(m_data.hv_history_norm) + 1)
            ax1.plot(
                eval_axis,
                m_data.hv_history_norm,
                color=color,
                linewidth=2.1,
                label=label,
            )
        ax1.axvline(
            self.n_initial,
            color="#555555",
            linestyle=":",
            linewidth=1.3,
            label=f"Fin muestra inicial común ($n_0={self.n_initial}$)",
        )
        ax1.set_title("Convergencia del Hipervolumen Normalizado")
        ax1.set_xlabel("Presupuesto de Evaluaciones Costosas Ejecutadas")
        ax1.set_ylabel("Hipervolumen Normalizado $\\mathrm{HV}(A_t; r)$")
        ax1.grid(True, linestyle="--", alpha=0.35)
        ax1.legend(loc="lower right", fontsize=8.5)

        fig.tight_layout()
        pareto_png = out_dir / "pareto_and_hv_comparison.png"
        fig.savefig(pareto_png)
        plt.close(fig)

        # 4. Gráfica de desglose de tiempos computacionales y validación del Surrogate RF
        fig2, axes2 = plt.subplots(1, 2, figsize=(13.0, 5.0), dpi=160)

        ax_t = axes2[0]
        keys_order = list(summary.methods)
        names_short = [palette[k][2] for k in keys_order]
        ops_times = [summary.methods[k].total_opensees_sec for k in keys_order]
        ovh_times = [
            summary.methods[k].total_wall_sec - summary.methods[k].total_opensees_sec
            for k in keys_order
        ]

        x_pos = np.arange(len(keys_order))
        ax_t.bar(x_pos, ops_times, width=0.5, label="Simulación OpenSeesPy (Pushover)", color="#3B7A57")
        ax_t.bar(
            x_pos,
            ovh_times,
            width=0.5,
            bottom=ops_times,
            label="Overhead Algorítmico (RF + NSGA-II + Geometría)",
            color="#F4A261",
        )
        max_tot_bar = max(1.0e-6, max(summary.methods[k].total_wall_sec for k in keys_order))
        ax_t.set_ylim(0.0, max_tot_bar * 1.18)
        for idx_bar, k_name in enumerate(keys_order):
            tot_v = summary.methods[k_name].total_wall_sec
            ovh_v = tot_v - summary.methods[k_name].total_opensees_sec
            ax_t.text(
                idx_bar,
                tot_v + 0.02 * max_tot_bar,
                f"{tot_v:.2f} s\n(alg: {ovh_v:.2f} s)",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )
        ax_t.set_xticks(x_pos)
        ax_t.set_xticklabels(names_short)
        ax_t.set_ylabel("Tiempo Instrumentado por Método [s]")
        ax_t.set_title("Comparación de Tiempos Instrumentados por Método")
        ax_t.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax_t.legend(loc="best", fontsize=8.5)

        ax_s = axes2[1]
        for method_name, method_data in summary.methods.items():
            active_diags = [d for d in method_data.active_diagnostics if d.acquisition_mode == "active_geometry"]
            if not active_diags:
                continue
            ev_ids = [d.eval_index for d in active_diags]
            val_rmses = [d.surrogate_val_rmse for d in active_diags]
            tr_rmses = [d.surrogate_train_rmse for d in active_diags]
            ax_s.plot(
                ev_ids,
                val_rmses,
                marker="o",
                color=palette[method_name][0],
                linewidth=1.8,
                label=palette[method_name][2] + " (validación)",
            )
            ax_s.plot(
                ev_ids,
                tr_rmses,
                marker="s",
                linestyle="--",
                color=palette[method_name][0],
                linewidth=1.5,
                label=palette[method_name][2] + " (entrenamiento)",
            )
        ax_s.set_title("Desempeño del Surrogate Random Forest en Ductilidad ($\\mu$)")
        ax_s.set_xlabel("Evaluación Activa $t$")
        ax_s.set_ylabel("Error RMSE en Ductilidad ($\\mu$)")
        ax_s.grid(True, linestyle="--", alpha=0.35)
        ax_s.legend(loc="best", fontsize=8.5)

        fig2.tight_layout()
        diag_png = out_dir / "timing_and_surrogate_diagnostics.png"
        fig2.savefig(diag_png)
        plt.close(fig2)

        # 5. Escribir experiment_summary.json de forma atómica DESPUÉS de CSV, NPZ y figuras (H06)
        json_path = out_dir / "experiment_summary.json"
        self._atomic_write_text(
            json_path,
            json.dumps(asdict(summary), indent=2, ensure_ascii=False),
        )

        # 6. Escribir marca final de completitud verificable para --resume (H06)
        complete_manifest = {
            "completed": True,
            "experiment_name": summary.experiment_name,
            "problem_fingerprint_sha256": summary.provenance.get("problem_fingerprint_sha256"),
            "e2k_sha256": summary.provenance.get("e2k_sha256"),
            "code_sha256": summary.provenance.get("code_sha256"),
            "seed": summary.provenance.get("seed"),
            "artifacts": [
                json_path.name,
                csv_path.name,
                npz_path.name,
                pareto_png.name,
                diag_png.name,
            ],
        }
        self._atomic_write_text(
            out_dir / "RUN_COMPLETE.json",
            json.dumps(complete_manifest, indent=2, ensure_ascii=False),
        )


def compute_multiseed_common_reference_stats(
    seed_summaries: List[Dict[str, Any]],
    fixed_bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Dict[str, Any]:
    """Reconstruye HV, AUC_HV e IGD+ empírico bajo una escala y referencia común multirréplica (H12).

    A partir de los vectores crudos `(f1_mass_ton, f2_neg_ductility)` verificados en cada semilla,
    construye una única caja de normalización global `(a_global, b_global)`, un único punto de
    referencia `r_norm = [1.10, 1.10]` y el frente empírico global combinado `R_emp_global`.
    De este modo las réplicas con distintas semillas se comparan exactamente en la misma región física.
    """
    if not seed_summaries:
        raise ValueError("Se requiere al menos un resumen de semilla para agregar métricas.")

    method_names = list(seed_summaries[0]["methods"].keys())
    all_valid_Y: List[List[float]] = []
    all_valid_X: List[List[int]] = []

    for s_data in seed_summaries:
        for m_name in method_names:
            for rec in s_data["methods"][m_name]["records"]:
                if rec.get("is_valid", False):
                    all_valid_Y.append([float(rec["f1_mass_ton"]), float(rec["f2_neg_ductility"])])
                    all_valid_X.append([int(v) for v in rec["x_vector"]])

    if not all_valid_Y:
        raise RuntimeError(
            "Ninguna de las semillas completadas contiene soluciones válidas para construir una referencia común."
        )

    Y_all = np.asarray(all_valid_Y, dtype=float)
    X_all = np.asarray(all_valid_X, dtype=int)

    if fixed_bounds is not None:
        a_global = np.asarray(fixed_bounds[0], dtype=float)
        b_global = np.asarray(fixed_bounds[1], dtype=float)
    else:
        a_global = np.min(Y_all, axis=0)
        b_global = np.max(Y_all, axis=0)

    span_global = np.maximum(1.0e-6, b_global - a_global)
    ref_raw_global = b_global + 0.10 * span_global
    ref_norm = np.array([1.10, 1.10], dtype=float)

    _, Y_emp_global_raw, _ = non_dominated_filter(X_all, Y_all)
    Y_emp_global_norm, _, _ = normalize_objectives(
        Y_emp_global_raw, bounds=(a_global, b_global)
    )

    per_seed_common: List[Dict[str, Any]] = []
    for s_data in seed_summaries:
        seed_val = int(s_data.get("provenance", {}).get("seed", s_data.get("config", {}).get("random_seed", -1)))
        m_entry: Dict[str, Any] = {}
        for m_name in method_names:
            m_raw = s_data["methods"][m_name]
            recs = m_raw["records"]
            running_Y: List[List[float]] = []
            running_X: List[List[int]] = []
            hv_hist_global: List[float] = []

            for rec in recs:
                if rec.get("is_valid", False):
                    running_Y.append([float(rec["f1_mass_ton"]), float(rec["f2_neg_ductility"])])
                    running_X.append([int(v) for v in rec["x_vector"]])
                if running_Y:
                    Y_cur_n, _, _ = normalize_objectives(
                        np.asarray(running_Y, dtype=float), bounds=(a_global, b_global)
                    )
                    hv_hist_global.append(hypervolume_2d(Y_cur_n, ref_norm))
                else:
                    hv_hist_global.append(0.0)

            hv_final_g = hv_hist_global[-1] if hv_hist_global else 0.0
            auc_hv_g = float(np.mean(hv_hist_global)) if hv_hist_global else 0.0

            if running_Y:
                has_front = True
                _, Y_nd, _ = non_dominated_filter(
                    np.asarray(running_X, dtype=int), np.asarray(running_Y, dtype=float)
                )
                Y_nd_g_norm, _, _ = normalize_objectives(Y_nd, bounds=(a_global, b_global))
                igd_emp_g: Optional[float] = igd_plus(Y_nd_g_norm, Y_emp_global_norm)
                hv_raw_g = hypervolume_2d(Y_nd, ref_raw_global)
                pf_size = int(Y_nd.shape[0])
            else:
                has_front = False
                igd_emp_g = None
                hv_raw_g = 0.0
                pf_size = 0

            m_entry[m_name] = {
                "has_valid_front": has_front,
                "n_valid_evals": int(m_raw.get("n_valid_evals", len(running_Y))),
                "pareto_size": pf_size,
                "hv_global_norm": hv_final_g,
                "hv_global_raw": hv_raw_g,
                "auc_hv_global_norm": auc_hv_g,
                "igd_plus_empirical_global_norm": igd_emp_g,
                "within_seed_hv_norm": float(m_raw["hv_final_norm"]),
                "within_seed_igd_plus_norm": m_raw["igd_plus_norm"],
                "total_opensees_sec": float(m_raw["total_opensees_sec"]),
                "total_wall_sec": float(m_raw["total_wall_sec"]),
            }
        per_seed_common.append({"seed": seed_val, "methods": m_entry})

    def _stats_1d(vals: List[float]) -> Dict[str, Optional[float]]:
        if not vals:
            return {"mean": None, "std": None, "median": None, "iqr": None, "min": None, "max": None}
        arr = np.asarray(vals, dtype=float)
        q25, q75 = np.percentile(arr, [25.0, 75.0])
        return {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "median": float(np.median(arr)),
            "iqr": float(q75 - q25),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
        }

    aggregate_global: Dict[str, Any] = {}
    aggregate_within_seed: Dict[str, Any] = {}
    for m_name in method_names:
        hvs_g = [r["methods"][m_name]["hv_global_norm"] for r in per_seed_common]
        aucs_g = [r["methods"][m_name]["auc_hv_global_norm"] for r in per_seed_common]
        igds_g = [
            r["methods"][m_name]["igd_plus_empirical_global_norm"]
            for r in per_seed_common
            if r["methods"][m_name]["igd_plus_empirical_global_norm"] is not None
        ]
        times_w = [r["methods"][m_name]["total_wall_sec"] for r in per_seed_common]
        times_o = [r["methods"][m_name]["total_opensees_sec"] for r in per_seed_common]

        aggregate_global[m_name] = {
            "n_runs": len(per_seed_common),
            "n_runs_with_valid_front": len(igds_g),
            "hv_global_norm": _stats_1d(hvs_g),
            "auc_hv_global_norm": _stats_1d(aucs_g),
            "igd_plus_empirical_global_norm": _stats_1d(igds_g),
            "instrumented_wall_sec_mean": float(np.mean(times_w)),
            "opensees_sec_mean": float(np.mean(times_o)),
        }

        hvs_local = [r["methods"][m_name]["within_seed_hv_norm"] for r in per_seed_common]
        igds_local = [
            r["methods"][m_name]["within_seed_igd_plus_norm"]
            for r in per_seed_common
            if r["methods"][m_name]["within_seed_igd_plus_norm"] is not None
        ]
        aggregate_within_seed[m_name] = {
            "note": "Normalización interna relativa a cada semilla individual (no comparable directamente entre escalas distintas).",
            "hv_within_seed_norm": _stats_1d(hvs_local),
            "igd_plus_empirical_within_seed_norm": _stats_1d(igds_local),
        }

    paired_global: Dict[str, Any] = {}
    if "Active_Pareto_Geometry" in method_names:
        for ctrl in (m for m in method_names if m != "Active_Pareto_Geometry"):
            if ctrl in method_names:
                diffs = [
                    r["methods"]["Active_Pareto_Geometry"]["hv_global_norm"]
                    - r["methods"][ctrl]["hv_global_norm"]
                    for r in per_seed_common
                ]
                key_name = f"geom_minus_{ctrl.lower()}"
                paired_global[key_name] = {
                    "values": diffs,
                    "wins": int(sum(1 for d in diffs if d > 0.0)),
                    "ties": int(sum(1 for d in diffs if d == 0.0)),
                    "losses": int(sum(1 for d in diffs if d < 0.0)),
                    "stats": _stats_1d(diffs),
                }

    return {
        "common_reference": {
            "defined_by_seeds": [r["seed"] for r in per_seed_common],
            "defined_by_n_valid_records": int(Y_all.shape[0]),
            "note": (
                "La caja de normalización y el frente empírico se reconstruyen con TODAS las semillas "
                "completadas hasta el momento: el agregado parcial cambia al añadir semillas; "
                "solo el agregado final (todas las semillas) es comparable entre campañas."
            ),
            "a_global_raw": a_global.tolist(),
            "b_global_raw": b_global.tolist(),
            "ref_point_norm": ref_norm.tolist(),
            "ref_point_raw_global": ref_raw_global.tolist(),
            "empirical_global_front_size": int(Y_emp_global_raw.shape[0]),
            "empirical_global_front_raw": Y_emp_global_raw.tolist(),
        },
        "global_common_reference_by_method": aggregate_global,
        "paired_differences_global_hv": paired_global,
        "within_seed_relative_by_method": aggregate_within_seed,
        "per_seed_runs": per_seed_common,
    }
