"""Compara mix_A, mix_C, mix_C_local y CHVEI en los cuatro modelos 3D sin oráculo."""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from src.evaluator.pushover_runner import PushoverConfig
from src.experiments.checkpointing import CheckpointStore, PersistentOrejonProblem, digest, sha256
from src.experiments.geometry_ablation import (
    MIX_C_LOCAL_WEIGHTS,
    POLICIES,
    atomic,
    front_indices,
    max_window_radius,
    reconstruct_mix_c_local_state,
    rng,
    select,
    select_mix_c_local,
)
from src.experiments.runner import collect_environment_versions, compute_code_fingerprint
from src.ml.random_forest import RandomForestRegressorScratch
from src.optimization.metrics import hypervolume_2d
from tests.orejon_chvei import (
    analyze_compromise_union,
    chvei,
    gp_predict,
    observed_front,
    summarize_mix_c_local,
    verify_catalog_mass_bounds,
)
from tests.run_orejon_vm import exclusive_job


ROOT = Path(__file__).resolve().parents[1]
METHODS = ("mix_A", "mix_C", "mix_C_local", "CHVEI")
CONTROLS = ("mix_A", "mix_C", "CHVEI")
DEFAULT_CONFIG = "config/orejon_mix_c_local_r2_chvei_staged_3d.json"
DEFAULT_OUTPUT = "data/results/orejon_mix_c_local_r2_chvei_staged_3d"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_config(path):
    config = read(ROOT / path)
    profile = read(ROOT / config["physical_profile"])["profile"]
    geometry = read(ROOT / profile["reference_geometry"])["buildings"]
    if config["n_initial"] != 10 or config["budget"] <= 10:
        raise ValueError("Se requieren diez iniciales y presupuesto total mayor que diez.")
    if not config["seeds"] or len(set(config["seeds"])) != len(config["seeds"]):
        raise ValueError("Se requieren semillas distintas.")
    if not set(config["buildings"]) <= set(geometry):
        raise ValueError("La configuración cita un edificio desconocido.")
    if config["candidate_count"] < 2 or not all(x > 0 for x in config["gp_lengths"]) or not config["gp_lengths"]:
        raise ValueError("Tamaño de muestra candidata o grilla GP inválida.")
    if config["reference"][0] <= 1 or config["reference"][1] != 0:
        raise ValueError("La referencia debe quedar más allá de la masa máxima y usar mu=0.")
    if (POLICIES["mix_A"] != [0, 0, 1]
            or POLICIES["mix_C"] != [0.5, 0.25, 0.25]
            or tuple(MIX_C_LOCAL_WEIGHTS) != (0.625, 0.375)):
        raise ValueError("Las políticas ya no corresponden a la ablación declarada.")
    if "methods" in config and tuple(config["methods"]) != METHODS:
        raise ValueError("La lista de métodos en la configuración no coincide con el protocolo.")
    if "mix_c_local_weights" in config and tuple(config["mix_c_local_weights"]) != (0.625, 0.375):
        raise ValueError("Los pesos de mix_C_local no coinciden con (0.625, 0.375).")
    PushoverConfig(**profile["pushover"])
    return config, profile, geometry


def identity(config, profile, geometry):
    # Sólo el presupuesto operativo queda fuera de la identidad científica.
    frozen = {key: value for key, value in config.items() if key != "budget"}
    helpers = [Path(__file__), ROOT / "tests/orejon_chvei.py", ROOT / "tests/run_orejon_vm.py"]
    return dict(
        protocol=digest([frozen, profile, geometry]),
        code=compute_code_fingerprint(ROOT),
        launchers={path.name: sha256(path) for path in helpers},
        environment=collect_environment_versions(),
    )


def points(rows):
    return np.asarray([(r["mass"], -r["mu"]) for r in rows if r["valid"]]).reshape(-1, 2)


def _method_checkpoint_paths(folder, method):
    """Filtra exactamente `<method>_<step_digits>.json` sin mezclar prefijos (p. ej. mix_C vs mix_C_local)."""
    prefix = f"{method}_"
    matched = []
    if not folder.exists():
        return matched
    for path in folder.glob(f"{method}_*.json"):
        stem = path.stem
        if not stem.startswith(prefix):
            continue
        suffix = stem[len(prefix):]
        if suffix.isdigit():
            matched.append((int(suffix), path))
    matched.sort(key=lambda item: item[0])
    return [path for _, path in matched]


class Case:
    def __init__(self, problem, store, config, frame, seed):
        self.problem = problem
        self.store = store
        self.config = config
        self.frame = frame
        self.seed = seed
        self.n0 = config["n_initial"]
        self.reference = np.asarray(config["reference"], dtype=float)
        self.low, self.high = problem.catalog.bounds_int
        self.mass_low, self.mass_high, self.mass_star = verify_catalog_mass_bounds(problem)
        self.mass_span = self.mass_high - self.mass_low
        self.r_max = max_window_radius(self.mass_low, self.mass_high, self.mass_star)
        self.initial = self.sample(self.n0, step=0, role=10)

    def sample(self, count, step, role):
        """Uniforme sin reemplazo mediante identificadores en base mixta."""
        generator = rng(self.seed, step, role)
        ids = generator.choice(self.problem.catalog.universe_size, count, replace=False)
        sizes = self.high - self.low + 1
        return np.column_stack(np.unravel_index(ids, tuple(sizes))) + self.low

    def normalize_mass(self, objectives):
        normalized = objectives.copy()
        normalized[:, 0] = (normalized[:, 0] - self.mass_low) / self.mass_span
        return normalized

    def hv(self, rows):
        return hypervolume_2d(self.normalize_mass(points(rows)), self.reference)

    def proposals(self, history, method, pool):
        step = len(history) + 1
        start = time.perf_counter()
        known = {tuple(row["x"]) for row in history}
        available = pool[[tuple(x) not in known for x in pool]]
        if not len(available):
            available = self.problem.catalog.sample_random(1, rng(self.seed, step, 11), known)
        mass = self.problem.mass_evaluator.evaluate_batch_ton(available)
        valid = [row for row in history if row["valid"]]
        info = dict(
            requested="untrained",
            effective="random_insufficient_data",
            fallback="insufficient_training",
            n_training=len(valid),
            mu_predicted=None,
            mu_sd=None,
            score=None,
            gp_length=None,
        )
        if method == "mix_C_local":
            reconstruct_mix_c_local_state(
                history, mass_star=self.mass_star, mass_min=self.mass_low, mass_max=self.mass_high
            )
            info.update(
                requested_branch="untrained",
                effective_branch="random_insufficient_data",
                fallback_reason="insufficient_training",
                expansion_reason=None,
                adjustment_reason="insufficient_training",
                reason="insufficient_training",
                draw=None,
                mass_star=float(self.mass_star),
                mass_min=float(self.mass_low),
                mass_max=float(self.mass_high),
                r_min=None,
                r_max=float(self.r_max),
                front_size=0,
                active_window=None,
                anchors=None,
            )
        chooser = rng(self.seed, step, 12)
        if len(valid) < 2:
            idx = int(chooser.integers(len(available)))
        else:
            train = np.asarray([row["x"] for row in valid])
            target = -np.asarray([row["mu"] for row in valid])
            if method == "CHVEI":
                scale = self.high - self.low
                mean, sd, length = gp_predict(
                    (train - self.low) / scale, target, (available - self.low) / scale,
                    self.config["gp_lengths"],
                )
                scores = chvei((mass - self.mass_low) / self.mass_span, mean, sd,
                               self.normalize_mass(points(valid)), self.reference)
                idx = int(chooser.choice(np.flatnonzero(scores == scores.max())))
                info.update(
                    requested="CHVEI",
                    effective="CHVEI",
                    fallback=None,
                    mu_predicted=float(-mean[idx]),
                    mu_sd=float(sd[idx]),
                    score=float(scores[idx]),
                    gp_length=length,
                )
            else:
                forest = RandomForestRegressorScratch(**self.config["rf"])
                forest.fit_all(train, target, rng(self.seed, step, 13))
                mean = forest.predict(available)
                estimates = np.column_stack([mass, mean])
                front = front_indices(estimates)
                draw = float(rng(self.seed, step, 14).random())
                if method == "mix_C_local":
                    prev_anchors = reconstruct_mix_c_local_state(
                        history,
                        mass_star=self.mass_star,
                        mass_min=self.mass_low,
                        mass_max=self.mass_high,
                    )
                    j, selection = select_mix_c_local(
                        estimates[front],
                        self.mass_star,
                        draw,
                        chooser,
                        prev_anchors=prev_anchors,
                        X_front=available[front],
                        mass_min=self.mass_low,
                        mass_max=self.mass_high,
                    )
                    idx = int(front[j])
                    info.update(selection, mu_predicted=float(-mean[idx]))
                else:
                    j, selection = select(estimates[front], method, draw, chooser)
                    idx = int(front[j])
                    info.update(
                        requested=selection["requested"],
                        effective=selection["effective"],
                        fallback=selection["fallback"],
                        draw=selection["draw"],
                        delta_nonconvexity=selection["delta_nonconvexity"],
                        mu_predicted=float(-mean[idx]),
                    )
        x_chosen = available[idx].tolist()
        mass_cheap = float(mass[idx])
        return dict(
            x=x_chosen,
            design_id="design_" + digest(x_chosen),
            mass_cheap=mass_cheap,
            mass_normalized=float((mass_cheap - self.mass_low) / self.mass_span),
            algorithm_sec=time.perf_counter() - start,
            **info,
        )

    def record(self, method, step, choice_factory, evaluator):
        key = f"{method}_{step:06}"
        row = self.store.read_json("observations", key)
        if row is not None:
            return row
        choice = self.store.read_json("choices", key)
        if choice is None:
            choice = self.store.json_value("choices", key, choice_factory())
        x = choice["x"]
        design_id = choice.get("design_id") or ("design_" + digest(x))
        mass_cheap = float(choice.get("mass_cheap") if choice.get("mass_cheap") is not None
                           else self.problem.mass_evaluator.evaluate_fast_ton(x))
        hits_before = self.store.hits
        result = evaluator.evaluate(x, design_id)
        valid = bool(result.is_valid and np.isfinite(result.ductility_mu) and result.ductility_mu > 0)
        censored = bool(getattr(result, "has_censored_axis", False))
        diag = getattr(result, "direction_diagnostics", None) or {}
        diag_x = diag.get("X") or {}
        diag_y = diag.get("Y") or {}
        status_x = diag_x.get("status", result.status if valid or censored else None)
        status_y = diag_y.get("status", result.status if valid or censored else None)
        term_x = diag_x.get("termination_cause", getattr(result, "termination_cause", None))
        term_y = diag_y.get("termination_cause", getattr(result, "termination_cause", None))
        censored_x = bool(diag_x.get("endpoint_censored", False))
        censored_y = bool(diag_y.get("endpoint_censored", False))
        ext_x = int(diag_x.get("extension_chunks", 0) or 0)
        ext_y = int(diag_y.get("extension_chunks", 0) or 0)
        mu_x = float(getattr(result, "ductility_mu_x", 0.0) or 0.0)
        mu_y = float(getattr(result, "ductility_mu_y", 0.0) or 0.0)

        if valid:
            numerical_failure = False
        elif diag_x or diag_y:
            pure_guard_censor = bool(
                censored
                and all(
                    d.get("status") in ("ok_drop_15pct", "ok_drop_20pct", "censored_at_target_drift", "ok_at_displacement_cap")
                    for d in (diag_x, diag_y) if d
                )
            )
            numerical_failure = not pure_guard_censor
        else:
            numerical_failure = not censored

        mass_obs = float(result.mass_ton)
        mu_obs = float(result.ductility_mu) if valid else None
        mu_pred = choice.get("mu_predicted")
        if valid and mu_pred is not None:
            signed_error_mu = float(mu_obs - float(mu_pred))
            abs_error_mu = float(abs(signed_error_mu))
            norm_mass_diff = (mass_obs - mass_cheap) / self.mass_span
            objective_distance = float(np.hypot(norm_mass_diff, signed_error_mu))
        else:
            signed_error_mu = None
            abs_error_mu = None
            objective_distance = None

        row = {
            **choice,
            "step": step,
            "design_id": design_id,
            "mass_cheap": mass_cheap,
            "mass_normalized": float((mass_cheap - self.mass_low) / self.mass_span),
            "valid": valid,
            "status": result.status,
            "status_x": status_x,
            "status_y": status_y,
            "termination_x": term_x,
            "termination_y": term_y,
            "censored": censored,
            "censored_x": censored_x,
            "censored_y": censored_y,
            "numerical_failure": numerical_failure,
            "extension_chunks_x": ext_x,
            "extension_chunks_y": ext_y,
            "mass": mass_obs,
            "mu": mu_obs,
            "mu_x": mu_x if mu_x > 0 else None,
            "mu_y": mu_y if mu_y > 0 else None,
            "signed_error_mu": signed_error_mu,
            "abs_error_mu": abs_error_mu,
            "objective_distance": objective_distance,
            "fe_sec": float(result.elapsed_sec),
            "reused": self.store.hits > hits_before,
        }
        return self.store.json_value("observations", key, row)

    def histories(self):
        """Lee sólo observaciones confirmadas; la elección pendiente está aparte."""
        obs_folder = self.store.folder / "checkpoints/observations"
        histories = {key: [] for key in ("initial", *METHODS)}
        for method, rows in histories.items():
            for path in _method_checkpoint_paths(obs_folder, method):
                row = self.store.read_json("observations", path.stem)
                rows.append(row)
            start = 1 if method == "initial" else self.n0 + 1
            if [r["step"] for r in rows] != list(range(start, start + len(rows))):
                raise ValueError(f"Trayectoria discontinua: {method}.")
        initial = histories.pop("initial")
        if len(initial) > self.n0 or [r["x"] for r in initial] != self.initial[:len(initial)].tolist():
            raise ValueError("La inicialización guardada no corresponde a la semilla.")
        for method, extra in histories.items():
            if extra and len(initial) != self.n0:
                raise ValueError("Faltan consultas iniciales.")
            histories[method] = initial + extra
            if len({tuple(row["x"]) for row in histories[method]}) != len(histories[method]):
                raise ValueError(f"Diseño repetido en la trayectoria {method}.")
        reconstruct_mix_c_local_state(
            histories["mix_C_local"],
            mass_star=self.mass_star,
            mass_min=self.mass_low,
            mass_max=self.mass_high,
        )
        return histories

    def run(self, budget):
        evaluator = self.problem.make_runner(PushoverConfig(**self.problem.config["pushover"]))
        histories = self.histories()
        done = min(map(len, histories.values()))
        for index in range(done, self.n0):
            x_init = self.initial[index].tolist()
            m_init = float(self.problem.mass_evaluator.evaluate_fast_ton(x_init))
            row = self.record(
                "initial",
                index + 1,
                lambda x_init=x_init, m_init=m_init: dict(
                    x=x_init,
                    design_id="design_" + digest(x_init),
                    mass_cheap=m_init,
                    mass_normalized=float((m_init - self.mass_low) / self.mass_span),
                    requested="initial",
                    effective="initial",
                    fallback=None,
                    n_training=0,
                    algorithm_sec=0.0,
                    mu_predicted=None,
                    mu_sd=None,
                    score=None,
                    gp_length=None,
                ),
                evaluator,
            )
            for rows in histories.values():
                rows.append(row)
            print(f"{self.frame} s{self.seed} inicial {index + 1}/10 · {row['status']}", flush=True)
        for step in range(max(done, self.n0) + 1, budget + 1):
            if all(len(rows) >= step for rows in histories.values()):
                continue
            pool = self.sample(self.config["candidate_count"], step, role=15)
            for method, rows in histories.items():
                if len(rows) >= step:
                    continue
                row = self.record(method, step, lambda rows=rows, method=method, pool=pool: self.proposals(rows, method, pool), evaluator)
                rows.append(row)
                print(f"{self.frame} s{self.seed} {method} {step}/{budget} · HV {self.hv(rows):.5f}"
                      f" · {row['status']} · {row['effective']}", flush=True)
        return histories


def _plot_mix_c_local_diagnostics(output, case, budget, local_summary):
    import matplotlib.pyplot as plt

    records = local_summary["step_records"]
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    steps = [r["step"] for r in records]
    m_star = case.mass_star

    axes[0].axhline(m_star, color="black", linestyle="--", linewidth=1.2, label=f"M* = {m_star:.2f} t")
    if steps:
        low_w = [r["active_window_low"] if r["active_window_low"] is not None else np.nan for r in records]
        high_w = [r["active_window_high"] if r["active_window_high"] is not None else np.nan for r in records]
        axes[0].fill_between(steps, low_w, high_w, color="tab:green", alpha=0.18, label="Ventana efectiva [M*-2r, M*+r]")
        knee_m = [r["knee_mass"] if r["knee_available"] else np.nan for r in records]
        gap_m = [r["gap_mass"] if r["gap_available"] else np.nan for r in records]
        chosen_m = [r["chosen_mass"] for r in records]
        axes[0].plot(steps, knee_m, "o-", color="tab:blue", label="Ancla rodilla")
        axes[0].plot(steps, gap_m, "s-", color="tab:orange", label="Ancla GAP")
        axes[0].plot(steps, chosen_m, "x", color="tab:red", markersize=7, label="Diseño sorteado")
    axes[0].set_ylabel("Masa sísmica [t]")
    axes[0].set_title(f"Evolución de anclas y ventana asimétrica · mix_C_local · {case.frame} s{case.seed} (B={budget})")
    axes[0].grid(alpha=0.25)
    axes[0].legend(loc="best", fontsize=8)

    if steps:
        r_min_v = [r["r_min"] if r["r_min"] is not None else np.nan for r in records]
        r_act = [r["active_r_applied"] if r["active_r_applied"] is not None else np.nan for r in records]
        r_knee = [r["knee_r_applied"] if r["knee_r_applied"] is not None else np.nan for r in records]
        r_gap = [r["gap_r_applied"] if r["gap_r_applied"] is not None else np.nan for r in records]
        axes[1].axhline(case.r_max, color="tab:purple", linestyle="-.", linewidth=1.0, label=f"r_max = {case.r_max:.2f} t")
        axes[1].plot(steps, r_act, "o-", color="tab:green", label="r aplicado (efectivo)")
        axes[1].plot(steps, r_knee, "--", color="tab:blue", alpha=0.8, label="r aplicado (rodilla)")
        axes[1].plot(steps, r_gap, "--", color="tab:orange", alpha=0.8, label="r aplicado (GAP)")
        axes[1].plot(steps, r_min_v, ":", color="0.35", label="r_min")
    axes[1].set_ylabel("Radio [t]")
    axes[1].set_title("Evolución de radios aplicados y radio mínimo r_min")
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc="best", fontsize=8)

    if steps:
        a_knee = [r["knee_alpha_applied"] if r["knee_alpha_applied"] is not None else np.nan for r in records]
        a_gap = [r["gap_alpha_applied"] if r["gap_alpha_applied"] is not None else np.nan for r in records]
        a_act = [r["active_alpha_applied"] if r["active_alpha_applied"] is not None else np.nan for r in records]
        axes[2].plot(steps, a_act, "o-", color="tab:green", label="alfa aplicado (efectivo)")
        axes[2].plot(steps, a_knee, "--", color="tab:blue", alpha=0.8, label="alfa aplicado (rodilla)")
        axes[2].plot(steps, a_gap, "--", color="tab:orange", alpha=0.8, label="alfa aplicado (GAP)")
    axes[2].set_xlabel("Paso de consulta")
    axes[2].set_ylabel("Factor alfa")
    axes[2].set_title("Evolución de alfa por rama")
    axes[2].grid(alpha=0.25)
    axes[2].legend(loc="best", fontsize=8)

    fig.tight_layout()
    fig.savefig(output / "mix_c_local_diagnostics.png", dpi=160)
    plt.close(fig)


def report(case, histories):
    """Compara el prefijo común disponible para las cuatro políticas."""
    budget = min(map(len, histories.values()))
    if budget < case.n0:
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    histories = {method: rows[:budget] for method, rows in histories.items()}
    compromise = analyze_compromise_union(
        histories, case.n0, case.mass_star, case.mass_low, case.mass_high
    )
    local_diag = summarize_mix_c_local(
        histories["mix_C_local"], case.n0, case.mass_star,
        mass_min=case.mass_low, mass_max=case.mass_high,
    )

    output = case.store.folder / "reports" / f"B{budget}"
    output.mkdir(parents=True, exist_ok=True)
    target_budget = int(case.config["budget"])
    metrics = dict(
        frame=case.frame,
        seed=case.seed,
        budget=budget,
        effective_budget=budget,
        target_budget=target_budget,
        is_partial_prefix=bool(budget < target_budget),
        n_initial=case.n0,
        reference=case.reference.tolist(),
        mass_bounds=dict(
            mass_min=float(case.mass_low),
            mass_max=float(case.mass_high),
            mass_span=float(case.mass_span),
            mass_star=float(case.mass_star),
            r_max=float(case.r_max),
        ),
        objective_distance_note=(
            "Con masa barata exacta (M_observada == M_barata), la diferencia en masa normalizada es nula "
            "y la distancia euclídea en (masa_normalizada, -mu) coincide con |mu_observada - mu_predicha| "
            "dentro de tolerancia de punto flotante."
        ),
        interpretation_note=(
            "Una mejora de mix_C_local frente a mix_C mide el efecto de la política local completa con el "
            "mismo bosque aleatorio y lote discreto. Frente a CHVEI también cambia el modelo sustituto "
            "(RF frente a GP Matérn 5/2). Este perfil por tramos (6,5 % a 9,75 %) se interpreta por separado "
            "de la campaña histórica sin extensión."
        ),
        methods={},
        paired_vs_mix_C_local={},
        empirical_union_reference=compromise,
        mix_c_local_diagnostics=local_diag,
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    curves_by_method = {}
    with (output / "progress.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=(
            "method", "step", "design_id", "hv", "mass_cheap", "mass", "mu_predicted", "mu",
            "signed_error_mu", "abs_error_mu", "objective_distance",
            "valid", "censored", "censored_x", "censored_y", "numerical_failure",
            "requested", "effective", "fallback",
            "status", "status_x", "status_y", "algorithm_sec", "fe_sec", "reused",
        ))
        writer.writeheader()
        for method, rows in histories.items():
            curve = [float(case.hv(rows[:i])) for i in range(1, budget + 1)]
            curves_by_method[method] = curve
            front = observed_front(points(rows))
            line = axes[0].plot(range(1, budget + 1), curve, label=method)[0]
            if len(front):
                axes[1].plot(front[:, 0], -front[:, 1], "o-", label=method, color=line.get_color())

            signed_errors = []
            abs_errors = []
            obj_distances = []
            dist_diffs = []
            for hv_val, row in zip(curve, rows):
                pred = row.get("mu_predicted")
                m_cheap = float(row.get("mass_cheap", row["mass"]))
                if row["valid"] and pred is not None:
                    s_err = float(row["mu"] - float(pred))
                    a_err = float(abs(s_err))
                    o_dist = float(np.hypot((float(row["mass"]) - m_cheap) / case.mass_span, s_err))
                    signed_errors.append(s_err)
                    abs_errors.append(a_err)
                    obj_distances.append(o_dist)
                    dist_diffs.append(abs(o_dist - a_err))
                else:
                    s_err = None
                    a_err = None
                    o_dist = None
                values = {
                    **row,
                    "method": method,
                    "design_id": row.get("design_id") or ("design_" + digest(row["x"])),
                    "mass_cheap": m_cheap,
                    "hv": hv_val,
                    "signed_error_mu": s_err,
                    "abs_error_mu": a_err,
                    "objective_distance": o_dist,
                }
                writer.writerow({key: values.get(key) for key in writer.fieldnames})

            n_total = len(rows)
            n_post = max(0, n_total - case.n0)
            n_valid = int(sum(bool(r["valid"]) for r in rows))
            n_censored = int(sum(bool(r.get("censored")) for r in rows))
            n_censored_invalid = int(sum(bool(r.get("censored")) and not bool(r["valid"]) for r in rows))
            n_num_fail = int(sum(bool(r.get("numerical_failure")) for r in rows))
            n_insufficient = int(sum(r.get("effective") == "random_insufficient_data" for r in rows[case.n0:]))
            comp_m = compromise["by_method"][method]
            max_diff_tol = float(max(dist_diffs)) if dist_diffs else 0.0

            metrics["methods"][method] = dict(
                hv=curve[-1],
                hv_initial=curve[case.n0 - 1],
                hv_mean=float(np.mean(curve[case.n0 - 1:])),
                hv_mean_from_initial=float(np.mean(curve[case.n0 - 1:])),
                hv_mean_post_initial=float(np.mean(curve[case.n0:])) if budget > case.n0 else curve[case.n0 - 1],
                hv_mean_all_steps=float(np.mean(curve)),
                hv_curve=curve,
                queries_attempted=n_total,
                post_initial_queries=n_post,
                valid=n_valid,
                valid_rate=float(n_valid / n_total) if n_total else 0.0,
                censored=n_censored,
                censored_excluded=n_censored_invalid,
                censored_valid=int(sum(bool(r.get("censored")) and bool(r["valid"]) for r in rows)),
                censoring_rate=float(n_censored / n_total) if n_total else 0.0,
                numerical_failures=n_num_fail,
                failure_rate=float(n_num_fail / n_total) if n_total else 0.0,
                insufficient_data_recoveries=n_insufficient,
                reused_evaluations=int(sum(bool(r.get("reused")) for r in rows)),
                new_interior_observed=comp_m["new_interior_observed"],
                new_interior_exclusive=comp_m["new_interior_exclusive"],
                new_interior_shared=comp_m["new_interior_shared"],
                mean_signed_error_mu=float(np.mean(signed_errors)) if signed_errors else None,
                mean_abs_error_mu=float(np.mean(abs_errors)) if abs_errors else None,
                mean_objective_distance=float(np.mean(obj_distances)) if obj_distances else None,
                max_abs_diff_objective_distance_vs_abs_error_mu=max_diff_tol,
                objective_distance_matches_abs_error_mu=bool(max_diff_tol <= 1e-8),
                algorithm_sec=float(sum(r["algorithm_sec"] for r in rows)),
                fe_sec_equivalent=float(sum(r["fe_sec"] for r in rows)),
            )

    local_m = metrics["methods"]["mix_C_local"]
    local_curve = curves_by_method["mix_C_local"]
    for ctrl in CONTROLS:
        ctrl_m = metrics["methods"][ctrl]
        ctrl_curve = curves_by_method[ctrl]
        metrics["paired_vs_mix_C_local"][ctrl] = dict(
            control=ctrl,
            effective_budget=budget,
            delta_hv_final=float(local_m["hv"] - ctrl_m["hv"]),
            delta_hv_mean_from_initial=float(local_m["hv_mean_from_initial"] - ctrl_m["hv_mean_from_initial"]),
            delta_hv_mean_post_initial=float(local_m["hv_mean_post_initial"] - ctrl_m["hv_mean_post_initial"]),
            delta_new_interior_observed=int(local_m["new_interior_observed"] - ctrl_m["new_interior_observed"]),
            delta_valid=int(local_m["valid"] - ctrl_m["valid"]),
            delta_censoring_rate=float(local_m["censoring_rate"] - ctrl_m["censoring_rate"]),
            delta_failure_rate=float(local_m["failure_rate"] - ctrl_m["failure_rate"]),
            delta_hv_curve=[float(a - b) for a, b in zip(local_curve, ctrl_curve)],
        )

    union_pts = compromise["union_front_points"]
    if union_pts:
        u_mass = [p["mass"] for p in union_pts]
        u_mu = [p["mu"] for p in union_pts]
        axes[1].plot(u_mass, u_mu, "k--", linewidth=1.1, alpha=0.65, label="Unión empírica")
    axes[0].axvline(case.n0, color="0.45", linestyle=":", label="Inicio compartido")
    axes[0].set(xlabel="Consultas por política", ylabel="Hipervolumen · referencia fija")
    axes[1].axvline(case.mass_star, color="0.25", linestyle="--", label=f"M* = {case.mass_star:.1f} t")
    axes[1].set(xlabel="Masa sísmica [t]", ylabel="Ductilidad", title="Frentes observados y M*")
    for ax in axes:
        ax.grid(alpha=.2)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)
    prefix_tag = f"B={budget} (parcial de {target_budget})" if budget < target_budget else f"B={budget}"
    fig.suptitle(f"Pórtico {case.frame} · semilla {case.seed} · {prefix_tag}")
    fig.tight_layout()
    fig.savefig(output / "progress.png", dpi=160)
    plt.close(fig)

    _plot_mix_c_local_diagnostics(output, case, budget, local_diag)

    if local_diag["step_records"]:
        with (output / "mix_c_local_steps.csv").open("w", newline="", encoding="utf-8") as stream:
            fieldnames = tuple(local_diag["step_records"][0].keys())
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            for rec in local_diag["step_records"]:
                writer.writerow(rec)

    with (output / "compromise_union.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=(
            "index", "mass", "mu", "distance_to_mass_star", "is_extreme",
            "from_shared_initial", "is_new_interior", "ownership", "exclusive_method",
            "methods", "post_initial_methods", "design_ids", "x_vectors",
        ))
        writer.writeheader()
        for pt in union_pts:
            writer.writerow(dict(
                index=pt["index"],
                mass=pt["mass"],
                mu=pt["mu"],
                distance_to_mass_star=pt["distance_to_mass_star"],
                is_extreme=pt["is_extreme"],
                from_shared_initial=pt["from_shared_initial"],
                is_new_interior=pt["is_new_interior"],
                ownership=pt["ownership"],
                exclusive_method=pt["exclusive_method"],
                methods=";".join(pt["methods"]),
                post_initial_methods=";".join(pt["post_initial_methods"]),
                design_ids=";".join(d["design_id"] for d in pt["designs"]),
                x_vectors=";".join(json.dumps(d["x"]) for d in pt["designs"]),
            ))

    atomic(output / "summary.json", metrics)
    return metrics


def write_campaign_summary(output, summaries):
    if not summaries:
        return
    paired_rows = []
    for item in summaries:
        for ctrl, diff in item["paired_vs_mix_C_local"].items():
            paired_rows.append(dict(
                frame=item["frame"],
                seed=item["seed"],
                effective_budget=item["effective_budget"],
                is_partial_prefix=item["is_partial_prefix"],
                control=ctrl,
                hv_mix_C_local=item["methods"]["mix_C_local"]["hv"],
                hv_control=item["methods"][ctrl]["hv"],
                delta_hv_final=diff["delta_hv_final"],
                delta_hv_mean_from_initial=diff["delta_hv_mean_from_initial"],
                delta_hv_mean_post_initial=diff["delta_hv_mean_post_initial"],
                delta_new_interior_observed=diff["delta_new_interior_observed"],
            ))
    payload = dict(
        n_cases=len(summaries),
        cases=[
            dict(
                frame=s["frame"],
                seed=s["seed"],
                effective_budget=s["effective_budget"],
                target_budget=s["target_budget"],
                is_partial_prefix=s["is_partial_prefix"],
                mass_star=s["mass_bounds"]["mass_star"],
                methods={
                    m: {k: v for k, v in d.items() if k != "hv_curve"}
                    for m, d in s["methods"].items()
                },
                paired_vs_mix_C_local={
                    c: {k: v for k, v in d.items() if k != "delta_hv_curve"}
                    for c, d in s["paired_vs_mix_C_local"].items()
                },
            )
            for s in summaries
        ],
        paired_differences=paired_rows,
    )
    atomic(output / "campaign_summary.json", payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(DEFAULT_CONFIG))
    parser.add_argument("--output", type=Path, default=Path(DEFAULT_OUTPUT))
    parser.add_argument("--buildings", nargs="+", choices=list("ABCD"))
    parser.add_argument("--seeds", type=int, help="Cantidad de semillas del prefijo predefinido.")
    parser.add_argument("--budget", type=int, help="Consultas totales por política, incluidas las diez iniciales.")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check", action="store_true", help="Comprueba entradas y cuenta llamadas; no simula.")
    action.add_argument("--report", action="store_true", help="Exporta resultados comparables ya guardados; no simula.")
    args = parser.parse_args()
    config, profile, geometry = load_config(args.config)
    buildings = args.buildings or config["buildings"]
    seed_count = args.seeds if args.seeds is not None else len(config["seeds"])
    budget = args.budget if args.budget is not None else config["budget"]
    if not 1 <= seed_count <= len(config["seeds"]) or budget < config["n_initial"]:
        parser.error("Cantidad de semillas o presupuesto fuera de rango.")
    if len(set(buildings)) != len(buildings) or not set(buildings) <= set(config["buildings"]):
        parser.error("Selección de edificios inválida.")
    seeds = config["seeds"][:seed_count]
    output = ROOT / args.output
    if args.check:
        calls = config["n_initial"] + len(METHODS) * (budget - config["n_initial"])
        print(json.dumps(dict(
            config=str(args.config),
            output=str(args.output),
            methods=list(METHODS),
            buildings=buildings,
            seeds=seeds,
            budget=budget,
            max_pushover_designs_per_pair=calls,
            max_pushover_designs=calls * len(buildings) * len(seeds),
        ), indent=2))
        return
    ident = identity(config, profile, geometry)
    with exclusive_job(output / "campaign.lock"):
        manifest = output / "identity.json"
        if not manifest.exists():
            if args.report:
                parser.error("Todavía no hay campaña guardada en esa salida.")
            atomic(manifest, ident)
        if read(manifest) != ident:
            raise ValueError("Cambió el protocolo, el evaluador, el código o el entorno. Usar otra salida.")
        summaries = []
        for frame in buildings:
            for seed in seeds:
                folder = output / frame / str(seed)
                if args.report and not folder.exists():
                    continue
                store = CheckpointStore(folder, dict(**ident, frame=frame, seed=seed), resume=True)
                problem = PersistentOrejonProblem(frame, geometry[frame], profile, store=store)
                case = Case(problem, store, config, frame, seed)
                histories = case.histories() if args.report else case.run(budget)
                if args.budget is not None or not args.report:
                    histories = {key: rows[:budget] for key, rows in histories.items()}
                summary = report(case, histories)
                if summary:
                    summaries.append(summary)
                    print(f"Informe {frame} s{seed}: {folder / 'reports' / ('B' + str(summary['budget']))}",
                          flush=True)
        write_campaign_summary(output, summaries)


if __name__ == "__main__":
    main()
