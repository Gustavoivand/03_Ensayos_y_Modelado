"""Piloto pareado de extensión del pushover 3D sin cambiar las campañas."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from src.evaluator.capacity_curve import idealize_capacity_curve
from src.evaluator.pushover_runner import PushoverConfig
from src.experiments.checkpointing import CheckpointStore, PersistentOrejonProblem, sha256
from src.experiments.geometry_ablation import atomic
from tests.run_orejon_chvei import DEFAULT_CONFIG, ROOT, identity, load_config, read
from tests.run_orejon_vm import exclusive_job


SOURCE = ROOT / "data/results/orejon_chvei_3d"
OUTPUT = ROOT / "data/results/orejon_censoring_pilot_20261107"
DESIGNS = tuple(range(1, 9))
REFINEMENT_DESIGNS = (1, 7)
FRAMES = "ABCD"


def axis_summary(result, axis, height, base_config, prefix=False):
    suffix = axis.lower()
    d = getattr(result, f"states_disp_{suffix}_m")
    v = getattr(result, f"states_base_shear_{suffix}_kn")
    drift = getattr(result, f"states_story_drift_{suffix}")
    if prefix:
        # El escenario extendido conserva el paso nominal del perfil original.
        # Cada fila de recorder corresponde a un paso exterior confirmado.
        n = base_config["num_steps_m"]
        d, v, drift = d[:n], v[:n], drift[:n]
    if not len(d):
        return {"termination": "no_curve", "mu": None}
    bilinear = idealize_capacity_curve(d, v, ultimate_drop_ratio=base_config["ultimate_drop_ratio"],
                                       idealization=base_config["capacity_idealization"])
    if prefix:
        if not bilinear.is_valid:
            cause = "invalid_bilinear"
        elif bilinear.limit_state_reached:
            cause = "strength_drop_15pct"
        elif len(d) == n and d[-1] >= .98 * base_config["target_drift_ratio"] * height:
            cause = "target_drift_cap"
        else:
            cause = "premature_numerical_failure"
    else:
        cause = result.direction_diagnostics[axis]["termination_cause"]
    drift_u = None
    if drift.ndim == 2 and len(drift) == len(d) and drift.shape[1] and bilinear.delta_u_m > 0:
        drift_u = max(float(np.interp(bilinear.delta_u_m, d, drift[:, i]))
                      for i in range(drift.shape[1]))
    return dict(termination=cause, mu=float(bilinear.ductility_mu) if bilinear.is_valid else None,
                delta_u_m=float(bilinear.delta_u_m), delta_y_m=float(bilinear.delta_y_m),
                peak_kn=float(bilinear.v_max_kn), roof_end_ratio=float(d[-1] / height),
                final_over_peak=float(v[-1] / max(np.max(v), 1e-12)),
                max_story_drift_at_u=drift_u)


def evaluate(task):
    folder, ident, frame, index, x, building, profile, variant, options = task
    store = CheckpointStore(folder, dict(**ident, frame=frame, index=index, variant=variant), resume=True)
    problem = PersistentOrejonProblem(frame, building, profile, store=store)
    result = problem.make_runner(PushoverConfig(**options)).evaluate(x, "pushover")
    height = problem.initial_model.total_height_m
    output = dict(frame=frame, design=index, variant=variant, x=x, mass=result.mass_ton,
                  elapsed_sec=result.elapsed_sec,
                  axes={axis: axis_summary(result, axis, height, profile["pushover"]) for axis in "XY"})
    if variant == "extended":
        output["original_prefix"] = {
            axis: axis_summary(result, axis, height, profile["pushover"], prefix=True) for axis in "XY"
        }
    atomic(Path(folder) / "diagnostics.json", output)
    return frame, index, variant, [output["axes"][axis]["termination"] for axis in "XY"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("Se requiere al menos un proceso.")
    config, profile, buildings = load_config(Path(DEFAULT_CONFIG))
    if read(SOURCE / "identity.json") != identity(config, profile, buildings):
        raise ValueError("La campaña CHVEI y el evaluador local no coinciden.")
    seed = config["seeds"][0]
    source = SOURCE / "A" / str(seed)
    original = CheckpointStore(source, dict(**identity(config, profile, buildings), frame="A", seed=seed),
                               resume=True)
    designs = {i: original.read_json("observations", f"initial_{i:06}")["x"] for i in DESIGNS}
    base = profile["pushover"]
    steps = base["num_steps_m"]
    extended = dict(base, target_drift_ratio=base["target_drift_ratio"] * 1.3,
                    num_steps_m=steps * 13 // 10)
    variants = {
        "extended": extended,
        "half_step": dict(extended, num_steps_m=2 * extended["num_steps_m"]),
        "lobatto9": dict(extended, n_integration_pts=9),
    }
    ident = dict(campaign=identity(config, profile, buildings), launcher=sha256(Path(__file__)),
                 source_seed=seed, designs={str(i): x for i, x in designs.items()},
                 variants=variants, refine=list(REFINEMENT_DESIGNS))
    tasks = [
        (OUTPUT / frame / f"design_{index:02}" / variant, ident, frame, index,
         designs[index], buildings[frame], profile, variant, options)
        for variant, options in variants.items()
        for index in (DESIGNS if variant == "extended" else REFINEMENT_DESIGNS)
        for frame in FRAMES
    ]
    with exclusive_job(OUTPUT / "pilot.lock"):
        manifest = OUTPUT / "manifest.json"
        if manifest.exists() and read(manifest) != ident:
            raise ValueError("Cambió la identidad del piloto.")
        if not manifest.exists():
            atomic(manifest, ident)
        with ProcessPoolExecutor(max_workers=args.jobs, mp_context=get_context("spawn")) as pool:
            futures = [pool.submit(evaluate, task) for task in tasks]
            for i, future in enumerate(as_completed(futures), 1):
                print(f"[{i}/{len(tasks)}]", *future.result(), flush=True)


if __name__ == "__main__":
    main()
