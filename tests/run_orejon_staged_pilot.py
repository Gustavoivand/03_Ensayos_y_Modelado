"""Verifica la extensión por tramos contra curvas 3D ya guardadas."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from src.experiments.checkpointing import CheckpointStore, sha256
from src.experiments.geometry_ablation import atomic
from tests.run_orejon_censoring_pilot import OUTPUT as BASELINE, evaluate
from tests.run_orejon_chvei import ROOT, identity, load_config, read
from tests.run_orejon_vm import exclusive_job


OUTPUT = ROOT / "data/results/orejon_staged_pushover_20261107"
CONFIG = Path("config/orejon_chvei_staged_3d.json")
CASES = (("A", 2), ("C", 1), ("C", 7), ("D", 4))
DROP = "strength_drop_15pct"
CAP = "target_drift_cap"


def main():
    config, profile, buildings = load_config(CONFIG)
    source = read(BASELINE / "manifest.json")
    ident = dict(campaign=identity(config, profile, buildings), launcher=sha256(Path(__file__)),
                 source_manifest=sha256(BASELINE / "manifest.json"))
    tasks = []
    for frame, index in CASES:
        options = dict(profile["pushover"])
        # C/1 alcanzó este tope con el perfil de medio paso del piloto anterior.
        if (frame, index) == ("C", 1):
            options["max_roof_drift_ratio"] = .0845
        folder = OUTPUT / frame / f"design_{index:02}"
        tasks.append((folder, ident, frame, index, source["designs"][str(index)],
                      buildings[frame], profile, "staged", options))
    with exclusive_job(OUTPUT / "pilot.lock"):
        with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as pool:
            for future in as_completed([pool.submit(evaluate, task) for task in tasks]):
                print(*future.result(), flush=True)
        checks = []
        for folder, _, frame, index, x, _, _, variant, options in tasks:
            store = CheckpointStore(folder, dict(**ident, frame=frame, index=index, variant=variant),
                                    resume=True)
            result = store.load_result("pushover", x)
            for axis, row in result.direction_diagnostics.items():
                d = getattr(result, f"states_disp_{axis.lower()}_m")
                v = getattr(result, f"states_base_shear_{axis.lower()}_kn")
                if not len(d) or d[-1] > row["roof_guard_m"] + 1e-8:
                    raise AssertionError(f"Curva ausente o tope excedido en {frame}/{index}/{axis}.")
                expected_increment = row["roof_guard_m"] / round(
                    options["max_roof_drift_ratio"] / options["target_drift_ratio"] * options["num_steps_m"])
                if not np.all(np.diff(np.r_[0., d]) <= expected_increment + 1e-8):
                    raise AssertionError(f"Incremento superior al nominal en {frame}/{index}/{axis}.")
                cause = row["termination_cause"]
                if cause == DROP:
                    if not row["online_strength_drop"] or v[-1] > .85 * np.max(v) + 1e-7:
                        raise AssertionError(f"Cruce sin respaldo en la curva de {frame}/{index}/{axis}.")
                    if np.any(v[np.argmax(v) + 1:-1] <= .85 * np.max(v)):
                        raise AssertionError(f"Se continuó después de la caída en {frame}/{index}/{axis}.")
                if cause == CAP and (not row["endpoint_censored"] or result.is_valid):
                    raise AssertionError(f"Censura admitida en {frame}/{index}/{axis}.")
                checks.append(dict(frame=frame, design=index, axis=axis, termination=cause,
                                   delta_end=float(d[-1]), final_over_peak=float(v[-1] / np.max(v)),
                                   **{key: row[key] for key in ("mu", "delta_u_m", "extension_chunks",
                                                               "nominal_increment_m", "roof_guard_m")}))
        causes = {row["termination"] for row in checks}
        if not {DROP, CAP} <= causes or not any(row["extension_chunks"] for row in checks):
            raise AssertionError("El piloto debe ejercitar caída, tope y extensión.")
        atomic(OUTPUT / "summary.json", dict(identity=ident, checks=checks))


if __name__ == "__main__":
    main()
