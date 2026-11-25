"""Resume los casos pareados y comprueba sensibilidad del cruce post-pico."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from src.evaluator.capacity_curve import idealize_capacity_curve
from src.experiments.checkpointing import CheckpointStore, digest
from src.experiments.geometry_ablation import atomic
from src.experiments.orejon_problem import OrejonProblem
from tests.run_orejon_censoring_pilot import (
    DEFAULT_CONFIG, DESIGNS, FRAMES, OUTPUT, SOURCE, evaluate, load_config, read,
)
from tests.run_orejon_vm import exclusive_job


DROP = "strength_drop_15pct"
CAP = "target_drift_cap"
FIELDS = ("mu", "delta_u_m", "peak_kn")
TOLERANCE = .05
EXPLORATORY_DRIFT = .03


def classify(axes):
    causes = {axis["termination"] for axis in axes.values()}
    if causes == {DROP}:
        return "drop_both"
    if causes <= {DROP, CAP}:
        return "censored"
    return "invalid_or_incomplete"


def original_cut(result, axis, cap, options):
    suffix = axis.lower()
    d = getattr(result, f"states_disp_{suffix}_m")
    v = getattr(result, f"states_base_shear_{suffix}_kn")
    if not len(d):
        return {"termination": "no_curve"}
    # Los subpasos de recuperación también aparecen en los recorders.
    # El corte debe hacerse por desplazamiento, nunca por índice de fila.
    end = int(np.searchsorted(d, cap, side="left"))
    reached = bool(d[-1] >= cap * (1 - 1e-5))
    if end < len(d):
        v = np.r_[v[:end], np.interp(cap, d, v)]
        d = np.r_[d[:end], cap]
    fit = idealize_capacity_curve(d, v, ultimate_drop_ratio=options["ultimate_drop_ratio"],
                                  idealization=options["capacity_idealization"])
    if not fit.is_valid:
        cause = "invalid_bilinear"
    elif fit.limit_state_reached:
        cause = DROP
    else:
        cause = CAP if reached else "premature_numerical_failure"
    return dict(termination=cause, mu=float(fit.ductility_mu),
                delta_u_m=float(fit.delta_u_m), peak_kn=float(fit.v_max_kn))


def changes(reference, other):
    same = reference["termination"] == other["termination"]
    differences = {
        field: abs(other[field] - reference[field]) / abs(reference[field])
        for field in FIELDS if reference.get(field) and other.get(field) is not None
    }
    return dict(same_termination=same, relative=differences,
                passes=same and len(differences) == len(FIELDS)
                and max(differences.values()) <= TOLERANCE)


def exploratory_drift_cut(result, axis, options):
    """Sensibilidad a otro estado límite, mediante interpolación en curvas guardadas."""
    suffix = axis.lower()
    d = getattr(result, f"states_disp_{suffix}_m")
    v = getattr(result, f"states_base_shear_{suffix}_kn")
    drift = getattr(result, f"states_story_drift_{suffix}")
    if drift.ndim != 2 or not drift.shape[1] or len(drift) != len(d):
        return {"termination": "no_story_drift"}
    hits = np.flatnonzero(np.max(drift, axis=1) >= EXPLORATORY_DRIFT)
    if not len(hits):
        return {"termination": "drift_not_observed"}
    k = int(hits[0])
    previous = drift[k - 1] if k else np.zeros(drift.shape[1])
    floors = drift[k] >= EXPLORATORY_DRIFT
    fraction = float(np.min((EXPLORATORY_DRIFT - previous[floors]) /
                            (drift[k, floors] - previous[floors])))
    d0, v0 = (d[k - 1], v[k - 1]) if k else (0., 0.)
    fit = idealize_capacity_curve(
        np.r_[d[:k], d0 + fraction * (d[k] - d0)],
        np.r_[v[:k], v0 + fraction * (v[k] - v0)],
        ultimate_drop_ratio=options["ultimate_drop_ratio"], idealization=options["capacity_idealization"],
    )
    cause = "invalid_bilinear" if not fit.is_valid else DROP if fit.limit_state_reached else "story_drift_limit"
    return dict(termination=cause, mu=float(fit.ductility_mu),
                delta_u_m=float(fit.delta_u_m), peak_kn=float(fit.v_max_kn))


def plot(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), layout="constrained")
    indices = np.arange(len(FRAMES))
    scenarios = (("before", "Tope 6,5 %"), ("after", "Tope 8,45 %"))
    categories = (("drop_both", "Caída del 15 % en X e Y", "#087c65"),
                  ("censored", "Censura en al menos un eje", "#cc7a24"),
                  ("invalid_or_incomplete", "Respuesta incompleta", "#817b8f"))
    for j, (key, title) in enumerate(scenarios):
        baseline = np.zeros(len(FRAMES))
        for category, label, color in categories:
            counts = [summary["buildings"][f].get(f"{key}_{category}", 0) for f in FRAMES]
            bars = axes[0].bar(indices + .34 * (j - .5), counts, .31, bottom=baseline,
                               color=color, alpha=.68 if j == 0 else 1, label=label if j == 1 else None)
            axes[0].bar_label(bars, labels=[str(n) if n else "" for n in counts],
                              label_type="center", color="white", fontsize=9)
            baseline += counts
        for i in indices:
            axes[0].text(i + .34 * (j - .5), 8.12, title.replace("Tope ", ""),
                         ha="center", va="bottom", fontsize=8)
    axes[0].set(xticks=indices, xticklabels=list(FRAMES), ylim=(0, 9.3),
                ylabel="Diseños por pórtico", title="Efecto de extender el pushover")
    axes[0].legend(fontsize=8, loc="lower center", bbox_to_anchor=(.5, -.30))
    for j, (key, label, color) in enumerate((
            ("sensitivity", "Perfil con caída del 15 %", "#176187"),
            ("drift_sensitivity", "Deriva exploratoria del 3 %", "#997013"))):
        for i, variant in enumerate(("half_step", "lobatto9")):
            subset = [r for r in summary[key] if r["variant"] == variant]
            passes = sum(r["passes"] for r in subset)
            axes[1].bar(i + .34 * (j - .5), passes, .31, color=color, label=label if i == 0 else None)
            axes[1].text(i + .34 * (j - .5), passes + .35, f"{passes}/{len(subset)}",
                         ha="center", fontsize=9)
    axes[1].set(xticks=[0, 1], xticklabels=["Medio paso", "Lobatto 7 → 9"], ylim=(0, 18),
                ylabel="Comparaciones por eje estables", title="Sensibilidad numérica (tolerancia del 5 %)")
    axes[1].legend(fontsize=8, loc="lower center", bbox_to_anchor=(.5, -.30))
    for ax in axes:
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    fig.savefig(OUTPUT / "comparison.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-drift", action="store_true",
                        help="Verifica por simulación directa el corte del primer diseño de cada pórtico.")
    args = parser.parse_args()
    manifest = read(OUTPUT / "manifest.json")
    _, profile, buildings = load_config(Path(DEFAULT_CONFIG))
    source_seed = manifest["source_seed"]
    original = CheckpointStore(SOURCE / "A" / str(source_seed),
                               dict(**manifest["campaign"], frame="A", seed=source_seed), resume=True)
    options = profile["pushover"]
    summary = dict(tolerance=TOLERANCE, exploratory_drift=EXPLORATORY_DRIFT, buildings={},
                   designs=[], sensitivity=[], drift_sensitivity=[], archived_A_check=[], direct_drift_check=[])
    if args.verify_drift:
        cfg = dict(options, story_drift_limit_x=EXPLORATORY_DRIFT,
                   story_drift_limit_y=EXPLORATORY_DRIFT, accept_capped_ductility=False)
        ident = dict(pilot=manifest, direct_profile=cfg)
        with exclusive_job(OUTPUT / "direct_drift3.lock"):
            for frame in FRAMES:
                evaluate((OUTPUT / "direct_drift3" / frame, ident, frame, 1,
                          manifest["designs"]["1"], buildings[frame], profile, "direct_drift3", cfg))
    for frame in FRAMES:
        height = OrejonProblem(frame, buildings[frame], profile).initial_model.total_height_m
        cap = options["target_drift_ratio"] * height
        counts = Counter()
        for index in DESIGNS:
            design = manifest["designs"][str(index)]
            base = OUTPUT / frame / f"design_{index:02}"
            folder = base / "extended"
            diagnostic = read(folder / "diagnostics.json")
            store = CheckpointStore(folder, dict(**manifest, frame=frame, index=index, variant="extended"),
                                    resume=True)
            result = store.load_result("pushover", design)
            after = diagnostic["axes"]
            before = {axis: original_cut(result, axis, cap, options) for axis in "XY"}
            drift = {axis: exploratory_drift_cut(result, axis, options) for axis in "XY"}
            if frame == "A":
                old = original.load_result("design_" + digest(design), design)
                reference = {
                    axis: dict(old.direction_diagnostics[axis],
                               termination=old.direction_diagnostics[axis]["termination_cause"],
                               peak_kn=getattr(old, f"v_max_{axis.lower()}_kn"))
                    for axis in "XY"
                }
                summary["archived_A_check"].extend(
                    dict(design=index, axis=axis, **changes(reference[axis], before[axis]))
                    for axis in "XY"
                )
                before = reference
            b, a = classify(before), classify(after)
            counts[f"before_{b}"] += 1
            counts[f"after_{a}"] += 1
            counts["rescued"] += int(b == "censored" and a == "drop_both")
            for axis in "XY":
                counts[f"before_axis_{before[axis]['termination']}"] += 1
                counts[f"after_axis_{after[axis]['termination']}"] += 1
                counts[f"exploratory_axis_{drift[axis]['termination']}"] += 1
            counts["exploratory_valid_both"] += int(all(drift[axis]["termination"] in {DROP, "story_drift_limit"}
                                                        for axis in "XY"))
            summary["designs"].append(dict(frame=frame, design=index, mass=diagnostic["mass"],
                                           before=before, after=after, exploratory_drift=drift,
                                           before_class=b, after_class=a))
            direct_path = OUTPUT / "direct_drift3" / frame / "diagnostics.json"
            if index == 1 and direct_path.exists():
                direct = read(direct_path)["axes"]
                summary["direct_drift_check"].extend(
                    dict(frame=frame, axis=axis, **changes(drift[axis], direct[axis])) for axis in "XY"
                )
            if index in manifest["refine"]:
                for variant in ("half_step", "lobatto9"):
                    ref_folder = base / variant
                    refined = read(ref_folder / "diagnostics.json")["axes"]
                    ref_store = CheckpointStore(ref_folder, dict(**manifest, frame=frame, index=index,
                                                                  variant=variant), resume=True)
                    ref_result = ref_store.load_result("pushover", design)
                    for axis in "XY":
                        summary["sensitivity"].append(dict(
                            frame=frame, design=index, variant=variant, axis=axis,
                            extended_cause=after[axis]["termination"], refined_cause=refined[axis]["termination"],
                            **changes(after[axis], refined[axis])
                        ))
                        summary["drift_sensitivity"].append(dict(
                            frame=frame, design=index, variant=variant, axis=axis,
                            **changes(drift[axis], exploratory_drift_cut(ref_result, axis, options))
                        ))
        summary["buildings"][frame] = dict(counts)
    atomic(OUTPUT / "summary.json", summary)
    for frame, counts in summary["buildings"].items():
        print(frame, counts)
    for variant in ("half_step", "lobatto9"):
        subset = [row for row in summary["sensitivity"] if row["variant"] == variant]
        print(variant, sum(row["passes"] for row in subset), "/", len(subset))
        subset = [row for row in summary["drift_sensitivity"] if row["variant"] == variant]
        print("Deriva exploratoria", variant, sum(row["passes"] for row in subset), "/", len(subset))
    print("Prefijos A reproducidos:", sum(row["passes"] for row in summary["archived_A_check"]), "/16")
    if summary["direct_drift_check"]:
        subset = summary["direct_drift_check"]
        print("Corte de deriva vs. simulación directa:", sum(row["passes"] for row in subset), "/", len(subset))
    plot(summary)


if __name__ == "__main__":
    main()
