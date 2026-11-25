"""Banco 2D con oráculo exhaustivo: anchor_CHVEI_f10 frente a CHVEI y NSGA-II directo.

Uso (desde 03_Ensayos_y_Modelado):
  .venv/Scripts/python.exe -X utf8 -m tests.run_planar_oracle_suite
  .venv/Scripts/python.exe -X utf8 -m tests.run_planar_oracle_suite --frames A --seeds 2 --output data/results/planar_oracle_smoke

No ejecuta pushovers: consulta la tabla exhaustiva ya calculada. Cada política sólo ve
las respuestas (mu) de los diseños que consultó; la masa es el objetivo barato exacto.
"""
import argparse
import itertools
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from src.experiments.geometry_ablation import front_indices, rng, select_mix_c_anchor
from src.optimization.geometry import find_knee_point_index
from src.optimization.metrics import hypervolume_2d
from src.optimization.nsga2 import NSGA2Config, NSGA2Optimizer
from tests.orejon_chvei import chvei, gp_predict

ROOT = Path(__file__).resolve().parents[1]


def catalog(frame_cfg):
    options = [len(frame_cfg[role]) for _ in frame_cfg["heights_m"]
               for role in ("column_sections_m", "beam_sections_m")]
    return np.array(list(itertools.product(*(range(n) for n in options))), dtype=int)


def key(obj):
    return (round(float(obj[0]), 10), round(float(obj[1]), 10))


def load_frame(cfg, frame):
    src = json.loads((ROOT / cfg["source_config"]).read_text(encoding="utf-8"))
    X = catalog(src["buildings"][frame])
    responses = json.loads((ROOT / cfg["oracle_dir"] / f"{frame}.json").read_text(encoding="utf-8"))["responses"]
    if len(responses) != len(X) or not all(r["valid"] for r in responses):
        raise ValueError(f"Oráculo {frame} incompatible con el catálogo o con respuestas inválidas.")
    ref = json.loads((ROOT / cfg["reference_dir"] / f"reference_{frame}.json").read_text(encoding="utf-8"))
    F = np.asarray(ref["front"], dtype=float)
    F = F[np.argsort(F[:, 0])]
    Zf = (F - F.min(axis=0)) / (F.max(axis=0) - F.min(axis=0))
    k = find_knee_point_index(Zf)
    dist = np.linalg.norm(Zf - Zf[k], axis=1)
    rhos = [cfg["knee_metric"]["primary_rho"], *cfg["knee_metric"]["secondary_rho"]]
    return dict(
        X=X, mass=np.array([r["mass"] for r in responses]), mu=np.array([r["mu"] for r in responses]),
        initial={int(s): v for s, v in src["initial"][frame].items()}, seeds=[int(s) for s in src["seeds"]],
        lower=np.asarray(ref["lower"]), span=np.asarray(ref["span"]), hv_ref=float(ref["hv_reference"]),
        front_keys=[key(f) for f in F], knee=F[k].tolist(),
        regions={rho: {key(F[i]) for i in np.flatnonzero(dist <= rho)} for rho in rhos},
        extremes={key(F[0]), key(F[-1])},
    )


def chvei_scores(data, cfg, rows, avail):
    """CHVEI (Loka et al.) con masa normalizada exacta y -mu modelado por GP Matérn 5/2."""
    m_lo, m_hi = data["mass"].min(), data["mass"].max()
    ids = np.array([r["design_id"] for r in rows])
    Xn = data["X"] / data["X"].max(axis=0)
    target = -np.array([r["mu"] for r in rows])
    mean, sd, length = gp_predict(Xn[ids], target, Xn[avail], cfg["gp_lengths"])
    cheap = (data["mass"][avail] - m_lo) / (m_hi - m_lo)
    observed = np.column_stack([(data["mass"][ids] - m_lo) / (m_hi - m_lo), target])
    return chvei(cheap, mean, sd, observed, np.asarray(cfg["chvei_reference"])), mean, cheap, length


def propose_surrogate(data, cfg, rows, method, seed, prev_anchors):
    step = len(rows) + 1
    seen = {r["design_id"] for r in rows}
    avail = np.array([i for i in range(len(data["X"])) if i not in seen])
    chooser = rng(seed, step, 12)
    if method == "random":
        return int(chooser.choice(avail)), dict(rule="random_catalog")
    score, mean, cheap, length = chvei_scores(data, cfg, rows, avail)
    eligible = np.arange(len(avail))
    info = dict(gp_length=length)
    if method.startswith("anchor_CHVEI"):
        floor = int(method.rsplit("_f", 1)[1]) / 100.0 if "_f" in method else 0.0
        Y = np.column_stack([cheap, mean])
        front = front_indices(Y)
        draw = float(rng(seed, step, 14).random())
        _, sel = select_mix_c_anchor(Y[front], draw, rng(seed, step, 16), 0.0, 1.0,
                                     prev_anchors=prev_anchors,
                                     params=dict(cfg["mix_c_anchor"], min_radius_front_fraction=floor))
        w = sel["active_window"]
        if w is not None:
            inside = np.flatnonzero(np.abs(cheap - w["center"]) <= w["r_applied"] + 1e-12)
            if len(inside):
                eligible = inside
        info.update(requested=sel["requested"], effective=sel["effective"], fallback=sel["fallback"],
                    anchors=sel["anchors"], active_window=w, n_window=int(len(eligible)))
    sub = score[eligible]
    if sub.max() <= 0:
        sub = -mean[eligible]  # sin mejora esperada: mayor mu predicha
        info["rule"] = "no_improvement_max_mean"
    else:
        info["rule"] = "max_chvei"
    j = int(eligible[chooser.choice(np.flatnonzero(sub == sub.max()))])
    info["score"] = float(score[j])
    return int(avail[j]), info


def run_nsga2(data, cfg, seed, budget, query):
    """NSGA-II directo: población inicial = diseños iniciales compartidos, generaciones de pop_size."""
    nc = cfg["nsga2"]
    X = data["X"]
    index = {tuple(x): i for i, x in enumerate(X)}
    opt = NSGA2Optimizer(X.min(axis=0), X.max(axis=0),
                         NSGA2Config(pop_size=nc["pop_size"], n_generations=1,
                                     crossover_prob=nc["crossover_prob"], mutation_prob=nc["mutation_prob"]))
    init = data["initial"][seed][:cfg["n_initial"]]
    for i in init:
        query(i, "initial")
    X_pop = X[init].copy()
    Y_pop = np.column_stack([data["mass"][init], -data["mu"][init]])
    evaluated = {tuple(x) for x in X_pop}
    generator = rng(seed, 0, 303)
    gen = 1
    while len(evaluated) < budget:
        X_off = opt.generate_offspring(X_pop, Y_pop, min(nc["pop_size"], budget - len(evaluated)),
                                       generator, exclude_keys=evaluated)
        if len(X_off) == 0:
            break
        ids = [index[tuple(x)] for x in X_off]
        for i in ids:
            query(i, f"nsga2_gen_{gen}")
            evaluated.add(tuple(X[i]))
        Y_off = np.column_stack([data["mass"][ids], -data["mu"][ids]])
        X_pop, Y_pop = opt.environmental_selection(np.vstack([X_pop, X_off]), np.vstack([Y_pop, Y_off]),
                                                   nc["pop_size"])
        gen += 1


def run_one(args):
    frame, seed, method, cfg, out_dir = args
    path = Path(out_dir) / frame / str(seed) / f"{method}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["summary"]
    data = load_frame(cfg, frame)
    budget = cfg["budget"][method]
    rows, curves = [], dict(hv=[], **{f"knee_{r}": [] for r in data["regions"]}, interior=[])
    observed = set()
    front_set = set(data["front_keys"])
    t0 = time.perf_counter()

    def query(i, rule, info=None):
        if any(r["design_id"] == i for r in rows):
            raise RuntimeError("Consulta duplicada.")
        mu = float(data["mu"][i])
        rows.append(dict(step=len(rows) + 1, design_id=int(i), mass=float(data["mass"][i]), mu=mu,
                         rule=rule, info=info))
        observed.add(key((data["mass"][i], -mu)))
        Y = np.array([(r["mass"], -r["mu"]) for r in rows])
        curves["hv"].append(100 * hypervolume_2d((Y - data["lower"]) / data["span"], cfg["hv_reference"])
                            / data["hv_ref"])
        for rho, region in data["regions"].items():
            curves[f"knee_{rho}"].append(100 * len(region & observed) / len(region))
        curves["interior"].append(len((front_set - data["extremes"]) & observed))

    if method == "NSGA2":
        run_nsga2(data, cfg, seed, budget, query)
    else:
        for i in data["initial"][seed][:cfg["n_initial"]]:
            query(int(i), "initial")
        prev = None
        while len(rows) < budget:
            i, info = propose_surrogate(data, cfg, rows, method, seed, prev)
            if info.get("anchors") is not None:
                prev = info["anchors"]
            query(i, info.get("rule"), info)
    n0 = cfg["n_initial"]
    summary = dict(frame=frame, seed=seed, method=method, budget=len(rows), seconds=time.perf_counter() - t0,
                   **{f"{name}_at_{b}": curves[name][b - 1] for name in curves for b in (n0, 50, budget)
                      if b <= len(rows)})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(summary=summary, curves=curves, rows=rows, knee=data["knee"]),
                               default=float, ensure_ascii=False), encoding="utf-8")
    return summary


def boot_ci(diff, gen, reps=10000):
    diff = np.asarray(diff, dtype=float)
    m = gen.choice(diff, (reps, len(diff))).mean(axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def paired(a, b, gen):
    d = np.asarray(a, float) - np.asarray(b, float)
    return dict(mean=float(d.mean()), ci95=boot_ci(d, gen), wins=int((d > 0).sum()),
                ties=int((d == 0).sum()), losses=int((d < 0).sum()))


def analyze(cfg, out_dir, frames, seeds, focus="anchor_CHVEI_f10"):
    gen = np.random.default_rng(20261125)
    rho0 = cfg["knee_metric"]["primary_rho"]
    metrics = [f"knee_{rho0}", *[f"knee_{r}" for r in cfg["knee_metric"]["secondary_rho"]], "hv", "interior"]
    curves = {}
    for f in frames:
        for s in seeds:
            for m in cfg["methods"]:
                d = json.loads((Path(out_dir) / f / str(s) / f"{m}.json").read_text(encoding="utf-8"))
                curves[(f, s, m)] = d["curves"]
    pairs = [(f, s) for f in frames for s in seeds]
    variants = [(m, 50) for m in cfg["methods"]] + [("NSGA2", cfg["budget"]["NSGA2"])]

    def val(f, s, m, b, metric):
        return curves[(f, s, m)][metric][b - 1]

    out, lines = dict(frames=frames, n_seeds=len(seeds), pooled={}, by_frame={}), []
    for scope, scope_pairs in [("todos", pairs)] + [(f, [p for p in pairs if p[0] == f]) for f in frames]:
        table = {}
        for m, b in variants:
            label = f"{m}@{b}"
            row = {}
            for metric in metrics:
                v = [val(f, s, m, b, metric) for f, s in scope_pairs]
                row[metric] = dict(mean=float(np.mean(v)))
                if not (m == focus and b == 50):
                    row[metric]["paired_focus_minus"] = paired(
                        [val(f, s, focus, 50, metric) for f, s in scope_pairs], v, gen)
            table[label] = row
        # Evaluaciones que NSGA-II necesita para igualar a la propuesta en B = 50. Sólo se
        # consideran pares en los que la propuesta mejoró sobre el diseño inicial común, y se
        # busca desde la evaluación n0 (antes ambos comparten exactamente los mismos datos).
        n0 = cfg["n_initial"]
        match = {}
        for metric in metrics:
            need, informative = [], 0
            for f, s in scope_pairs:
                target = val(f, s, focus, 50, metric)
                if target <= val(f, s, focus, n0, metric) + 1e-12:
                    continue
                informative += 1
                c = curves[(f, s, "NSGA2")][metric]
                need.append(next((t + 1 for t in range(n0 - 1, len(c)) if c[t] >= target - 1e-12), None))
            reached = [n for n in need if n is not None]
            match[metric] = dict(informative_pairs=informative, reached=len(reached), total=len(need),
                                 median_evals=float(np.median(reached)) if reached else None)
        key_out = "pooled" if scope == "todos" else "by_frame"
        if scope == "todos":
            out["pooled"] = dict(table=table, nsga2_evals_to_match=match)
        else:
            out["by_frame"][scope] = dict(table=table, nsga2_evals_to_match=match)
        lines.append(f"\n=== {scope} ({len(scope_pairs)} pares pórtico-semilla) ===")
        lines.append(f"{'método':<22}" + "".join(f"{mt:>14}" for mt in metrics))
        for label, row in table.items():
            lines.append(f"{label:<22}" + "".join(f"{row[mt]['mean']:>14.2f}" for mt in metrics))
        lines.append(f"Diferencia pareada {focus}@50 - método: media [IC95] (G/E/P)")
        for label, row in table.items():
            if label == f"{focus}@50":
                continue
            parts = []
            for mt in metrics:
                p = row[mt]["paired_focus_minus"]
                parts.append(f"{mt}: {p['mean']:+.2f} [{p['ci95'][0]:+.2f}; {p['ci95'][1]:+.2f}] "
                             f"({p['wins']}/{p['ties']}/{p['losses']})")
            lines.append(f"  vs {label:<20} " + " | ".join(parts))
        lines.append("NSGA-II: evaluaciones para igualar a la propuesta en B=50, en pares donde ésta mejoró "
                     "el inicio (alcanzados en <=125 / pares, mediana): " +
                     "; ".join(f"{mt}: {v['reached']}/{v['total']}, {v['median_evals']}" for mt, v in match.items()))
    (Path(out_dir) / "summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    text = "\n".join(lines)
    (Path(out_dir) / "summary.txt").write_text(text, encoding="utf-8")
    plot(cfg, out_dir, frames, seeds, curves)
    return text


def plot(cfg, out_dir, frames, seeds, curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rho0 = cfg["knee_metric"]["primary_rho"]
    fig, axes = plt.subplots(2, len(frames), figsize=(4.2 * len(frames), 7), squeeze=False)
    for col, f in enumerate(frames):
        for row, (metric, label) in enumerate([("hv", "cobertura HV (%)"),
                                               (f"knee_{rho0}", f"cobertura rodilla rho={rho0} (%)")]):
            ax = axes[row][col]
            for m in cfg["methods"]:
                C = np.array([curves[(f, s, m)][metric] for s in seeds])
                ax.plot(np.arange(1, C.shape[1] + 1), C.mean(axis=0), label=m)
            ax.axvline(50, color="k", ls=":", lw=1)
            ax.set_title(f"Pórtico {f}")
            ax.set_xlabel("evaluaciones costosas")
            ax.set_ylabel(label)
            ax.grid(alpha=.3)
    axes[0][-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(Path(out_dir) / "evolution.png", dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/planar_oracle_suite_20261125.json")
    ap.add_argument("--output")
    ap.add_argument("--frames", nargs="*")
    ap.add_argument("--seeds", type=int, help="usar sólo las primeras N semillas")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    cfg = json.loads((ROOT / a.config).read_text(encoding="utf-8"))
    frames = a.frames or cfg["frames"]
    src = json.loads((ROOT / cfg["source_config"]).read_text(encoding="utf-8"))
    seeds = [int(s) for s in src["seeds"]][: a.seeds or None]
    out_dir = ROOT / (a.output or f"data/results/{cfg['name']}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config_used.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    jobs = [(f, s, m, cfg, str(out_dir)) for f in frames for s in seeds for m in cfg["methods"]]
    t0 = time.time()
    with Pool(a.workers) as pool:
        for i, s in enumerate(pool.imap_unordered(run_one, jobs), start=1):
            print(f"[{i}/{len(jobs)}] {s['frame']} {s['seed']} {s['method']:<18} "
                  f"HV@50={s['hv_at_50']:.2f} rodilla@50={s[f'knee_{cfg['knee_metric']['primary_rho']}_at_50']:.0f} "
                  f"{s['seconds']:.1f}s (total {time.time() - t0:.0f}s)", flush=True)
    print(analyze(cfg, out_dir, frames, seeds))


if __name__ == "__main__":
    main()
