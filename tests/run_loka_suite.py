"""Suite BNH/SRN de Loka et al. (2024) con políticas geométricas y CHVEI con factibilidad.

Uso (desde 03_Ensayos_y_Modelado):
  .venv/Scripts/python.exe -m tests.run_loka_suite --config config/loka_suite_20261123.json
  .venv/Scripts/python.exe -m tests.run_loka_suite --config ... --problems BNH --seeds 1 --budget 40 --output data/results/loka_smoke

Cada corrida (problema, semilla, método) es independiente; los métodos de una misma semilla
comparten el diseño inicial y el lote de candidatos de cada paso. Sólo cuentan las
evaluaciones costosas (f2, g2); f1 y g1 se calculan exactamente sobre el lote.
"""
import argparse
import csv
import json
import os
import time
from math import erfc, sqrt
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from src.experiments.geometry_ablation import (
    front_indices, rng, select, select_mix_c_anchor, select_mix_c_local,
)
from src.experiments.loka_benchmarks import (
    dense_reference, get_problem, halton, knee_coverage, knee_recovery, true_front_and_knee,
)
from src.ml.random_forest import RandomForestRegressorScratch
from src.optimization.metrics import hypervolume_2d
from tests.orejon_chvei import chvei, gp_predict

ROOT = Path(__file__).resolve().parents[1]


def normal_cdf(z):
    return np.fromiter((0.5 * erfc(-v / sqrt(2)) for v in np.ravel(z)), float, count=np.size(z))


def observed_points(history, feasible_only=True):
    rows = [h for h in history if h["feasible"]] if feasible_only else history
    return np.asarray([(h["f_cheap"], h["f_expensive"]) for h in rows], dtype=float).reshape(-1, 2)


def candidate_lot(problem, seed, step, count):
    """Lote uniforme común a todos los métodos; se descartan los infactibles baratos."""
    X = problem.scale(rng(seed, step, 20).random((count, problem.dim)))
    ok = problem.g_cheap(X) <= 0
    return X[ok]


def propose(problem, cfg, ref_info, seed, step, method, history, prev_anchors):
    X = candidate_lot(problem, seed, step, cfg["candidate_count"])
    f_cheap = problem.f_cheap(X)
    chooser = rng(seed, step, 12)
    info = dict(method=method)
    if method == "random":
        return X[int(chooser.integers(len(X)))], dict(info, effective="random")
    train = problem.unit(np.asarray([h["x"] for h in history]))
    y_f = np.asarray([h["f_expensive"] for h in history])
    y_g = np.asarray([h["g_expensive"] for h in history])
    U = problem.unit(X)
    # "anchor_CHVEI_f10": híbrida con piso de radio = 0,10 del rango barato del frente estimado.
    floor_fraction = 0.0
    if method.startswith("anchor_CHVEI_f"):
        floor_fraction = int(method.rsplit("_f", 1)[1]) / 100.0
        method = "anchor_CHVEI"
    if method in ("CHVEI_C", "anchor_CHVEI"):
        mf, sf, lf = gp_predict(train, y_f, U, cfg["gp_lengths"])
        mg, sg, lg = gp_predict(train, y_g, U, cfg["gp_lengths"])
        pof = np.where(sg > 0, normal_cdf(-mg / np.maximum(sg, 1e-300)), (mg <= 0).astype(float))
        score = chvei(f_cheap, mf, sf, observed_points(history), problem.reference) * pof
        eligible = np.arange(len(X))
        extra = {}
        if method == "anchor_CHVEI":
            # Híbrida: la ventana de mix_C_anchor (sobre el frente de la media del GP) define
            # la región; CHVEI x PoF elige el máximo dentro de ella.
            pool = np.flatnonzero(mg <= 0)
            if len(pool) == 0:
                pool = np.arange(len(X))
            Y = np.column_stack([f_cheap[pool], mf[pool]])
            front = front_indices(Y)
            draw = float(rng(seed, step, 14).random())
            _, sel = select_mix_c_anchor(Y[front], draw, rng(seed, step, 16), ref_info["cheap_min"],
                                         ref_info["cheap_max"], prev_anchors=prev_anchors,
                                         params=dict(cfg["mix_c_anchor"],
                                                     min_radius_front_fraction=floor_fraction))
            w = sel["active_window"]
            if w is not None:
                eps = 1e-12 * max(1.0, abs(w["center"]), w["r_applied"])
                inside = np.flatnonzero(np.abs(f_cheap - w["center"]) <= w["r_applied"] + eps)
                if len(inside):
                    eligible = inside
            extra = {key: sel.get(key) for key in ("requested", "effective", "fallback", "draw",
                                                    "front_size", "anchors", "active_window")}
            extra["n_window_candidates"] = int(len(eligible))
        sub = score[eligible]
        if sub.max() <= 0:
            sub, rule = pof[eligible], "pof_only_no_improvement"
        else:
            rule = "chvei_x_pof"
        k = int(eligible[chooser.choice(np.flatnonzero(sub == sub.max()))])
        return X[k], dict(info, rule=rule, score=float(score[k]), pof=float(pof[k]),
                          f_pred=float(mf[k]), gp_length_f=lf, gp_length_g=lg,
                          **({"effective": rule} if method == "CHVEI_C" else extra))
    # Sufijo "_gp": mismo selector con la media del GP de CHVEI_C en lugar del RF.
    surrogate = "gp" if method.endswith("_gp") else "rf"
    method = method[:-3] if surrogate == "gp" else method
    if surrogate == "gp":
        f_pred, _, _ = gp_predict(train, y_f, U, cfg["gp_lengths"])
        g_pred, _, _ = gp_predict(train, y_g, U, cfg["gp_lengths"])
    else:
        rf_f = RandomForestRegressorScratch(**cfg["rf"]).fit_all(train, y_f, rng(seed, step, 13))
        rf_g = RandomForestRegressorScratch(**cfg["rf"]).fit_all(train, y_g, rng(seed, step, 15))
        f_pred, g_pred = rf_f.predict(U), rf_g.predict(U)
    info["surrogate"] = surrogate
    pool = np.flatnonzero(g_pred <= 0)
    feasibility_rule = "predicted_feasible"
    if len(pool) == 0:
        pool = np.arange(len(X))
        feasibility_rule = "no_predicted_feasible_all_candidates"
    Y = np.column_stack([f_cheap[pool], f_pred[pool]])
    front = front_indices(Y)
    draw = float(rng(seed, step, 14).random())
    if method == "mix_C_local":
        j, sel = select_mix_c_local(Y[front], ref_info["mass_star"], draw, chooser,
                                    prev_anchors=prev_anchors, mass_min=ref_info["cheap_min"],
                                    mass_max=ref_info["cheap_max"])
    elif method == "mix_C_anchor":
        j, sel = select_mix_c_anchor(Y[front], draw, chooser, ref_info["cheap_min"],
                                     ref_info["cheap_max"], prev_anchors=prev_anchors,
                                     params=cfg["mix_c_anchor"])
    else:
        j, sel = select(Y[front], method, draw, chooser)
    k = int(pool[front[j]])
    keep = ("requested", "effective", "fallback", "draw", "front_size", "anchors", "active_window")
    return X[k], dict(info, feasibility_rule=feasibility_rule, f_pred=float(f_pred[k]),
                      g_pred=float(g_pred[k]), **{key: sel.get(key) for key in keep if key in sel})


def run_one(args):
    problem_name, seed, method, cfg, ref_info, out_dir = args
    path = Path(out_dir) / problem_name / str(seed) / f"{method}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["summary"]
    problem = get_problem(problem_name, cfg.get("swap_objectives", False))
    n0 = cfg["n_initial"] or 11 * problem.dim + 1
    shift = np.random.default_rng(np.random.SeedSequence([int(seed), 0, 99])).random(problem.dim)
    X0 = problem.scale(halton(n0, problem.dim, shift))
    history, prev_anchors, hv_curve = [], None, []
    t0 = time.perf_counter()

    def add(x, step, info):
        ev = problem.evaluate(x)
        history.append(dict(step=step, x=[float(v) for v in np.ravel(x)],
                            f_cheap=float(ev["f_cheap"][0]), f_expensive=float(ev["f_expensive"][0]),
                            g_cheap=float(ev["g_cheap"][0]), g_expensive=float(ev["g_expensive"][0]),
                            feasible=bool(ev["feasible"][0]), info=info))
        hv_curve.append(hypervolume_2d(observed_points(history), problem.reference))

    for i, x in enumerate(X0, start=1):
        add(x, i, dict(method="initial"))
    for step in range(n0 + 1, cfg["budget"] + 1):
        x, info = propose(problem, cfg, ref_info, seed, step, method, history, prev_anchors)
        if info.get("anchors") is not None:
            prev_anchors = info["anchors"]
        add(x, step, info)
    hv_true = ref_info["hv"]
    post = hv_curve[n0:]
    summary = dict(problem=problem_name, seed=int(seed), method=method, n_initial=n0,
                   budget=cfg["budget"], hv=hv_curve[-1], hv_initial=hv_curve[n0 - 1],
                   hv_mean_post_initial=float(np.mean(post)) if post else hv_curve[-1],
                   gap_to_truth_pct=100 * (hv_true - hv_curve[-1]) / hv_true,
                   n_feasible=int(sum(h["feasible"] for h in history)),
                   n_feasible_post_initial=int(sum(h["feasible"] for h in history[n0:])),
                   seconds=time.perf_counter() - t0)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(summary=summary, hv_curve=hv_curve, history=history),
                               default=float, ensure_ascii=False), encoding="utf-8")
    return summary


def bootstrap_ci(values, rng_, reps=10000):
    values = np.asarray(values, dtype=float)
    means = rng_.choice(values, (reps, len(values))).mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def aggregate(summaries, cfg, refs, out_dir, focus="mix_C_anchor", tag=""):
    out = dict(config=cfg, references=refs, problems={})
    boot = np.random.default_rng(20261123)
    lines = []
    for prob in cfg["problems"]:
        rows = [s for s in summaries if s["problem"] == prob]
        by = {m: {s["seed"]: s for s in rows if s["method"] == m} for m in cfg["methods"]}
        seeds = sorted(set.intersection(*(set(v) for v in by.values())))
        table = {}
        for m in cfg["methods"]:
            hv = np.array([by[m][s]["hv"] for s in seeds])
            gap = np.array([by[m][s]["gap_to_truth_pct"] for s in seeds])
            auc = np.array([by[m][s]["hv_mean_post_initial"] for s in seeds])
            feas = np.array([by[m][s]["n_feasible_post_initial"] for s in seeds])
            entry = dict(hv_mean=float(hv.mean()), hv_sd=float(hv.std(ddof=1)) if len(hv) > 1 else 0.0,
                         gap_pct_mean=float(gap.mean()), auc_mean=float(auc.mean()),
                         feasible_post_initial_mean=float(feas.mean()))
            if m != focus and focus in by:
                diff = np.array([by[focus][s]["hv"] - by[m][s]["hv"] for s in seeds])
                entry["paired_focus_minus_method"] = dict(
                    mean=float(diff.mean()), ci95=bootstrap_ci(diff, boot) if len(diff) > 1 else None,
                    wins=int((diff > 0).sum()), ties=int((diff == 0).sum()), losses=int((diff < 0).sum()))
            table[m] = entry
        out["problems"][prob] = dict(n_seeds=len(seeds), hv_true=refs[prob]["hv"], methods=table)
        lines.append(f"\n{prob}  (HV verdadero ~ {refs[prob]['hv']:.6g}, {len(seeds)} semillas)")
        lines.append(f"{'método':<14}{'HV medio':>14}{'brecha %':>10}{'AUC':>14}{'fact.post':>10}   {focus} - método [IC95] (G/E/P)")
        for m, e in table.items():
            p = e.get("paired_focus_minus_method")
            ptxt = "" if p is None else (f"{p['mean']:+.4g} [{p['ci95'][0]:+.4g}; {p['ci95'][1]:+.4g}] "
                                         f"({p['wins']}/{p['ties']}/{p['losses']})" if p["ci95"] else f"{p['mean']:+.4g}")
            lines.append(f"{m:<14}{e['hv_mean']:>14.6g}{e['gap_pct_mean']:>10.3f}{e['auc_mean']:>14.6g}"
                         f"{e['feasible_post_initial_mean']:>10.1f}   {ptxt}")
    (Path(out_dir) / f"summary{tag}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    with open(Path(out_dir) / f"runs{tag}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summaries[0].keys()))
        w.writeheader()
        w.writerows(summaries)
    text = "\n".join(lines)
    (Path(out_dir) / f"summary{tag}.txt").write_text(text, encoding="utf-8")
    return text


def knee_analysis(cfg, out_dir, focus, tag=""):
    """Métrica principal acordada: puntos factibles recuperados en la rodilla verdadera.

    Parámetros fijados antes de la campaña en cfg["knee_metric"] (eps, rho); la malla
    de sensibilidad se reporta como secundaria. Se cuentan las observaciones posteriores
    al diseño inicial (el inicial es común a todos los métodos).
    """
    km = cfg["knee_metric"]
    boot = np.random.default_rng(20261124)
    out, lines = {}, []
    for prob in cfg["problems"]:
        truth = true_front_and_knee(get_problem(prob, cfg.get("swap_objectives", False)),
                                    cfg["reference_grid_per_axis"])
        # metric -> (eps, rho) -> method -> seed -> valor
        metrics = {"puntos": {}, "cobertura_pct": {}}
        grid = [(e, r) for e in km["sensitivity_eps"] for r in km["sensitivity_rho"]]
        for m in cfg["methods"]:
            for path in sorted((Path(out_dir) / prob).glob(f"*/{m}.json")):
                d = json.loads(path.read_text(encoding="utf-8"))
                n0 = d["summary"]["n_initial"]
                post = [h for h in d["history"][n0:] if h["feasible"]]
                P = [(h["f_cheap"], h["f_expensive"]) for h in post]
                seed = d["summary"]["seed"]
                for e, r in grid:
                    metrics["puntos"].setdefault((e, r), {}).setdefault(m, {})[seed] = \
                        float(knee_recovery(P, truth, e, r).sum())
                    metrics["cobertura_pct"].setdefault((e, r), {}).setdefault(m, {})[seed] = \
                        100.0 * knee_coverage(P, truth, e, r)
        out[prob] = dict(knee=truth["knee"].tolist(), knee_norm=truth["knee_norm"].tolist(),
                         eps=km["eps"], rho=km["rho"])
        for name, counts in metrics.items():
            prim = counts[(km["eps"], km["rho"])]
            seeds = sorted(set.intersection(*(set(v) for v in prim.values())))
            table = {}
            for m in cfg["methods"]:
                v = np.array([prim[m][s] for s in seeds], dtype=float)
                e = dict(mean=float(v.mean()), median=float(np.median(v)), min=float(v.min()), max=float(v.max()))
                if m != focus:
                    diff = np.array([prim[focus][s] - prim[m][s] for s in seeds], dtype=float)
                    e["paired_focus_minus_method"] = dict(mean=float(diff.mean()), ci95=bootstrap_ci(diff, boot),
                        wins=int((diff > 0).sum()), ties=int((diff == 0).sum()), losses=int((diff < 0).sum()))
                table[m] = e
            sens = {f"eps={e},rho={r}": {m: float(np.mean([counts[(e, r)][m][s] for s in seeds]))
                                          for m in cfg["methods"]} for e, r in grid}
            out[prob][name] = dict(n_seeds=len(seeds), primary=table, sensitivity=sens)
            lines.append(f"\n{prob} [{name}]: rodilla verdadera f=({truth['knee'][0]:.3f}, {truth['knee'][1]:.3f}); "
                         f"eps={km['eps']}, rho={km['rho']}; post-inicial, {len(seeds)} semillas")
            lines.append(f"{'método':<16}{'media':>8}{'mediana':>9}{'mín':>7}{'máx':>7}   {focus} - método [IC95] (G/E/P)")
            for m, e in table.items():
                p = e.get("paired_focus_minus_method")
                pt = "" if p is None else f"{p['mean']:+.2f} [{p['ci95'][0]:+.2f}; {p['ci95'][1]:+.2f}] ({p['wins']}/{p['ties']}/{p['losses']})"
                lines.append(f"{m:<16}{e['mean']:>8.2f}{e['median']:>9.1f}{e['min']:>7.1f}{e['max']:>7.1f}   {pt}")
            lines.append("Sensibilidad (media por método):")
            for key, row in sens.items():
                lines.append(f"  {key:<18} " + "  ".join(f"{m}={v:.1f}" for m, v in row.items()))
    (Path(out_dir) / f"summary_knee{tag}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    text = "\n".join(lines)
    (Path(out_dir) / f"summary_knee{tag}.txt").write_text(text, encoding="utf-8")
    return text


def plot(cfg, out_dir, refs, tag=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(cfg["problems"]), figsize=(6 * len(cfg["problems"]), 4.2), squeeze=False)
    for ax, prob in zip(axes[0], cfg["problems"]):
        for m in cfg["methods"]:
            curves = [json.loads(p.read_text(encoding="utf-8"))["hv_curve"]
                      for p in sorted((Path(out_dir) / prob).glob(f"*/{m}.json"))]
            if not curves:
                continue
            C = np.asarray(curves)
            ax.plot(np.arange(1, C.shape[1] + 1), C.mean(axis=0), label=m)
        ax.axhline(refs[prob]["hv"], color="k", ls=":", lw=1, label="HV verdadero (malla)")
        ax.set_title(prob); ax.set_xlabel("evaluaciones costosas"); ax.set_ylabel("HV medio")
        ax.grid(alpha=.3)
    axes[0][-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(Path(out_dir) / f"hv_evolution{tag}.png", dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/loka_suite_20261123.json")
    ap.add_argument("--output")
    ap.add_argument("--problems", nargs="*")
    ap.add_argument("--methods", nargs="*")
    ap.add_argument("--seeds", type=int, help="usar sólo las primeras N semillas")
    ap.add_argument("--budget", type=int)
    ap.add_argument("--focus", default="mix_C_anchor")
    ap.add_argument("--tag", default="", help="sufijo de los archivos agregados")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    cfg = json.loads((ROOT / a.config).read_text(encoding="utf-8"))
    if a.problems: cfg["problems"] = a.problems
    if a.methods: cfg["methods"] = a.methods
    if a.seeds: cfg["seeds"] = cfg["seeds"][:a.seeds]
    if a.budget: cfg["budget"] = a.budget
    out_dir = ROOT / (a.output or f"data/results/{cfg['name']}")
    out_dir.mkdir(parents=True, exist_ok=True)
    refs = {}
    for prob in cfg["problems"]:
        r = dense_reference(get_problem(prob, cfg.get("swap_objectives", False)), cfg["reference_grid_per_axis"])
        r["mass_star"] = 0.5 * (r["cheap_min"] + r["cheap_max"])
        refs[prob] = r
    (out_dir / "config_used.json").write_text(json.dumps(dict(config=cfg, references=refs), indent=2), encoding="utf-8")
    jobs = [(p, s, m, cfg, refs[p], str(out_dir)) for p in cfg["problems"] for s in cfg["seeds"] for m in cfg["methods"]]
    t0 = time.time()
    summaries = []
    with Pool(a.workers) as pool:
        for i, s in enumerate(pool.imap_unordered(run_one, jobs), start=1):
            summaries.append(s)
            print(f"[{i}/{len(jobs)}] {s['problem']} {s['seed']} {s['method']:<13} HV={s['hv']:.6g} "
                  f"fact={s['n_feasible']} {s['seconds']:.1f}s  (total {time.time()-t0:.0f}s)", flush=True)
    summaries.sort(key=lambda s: (s["problem"], s["seed"], s["method"]))
    print(aggregate(summaries, cfg, refs, out_dir, a.focus, a.tag))
    plot(cfg, out_dir, refs, a.tag)
    if "knee_metric" in cfg:
        print(knee_analysis(cfg, out_dir, a.focus, a.tag))


if __name__ == "__main__":
    main()
