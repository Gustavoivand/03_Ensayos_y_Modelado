"""Ablación decisiva en el banco 2D con oráculo: ventana adaptativa frente a ventanas fijas.

Pregunta: ¿la ley de radio (expandir si el ancla sale de la ventana, contraer si queda casi
fija) aporta algo frente a una ventana de radio fijo alrededor del mismo ancla? Todos los
brazos con sustituto usan el mismo GP Matérn 5/2 con ARD y CHVEI dentro de la ventana; sólo
cambia la regla del radio. Semillas y diseños iniciales desacoplados por pórtico.

Uso (desde 03_Ensayos_y_Modelado):
  .venv/Scripts/python.exe -X utf8 -m tests.run_window_ablation_2d --check
  .venv/Scripts/python.exe -X utf8 -m tests.run_window_ablation_2d --frames A --seeds 2 --output data/results/window_ablation_smoke
  .venv/Scripts/python.exe -X utf8 -m tests.run_window_ablation_2d
"""
import argparse
import hashlib
import json
import os
import subprocess
import time
from math import erfc, sqrt, comb
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from src.experiments.geometry_ablation import front_indices, select_mix_c_anchor
from src.ml.gp_ard import gp_ard_predict
from src.optimization.geometry import find_knee_point_index
from src.optimization.metrics import hypervolume_2d
from src.optimization.nsga2 import NSGA2Config, NSGA2Optimizer
from tests.orejon_chvei import chvei
from tests.run_planar_oracle_suite import key, load_frame

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Semillas desacopladas por pórtico
# ---------------------------------------------------------------------------
def frame_rng(seed, frame, step, role):
    """RNG por (semilla, pórtico, paso, rol): ningún flujo se comparte entre pórticos."""
    return np.random.default_rng(np.random.SeedSequence([int(seed), ord(frame), int(step), int(role)]))


def initial_designs(seed, frame, n_catalog, n0):
    return frame_rng(seed, frame, 0, 10).choice(n_catalog, n0, replace=False).astype(int).tolist()


# ---------------------------------------------------------------------------
# Referencias de rodilla (cuerda = principal; utopía L2 = secundaria, no circular)
# ---------------------------------------------------------------------------
def knee_regions(cfg, frame):
    ref = json.loads((ROOT / cfg["reference_dir"] / f"reference_{frame}.json").read_text(encoding="utf-8"))
    F = np.asarray(ref["front"], dtype=float)
    F = F[np.argsort(F[:, 0])]
    Z = (F - F.min(axis=0)) / (F.max(axis=0) - F.min(axis=0))
    knees = {"chord": find_knee_point_index(Z), "utopia": int(np.argmin(np.linalg.norm(Z, axis=1)))}
    regions = {}
    for name, k in knees.items():
        for rho in cfg["metrics"]["rho"]:
            regions[f"{name}_{rho}"] = {key(F[i]) for i in np.flatnonzero(np.linalg.norm(Z - Z[k], axis=1) <= rho)}
    return regions, {n: F[k].tolist() for n, k in knees.items()}


# ---------------------------------------------------------------------------
# Políticas
# ---------------------------------------------------------------------------
def propose(data, cfg, rows, arm, seed, frame, prev_anchors):
    spec = cfg["arms"][arm]
    step = len(rows) + 1
    seen = {r["design_id"] for r in rows}
    avail = np.array([i for i in range(len(data["X"])) if i not in seen])
    chooser = frame_rng(seed, frame, step, 12)
    if spec["kind"] == "random":
        return int(chooser.choice(avail)), dict(rule="random_catalog")
    m_lo, m_hi = data["mass"].min(), data["mass"].max()
    Xn = data["X"] / data["X"].max(axis=0)
    ids = np.array([r["design_id"] for r in rows])
    target = -np.array([r["mu"] for r in rows])
    mean, sd, lengths = gp_ard_predict(Xn[ids], target, Xn[avail], **cfg["gp_ard"])
    cheap = (data["mass"][avail] - m_lo) / (m_hi - m_lo)
    observed = np.column_stack([(data["mass"][ids] - m_lo) / (m_hi - m_lo), target])
    score = chvei(cheap, mean, sd, observed, np.asarray(cfg["chvei_reference"]))
    eligible = np.arange(len(avail))
    info = dict(gp_lengths=lengths)
    if spec["kind"] == "window":
        Y = np.column_stack([cheap, mean])
        front = front_indices(Y)  # frente de la media del GP sobre diseños no consultados
        draw = float(frame_rng(seed, frame, step, 14).random())
        params = dict(cfg["window_base"], **spec["window"])
        _, sel = select_mix_c_anchor(Y[front], draw, frame_rng(seed, frame, step, 16), 0.0, 1.0,
                                     prev_anchors=prev_anchors, params=params)
        w = sel["active_window"]
        if w is not None:
            inside = np.flatnonzero(np.abs(cheap - w["center"]) <= w["r_applied"] + 1e-12)
            if len(inside):
                eligible = inside
        info.update(requested=sel["requested"], effective=sel["effective"], fallback=sel["fallback"],
                    anchors=sel["anchors"], active_window=w, n_window=int(len(eligible)))
    sub = score[eligible]
    if sub.max() <= 0:
        sub, info["rule"] = -mean[eligible], "no_improvement_max_mean"
    else:
        info["rule"] = "max_chvei"
    j = int(eligible[chooser.choice(np.flatnonzero(sub == sub.max()))])
    info["score"] = float(score[j])
    return int(avail[j]), info


def run_nsga2(data, cfg, spec, seed, frame, init, budget, query):
    """NSGA-II directo; población inicial = élite de los diseños iniciales compartidos."""
    X = data["X"]
    index = {tuple(x): i for i, x in enumerate(X)}
    opt = NSGA2Optimizer(X.min(axis=0), X.max(axis=0),
                         NSGA2Config(pop_size=spec["pop_size"], n_generations=1,
                                     crossover_prob=spec["crossover_prob"], mutation_prob=spec["mutation_prob"]))
    for i in init:
        query(i, "initial")
    X_pop = X[init].copy()
    Y_pop = np.column_stack([data["mass"][init], -data["mu"][init]])
    if len(init) > spec["pop_size"]:
        X_pop, Y_pop = opt.environmental_selection(X_pop, Y_pop, spec["pop_size"])
    evaluated = {tuple(X[i]) for i in init}
    gen_rng = frame_rng(seed, frame, 0, 303)
    gen = 1
    while len(evaluated) < budget:
        X_off = opt.generate_offspring(X_pop, Y_pop, min(spec["pop_size"], budget - len(evaluated)),
                                       gen_rng, exclude_keys=evaluated)
        if len(X_off) == 0:
            break
        ids = [index[tuple(x)] for x in X_off]
        for i in ids:
            query(i, f"nsga2_gen_{gen}")
            evaluated.add(tuple(X[i]))
        Y_off = np.column_stack([data["mass"][ids], -data["mu"][ids]])
        X_pop, Y_pop = opt.environmental_selection(np.vstack([X_pop, X_off]), np.vstack([Y_pop, Y_off]),
                                                   spec["pop_size"])
        gen += 1


def run_one(args):
    frame, seed, arm, cfg, out_dir = args
    path = Path(out_dir) / frame / str(seed) / f"{arm}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["summary"]
    data = load_frame(cfg, frame)
    regions, knees = knee_regions(cfg, frame)
    spec = cfg["arms"][arm]
    budget = spec["budget"]
    n0 = cfg["n_initial"]
    init = initial_designs(seed, frame, len(data["X"]), n0)
    rows, observed = [], set()
    curves = dict(hv=[], interior=[], **{f"knee_{k}": [] for k in regions})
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
        curves["interior"].append(len((front_set - data["extremes"]) & observed))
        for k, reg in regions.items():
            curves[f"knee_{k}"].append(100 * len(reg & observed) / len(reg))

    if spec["kind"] == "nsga2":
        run_nsga2(data, cfg, spec, seed, frame, init, budget, query)
    else:
        for i in init:
            query(int(i), "initial")
        prev = None
        while len(rows) < budget:
            i, info = propose(data, cfg, rows, arm, seed, frame, prev)
            if info.get("anchors") is not None:
                prev = info["anchors"]
            query(i, info.get("rule"), info)
    summary = dict(frame=frame, seed=int(seed), arm=arm, budget=len(rows), seconds=time.perf_counter() - t0,
                   **{f"{m}_at_{b}": curves[m][b - 1] for m in curves for b in (n0, 50, budget) if b <= len(rows)})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(summary=summary, curves=curves, rows=rows, knees=knees, initial=init),
                               default=float, ensure_ascii=False), encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Estadística (correcciones de la revisión independiente)
# ---------------------------------------------------------------------------
def block_bootstrap(diff_by_seed, gen, reps=20000):
    """IC95 de la media remuestreando semillas completas (cada bloque = sus cuatro pórticos)."""
    blocks = np.array([np.mean(v) for v in diff_by_seed])
    sizes = np.array([len(v) for v in diff_by_seed])
    sums = np.array([np.sum(v) for v in diff_by_seed])
    idx = gen.integers(0, len(blocks), (reps, len(blocks)))
    means = sums[idx].sum(axis=1) / sizes[idx].sum(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def block_sign_flip_p(diff_by_seed, gen, reps=20000):
    """Permutación de signos por bloque de semilla (bilateral)."""
    sums = np.array([np.sum(v) for v in diff_by_seed])
    obs = abs(sums.sum())
    flips = gen.choice([-1.0, 1.0], (reps, len(sums)))
    return float((np.sum(np.abs((flips * sums).sum(axis=1)) >= obs - 1e-12) + 1) / (reps + 1))


def wilcoxon_p(d):
    """Rangos con signo, aproximación normal con corrección por empates; ceros descartados."""
    d = np.asarray(d, float)
    d = d[d != 0]
    n = len(d)
    if n == 0:
        return 1.0
    a = np.abs(d)
    order = np.argsort(a)
    ranks = np.empty(n)
    sa = a[order]
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sa[j + 1] == sa[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    w = ranks[d > 0].sum()
    mean = n * (n + 1) / 4
    _, counts = np.unique(a, return_counts=True)
    var = n * (n + 1) * (2 * n + 1) / 24 - np.sum(counts ** 3 - counts) / 48
    if var <= 0:
        return 1.0
    z = (w - mean - 0.5 * np.sign(w - mean)) / sqrt(var)
    return float(erfc(abs(z) / sqrt(2)))


def sign_test_p(d):
    d = np.asarray(d, float)
    pos, neg = int((d > 0).sum()), int((d < 0).sum())
    n = pos + neg
    if n == 0:
        return 1.0
    k = min(pos, neg)
    return float(min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n))


def holm(pvals):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj, running = [0.0] * len(pvals), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj


def contrast(curves, a, b, metric, b_a, b_b, seeds, frames, gen):
    by_seed = [[curves[(f, s, a)][metric][b_a - 1] - curves[(f, s, b)][metric][b_b - 1] for f in frames]
               for s in seeds]
    flat = np.concatenate(by_seed)
    return dict(mean=float(flat.mean()), ci95_block=block_bootstrap(by_seed, gen),
                p_block_perm=block_sign_flip_p(by_seed, gen), p_wilcoxon=wilcoxon_p(flat),
                p_sign=sign_test_p(flat), wins=int((flat > 0).sum()), ties=int((flat == 0).sum()),
                losses=int((flat < 0).sum()))


def evals_to_match(curves, focus, metric, seeds, frames, n0, nsga="NSGA2"):
    """Mediana de supervivencia (no alcanzar en el tope cuenta como +inf) y cruce de curvas medias."""
    need = []
    for f in frames:
        for s in seeds:
            target = curves[(f, s, focus)][metric][49]
            c = curves[(f, s, nsga)][metric]
            need.append(next((t + 1 for t in range(n0 - 1, len(c)) if c[t] >= target - 1e-12), np.inf))
    need = np.sort(np.array(need, float))
    med = float(np.median(need))
    mean_focus = np.mean([curves[(f, s, focus)][metric][49] for f in frames for s in seeds])
    mean_nsga = np.mean([curves[(f, s, nsga)][metric] for f in frames for s in seeds], axis=0)
    cross = next((t + 1 for t in range(n0 - 1, len(mean_nsga)) if mean_nsga[t] >= mean_focus - 1e-12), None)
    return dict(median_survival=(med if np.isfinite(med) else ">tope"), reached=int(np.isfinite(need).sum()),
                total=len(need), mean_curve_crossing=cross)


def analyze(cfg, out_dir, frames, seeds):
    gen = np.random.default_rng(cfg["analysis_seed"])
    curves = {}
    for f in frames:
        for s in seeds:
            for arm in cfg["arms"]:
                d = json.loads((Path(out_dir) / f / str(s) / f"{arm}.json").read_text(encoding="utf-8"))
                curves[(f, s, arm)] = d["curves"]
    metrics = list(next(iter(curves.values())).keys())
    out = dict(frames=frames, n_seeds=len(seeds), means={}, preregistered={}, secondary={}, by_frame={})
    lines = []
    variants = [(a, 50) for a in cfg["arms"]] + [("NSGA2", cfg["arms"]["NSGA2"]["budget"])]
    for a, b in variants:
        out["means"][f"{a}@{b}"] = {m: float(np.mean([curves[(f, s, a)][m][b - 1] for f in frames for s in seeds]))
                                    for m in metrics}
    pre = cfg["preregistered"]
    focus = pre.get("focus", "win_adapt")
    res = [contrast(curves, c["a"], c["b"], pre["metric"], 50, c.get("b_budget", 50), seeds, frames, gen)
           for c in pre["contrasts"]]
    adj = holm([r["p_block_perm"] for r in res])
    for c, r, p in zip(pre["contrasts"], res, adj):
        r["p_holm_block_perm"] = p
        out["preregistered"][c["name"]] = dict(a=c["a"], b=f"{c['b']}@{c.get('b_budget', 50)}", **r)
    # Secundarias: todas las métricas para los contrastes declarados en la configuración.
    default_pairs = [(c["a"], c["b"], c.get("b_budget", 50)) for c in pre["contrasts"]] + [
        ("win_adapt", "NSGA2", 50), ("win_adapt", "NSGA2", cfg["arms"]["NSGA2"]["budget"]),
        ("win_adapt", "random", 50)]
    sec_pairs = [tuple(p) for p in cfg.get("secondary_pairs", default_pairs)]
    for a, b, bb in sec_pairs:
        out["secondary"][f"{a}@50 - {b}@{bb}"] = {m: contrast(curves, a, b, m, 50, bb, seeds, frames, gen)
                                                  for m in metrics}
    for f in frames:
        out["by_frame"][f] = {}
        rs = [contrast(curves, c["a"], c["b"], pre["metric"], 50, c.get("b_budget", 50), seeds, [f], gen)
              for c in pre["contrasts"]]
        for c, r in zip(pre["contrasts"], rs):
            out["by_frame"][f][c["name"]] = r
    out["evals_to_match"] = {m: evals_to_match(curves, focus, m, seeds, frames, cfg["n_initial"])
                             for m in metrics}
    # Regla de decisión fijada en la configuración: todos los contrastes listados deben ser
    # positivos, con IC por bloques sobre cero y p de Holm < 0,05.
    rule = pre.get("decision", dict(contrasts=["P1", "P2"],
                                    labels=["ley_de_radio_respaldada", "ley_de_radio_no_respaldada"]))
    ok = all(out["preregistered"][n]["mean"] > 0 and out["preregistered"][n]["ci95_block"][0] > 0
             and out["preregistered"][n]["p_holm_block_perm"] < 0.05 for n in rule["contrasts"])
    out["decision"] = rule["labels"][0] if ok else rule["labels"][1]
    out["decision_by_contrast"] = {
        n: bool(out["preregistered"][n]["mean"] > 0 and out["preregistered"][n]["ci95_block"][0] > 0
                and out["preregistered"][n]["p_holm_block_perm"] < 0.05) for n in out["preregistered"]}
    lines.append(f"Ablación de ventana 2D ({len(frames)} pórticos x {len(seeds)} semillas)")
    lines.append(f"{'brazo':<20}" + "".join(f"{m:>16}" for m in metrics))
    for name, row in out["means"].items():
        lines.append(f"{name:<20}" + "".join(f"{row[m]:>16.2f}" for m in metrics))
    lines.append(f"\nContrastes prerregistrados ({pre['metric']} a B=50; Holm sobre permutación por bloques):")
    for n, r in out["preregistered"].items():
        lines.append(f"  {n}: {r['a']} - {r['b']}: {r['mean']:+.2f} [{r['ci95_block'][0]:+.2f}; {r['ci95_block'][1]:+.2f}] "
                     f"p_bloq={r['p_block_perm']:.4f} p_Holm={r['p_holm_block_perm']:.4f} "
                     f"p_Wilc={r['p_wilcoxon']:.4f} p_signos={r['p_sign']:.4f} G/E/P={r['wins']}/{r['ties']}/{r['losses']}")
    lines.append(f"Decisión según la regla prerregistrada: {out['decision']}")
    lines.append("\nSecundarias (media [IC95 bloques] G/E/P):")
    for name, row in out["secondary"].items():
        lines.append(f"  {name}")
        for m, r in row.items():
            lines.append(f"    {m:<16} {r['mean']:+8.2f} [{r['ci95_block'][0]:+.2f}; {r['ci95_block'][1]:+.2f}] "
                         f"{r['wins']}/{r['ties']}/{r['losses']} p_Wilc={r['p_wilcoxon']:.4f}")
    lines.append("\nPor pórtico (métrica principal):")
    for f, row in out["by_frame"].items():
        lines.append("  " + f + ": " + "; ".join(
            f"{n} {r['mean']:+.2f} [{r['ci95_block'][0]:+.2f}; {r['ci95_block'][1]:+.2f}] p_Wilc={r['p_wilcoxon']:.3f}"
            for n, r in row.items()))
    lines.append(f"Contrastes que superan el criterio: {out['decision_by_contrast']}")
    lines.append(f"\nNSGA-II: evaluaciones para igualar a {focus}@50 (mediana de supervivencia; cruce de curvas medias):")
    for m, r in out["evals_to_match"].items():
        lines.append(f"  {m:<16} {r['median_survival']} ({r['reached']}/{r['total']} alcanzan); cruce {r['mean_curve_crossing']}")
    (Path(out_dir) / "summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str),
                                                encoding="utf-8")
    text = "\n".join(lines)
    (Path(out_dir) / "summary.txt").write_text(text, encoding="utf-8")
    return text


def provenance(cfg_path):
    files = [cfg_path, ROOT / "tests/run_window_ablation_2d.py", ROOT / "src/ml/gp_ard.py",
             ROOT / "src/experiments/geometry_ablation.py", ROOT / "tests/orejon_chvei.py",
             ROOT / "tests/run_planar_oracle_suite.py", ROOT / "src/optimization/nsga2.py"]
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--"] + [str(f.relative_to(ROOT)) for f in files],
                               cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        head, dirty = None, "git no disponible"
    return dict(git_head=head, uncommitted_inputs=dirty.splitlines() if dirty else [],
                sha256={str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/window_ablation_2d.json")
    ap.add_argument("--output")
    ap.add_argument("--frames", nargs="*")
    ap.add_argument("--seeds", type=int, help="usar sólo las primeras N semillas")
    ap.add_argument("--check", action="store_true", help="validar configuración y procedencia sin correr")
    ap.add_argument("--allow-uncommitted", action="store_true",
                    help="permitir la campaña principal con entradas sin commit (sólo pruebas)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    cfg_path = ROOT / a.config
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    frames = a.frames or cfg["frames"]
    seeds = cfg["seeds"][: a.seeds or None]
    out_dir = ROOT / (a.output or f"data/results/{cfg['name']}")
    prov = provenance(cfg_path)
    main_campaign = a.output is None and a.seeds is None and a.frames is None
    print(json.dumps(dict(frames=frames, n_seeds=len(seeds), arms=list(cfg["arms"]), output=str(out_dir),
                          trajectories=len(frames) * len(seeds) * len(cfg["arms"]), **prov), indent=2))
    if main_campaign and prov["uncommitted_inputs"] and not a.allow_uncommitted:
        raise SystemExit("La campaña principal exige configuración y código con commit (prerregistro verificable).")
    if a.check:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "provenance.json").write_text(json.dumps(dict(config=cfg, **prov), indent=2, ensure_ascii=False),
                                             encoding="utf-8")
    jobs = [(f, s, arm, cfg, str(out_dir)) for f in frames for s in seeds for arm in cfg["arms"]]
    t0 = time.time()
    with Pool(a.workers) as pool:
        for i, s in enumerate(pool.imap_unordered(run_one, jobs), start=1):
            print(f"[{i}/{len(jobs)}] {s['frame']} {s['seed']} {s['arm']:<14} HV@50={s['hv_at_50']:.2f} "
                  f"rodilla@50={s['knee_chord_0.1_at_50']:.0f} {s['seconds']:.1f}s (total {time.time() - t0:.0f}s)",
                  flush=True)
    print(analyze(cfg, out_dir, frames, seeds))


if __name__ == "__main__":
    main()
