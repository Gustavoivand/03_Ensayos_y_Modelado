"""Auditoría de fugas del oráculo, acoplamiento entre pórticos y equidad de competidores (NSGA-II y CHVEI)."""
import copy
import json
from pathlib import Path
import numpy as np

TESIS_ROOT = Path(__file__).resolve().parents[3]
ENSAYOS = TESIS_ROOT / "03_Ensayos_y_Modelado"

import sys
sys.path.insert(0, str(ENSAYOS))

from src.experiments.geometry_ablation import front_indices, rng, select_mix_c_anchor
from src.optimization.metrics import hypervolume_2d
from src.optimization.nsga2 import NSGA2Config, NSGA2Optimizer
from tests.orejon_chvei import chvei, distances_squared, gp_predict, matern52
from tests.run_planar_oracle_suite import chvei_scores, load_frame, propose_surrogate, key as obj_key

SUITE_DIR = ENSAYOS / "data/results/planar_oracle_suite_20261125"
OUT_PATH = TESIS_ROOT / "docs-local/revision-oraculo-2d/auditoria_protocolo_equidad.json"


def canary_oracle_leak_test(cfg):
    """Envenena con NaN todas las respuestas no consultadas y borra las referencias del oráculo."""
    true_data = load_frame(cfg, "A")
    seed = true_data["seeds"][0]
    results = {}

    for method in cfg["methods"]:
        saved = json.loads((SUITE_DIR / "A" / str(seed) / f"{method}.json").read_text(encoding="utf-8"))
        saved_ids = [r["design_id"] for r in saved["rows"]]
        budget = cfg["budget"][method]

        # Construir diccionario envenenado: mu todo NaN, sin referencia ni frente verdadero
        poisoned = dict(
            X=true_data["X"].copy(),
            mass=true_data["mass"].copy(),
            mu=np.full(len(true_data["X"]), np.nan),
            initial=copy.deepcopy(true_data["initial"]),
            seeds=list(true_data["seeds"]),
            lower=None,
            span=None,
            hv_ref=None,
            front_keys=None,
            knee=None,
            regions=None,
            extremes=None,
        )
        rows = []

        def guarded_query(i, rule, info=None):
            i = int(i)
            # Revelar únicamente el diseño consultado en el instante de consulta
            poisoned["mu"][i] = float(true_data["mu"][i])
            rows.append(dict(step=len(rows) + 1, design_id=i, mass=float(poisoned["mass"][i]),
                             mu=float(poisoned["mu"][i]), rule=rule, info=info))

        if method == "NSGA2":
            # Replicar run_nsga2 asegurando que mu[ids] sólo se lea tras guarded_query
            nc = cfg["nsga2"]
            X = poisoned["X"]
            index = {tuple(x): i for i, x in enumerate(X)}
            opt = NSGA2Optimizer(X.min(axis=0), X.max(axis=0),
                                 NSGA2Config(pop_size=nc["pop_size"], n_generations=1,
                                             crossover_prob=nc["crossover_prob"], mutation_prob=nc["mutation_prob"]))
            init = poisoned["initial"][seed][:cfg["n_initial"]]
            for i in init:
                guarded_query(i, "initial")
            X_pop = X[init].copy()
            Y_pop = np.column_stack([poisoned["mass"][init], -poisoned["mu"][init]])
            assert not np.any(np.isnan(Y_pop))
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
                    guarded_query(i, f"nsga2_gen_{gen}")
                    evaluated.add(tuple(X[i]))
                Y_off = np.column_stack([poisoned["mass"][ids], -poisoned["mu"][ids]])
                assert not np.any(np.isnan(Y_off))
                X_pop, Y_pop = opt.environmental_selection(np.vstack([X_pop, X_off]), np.vstack([Y_pop, Y_off]),
                                                           nc["pop_size"])
                gen += 1
        else:
            for i in poisoned["initial"][seed][:cfg["n_initial"]]:
                guarded_query(int(i), "initial")
            prev = None
            while len(rows) < budget:
                # Comprobar que siguen siendo NaN todos los no consultados
                unseen = [j for j in range(len(poisoned["X"])) if j not in {r["design_id"] for r in rows}]
                assert np.all(np.isnan(poisoned["mu"][unseen]))
                i, info = propose_surrogate(poisoned, cfg, rows, method, seed, prev)
                if info.get("anchors") is not None:
                    prev = info["anchors"]
                guarded_query(i, info.get("rule"), info)

        canary_ids = [r["design_id"] for r in rows]
        results[method] = dict(
            exact_match=(canary_ids == saved_ids),
            n_queried=len(canary_ids),
            remaining_nan_in_mu=int(np.isnan(poisoned["mu"]).sum()),
        )
    return results


def check_initial_and_cross_frame_coupling(cfg):
    src = json.loads((ENSAYOS / cfg["source_config"]).read_text(encoding="utf-8"))
    frames = cfg["frames"]
    seeds = [int(s) for s in src["seeds"]]

    # 1. Iniciales idénticos entre A, B, C, D en gradient_v2.json
    same_initial_across_frames = all(
        src["initial"]["A"][str(s)] == src["initial"][f][str(s)]
        for s in seeds for f in ("B", "C", "D")
    )

    # 2. Cruzar iniciales con runs.csv / steps.csv de la ablación previa
    import csv
    prev_init = {}
    with (ENSAYOS / "data/results/geometria_gradient_v2_run/analysis/steps.csv").open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            if row["policy"] == "mix_A" and int(row["step"]) <= 20:
                prev_init.setdefault((row["frame"], int(row["seed"])), []).append(
                    (int(row["step"]), int(row["design_id"]))
                )
    prev_matches = 0
    for (f, s), items in prev_init.items():
        items.sort()
        ids = [did for _, did in items]
        if ids == src["initial"][f][str(s)][:20]:
            prev_matches += 1

    # 3. Acoplamiento de trayectorias entre pórticos por semilla
    random_identical_across_frames = 0
    hybrid_requested_identical_across_frames = 0
    nsga2_jaccard_pairs = []

    for s in seeds:
        rand_trajs = [
            [r["design_id"] for r in json.loads((SUITE_DIR / f / str(s) / "random.json").read_text("utf-8"))["rows"]]
            for f in frames
        ]
        if all(t == rand_trajs[0] for t in rand_trajs[1:]):
            random_identical_across_frames += 1

        hyb_reqs = [
            [r["info"]["requested"] for r in json.loads((SUITE_DIR / f / str(s) / "anchor_CHVEI_f10.json").read_text("utf-8"))["rows"][20:]]
            for f in frames
        ]
        if all(rq == hyb_reqs[0] for rq in hyb_reqs[1:]):
            hybrid_requested_identical_across_frames += 1

        nsga_sets = [
            set(r["design_id"] for r in json.loads((SUITE_DIR / f / str(s) / "NSGA2.json").read_text("utf-8"))["rows"][20:50])
            for f in frames
        ]
        for i in range(len(frames)):
            for j in range(i + 1, len(frames)):
                nsga2_jaccard_pairs.append(len(nsga_sets[i] & nsga_sets[j]) / len(nsga_sets[i] | nsga_sets[j]))

    return dict(
        same_initial_across_frames_all_30_seeds=same_initial_across_frames,
        prev_ablation_initial_exact_matches=f"{prev_matches}/{len(prev_init)}",
        random_50_ids_identical_across_ABCD_seeds=f"{random_identical_across_frames}/30",
        hybrid_branch_draws_identical_across_ABCD_seeds=f"{hybrid_requested_identical_across_frames}/30",
        nsga2_post_initial_30_jaccard_across_frames_mean=float(np.mean(nsga2_jaccard_pairs)),
    )


def verify_chvei_mc_and_reference(cfg):
    """Comprueba exactitud matemática de chvei frente a Monte Carlo y el efecto de ref_response=0.0."""
    rng_mc = np.random.default_rng(42)
    observed = np.array([[0.15, -2.2], [0.45, -3.1], [0.80, -3.9]])
    masses = np.array([0.02, 0.15, 0.30, 0.60, 0.95])
    means = np.array([-2.05, -2.50, -3.20, -3.85, -4.10])
    sds = np.array([0.25, 0.30, 0.20, 0.35, 0.25])
    ref = np.array([1.1, 0.0])

    exact = chvei(masses, means, sds, observed, ref)
    base_hv = hypervolume_2d(observed, ref)
    n_mc = 200000
    mc_est = []
    for m, mu_p, sd_p in zip(masses, means, sds):
        ys = rng_mc.normal(mu_p, sd_p, size=n_mc)
        # Vectorizar HV incremento exacto para comprobación rápida
        gains = []
        # Sample 25000 por punto para rapidez exacta
        ys_sub = ys[:25000]
        for y in ys_sub:
            pts = np.vstack([observed, [m, y]])
            gains.append(hypervolume_2d(pts, ref) - base_hv)
        mc_est.append(float(np.mean(gains)))
    mc_est = np.array(mc_est)

    # Comprobar invariancia a ref_response una vez observado cheap = 0.0
    observed_with_zero = np.vstack([[0.0, -2.01], observed])
    c_ref0 = chvei(masses, means, sds, observed_with_zero, np.array([1.1, 0.0]))
    c_ref_tight = chvei(masses, means, sds, observed_with_zero, np.array([1.1, -1.5]))
    invariance_after_m0_max_diff = float(np.max(np.abs(c_ref0 - c_ref_tight)))

    # Ratio de score para diseño ligero (m=0.02 < 0.15) con ref_response=0.0 vs ref_response=-1.8
    c_before_0 = chvei(np.array([0.02]), np.array([-2.05]), np.array([0.25]), observed, np.array([1.1, 0.0]))[0]
    c_before_tight = chvei(np.array([0.02]), np.array([-2.05]), np.array([0.25]), observed, np.array([1.1, -1.8]))[0]

    # Contar en cuántas de las 120 corridas se consulta cheap==0.0 (design_id==0) en CHVEI vs anchor_CHVEI_f10
    frames = cfg["frames"]
    src = json.loads((ENSAYOS / cfg["source_config"]).read_text(encoding="utf-8"))
    seeds = [int(s) for s in src["seeds"]]
    min_mass_queries = {m: {"in_init": 0, "queried_post": 0, "post_steps": []} for m in ("CHVEI", "anchor_CHVEI_f10")}
    ties_and_fallbacks = {m: {"ties_count": 0, "no_improvement_steps": 0} for m in ("CHVEI", "anchor_CHVEI_f10")}

    for f in frames:
        d_frame = load_frame(cfg, f)
        m_min = d_frame["mass"].min()
        min_ids = set(np.flatnonzero(np.isclose(d_frame["mass"], m_min, atol=1e-12)).tolist())
        for s in seeds:
            for m in ("CHVEI", "anchor_CHVEI_f10"):
                traj = json.loads((SUITE_DIR / f / str(s) / f"{m}.json").read_text("utf-8"))
                init_ids = {r["design_id"] for r in traj["rows"][:20]}
                post_rows = traj["rows"][20:]
                if init_ids & min_ids:
                    min_mass_queries[m]["in_init"] += 1
                else:
                    hit_steps = [r["step"] for r in post_rows if r["design_id"] in min_ids]
                    if hit_steps:
                        min_mass_queries[m]["queried_post"] += 1
                        min_mass_queries[m]["post_steps"].append(min(hit_steps))
                for r in post_rows:
                    if r["rule"] == "no_improvement_max_mean":
                        ties_and_fallbacks[m]["no_improvement_steps"] += 1

    return dict(
        mc_vs_exact_chvei_max_diff=float(np.max(np.abs(exact - mc_est))),
        invariance_after_min_mass_observed_max_diff=invariance_after_m0_max_diff,
        light_design_score_ref0=float(c_before_0),
        light_design_score_ref_minus18=float(c_before_tight),
        light_design_inflation_ratio=float(c_before_0 / c_before_tight),
        min_mass_design_query_stats={
            m: dict(
                in_init=v["in_init"],
                queried_post_out_of_remaining=f"{v['queried_post']}/{120 - v['in_init']}",
                median_step_when_queried=float(np.median(v["post_steps"])) if v["post_steps"] else None,
            )
            for m, v in min_mass_queries.items()
        },
        no_improvement_fallback_counts={m: v["no_improvement_steps"] for m, v in ties_and_fallbacks.items()},
    )


def run_nsga2_sensitivity(cfg):
    """Sensibilidad de NSGA-II a pop_size y probabilidades (manteniendo o variando n0)."""
    frames = cfg["frames"]
    frame_data = {f: load_frame(cfg, f) for f in frames}
    seeds = frame_data["A"]["seeds"]

    configs_to_test = [
        ("baseline_pop20_mut020_pc090_init20", 20, 0.90, 0.20, 20),
        ("pop10_mut020_pc090_init20_elite10", 10, 0.90, 0.20, 20),
        ("pop10_mut025_pc090_init20_elite10", 10, 0.90, 0.25, 20),
        ("pop10_mut035_pc090_init20_elite10", 10, 0.90, 0.35, 20),
        ("pop6_mut025_pc090_init20_elite6", 6, 0.90, 0.25, 20),
        ("pop10_mut025_pc090_init10", 10, 0.90, 0.25, 10),
    ]

    # Cargar valores de anchor_CHVEI_f10@50 para comparación pareada
    hyb_50 = {}
    for f in frames:
        for s in seeds:
            d = json.loads((SUITE_DIR / f / str(s) / "anchor_CHVEI_f10.json").read_text("utf-8"))
            hyb_50[(f, s)] = {mt: d["curves"][mt][49] for mt in ("knee_0.1", "knee_0.2", "hv", "interior")}

    sens_results = {}
    gen_boot = np.random.default_rng(20261125)

    for label, pop_sz, pc, pm, n_init in configs_to_test:
        vals_50 = {mt: [] for mt in ("knee_0.1", "knee_0.2", "hv", "interior")}
        vals_125 = {mt: [] for mt in ("knee_0.1", "knee_0.2", "hv", "interior")}
        diffs_hyb_minus_50 = {mt: [] for mt in ("knee_0.1", "knee_0.2", "hv", "interior")}

        for f in frames:
            data = frame_data[f]
            X = data["X"]
            index = {tuple(x): i for i, x in enumerate(X)}
            front_set = set(data["front_keys"])
            interior_set = front_set - data["extremes"]

            for s in seeds:
                opt = NSGA2Optimizer(X.min(axis=0), X.max(axis=0),
                                     NSGA2Config(pop_size=pop_sz, n_generations=1,
                                                 crossover_prob=pc, mutation_prob=pm))
                init = data["initial"][s][:n_init]
                queried_ids = list(init)
                X_eval = X[init].copy()
                Y_eval = np.column_stack([data["mass"][init], -data["mu"][init]])
                if len(X_eval) > pop_sz:
                    X_pop, Y_pop = opt.environmental_selection(X_eval, Y_eval, pop_sz)
                else:
                    X_pop, Y_pop = X_eval.copy(), Y_eval.copy()
                evaluated = {tuple(x) for x in X_eval}
                generator = rng(s, 0, 303)
                while len(evaluated) < 125:
                    X_off = opt.generate_offspring(X_pop, Y_pop, min(pop_sz, 125 - len(evaluated)),
                                                   generator, exclude_keys=evaluated)
                    if len(X_off) == 0:
                        break
                    ids = [index[tuple(x)] for x in X_off]
                    for i in ids:
                        queried_ids.append(i)
                        evaluated.add(tuple(X[i]))
                    Y_off = np.column_stack([data["mass"][ids], -data["mu"][ids]])
                    X_pop, Y_pop = opt.environmental_selection(np.vstack([X_pop, X_off]), np.vstack([Y_pop, Y_off]),
                                                               pop_sz)

                for b, bucket in ((50, vals_50), (125, vals_125)):
                    sub_ids = queried_ids[:b]
                    Y_sub = np.column_stack([data["mass"][sub_ids], -data["mu"][sub_ids]])
                    obs_k = {obj_key((data["mass"][i], -data["mu"][i])) for i in sub_ids}
                    hv_v = 100.0 * hypervolume_2d((Y_sub - data["lower"]) / data["span"], cfg["hv_reference"]) / data["hv_ref"]
                    k01_v = 100.0 * len(data["regions"][0.1] & obs_k) / len(data["regions"][0.1])
                    k02_v = 100.0 * len(data["regions"][0.2] & obs_k) / len(data["regions"][0.2])
                    int_v = len(interior_set & obs_k)
                    bucket["hv"].append(hv_v)
                    bucket["knee_0.1"].append(k01_v)
                    bucket["knee_0.2"].append(k02_v)
                    bucket["interior"].append(int_v)

                for mt in ("knee_0.1", "knee_0.2", "hv", "interior"):
                    diffs_hyb_minus_50[mt].append(hyb_50[(f, s)][mt] - vals_50[mt][-1])

        summary_cfg = {}
        for mt in ("knee_0.1", "knee_0.2", "hv", "interior"):
            d = np.array(diffs_hyb_minus_50[mt], dtype=float)
            boot_m = gen_boot.choice(d, (10000, len(d))).mean(axis=1)
            summary_cfg[mt] = dict(
                mean_at_50=float(np.mean(vals_50[mt])),
                mean_at_125=float(np.mean(vals_125[mt])),
                hyb50_minus_nsga50_mean=float(d.mean()),
                hyb50_minus_nsga50_ci95=[float(np.percentile(boot_m, 2.5)), float(np.percentile(boot_m, 97.5))],
                wins=int((d > 0).sum()),
                ties=int((d == 0).sum()),
                losses=int((d < 0).sum()),
            )
        sens_results[label] = summary_cfg
    return sens_results


def check_gp_anisotropy_and_ard_sensitivity(cfg):
    """Evalúa la anisotropía física de mu(x1,x2,x3,x4) en el oráculo y prueba GP con varianza perfilada / ARD."""
    frames = cfg["frames"]
    anisotropy = {}
    for f in frames:
        d = load_frame(cfg, f)
        X = d["X"]
        mu = d["mu"]
        # Varianza explicada marginal por cada gen (columna p1, viga p1, columna p2, viga p2)
        total_var = float(np.var(mu))
        gene_vars = []
        for g in range(4):
            means_g = [float(np.mean(mu[X[:, g] == val])) for val in range(5)]
            gene_vars.append(float(np.var(means_g)) / total_var)
        anisotropy[f] = dict(
            col_story1_var_share=gene_vars[0],
            beam_story1_var_share=gene_vars[1],
            col_story2_var_share=gene_vars[2],
            beam_story2_var_share=gene_vars[3],
        )

    # Sensibilidad rápida en los 4 pórticos x 30 semillas:
    # Comparar GP isotrópico actual vs (a) GP isotrópico con varianza perfilada MLE alpha_hat(l),
    # y (b) GP ARD (4 escalas de longitud + alpha_hat por L-BFGS-B) tanto en CHVEI como en anchor_CHVEI_f10!
    # Para que corra rápido (~15 s), optimizamos ARD con 1 arranque rápido L-BFGS-B maxiter=25.
    def gp_predict_profile_iso(train, target, candidates, lengths):
        center = float(np.mean(target))
        y = target - center
        n = len(y)
        d2 = distances_squared(train, train)
        np.fill_diagonal(d2, 0.0)
        best = None
        for l in lengths:
            K = matern52(d2, l)
            K.flat[::n + 1] += 1e-8
            L = np.linalg.cholesky(K)
            w = np.linalg.solve(L, y)
            alpha = max(float((w @ w) / n), 1e-12)
            # -log marginal likelihood concentrada (salvo constantes)
            nll = 0.5 * n * np.log(alpha) + np.log(np.diag(L)).sum()
            if best is None or nll < best[0]:
                best = (nll, l, L, w, alpha)
        _, l, L, w, alpha = best
        cross = matern52(distances_squared(train, candidates), l)
        proj = np.linalg.solve(L, cross)
        # w = L^{-1} y; K^{-1} y = L^{-T} w; cross^T K^{-1} y = proj^T w
        mean = center + (w @ proj)
        std = np.sqrt(alpha * np.maximum(1.0 - np.sum(proj * proj, axis=0), 0.0))
        return mean, std, l

    def gp_predict_ard(train, target, candidates):
        """GP Matérn 5/2 con ARD (l_1..l_4) y varianza perfilada MLE mediante descenso coordenado en rejilla fina."""
        center = float(np.mean(target))
        y = target - center
        n, dim = train.shape

        def nll_and_state(ls):
            sc_tr = train / ls
            d2 = distances_squared(sc_tr, sc_tr)
            np.fill_diagonal(d2, 0.0)
            K = matern52(d2, 1.0)
            K.flat[::n + 1] += 1e-8
            try:
                L = np.linalg.cholesky(K)
            except np.linalg.LinAlgError:
                return 1e12, None
            w = np.linalg.solve(L, y)
            alpha = max(float((w @ w) / n), 1e-12)
            loss = 0.5 * n * np.log(alpha) + np.log(np.diag(L)).sum()
            return float(loss), (ls.copy(), L, w, alpha)

        grid_1d = [0.08, 0.15, 0.25, 0.40, 0.65, 1.0, 1.6, 2.8, 5.0]
        # Inicializar con el mejor isotrópico
        best_loss, best_state = 1e18, None
        ls_cur = np.ones(dim, dtype=float) * 0.55
        for g in grid_1d:
            cand = np.full(dim, g, dtype=float)
            loss, st = nll_and_state(cand)
            if loss < best_loss and st is not None:
                best_loss, best_state, ls_cur = loss, st, cand.copy()
        # 2 barridos de descenso coordenado ARD
        for _ in range(2):
            for j in range(dim):
                for g in grid_1d:
                    cand = ls_cur.copy()
                    cand[j] = g
                    loss, st = nll_and_state(cand)
                    if loss < best_loss and st is not None:
                        best_loss, best_state, ls_cur = loss, st, cand.copy()
        ls, L, w, alpha = best_state
        cross = matern52(distances_squared(train / ls, candidates / ls), 1.0)
        proj = np.linalg.solve(L, cross)
        mean = center + (w @ proj)
        std = np.sqrt(alpha * np.maximum(1.0 - np.sum(proj * proj, axis=0), 0.0))
        return mean, std, ls.tolist()

    # Correr sensibilidad GP (profile_iso en los 120 pares; ARD en submuestra estratificada de las primeras 10 semillas x 4 pórticos = 40 pares para tiempo controlado, o los 120 pares para profile_iso)
    frame_data = {f: load_frame(cfg, f) for f in frames}
    seeds = frame_data["A"]["seeds"]

    def eval_gp_variant(gp_fn, seed_subset):
        out = {m: {mt: [] for mt in ("knee_0.1", "knee_0.2", "hv", "interior")}
               for m in ("CHVEI", "anchor_CHVEI_f10")}
        for f in frames:
            data = frame_data[f]
            m_lo, m_hi = data["mass"].min(), data["mass"].max()
            Xn = data["X"] / data["X"].max(axis=0)
            front_set = set(data["front_keys"])
            interior_set = front_set - data["extremes"]
            for s in seed_subset:
                for method in ("CHVEI", "anchor_CHVEI_f10"):
                    rows = []
                    for i in data["initial"][s][:20]:
                        rows.append(dict(design_id=int(i), mass=float(data["mass"][i]), mu=float(data["mu"][i])))
                    prev = None
                    while len(rows) < 50:
                        step = len(rows) + 1
                        seen = {r["design_id"] for r in rows}
                        avail = np.array([i for i in range(len(data["X"])) if i not in seen])
                        chooser = rng(s, step, 12)
                        ids = np.array([r["design_id"] for r in rows])
                        target = -np.array([r["mu"] for r in rows])
                        mean, sd, _ = gp_fn(Xn[ids], target, Xn[avail])
                        cheap = (data["mass"][avail] - m_lo) / (m_hi - m_lo)
                        observed = np.column_stack([(data["mass"][ids] - m_lo) / (m_hi - m_lo), target])
                        score = chvei(cheap, mean, sd, observed, np.asarray(cfg["chvei_reference"]))
                        eligible = np.arange(len(avail))
                        if method == "anchor_CHVEI_f10":
                            Y = np.column_stack([cheap, mean])
                            front = front_indices(Y)
                            draw = float(rng(s, step, 14).random())
                            _, sel = select_mix_c_anchor(
                                Y[front], draw, rng(s, step, 16), 0.0, 1.0,
                                prev_anchors=prev,
                                params=dict(cfg["mix_c_anchor"], min_radius_front_fraction=0.10),
                            )
                            prev = sel["anchors"]
                            w = sel["active_window"]
                            if w is not None:
                                inside = np.flatnonzero(np.abs(cheap - w["center"]) <= w["r_applied"] + 1e-12)
                                if len(inside):
                                    eligible = inside
                        sub = score[eligible]
                        if sub.max() <= 0:
                            sub = -mean[eligible]
                        j = int(eligible[chooser.choice(np.flatnonzero(sub == sub.max()))])
                        pick = int(avail[j])
                        rows.append(dict(design_id=pick, mass=float(data["mass"][pick]), mu=float(data["mu"][pick])))
                    sub_ids = [r["design_id"] for r in rows]
                    Y_sub = np.column_stack([data["mass"][sub_ids], -data["mu"][sub_ids]])
                    obs_k = {obj_key((data["mass"][i], -data["mu"][i])) for i in sub_ids}
                    out[method]["hv"].append(
                        100.0 * hypervolume_2d((Y_sub - data["lower"]) / data["span"], cfg["hv_reference"]) / data["hv_ref"]
                    )
                    out[method]["knee_0.1"].append(100.0 * len(data["regions"][0.1] & obs_k) / len(data["regions"][0.1]))
                    out[method]["knee_0.2"].append(100.0 * len(data["regions"][0.2] & obs_k) / len(data["regions"][0.2]))
                    out[method]["interior"].append(len(interior_set & obs_k))
        res_s = {}
        gen_b = np.random.default_rng(20261125)
        for mt in ("knee_0.1", "knee_0.2", "hv", "interior"):
            c_arr = np.array(out["CHVEI"][mt], dtype=float)
            h_arr = np.array(out["anchor_CHVEI_f10"][mt], dtype=float)
            d = h_arr - c_arr
            bm = gen_b.choice(d, (10000, len(d))).mean(axis=1)
            res_s[mt] = dict(
                CHVEI_mean=float(c_arr.mean()),
                hybrid_mean=float(h_arr.mean()),
                diff_mean=float(d.mean()),
                diff_ci95=[float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))],
                wins=int((d > 0).sum()),
                ties=int((d == 0).sum()),
                losses=int((d < 0).sum()),
            )
        return res_s

    iso_profile_120 = eval_gp_variant(lambda tr, tg, ca: gp_predict_profile_iso(tr, tg, ca, cfg["gp_lengths"]), seeds)
    # También baseline exacto sobre las primeras 10 semillas (40 pares) para comparar manzana con manzana con ARD
    baseline_40 = eval_gp_variant(lambda tr, tg, ca: gp_predict(tr, tg, ca, cfg["gp_lengths"]), seeds[:10])
    ard_40 = eval_gp_variant(gp_predict_ard, seeds[:10])

    return dict(
        oracle_gene_variance_shares=anisotropy,
        gp_profile_mle_variance_120_pairs=iso_profile_120,
        gp_baseline_first10seeds_40_pairs=baseline_40,
        gp_ard_matern52_first10seeds_40_pairs=ard_40,
    )


def main():
    cfg = json.loads((ENSAYOS / "config/planar_oracle_suite_20261125.json").read_text(encoding="utf-8"))
    print("1. Running canary oracle leak test...")
    canary = canary_oracle_leak_test(cfg)
    print("Canary:", canary)

    print("2. Checking initial design sharing and cross-frame coupling...")
    coupling = check_initial_and_cross_frame_coupling(cfg)
    print("Coupling:", coupling)

    print("3. Verifying CHVEI mathematical exactness and reference [1.1, 0.0]...")
    chvei_audit = verify_chvei_mc_and_reference(cfg)
    print("CHVEI audit:", chvei_audit)

    print("4. Running NSGA-II hyperparameter/pop_size sensitivity...")
    nsga2_sens = run_nsga2_sensitivity(cfg)
    for k, v in nsga2_sens.items():
        print(f"  {k}: knee0.1={v['knee_0.1']['mean_at_50']:.2f} (diff {v['knee_0.1']['hyb50_minus_nsga50_mean']:+.2f}), "
              f"HV={v['hv']['mean_at_50']:.2f} (diff {v['hv']['hyb50_minus_nsga50_mean']:+.2f})")

    print("5. Running GP anisotropy and ARD/profile-variance sensitivity...")
    gp_sens = check_gp_anisotropy_and_ard_sensitivity(cfg)
    print("Anisotropy:", gp_sens["oracle_gene_variance_shares"])
    print("Profile MLE (120 pairs):", gp_sens["gp_profile_mle_variance_120_pairs"]["knee_0.1"],
          gp_sens["gp_profile_mle_variance_120_pairs"]["hv"])
    print("Baseline (40 pairs):", gp_sens["gp_baseline_first10seeds_40_pairs"]["knee_0.1"],
          gp_sens["gp_baseline_first10seeds_40_pairs"]["hv"])
    print("ARD (40 pairs):", gp_sens["gp_ard_matern52_first10seeds_40_pairs"]["knee_0.1"],
          gp_sens["gp_ard_matern52_first10seeds_40_pairs"]["hv"])

    full = dict(
        canary_oracle_leak_test=canary,
        initial_and_cross_frame_coupling=coupling,
        chvei_mathematical_and_reference_audit=chvei_audit,
        nsga2_fairness_sensitivity=nsga2_sens,
        gp_fidelity_and_anisotropy=gp_sens,
    )
    OUT_PATH.write_text(json.dumps(full, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
