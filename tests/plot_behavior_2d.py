"""Figuras de comportamiento de los modelos en el banco 2D con oráculo (sin simulaciones nuevas).

Lee las trayectorias guardadas de la confirmación (confirm_fixed25_2d_20261125) y de la
ablación (window_ablation_2d_20261125) y dibuja:
  - frentes reales de los cuatro pórticos con sus regiones de rodilla;
  - evolución de la cobertura de HV, de la ganancia de HV y de la cobertura de rodilla;
  - probabilidad de descubrir cada punto del frente real;
  - frentes observados en una semilla ilustrativa.
Uso (desde 03_Ensayos_y_Modelado):
  .venv/Scripts/python.exe -X utf8 -m tests.plot_behavior_2d
Salida: informes/Graficas_Comportamiento_2D/figuras/*.pdf|png y tablas.json
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.optimization.geometry import find_knee_point_index
from src.optimization.pareto import non_dominated_indices
from tests.run_planar_oracle_suite import key, load_frame

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "informes" / "Graficas_Comportamiento_2D" / "figuras"
CONF = ROOT / "data/results/confirm_fixed25_2d_20261125"
ABL = ROOT / "data/results/window_ablation_2d_20261125"
FRAMES = ["A", "B", "C", "D"]
N0 = 20

# Colores fijos por modelo (paleta categórica validada; el color sigue al modelo en todas las figuras).
STYLE = {
    "CHVEI_ard": dict(color="#2a78d6", ls="-", label="CHVEI (GP ARD)"),
    "win_fixed25": dict(color="#eb6834", ls="-", label="Ventana fija 0,25"),
    "NSGA2": dict(color="#1baf7a", ls="-", label="NSGA-II"),
    "win_adapt": dict(color="#eda100", ls="--", label="Ventana adaptativa"),
    "win_fixed10": dict(color="#e87ba4", ls="-.", label="Ventana fija 0,10"),
    "random": dict(color="#8a8984", ls=":", label="Aleatorio"),
}
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"

plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.6, "figure.dpi": 150, "savefig.bbox": "tight", "pdf.fonttype": 42,
    "axes.formatter.use_locale": False,
})


def load_campaign(folder):
    cfg = json.loads((folder / "provenance.json").read_text(encoding="utf-8"))["config"]
    runs = {}
    for f in FRAMES:
        for s in cfg["seeds"]:
            for arm in cfg["arms"]:
                runs[(f, s, arm)] = json.loads((folder / f / str(s) / f"{arm}.json").read_text(encoding="utf-8"))
    return cfg, runs


def truth(cfg, frame):
    ref = json.loads((ROOT / cfg["reference_dir"] / f"reference_{frame}.json").read_text(encoding="utf-8"))
    F = np.asarray(ref["front"], float)
    F = F[np.argsort(F[:, 0])]
    Z = (F - F.min(0)) / (F.max(0) - F.min(0))
    kc = find_knee_point_index(Z)
    ku = int(np.argmin(np.linalg.norm(Z, axis=1)))
    d = np.linalg.norm(Z - Z[kc], axis=1)
    data = load_frame(cfg, frame)
    return dict(F=F, Z=Z, kc=kc, ku=ku, reg01=d <= 0.1, reg02=d <= 0.2,
                mass=data["mass"], mu=data["mu"])


def mean_ci(M):
    """Media y banda IC95 (aprox. normal) por columna; M = semillas x pasos."""
    M = np.asarray(M, float)
    m = M.mean(0)
    h = 1.96 * M.std(0, ddof=1) / np.sqrt(M.shape[0])
    return m, m - h, m + h


def curve_matrix(runs, cfg, arm, metric, frames=FRAMES, gain=False):
    """Matriz semilla x paso; con varios pórticos, promedia primero dentro de cada semilla."""
    rows = []
    for s in cfg["seeds"]:
        per = []
        for f in frames:
            c = np.asarray(runs[(f, s, arm)]["curves"][metric], float)
            per.append(c - c[N0 - 1] if gain else c)
        rows.append(np.mean(per, axis=0))
    return np.array(rows)


def plot_lines(ax, runs, cfg, arms, metric, frames=FRAMES, gain=False, xmax=125, label_ends=None, xmin=None):
    """Media e IC95 por modelo. Etiquetas directas al final solo con <= 4 series (con más, leyenda)."""
    if label_ends is None:
        label_ends = len(arms) <= 4
    xmin = xmin if xmin is not None else (N0 if gain else 15)
    ends, ymins, ymaxs = [], [], []
    for arm in arms:
        M = curve_matrix(runs, cfg, arm, metric, frames, gain)
        x = np.arange(1, M.shape[1] + 1)
        m, lo, hi = mean_ci(M)
        st = STYLE[arm]
        keep = x >= xmin
        ax.fill_between(x[keep], lo[keep], hi[keep], color=st["color"], alpha=0.15, linewidth=0)
        ax.plot(x[keep], m[keep], color=st["color"], ls=st["ls"], label=st["label"])
        ends.append((x[-1], m[-1], arm))
        ymins.append(lo[keep].min())
        ymaxs.append(hi[keep].max())
    for v in (N0, 50):
        if v > xmin:
            ax.axvline(v, color=INK2, lw=0.8, ls=":")
    ax.set_xlim(xmin, xmax)
    lo_, hi_ = min(ymins), max(ymaxs)
    pad = 0.08 * (hi_ - lo_ if hi_ > lo_ else 1.0)
    ax.set_ylim(lo_ - pad, hi_ + pad)
    if label_ends:
        # Etiquetas directas al final de cada curva, separadas verticalmente si chocan.
        span = hi_ - lo_ + 2 * pad
        placed = []
        for x, y, arm in sorted(ends, key=lambda e: e[1]):
            yy = y if not placed or y - placed[-1] > 0.075 * span else placed[-1] + 0.075 * span
            placed.append(yy)
            ax.annotate(STYLE[arm]["label"].split(" (")[0], (x, y), xytext=(x + 1.5, yy),
                        fontsize=6.8, color=INK, va="center", annotation_clip=False)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=170)
    plt.close(fig)


# ---------------------------------------------------------------------------
def fig_true_fronts(cfg):
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6))
    for ax, f in zip(axes.ravel(), FRAMES):
        t = truth(cfg, f)
        ax.scatter(t["mass"], t["mu"], s=4, color="#c9c8c3", linewidths=0, label="Catálogo (625 diseños)")
        F = t["F"]
        mu = -F[:, 1]
        ax.plot(F[:, 0], mu, color=INK, lw=1.2, marker="o", ms=3, label="Frente real")
        ax.scatter(F[t["reg02"], 0], mu[t["reg02"]], s=34, facecolors="none", edgecolors="#eb6834",
                   linewidths=0.9, label="Región de rodilla ρ = 0,2")
        ax.scatter(F[t["reg01"], 0], mu[t["reg01"]], s=34, color="#eb6834", zorder=3, label="Región de rodilla ρ = 0,1")
        ax.scatter(F[t["kc"], 0], mu[t["kc"]], marker="*", s=150, color="#eb6834", edgecolors=INK,
                   linewidths=0.6, zorder=4, label="Rodilla por cuerda")
        ax.scatter(F[t["ku"], 0], mu[t["ku"]], marker="D", s=40, color="#2a78d6", edgecolors=INK,
                   linewidths=0.6, zorder=4, label="Rodilla por utopía")
        ax.set_title(f"Pórtico {f}: {len(F)} puntos en el frente real", loc="left")
        ax.set_xlabel("Masa (t)")
        ax.set_ylabel("Ductilidad μ")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    save(fig, "01_frentes_reales")


def fig_evolution_by_frame(cfg, runs, arms, metric, ylabel, name, gain=False):
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4), sharex=True)
    for ax, f in zip(axes.ravel(), FRAMES):
        plot_lines(ax, runs, cfg, arms, metric, [f], gain)
        ax.set_title(f"Pórtico {f}", loc="left")
        ax.set_ylabel(ylabel)
    for ax in axes[1]:
        ax.set_xlabel("Evaluaciones costosas")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(arms), frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout()
    save(fig, name)


def fig_pooled_pair(cfg, runs, arms, specs, name, xmax=125):
    fig, axes = plt.subplots(1, len(specs), figsize=(7.2, 2.9))
    for ax, (metric, ylabel, title, gain) in zip(np.atleast_1d(axes), specs):
        plot_lines(ax, runs, cfg, arms, metric, FRAMES, gain, xmax=xmax)
        ax.set_title(title, loc="left")
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Evaluaciones costosas")
    h, l = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(arms), frameon=False, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    save(fig, name)


def fig_paired_difference(cfg, runs):
    """Diferencia pareada ventana fija − CHVEI a lo largo de las evaluaciones (60 semillas)."""
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
    specs = [("knee_chord_0.1", "Rodilla por cuerda ρ = 0,1"), ("knee_utopia_0.1", "Rodilla por utopía ρ = 0,1"),
             ("hv", "Cobertura de HV")]
    for ax, (metric, title) in zip(axes, specs):
        D = (curve_matrix(runs, cfg, "win_fixed25", metric) - curve_matrix(runs, cfg, "CHVEI_ard", metric))[:, :50]
        x = np.arange(1, 51)
        m, lo, hi = mean_ci(D)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.fill_between(x, lo, hi, color="#eb6834", alpha=0.2, linewidth=0)
        ax.plot(x, m, color="#eb6834")
        ax.axvline(N0, color=INK2, lw=0.8, ls=":")
        ax.set_xlim(1, 50)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Evaluaciones costosas")
        ax.set_ylabel("Diferencia (pp)")
    fig.tight_layout()
    save(fig, "05_diferencia_pareada_fija_vs_chvei")


def discovery(cfg, runs, arm, frame):
    t = truth(cfg, frame)
    keys = [key(p) for p in t["F"]]
    freq = np.zeros(len(keys))
    for s in cfg["seeds"]:
        obs = {key((r["mass"], -r["mu"])) for r in runs[(frame, s, arm)]["rows"][:50]}
        freq += np.array([k in obs for k in keys], float)
    return t, freq / len(cfg["seeds"])


def fig_discovery(cfg, runs, arms):
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))
    for ax, f in zip(axes.ravel(), FRAMES):
        t = None
        for arm in arms:
            t, p = discovery(cfg, runs, arm, f)
            ax.plot(t["F"][:, 0], 100 * p, color=STYLE[arm]["color"], ls=STYLE[arm]["ls"],
                    marker="o", ms=2.5, label=STYLE[arm]["label"] + " @50")
        F = t["F"]
        reg = F[t["reg01"], 0]
        ax.axvspan(reg.min() - 0.05, reg.max() + 0.05, color="#eb6834", alpha=0.10, linewidth=0,
                   label="Región de rodilla ρ = 0,1")
        ax.axvline(F[t["kc"], 0], color="#eb6834", lw=0.8, ls="--")
        ax.set_ylim(0, 105)
        ax.set_title(f"Pórtico {f}", loc="left")
        ax.set_xlabel("Masa del punto del frente real (t)")
        ax.set_ylabel("Corridas que lo encuentran (%)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout()
    save(fig, "06_descubrimiento_frente_real")


def observed_front(rows):
    P = np.array([(r["mass"], -r["mu"]) for r in rows])
    nd = P[non_dominated_indices(P)]
    return nd[np.argsort(nd[:, 0])]


def fig_observed_fronts(cfg, runs, arms, seed):
    fig, axes = plt.subplots(4, len(arms), figsize=(7.2, 8.6), sharey="row")
    for i, f in enumerate(FRAMES):
        t = truth(cfg, f)
        F = t["F"]
        for j, arm in enumerate(arms):
            ax = axes[i, j]
            rows = runs[(f, seed, arm)]["rows"][:50]
            ax.plot(F[:, 0], -F[:, 1], color="#b9b8b3", lw=1.0, marker="o", ms=2.2, label="Frente real")
            ax.scatter(F[t["reg01"], 0], -F[t["reg01"], 1], s=28, facecolors="none", edgecolors="#eb6834",
                       linewidths=0.9, label="Rodilla ρ = 0,1")
            init = np.array([(r["mass"], r["mu"]) for r in rows[:N0]])
            post = np.array([(r["mass"], r["mu"]) for r in rows[N0:]])
            ax.scatter(init[:, 0], init[:, 1], s=7, color="#8a8984", linewidths=0, label="Iniciales (20)")
            ax.scatter(post[:, 0], post[:, 1], s=9, color=STYLE[arm]["color"], linewidths=0,
                       label="Consultas 21–50")
            nd = observed_front(rows)
            ax.plot(nd[:, 0], -nd[:, 1], color=STYLE[arm]["color"], lw=1.0, drawstyle="steps-post",
                    label="Frente observado")
            if i == 0:
                ax.set_title(STYLE[arm]["label"], loc="left")
            if j == 0:
                ax.set_ylabel(f"Pórtico {f}\nDuctilidad μ")
            if i == 3:
                ax.set_xlabel("Masa (t)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout()
    save(fig, "07_frentes_observados_semilla")


def tables(cfg, runs, arms, campaign):
    out = {}
    for arm in arms:
        out[arm] = {}
        for metric in ("hv", "knee_chord_0.1", "knee_utopia_0.1", "interior"):
            M = curve_matrix(runs, cfg, arm, metric)
            out[arm][metric] = {str(b): float(M[:, b - 1].mean()) for b in (20, 30, 40, 50, 75, 100, 125)
                                if b <= M.shape[1]}
    return {campaign: out}


def main():
    cfg_c, runs_c = load_campaign(CONF)
    arms_c = ["CHVEI_ard", "win_fixed25", "NSGA2"]
    fig_true_fronts(cfg_c)
    fig_evolution_by_frame(cfg_c, runs_c, arms_c, "hv", "Cobertura de HV (%)", "02_hv_por_portico")
    fig_pooled_pair(cfg_c, runs_c, arms_c, [
        ("hv", "Ganancia desde B = 20 (pp)", "Ganancia de HV (4 pórticos)", True),
        ("interior", "Puntos interiores del frente real", "Compromisos interiores encontrados", False)],
        "03_ganancia_hv_e_interiores")
    fig_evolution_by_frame(cfg_c, runs_c, arms_c, "knee_chord_0.1", "Cobertura de rodilla ρ = 0,1 (%)",
                           "04_rodilla_por_portico")
    fig_paired_difference(cfg_c, runs_c)
    fig_discovery(cfg_c, runs_c, arms_c)
    seed = cfg_c["seeds"][0]
    fig_observed_fronts(cfg_c, runs_c, arms_c, seed)
    cfg_a, runs_a = load_campaign(ABL)
    arms_a = ["CHVEI_ard", "win_fixed25", "NSGA2", "win_adapt", "win_fixed10", "random"]
    fig_pooled_pair(cfg_a, runs_a, arms_a, [
        ("hv", "Cobertura de HV (%)", "Ablación: cobertura de HV", False),
        ("knee_chord_0.1", "Cobertura de rodilla ρ = 0,1 (%)", "Ablación: rodilla por cuerda", False)],
        "08_ablacion_hv_y_rodilla")
    tab = tables(cfg_c, runs_c, arms_c, "confirmacion")
    tab.update(tables(cfg_a, runs_a, arms_a, "ablacion"))
    tab["semilla_ilustrativa"] = seed
    (OUT.parent / "tablas.json").write_text(json.dumps(tab, indent=2, ensure_ascii=False), encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
