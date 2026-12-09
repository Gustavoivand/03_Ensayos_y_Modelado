"""Figuras de los pórticos A-D y de los conceptos (rodillas y ventana), sin simulaciones nuevas.

Uso (desde 03_Ensayos_y_Modelado):
  .venv/Scripts/python.exe -X utf8 -m tests.plot_frames_and_concepts_2d
Salida: informes/Graficas_Comportamiento_2D/figuras/09..13_*.pdf|png y conceptos.json
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon, Rectangle, Circle

from src.experiments.geometry_ablation import front_indices
from src.ml.gp_ard import gp_ard_predict
from src.optimization.geometry import find_knee_point_index
from tests.orejon_chvei import chvei
from tests.plot_behavior_2d import ABL, CONF, FRAMES, INK, INK2, OUT, STYLE, load_campaign, save
from tests.run_planar_oracle_suite import catalog, load_frame

ROOT = Path(__file__).resolve().parents[1]
SRC = json.loads((ROOT / "config/geometria_20261103/gradient_v2.json").read_text(encoding="utf-8"))
C_COL, C_BEAM, C_LOAD = "#2a78d6", "#eb6834", "#52514e"


def fmt(v):
    return f"{v:.2f}".replace(".", ",")


# ---------------------------------------------------------------------------
# Pórticos
# ---------------------------------------------------------------------------
def fig_frames():
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.2))
    for ax, f in zip(axes.ravel(), FRAMES):
        b = SRC["buildings"][f]
        xs = np.r_[0, np.cumsum(b["spans_m"])]
        zs = np.r_[0, np.cumsum(b["heights_m"])]
        for k in range(1, len(zs)):
            for x in xs:
                ax.plot([x, x], [zs[k - 1], zs[k]], color=C_COL, lw=3.2, solid_capstyle="butt", zorder=2)
            ax.plot([xs[0], xs[-1]], [zs[k], zs[k]], color=C_BEAM, lw=3.2, solid_capstyle="butt", zorder=2)
            ax.text(xs[0] - 0.18, (zs[k - 1] + zs[k]) / 2, f"C{k}", color=C_COL, ha="right", va="center",
                    fontsize=8, fontweight="bold")
            ax.text((xs[0] + xs[1]) / 2, zs[k] + 0.12, f"V{k}", color=C_BEAM, ha="center", va="bottom",
                    fontsize=8, fontweight="bold")
            # Carga lateral del pushover: proporcional a masa x altura (dibujo indicativo).
            L = 0.55 + 0.35 * k
            ax.annotate("", xy=(xs[0] - 0.05, zs[k]), xytext=(xs[0] - 0.05 - L, zs[k]),
                        arrowprops=dict(arrowstyle="-|>", color=C_LOAD, lw=1.2))
        for x in xs:  # empotramientos
            ax.add_patch(Rectangle((x - 0.22, -0.16), 0.44, 0.16, facecolor="none", edgecolor=INK,
                                   hatch="////", lw=0.8))
        for j, L in enumerate(b["spans_m"]):  # cotas de vanos
            ax.annotate("", xy=(xs[j], -0.55), xytext=(xs[j + 1], -0.55),
                        arrowprops=dict(arrowstyle="<->", color=INK2, lw=0.8))
            ax.text((xs[j] + xs[j + 1]) / 2, -0.72, f"{fmt(L)} m", ha="center", va="top", fontsize=7.5, color=INK2)
        for k, h in enumerate(b["heights_m"], 1):  # cotas de entrepisos
            xr = xs[-1] + 0.45
            ax.annotate("", xy=(xr, zs[k - 1]), xytext=(xr, zs[k]), arrowprops=dict(arrowstyle="<->", color=INK2, lw=0.8))
            ax.text(xr + 0.12, (zs[k - 1] + zs[k]) / 2, f"{fmt(h)} m", va="center", fontsize=7.5, color=INK2)
        n = len(b["spans_m"])
        ax.set_title(f"Pórtico {f}: {n} vano{'s' if n > 1 else ''}, 2 pisos", loc="left")
        ax.set_xlim(-2.3, xs[-1] + 1.6)
        ax.set_ylim(-1.2, zs[-1] + 0.7)
        ax.set_aspect("equal")
        ax.axis("off")
    fig.text(0.5, 0.005, "Azul: columnas (C1 piso 1, C2 piso 2). Naranja: vigas (V1, V2). Flechas: carga lateral "
             "del pushover, proporcional a masa × altura. Base empotrada.", ha="center", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, "09_porticos_A_D")


def fig_sections():
    b = SRC["buildings"]["A"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4))
    for ax, key, title, color in [(axes[0], "column_sections_m", "Columnas (C1, C2): 5 opciones", C_COL),
                                  (axes[1], "beam_sections_m", "Vigas (V1, V2): 5 opciones", C_BEAM)]:
        x = 0.0
        for i, (bw, h) in enumerate(b[key]):
            ax.add_patch(Rectangle((x, 0), bw, h, facecolor=color, alpha=0.25, edgecolor=color, lw=1.2))
            ax.text(x + bw / 2, -0.04, f"{i}\n{int(round(bw * 100))}×{int(round(h * 100))}", ha="center",
                    va="top", fontsize=7)
            x += bw + 0.1
        ax.set_xlim(-0.05, x)
        ax.set_ylim(-0.16, 0.55)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, loc="left")
    fig.text(0.5, -0.02, "Índice de catálogo y dimensiones b×h en cm, dibujadas a escala. Concreto f'c = 24 MPa, "
             "acero fy = 420 MPa; cuantía 2 % en columnas y 1,2 % en vigas.", ha="center", fontsize=7.5, color=INK2)
    fig.tight_layout()
    save(fig, "10_catalogo_secciones")


def key_designs():
    """Diseños característicos del frente real de cada pórtico (desde el oráculo)."""
    cfg = json.loads((CONF / "provenance.json").read_text(encoding="utf-8"))["config"]
    out = {}
    for f in FRAMES:
        data = load_frame(cfg, f)
        X = data["X"]
        ref = json.loads((ROOT / cfg["reference_dir"] / f"reference_{f}.json").read_text(encoding="utf-8"))
        F = np.asarray(ref["front"], float)
        F = F[np.argsort(F[:, 0])]
        Z = (F - F.min(0)) / (F.max(0) - F.min(0))
        picks = {"masa mínima": 0, "rodilla cuerda": find_knee_point_index(Z),
                 "rodilla utopía": int(np.argmin(np.linalg.norm(Z, axis=1))), "ductilidad máxima": len(F) - 1}
        b = SRC["buildings"][f]
        rows = {}
        for name, k in picks.items():
            i = int(np.flatnonzero(np.isclose(data["mass"], F[k, 0]) & np.isclose(-data["mu"], F[k, 1]))[0])
            c1, v1, c2, v2 = X[i]
            sec = lambda s: f"{int(round(s[0] * 100))}×{int(round(s[1] * 100))}"
            rows[name] = dict(design_id=i, mass=float(data["mass"][i]), mu=float(data["mu"][i]),
                              C1=sec(b["column_sections_m"][c1]), V1=sec(b["beam_sections_m"][v1]),
                              C2=sec(b["column_sections_m"][c2]), V2=sec(b["beam_sections_m"][v2]))
        out[f] = dict(spans=b["spans_m"], heights=b["heights_m"], front_size=len(F),
                      mass_range=[float(data["mass"].min()), float(data["mass"].max())],
                      mu_range=[float(data["mu"].min()), float(data["mu"].max())], designs=rows)
    return out


# ---------------------------------------------------------------------------
# Rodillas
# ---------------------------------------------------------------------------
def fig_knees():
    cfg = json.loads((CONF / "provenance.json").read_text(encoding="utf-8"))["config"]
    ref = json.loads((ROOT / cfg["reference_dir"] / "reference_B.json").read_text(encoding="utf-8"))
    F = np.asarray(ref["front"], float)
    F = F[np.argsort(F[:, 0])]
    Z = (F - F.min(0)) / (F.max(0) - F.min(0))
    a, bpt = Z[0], Z[-1]
    chord = bpt - a
    n = np.array([chord[1], -chord[0]]) / np.linalg.norm(chord)
    if np.dot(n, -a) < 0:
        n = -n
    d = (Z - a) @ n
    kc = find_knee_point_index(Z)
    ku = int(np.argmin(np.linalg.norm(Z, axis=1)))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6))
    for ax in axes:
        ax.plot(Z[:, 0], Z[:, 1], color=INK, lw=1.0, marker="o", ms=2.8, zorder=3, label="Frente real (normalizado)")
        ax.set_xlabel("Masa normalizada  $z_1$")
        ax.set_ylabel("$-\\mu$ normalizada  $z_2$")
        ax.set_xlim(-0.08, 1.08)
        ax.set_ylim(-0.08, 1.08)
        ax.set_aspect("equal")
    ax = axes[0]
    ax.plot([a[0], bpt[0]], [a[1], bpt[1]], color=C_LOAD, lw=1.0, ls="--", label="Cuerda entre extremos")
    for i in range(1, len(Z) - 1, 3):
        foot = Z[i] - d[i] * n
        ax.plot([Z[i, 0], foot[0]], [Z[i, 1], foot[1]], color="#b9b8b3", lw=0.7)
    foot = Z[kc] - d[kc] * n
    ax.plot([Z[kc, 0], foot[0]], [Z[kc, 1], foot[1]], color="#eb6834", lw=1.6, label=f"Distancia máxima d* = {fmt(d[kc])}")
    ax.scatter(*Z[kc], marker="*", s=180, color="#eb6834", edgecolors=INK, zorder=5, label="Rodilla por cuerda")
    ax.add_patch(Circle(Z[kc], 0.1, fill=False, ls=":", color="#eb6834", lw=1.0))
    ax.set_title("(a) Rodilla por cuerda", loc="left")
    ax.legend(loc="upper right", fontsize=6.8, frameon=False)
    ax = axes[1]
    ax.scatter(0, 0, marker="P", s=80, color=INK, zorder=5, label="Utopía (0, 0)")
    ax.plot([0, Z[ku, 0]], [0, Z[ku, 1]], color="#2a78d6", lw=1.6, label=f"Distancia mínima = {fmt(np.linalg.norm(Z[ku]))}")
    th = np.linspace(0, np.pi / 2, 100)
    r = np.linalg.norm(Z[ku])
    ax.plot(r * np.cos(th), r * np.sin(th), color="#2a78d6", lw=0.8, ls=":")
    ax.scatter(*Z[ku], marker="D", s=50, color="#2a78d6", edgecolors=INK, zorder=5, label="Rodilla por utopía")
    ax.add_patch(Circle(Z[ku], 0.1, fill=False, ls=":", color="#2a78d6", lw=1.0))
    ax.set_title("(b) Rodilla por utopía", loc="left")
    ax.legend(loc="upper right", fontsize=6.8, frameon=False)
    fig.text(0.5, -0.01, "Pórtico B. Objetivos en minimización y normalizados al frente: z1 = masa, z2 = −μ "
             "(0 = máxima ductilidad). Círculo punteado: región de rodilla ρ = 0,1.", ha="center", fontsize=7.5,
             color=INK2)
    fig.tight_layout()
    save(fig, "11_rodilla_cuerda_y_utopia")
    return dict(frame="B", d_star=float(d[kc]), utopia_distance=float(np.linalg.norm(Z[ku])),
                knee_chord=Z[kc].tolist(), knee_utopia=Z[ku].tolist())


# ---------------------------------------------------------------------------
# Ventana
# ---------------------------------------------------------------------------
def window_state(frame="B", step=32, seed_index=0):
    """Reconstruye el estado de win_fixed25 (confirmación) en un paso: GP, frente estimado, ancla y CHVEI."""
    cfg, runs = load_campaign(CONF)
    seed = cfg["seeds"][seed_index]
    d = runs[(frame, seed, "win_fixed25")]
    rows = d["rows"][: step - 1]
    info = d["rows"][step - 1]["info"]
    data = load_frame(cfg, frame)
    X = data["X"]
    Xn = X / X.max(axis=0)
    seen = {r["design_id"] for r in rows}
    avail = np.array([i for i in range(len(X)) if i not in seen])
    ids = np.array([r["design_id"] for r in rows])
    target = -np.array([r["mu"] for r in rows])
    mean, sd, _ = gp_ard_predict(Xn[ids], target, Xn[avail], **cfg["gp_ard"])
    m_lo, m_hi = data["mass"].min(), data["mass"].max()
    cheap = (data["mass"][avail] - m_lo) / (m_hi - m_lo)
    observed = np.column_stack([(data["mass"][ids] - m_lo) / (m_hi - m_lo), target])
    score = chvei(cheap, mean, sd, observed, np.asarray(cfg["chvei_reference"]))
    front = front_indices(np.column_stack([cheap, mean]))
    w = info["active_window"]
    picks = {}
    for r in (0.25, 0.10):
        rr = max(r, w["r_applied"]) if r == 0.25 else r
        inside = np.flatnonzero(np.abs(cheap - w["center"]) <= rr + 1e-12)
        picks[r] = int(inside[np.argmax(score[inside])])
    picks["global"] = int(np.argmax(score))
    chosen = d["rows"][step - 1]["design_id"]
    return dict(cfg=cfg, frame=frame, seed=seed, step=step, avail=avail, cheap=cheap, mean=mean, sd=sd,
                score=score, front=front, observed=observed, info=info, picks=picks,
                reproduced=bool(int(avail[picks[0.25]]) == chosen), data=data)


def fig_window(st):
    w = st["info"]["active_window"]
    c = w["center"]
    cheap, mean, score, front = st["cheap"], st["mean"], st["score"], st["front"]
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.6), sharex=True, gridspec_kw=dict(height_ratios=[3, 2]))
    ax = axes[0]
    for r, alpha, lab in ((0.25, 0.10, "Ventana r = 0,25"), (0.10, 0.22, "Ventana r = 0,10")):
        ax.axvspan(max(0, c - r), min(1, c + r), color="#eb6834", alpha=alpha, linewidth=0, label=lab)
        axes[1].axvspan(max(0, c - r), min(1, c + r), color="#eb6834", alpha=alpha, linewidth=0)
    ax.scatter(cheap, -mean, s=5, color="#c9c8c3", linewidths=0, label="Diseños no consultados (μ predicha)")
    order = front[np.argsort(cheap[front])]
    ax.plot(cheap[order], -mean[order], color="#8a8984", lw=1.0, drawstyle="steps-post",
            label="Frente estimado (media del GP)")
    ax.scatter(st["observed"][:, 0], -st["observed"][:, 1], s=14, color=INK, zorder=3,
               label=f"Diseños ya evaluados ({len(st['observed'])})")
    ax.axvline(c, color="#eb6834", lw=1.2, ls="--")
    anchor_name = "rodilla" if st["info"]["effective"] == "knee" else "GAP"
    ax.annotate(f"Ancla ({anchor_name})", (c, ax.get_ylim()[1] if False else 1), xycoords=("data", "axes fraction"),
                xytext=(4, -10), textcoords="offset points", fontsize=7.5, color=INK)
    marks = [("global", "#2a78d6", "o", "Máximo CHVEI global"), (0.25, "#eb6834", "s", "Máximo CHVEI en r = 0,25"),
             (0.10, "#b4441a", "^", "Máximo CHVEI en r = 0,10")]
    for k, col, mk, lab in marks:
        j = st["picks"][k]
        ax.scatter(cheap[j], -mean[j], s=70, marker=mk, color=col, edgecolors=INK, zorder=5, label=lab)
        axes[1].scatter(cheap[j], score[j], s=60, marker=mk, color=col, edgecolors=INK, zorder=5)
    ax.set_ylabel("Ductilidad μ")
    ax.set_title(f"Pórtico {st['frame']}, semilla {st['seed']}, paso {st['step']} (estado reconstruido de la "
                 "ventana fija 0,25)", loc="left")
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", fontsize=6.8, frameon=False, ncol=3, bbox_to_anchor=(0.5, -0.07))
    axes[1].scatter(cheap, score, s=5, color="#8a8984", linewidths=0)
    axes[1].set_ylabel("Puntaje CHVEI")
    axes[1].set_xlabel("Masa normalizada del catálogo")
    axes[1].set_xlim(-0.02, 1.02)
    fig.tight_layout()
    save(fig, "12_ventana_fija_025_y_010")


def fig_radius():
    cfg, runs = load_campaign(ABL)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    # (a) Una corrida de la ventana adaptativa: centro del ancla y ventana [a - r, a + r].
    d = runs[("B", cfg["seeds"][0], "win_adapt")]
    steps, cen, rad, br = [], [], [], []
    for r in d["rows"][20:50]:
        w = r["info"]["active_window"]
        if w is None:
            continue
        steps.append(r["step"]); cen.append(w["center"]); rad.append(w["r_applied"]); br.append(r["info"]["effective"])
    steps, cen, rad = map(np.asarray, (steps, cen, rad))
    ax = axes[0]
    ax.fill_between(steps, np.clip(cen - rad, 0, 1), np.clip(cen + rad, 0, 1), color="#eda100", alpha=0.25,
                    linewidth=0, step="mid", label="Ventana [a − r, a + r]")
    for b_, mk, lab in (("knee", "o", "Ancla rodilla"), ("gap", "s", "Ancla GAP")):
        sel = np.array([x == b_ for x in br])
        ax.scatter(steps[sel], cen[sel], marker=mk, s=16, color=INK, label=lab, zorder=3)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Paso de adquisición")
    ax.set_ylabel("Masa normalizada")
    ax.set_title("(a) Ventana adaptativa en una corrida", loc="left")
    ax.legend(fontsize=6.6, frameon=False, loc="upper right")
    # (b) Radio aplicado (mediana y rango intercuartílico) en 120 corridas por brazo.
    ax = axes[1]
    for arm in ("win_adapt", "win_fixed25", "win_fixed10"):
        R = np.full((len(cfg["seeds"]) * 4, 30), np.nan)
        k = 0
        for f in FRAMES:
            for s in cfg["seeds"]:
                for j, r in enumerate(runs[(f, s, arm)]["rows"][20:50]):
                    w = r["info"]["active_window"]
                    if w is not None:
                        R[k, j] = w["r_applied"]
                k += 1
        x = np.arange(21, 51)
        st = STYLE[arm]
        ax.fill_between(x, np.nanpercentile(R, 25, 0), np.nanpercentile(R, 75, 0), color=st["color"], alpha=0.18,
                        linewidth=0)
        ax.plot(x, np.nanmedian(R, 0), color=st["color"], ls=st["ls"], label=st["label"])
    ax.set_xlabel("Paso de adquisición")
    ax.set_ylabel("Radio aplicado r")
    ax.set_title("(b) Radio en 120 corridas (mediana y RIC)", loc="left")
    ax.legend(fontsize=6.6, frameon=False)
    fig.tight_layout()
    save(fig, "13_radio_ventana_adaptativa_y_fijas")


def main():
    fig_frames()
    fig_sections()
    designs = key_designs()
    knees = fig_knees()
    st = window_state()
    fig_window(st)
    fig_radius()
    w = st["info"]["active_window"]
    out = dict(designs=designs, knees=knees, window=dict(
        frame=st["frame"], seed=st["seed"], step=st["step"], center=w["center"], r_applied=w["r_applied"],
        effective=st["info"]["effective"], reproduced_choice=st["reproduced"],
        n_window_025=int(np.sum(np.abs(st["cheap"] - w["center"]) <= max(0.25, w["r_applied"]) + 1e-12)),
        n_window_010=int(np.sum(np.abs(st["cheap"] - w["center"]) <= 0.10 + 1e-12)),
        n_avail=int(len(st["avail"])),
        picks={str(k): dict(mass=float(st["data"]["mass"][st["avail"][j]]), mu_pred=float(-st["mean"][j]),
                            mu_real=float(st["data"]["mu"][st["avail"][j]]), score=float(st["score"][j]))
               for k, j in st["picks"].items()}))
    (OUT.parent / "conceptos.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out["window"], indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
