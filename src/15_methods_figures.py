"""
15_methods_figures.py — Figuras de Métodos: (1) flujo del estudio y (2) diagrama de depuración de registros.
Las cifras se leen de las tablas del pipeline (outputs/tables/02_flujo_final.csv y 03_caracteristicas_muestra.csv).
Uso:  python src\\15_methods_figures.py          (inglés)  -> outputs/figures_en/
      python src\\15_methods_figures.py es       (español) -> outputs/figures/
Salida: fig01_flujo_estudio.png/.pdf y fig01b_depuracion.png/.pdf
"""
import sys
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Ellipse, Rectangle

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "outputs" / "tables"
flujo = pd.read_csv(TAB / "02_flujo_final.csv")
total = pd.read_csv(TAB / "03_caracteristicas_muestra.csv").set_index("grupo").loc["Total"]
N_FINAL, N_UNIV = int(total["n"]), int(total["universidades"])

EN = not (len(sys.argv) > 1 and sys.argv[1].lower() == "es")
T = dict(
    s1=("Data source and\nselection", "Fuente y\nselección"),
    s2=("Dataset\npreparation", "Preparación\nde la base"),
    s3=("Multilevel\nmodelling", "Multinivel y\nmodelamiento"),
    s4=("Explainability\n(SHAP)", "Explicabilidad\n(SHAP)"),
    s5=("Evaluation", "Evaluación"),
    c1=("undergraduate · 2022–2025", "cortes 2022–2025 · pregrado"),
    base=("cleaned dataset", "base depurada"),
    reg=(f"{N_FINAL:,} records", f"{N_FINAL:,} registros".replace(",", " ")),
    univ=(f"{N_UNIV} universities", f"{N_UNIV} universidades"),
    u=("University", "Universidad"), p=("Programme", "Programa"), g=("Graduate", "Egresado"),
    m=("ICC and models", "CCI y modelos"),
    m2=("baselines vs. machine learning", "referencias vs. aprendizaje autom."),
    blocks=(["Institutional", "Academic", "Demographic", "Temporal"],
            ["Institucional", "Académico", "Demográfico", "Temporal"]),
    imp=("Importance by block", "Importancia por bloque"),
    imp2=("TreeSHAP · permutation", "TreeSHAP · permutación"),
    e1=("Internal test", "Prueba interna"), e2=("Unseen universities", "Univ. no observadas"),
    e3=("Temporal", "Temporal"),
    ci=("95% CI by university", "IC 95 % por universidad"),
    l1=("Model fitting", "Ajuste de modelos"),
    l2=("Evaluation (data not used for fitting)", "Evaluación (datos no usados para ajustar)"),
    icc=("ICC: intraclass correlation coefficient", "CCI: coeficiente de correlación intraclase"),
)
t = {k: v[0] if EN else v[1] for k, v in T.items()}

NAVY = ["#1b2f4e", "#1f3d66", "#22508a", "#2a64a6", "#3478bd"]
B1, B2, B3, B4, ORANGE = "#1f3d66", "#4f8cc9", "#8fb6df", "#c6dbef", "#d9822b"
INK, INK2, EDGE, CARD = "#1b1b1b", "#555555", "#d5dbe3", "#f7f9fb"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"]})

fig, ax = plt.subplots(figsize=(11, 3.75))
ax.set_xlim(0, 110); ax.set_ylim(0, 37.5); ax.axis("off")

W, GAP, TIP, X0 = 21.0, 0.6, 1.6, 0.5
for i, key in enumerate(["s1", "s2", "s3", "s4", "s5"]):
    x = X0 + i * (W + GAP)
    y0, y1 = 29.0, 36.5
    pts = [(x, y0), (x + W - TIP, y0), (x + W, (y0 + y1) / 2), (x + W - TIP, y1), (x, y1)]
    if i:
        pts.append((x + TIP, (y0 + y1) / 2))
    ax.add_patch(Polygon(pts, closed=True, fc=NAVY[i], ec="none"))
    cx = x + (4.2 if i == 0 else 5.6)
    ax.add_patch(Ellipse((cx, 32.75), 2.6, 2.6 * 11 / 3.75 * 37.5 / 110, fc="white", ec="none"))
    ax.text(cx, 32.75, str(i + 1), ha="center", va="center", fontsize=11, fontweight="bold", color=NAVY[i])
    ax.text(cx + 2.4, 32.75, t[key], ha="left", va="center", fontsize=8.6, fontweight="bold", color="white",
            linespacing=1.15)
    # tarjeta
    ax.add_patch(FancyBboxPatch((x + 0.7, 4.2), W - 2.0, 23.6, boxstyle="round,pad=0,rounding_size=0.8",
                                fc=CARD, ec=EDGE, lw=1.0))

def card_text(i, title, sub):
    cx = X0 + i * (W + GAP) + 0.7 + (W - 2.0) / 2
    ax.text(cx, 9.6, title, ha="center", va="center", fontsize=9, fontweight="bold", color=INK)
    ax.text(cx, 6.6, sub, ha="center", va="center", fontsize=6.6, color=INK2)
    return cx

# 1 · base de datos
cx = card_text(0, "TUNI · SUNEDU", t["c1"])
for yy in (21.6, 18.4, 15.2):   # tres discos apilados
    ax.add_patch(Rectangle((cx - 3.4, yy - 1.2), 6.8, 2.4, fc=B1, ec="none"))
    ax.add_patch(Ellipse((cx, yy - 1.2), 6.8, 1.5, fc=B1, ec="none"))
    ax.add_patch(Ellipse((cx, yy + 1.2), 6.8, 1.5, fc=B1, ec="white", lw=1.4))
ax.add_patch(Ellipse((cx, 22.8), 6.8, 1.5, fc=B1, ec="white", lw=1.4))

# 2 · preparación
cx = card_text(1, t["reg"], t["univ"])
for k, yr in enumerate(["2022", "2023", "2024", "2025"]):
    bx = cx - 7.6 + k * 4.0
    ax.add_patch(FancyBboxPatch((bx, 22.6), 3.4, 2.4, boxstyle="round,pad=0,rounding_size=0.4", fc="white",
                                ec=INK2, lw=1.0))
    ax.text(bx + 1.7, 23.8, yr, ha="center", va="center", fontsize=6.6, fontweight="bold", color=INK)
ax.annotate("", xy=(cx, 17.3), xytext=(cx, 22.2), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.0))
ax.add_patch(FancyBboxPatch((cx - 6.2, 14.2), 12.4, 2.8, boxstyle="round,pad=0,rounding_size=0.4", fc="white",
                            ec=INK2, lw=1.2))
ax.text(cx, 15.6, t["base"], ha="center", va="center", fontsize=7.4, fontweight="bold", color=INK)

# 3 · multinivel
cx = card_text(2, t["m"], t["m2"])
ax.add_patch(FancyBboxPatch((cx - 5.4, 13.0), 10.8, 13.0, boxstyle="round,pad=0,rounding_size=0.4", fc="white",
                            ec=INK, lw=1.3))
ax.text(cx, 24.6, t["u"], ha="center", va="center", fontsize=7, fontweight="bold", color=INK)
ax.add_patch(FancyBboxPatch((cx - 4.0, 14.0), 8.0, 9.2, boxstyle="round,pad=0,rounding_size=0.3", fc=B4, ec=B1,
                            lw=1.2))
ax.text(cx, 21.9, t["p"], ha="center", va="center", fontsize=7, fontweight="bold", color=INK)
ax.add_patch(FancyBboxPatch((cx - 2.9, 15.0), 5.8, 5.2, boxstyle="round,pad=0,rounding_size=0.3", fc=NAVY[2],
                            ec="none"))
ax.text(cx, 17.6, t["g"], ha="center", va="center", fontsize=7, fontweight="bold", color="white")

# 4 · SHAP
cx = card_text(3, t["imp"], t["imp2"])
for k, (lab, col) in enumerate(zip(t["blocks"], [B1, B2, B3, B4])):
    yy = 23.6 - k * 3.0
    ax.text(cx - 0.6, yy, lab, ha="right", va="center", fontsize=6.4, color=INK2)
    ax.add_patch(Rectangle((cx, yy - 0.95), 7.2, 1.9, fc=col, ec="none"))

# 5 · evaluación
cx = card_text(4, "MAE · RMSE · R²", t["ci"])
xl = cx - 8.6
for (lab, nb, no), yy in zip([(t["e1"], 9, 1), (t["e2"], 8, 2), (t["e3"], 3, 1)], [24.2, 19.8, 15.4]):
    ax.text(xl, yy + 1.0, lab, ha="left", va="bottom", fontsize=6.4, color=INK2)
    n = nb + no
    w = 17.2 / n
    for k in range(n):
        ax.add_patch(Rectangle((xl + k * w, yy - 0.9), w - 0.3, 1.8, fc=B1 if k < nb else ORANGE, ec="none"))

# leyenda
ax.add_patch(Rectangle((1.2, 0.6), 1.3, 1.6, fc=B1, ec="none"))
ax.text(3.2, 1.4, t["l1"], va="center", fontsize=6.8, color=INK2)
ax.add_patch(Rectangle((18.5, 0.6), 1.3, 1.6, fc=ORANGE, ec="none"))
ax.text(20.5, 1.4, t["l2"], va="center", fontsize=6.8, color=INK2)
ax.text(108.6, 1.4, t["icc"], ha="right", va="center", fontsize=6.8, color=INK2)

out = ROOT / "outputs" / ("figures_en" if EN else "figures")
out.mkdir(parents=True, exist_ok=True)


def guardar(fig, nombre):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{nombre}.{ext}", dpi=600 if ext == "png" else None, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("OK", nombre)


guardar(fig, "fig01_flujo_estudio")

# =================== Diagrama de depuración ===================
PASOS = ["Registros iniciales", "Solo universidades", "Solo pregrado", "Con nota registrada", "Nota distinta de 0",
         "Nota entre 7 y 20"]
f = flujo[flujo.anio != "todos"].groupby("paso")["n"].sum()
n_main = [int(f[p]) for p in PASOS]
dup = -int(flujo.loc[flujo.paso.str.startswith("Duplicados"), "n"].iloc[0])
n_final = int(flujo.loc[flujo.paso == "Base analítica final", "n"].iloc[0])
assert n_main[-1] - dup == n_final, "el flujo no cuadra"
n_main.append(n_final)
n_exc = [a - b for a, b in zip(n_main[:-2], n_main[1:-1])] + [dup]

if EN:
    MAIN = ["Initial records (2022–2025 cohorts)", "Universities only", "Undergraduate only (professional degree)",
            "With a recorded grade", "Grade other than 0", "Grade between 7 and 20", "Final analytical dataset"]
    EXC = [("Not a university", "higher schools, graduate schools and institutes"),
           ("Not undergraduate", "master's, doctoral and specialty programmes"),
           ("Missing grade", "no average grade in the source"), ("Grade equal to 0", "grade not recorded"),
           ("Out of range", "NPE below 7 or above 20"), ("Duplicates", "same person and programme within a cohort")]
    EXCL = "Excluded"
    fmt = lambda v: f"{v:,}"
else:
    MAIN = ["Registros iniciales (cortes 2022–2025)", "Solo universidades", "Solo pregrado (carrera profesional)",
            "Con nota registrada", "Nota distinta de 0", "Nota entre 7 y 20", "Base analítica final"]
    EXC = [("No universidad", "escuelas superiores, de posgrado e institutos"),
           ("No pregrado", "maestría, doctorado y segunda especialidad"),
           ("Nota faltante", "sin nota promedio en la fuente"), ("Nota igual a 0", "nota no registrada"),
           ("Fuera de rango", "NPE menor que 7 o mayor que 20"), ("Duplicados", "misma persona y programa en un corte")]
    EXCL = "Excluidos"
    fmt = lambda v: f"{v:,}".replace(",", " ")

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"]})
W, H = 580, 590
fig = plt.figure(figsize=(W / 72, H / 72))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
mx, mw, mh = 20, 240, 46; cx = mx + mw / 2; ex, ew = 305, 255
by = lambda i: 20 + i * 82


def caja(x, y, w, h, fc="white", lw=1.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=6", fc=fc, ec="black", lw=lw))


def flecha(p, q):
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color="black", lw=1.0, mutation_scale=10,
                                                    shrinkA=0, shrinkB=0))


for i, (lab, n) in enumerate(zip(MAIN, n_main)):
    ultimo = i == 6
    caja(mx, by(i), mw, mh, "#e6e6e6" if ultimo else ("#dce8f7" if i == 0 else "white"), 1.6 if ultimo else 1.0)
    ax.text(cx, by(i) + 16, lab, ha="center", va="center", fontsize=11, fontweight="bold")
    ax.text(cx, by(i) + 32, f"n = {fmt(n)}", ha="center", va="center", fontsize=11,
            fontweight="bold" if ultimo else "normal")
    if i:
        flecha((cx, by(i - 1) + mh), (cx, by(i)))
for j, ((lab, det), n) in enumerate(zip(EXC, n_exc), 1):
    m = by(j - 1) + mh + 18
    caja(ex, m - 20, ew, 40)
    ax.text(ex + 8, m - 7, f"{EXCL}: {lab} (n = {fmt(n)})", ha="left", va="center", fontsize=10.5, fontweight="bold")
    ax.text(ex + 8, m + 9, det, ha="left", va="center", fontsize=9.5)
    flecha((cx, m), (ex, m))
guardar(fig, "fig01b_depuracion")
print("Listo. Figuras en", out)
