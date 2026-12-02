"""
14_figures_en.py — Versión en inglés de las 9 figuras del artículo, sin volver a estimar ningún modelo.

Lee las tablas ya generadas (outputs/tables), la base analítica (data/processed) y el modelo CatBoost
guardado (outputs/models), y redibuja cada figura con el mismo diseño que los scripts 03–13, pero con los
textos en inglés. Las figuras se guardan en outputs/figures_en/ con los mismos nombres de archivo.

Uso:  python src\\14_figures_en.py
      python src\\14_figures_en.py --tables resultados_corrida_1\\tables   (usar otra carpeta de tablas)
Tiempo: 1–2 minutos (lo más lento es recalcular los valores SHAP de la Figura 6).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, load_config, out_dir, path, setup_matplotlib  # noqa: E402

# Término usado en el manuscrito en inglés para la nota promedio al egreso.
# Cámbielo si en el artículo usa otro (p. ej., "GGPA" o "graduation GPA").
TERM = "NPE"

MODELS = {
    "Mixto institucional": "Institutional mixed model",
    "Mixto + covariables": "Mixed model + covariates",
    "Media universidad-programa": "University–programme mean",
    "Media universidad": "University mean",
    "Media global": "Global mean",
    "Media del programa (universidades de entrenamiento)": "Programme mean (training universities)",
}
M_MODELS = {
    "M0: año": "M0: year",
    "M1: + constitución, licenciamiento y área": "M1: + legal status, licensing and field",
    "M2: + edad, sexo, créditos y macrorregión": "M2: + age, sex, credits and macroregion",
}
SEGMENTS = {"Todas": "All universities", "Universidades vistas": "Seen universities",
            "Universidades nuevas": "New universities"}
VAR = {"sexo": "Sex", "gestion": "Ownership", "macroregion": "Macroregion", "grupo_edad": "Age",
       "discapacidad": "Disability"}
CAT = {"F": "Women", "M": "Men", "PUBLICO": "Public", "PRIVADO": "Private", "SI": "Yes", "NO": "No",
       "LIMA Y CALLAO": "Lima and Callao", "NO REGISTRADO": "Not recorded", "CENTRO": "Centre",
       "NORTE": "North", "ORIENTE": "East", "SUR": "South",
       "≤23": "≤ 23 years", "24–27": "24–27 years", "28–34": "28–34 years", "≥35": "≥ 35 years"}
BLOCKS = {"institucional": "Institutional", "academico": "Academic", "demografico": "Demographic",
          "temporal": "Temporal"}


def m(name):
    return MODELS.get(name, name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", default=None, help="carpeta de tablas (por defecto, outputs/tables)")
    args = ap.parse_args()
    cfg = load_config()
    plt = setup_matplotlib()
    T = Path(args.tables) if args.tables else out_dir(cfg, "tables")
    if not T.is_absolute():
        T = ROOT / T
    FIG = path(cfg, "outputs") / "figures_en"
    FIG.mkdir(parents=True, exist_ok=True)

    def save(fig, name):
        fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
        fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
        plt.close(fig)
        print("OK", name)

    def table(name):
        return pd.read_csv(T / f"{name}.csv")

    try:
        df = pd.read_parquet(path(cfg, "processed") / "base_analitica.parquet")
    except Exception:
        df = None
        print("AVISO: no se encontró data/processed/base_analitica.parquet; se omiten las partes que la necesitan.")

    # ---------- fig02: distribución de la NPE por gestión y corte ----------
    if df is not None:
        years = sorted(df["anio"].unique())
        fig, axes = plt.subplots(1, len(years), figsize=(3.2 * len(years), 2.8), sharey=True)
        axes = np.atleast_1d(axes)
        bins = np.arange(7, 20.25, 0.25)
        for ax, y in zip(axes, years):
            d = df[df.anio == y]
            for g, c in zip(sorted(d["gestion"].unique()), ["#3b6ea8", "#d08c2a", "#888888"]):
                ax.hist(d.loc[d.gestion == g, "nota"], bins=bins, alpha=0.6, color=c, label=CAT.get(g, g.title()))
                ax.axvline(d.loc[d.gestion == g, "nota"].mean(), color=c, ls="--", lw=1)
            ax.set_title(f"Cohort {y}")
            ax.set_xlabel(f"{TERM} (0–20 scale)")
        axes[0].set_ylabel("Graduates")
        axes[0].legend(frameon=False)
        save(fig, "fig02_distribucion_npe")

    # ---------- fig03: componentes de varianza ----------
    tab = table("04_modelos_multinivel")
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    labels = ["University", "Programme (within university)", "Residual (graduates)"]
    cols = ["#3b6ea8", "#7aa6d6", "#cfcfcf"]
    for i, r in tab.iterrows():
        left = 0
        for lab, key, c in zip(labels, ["var_universidad", "var_programa", "var_residual"], cols):
            w = 100 * r[key] / r["var_total"]
            ax.barh(i, w, left=left, color=c, label=lab if i == 0 else None)
            if w > 6:
                ax.text(left + w / 2, i, f"{w:.0f}%", ha="center", va="center", fontsize=8)
            left += w
    ax.set_yticks(range(len(tab)), [M_MODELS.get(x, x) for x in tab["modelo"]])
    ax.invert_yaxis()
    ax.set_xlabel("% of estimated variance")
    ax.legend(frameon=False, ncol=3, bbox_to_anchor=(0.5, -0.35), loc="upper center", fontsize=8)
    save(fig, "fig03_componentes_varianza")

    # ---------- fig04: comparación de modelos ----------
    t = table("05_prueba_metricas_ic").sort_values("MAE", ascending=False)
    fig, ax = plt.subplots(figsize=(5.2, 0.35 * len(t) + 0.8))
    colors = np.where(t.tipo == "Aprendizaje automático", "#3b6ea8", "#9a9a9a")
    names = [m(x) for x in t.modelo]
    ax.barh(names, t.MAE, color=colors)
    ax.errorbar(t.MAE, names, xerr=[t.MAE - t.MAE_li, t.MAE_ls - t.MAE], fmt="none", ecolor="black", lw=0.8, capsize=2)
    ax.set_xlabel("Test MAE (points; 95% CI, university-cluster bootstrap)")
    ax.set_xlim(0, t.MAE_ls.max() * 1.08)
    save(fig, "fig04_comparacion_modelos")

    # ---------- fig05: universidades no vistas ----------
    tab = table("06_universidades_no_vistas")
    per_u = table("06_mae_por_universidad").set_index("universidad")
    order = tab["modelo"].tolist()
    fig, ax = plt.subplots(figsize=(5.4, 0.4 * len(order) + 0.8))
    ax.boxplot([per_u[x].dropna() for x in order], vert=False, tick_labels=[m(x) for x in order], showfliers=True,
               flierprops={"markersize": 2})
    ax.invert_yaxis()
    ax.set_xlabel("MAE per unseen university (points)")
    save(fig, "fig05_universidades_no_vistas")

    # ---------- fig06: NPE contextualizada ----------
    trans = table("07_matriz_transicion_quintiles").set_index("quintil_bruto")
    rr = table("07_cambios_ranking")
    desc = table("03_caracteristicas_muestra").set_index("grupo")
    pub = [g for g in desc.index if g.lower().startswith("gestión publ")]
    pct_pub = 100 * desc.loc[pub[0], "n"] / desc.loc["Total", "n"] if pub else np.nan
    labs = list(trans.columns)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 3.1), gridspec_kw={"width_ratios": [1.3, 1], "wspace": 0.55})
    im = a1.imshow(trans.values, cmap="Blues", vmin=0, vmax=100)
    a1.set_xticks(range(5), [lb.split(" ")[0] for lb in labs])
    a1.set_yticks(range(5), [lb.split(" ")[0] for lb in labs])
    a1.set_xlabel(f"Quintile by contextualised {TERM}")
    a1.set_ylabel(f"Quintile by raw {TERM}")
    for i in range(5):
        for j in range(5):
            v = trans.values[i, j]
            a1.text(j, i, f"{np.ceil(v - 0.5):.0f}", ha="center", va="center", fontsize=7, color="white" if v > 55 else "black")
    cb = fig.colorbar(im, ax=a1, fraction=0.046)
    cb.set_label("% of row", fontsize=7)
    r20 = rr[rr.grupo == "20 % superior"].iloc[0]
    a2.bar([f"Raw {TERM}", f"Contextualised\n{TERM}"], [r20.pct_publica_bruto, r20.pct_publica_contexto],
           color=["#9a9a9a", "#3b6ea8"])
    a2.axhline(pct_pub, ls="--", color="black", lw=0.8)
    a2.set_ylabel("% of graduates from public\nuniversities in the top 20%", fontsize=8)
    save(fig, "fig06_npe_contextualizada")

    # ---------- fig07: auditoría por subgrupos ----------
    tab = table("08_auditoria_subgrupos")
    modelos = list(dict.fromkeys(tab.modelo))
    fig, axes = plt.subplots(1, len(modelos), figsize=(3.6 * len(modelos), 0.22 * len(tab) / len(modelos) + 1.2),
                             sharey=True, sharex=True)
    axes = np.atleast_1d(axes)
    for ax, mod in zip(axes, modelos):
        t = tab[tab.modelo == mod].reset_index(drop=True)
        y = np.arange(len(t))
        ax.errorbar(t.sesgo, y, xerr=[t.sesgo - t.sesgo_li, t.sesgo_ls - t.sesgo], fmt="o", ms=3, color="#3b6ea8",
                    ecolor="gray", lw=0.8)
        ax.axvline(0, color="black", lw=0.6)
        ax.set_yticks(y, [f"{VAR.get(v, v)}: {CAT.get(str(c), str(c).capitalize())}"
                          for v, c in zip(t.variable, t.categoria)], fontsize=7)
        ax.invert_yaxis()
        ax.set_title(m(mod), fontsize=9)
        ax.set_xlabel("Mean bias (predicted − observed)")
    save(fig, "fig07_auditoria_subgrupos")

    # ---------- fig08: explicabilidad ----------
    blk = table("09_shap_por_bloque")
    perm = table("09_permutacion_por_bloque")
    S = X = None
    if df is not None:
        try:
            from catboost import CatBoostRegressor, Pool
            from models import _prep, load_params
            mdir = out_dir(cfg, "models")
            sel = load_params(mdir / "seleccion.json")
            cat, num = sel["predictores_cat"], sel["predictores_num"]
            te = df[df.particion == "test"]
            if len(te) > cfg["shap"]["max_n"]:
                te = te.sample(cfg["shap"]["max_n"], random_state=cfg["split"]["seed"])
            X = _prep(te, cat, num)
            cbm = CatBoostRegressor()
            cbm.load_model(str(mdir / "catboost.cbm"))
            sv = cbm.get_feature_importance(Pool(X, cat_features=cat), type="ShapValues")[:, :-1]
            S = pd.DataFrame(sv, columns=X.columns, index=X.index)
        except Exception as e:  # sin modelo guardado: se dibujan solo los paneles de bloques
            print("AVISO: no se pudieron recalcular los SHAP individuales:", e)
    npan = 4 if S is not None else 2
    fig, ax = plt.subplots(1, npan, figsize=(13 if npan == 4 else 6.6, 2.9), gridspec_kw={"wspace": 0.75})
    ax[0].barh([BLOCKS.get(b, b) for b in blk.bloque], blk.shap_abs_medio, color="#3b6ea8")
    ax[0].invert_yaxis()
    ax[0].set_xlabel("Mean |SHAP| by block (CatBoost)")
    w = 0.38
    bl = blk.bloque.tolist()
    for i, (mod, c) in enumerate(zip(perm.modelo.unique(), ["#3b6ea8", "#d08c2a"])):
        t = perm[perm.modelo == mod].set_index("bloque").reindex(bl)
        ax[1].barh(np.arange(len(bl)) + i * w, t.dMAE, height=w, xerr=t.dMAE_de, color=c, label=m(mod))
    ax[1].set_yticks(np.arange(len(bl)) + w / 2, [BLOCKS.get(b, b) for b in bl])
    ax[1].invert_yaxis()
    ax[1].set_xlabel("Increase in MAE when permuted")
    ax[1].legend(frameon=False, fontsize=7)
    if S is not None:
        for a, (var, lab, nom) in zip(ax[2:], (("edad", "Age at graduation (years)", "age"),
                                               ("creditos", "Credits passed", "credits"))):
            if var in S:
                a.scatter(X[var], S[var], s=3, alpha=0.3, color="#3b6ea8")
                a.axhline(0, color="black", lw=0.6)
                a.set_xlabel(lab)
                a.set_ylabel(f"SHAP value for {nom}")
    save(fig, "fig08_explicabilidad")

    # ---------- fig09: validación temporal ----------
    tab = table("12_validacion_temporal")
    E = table("13_efecto_universidad_por_anio").set_index(table("13_efecto_universidad_por_anio").columns[0])
    years_e = [c for c in E.columns]
    test_year = max(int(c) for c in years_e)
    segs = tab.segmento.unique()
    fig, axes = plt.subplots(1, len(segs), figsize=(3.4 * len(segs) + 1.6, 3.2), sharey=len(segs) > 1)
    axes = np.atleast_1d(axes)
    for ax, s in zip(axes, segs):
        t = tab[tab.segmento == s].set_index("modelo").sort_values("MAE")
        ax.barh([m(x) for x in t.index], t.MAE, xerr=[t.MAE - t.MAE_li, t.MAE_ls - t.MAE], color="#3b6ea8",
                ecolor="black")
        ax.set_title(SEGMENTS.get(s, s), fontsize=9)
        ax.set_xlabel(f"MAE in {test_year}")
    axes[0].invert_yaxis()
    save(fig, "fig09_validacion_temporal")

    # ---------- fig10: estabilidad del efecto universidad y tendencia ----------
    a, b = years_e[-2], years_e[-1]
    d = E[[a, b]].dropna()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 3.0))
    a1.scatter(d[a], d[b], s=12, color="#3b6ea8")
    lim = [min(d.min()), max(d.max())]
    a1.plot(lim, lim, color="gray", lw=0.8, ls="--")
    a1.set_xlabel(f"University effect {a}")
    a1.set_ylabel(f"University effect {b}")
    if df is not None:
        years = sorted(df["anio"].unique())
        pres = df.groupby("universidad")["anio"].nunique()
        panel = set(pres[pres == len(years)].index)
        for lab, dd, c in (("Balanced panel", df[df.universidad.isin(panel)], "#3b6ea8"), ("All", df, "#9a9a9a")):
            mm = dd.groupby("anio")["nota"].mean()
            a2.plot(mm.index, mm.values, marker="o", color=c, label=lab)
        a2.set_xticks(years)
        a2.set_ylabel(f"Observed mean {TERM}")
        a2.legend(frameon=False, fontsize=8)
    else:
        a2.axis("off")
    save(fig, "fig10_estabilidad_tendencia")
    print("Listo. Figuras en inglés en", FIG)


if __name__ == "__main__":
    main()
