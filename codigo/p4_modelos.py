"""Parte 4. Análisis estadístico del experimento (2.160 corridas).

Corrige la seudorreplicación: la unidad independiente es la instancia (90), no el
bloque instancia x radio (270). Por eso el bootstrap remuestrea instancias, las pruebas
globales usan promedios por instancia y las regresiones usan errores robustos por instancia.
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd())
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor

from comun import BASE, SEMILLA
from estilo import ANCHO, GRIS_CLARO, AGUAMARINA, AMARILLO, AZUL, GRIS, NARANJA, TEXTO, guardar, num, panel, plt

R, F = BASE + "resultados/", BASE + "resultados/fig/"
out = []
df = pd.read_csv(R + "corridas_ampliado.csv")
df["sel"] = df.seleccion.str[:2]
df["rut"] = df.ruteo.str[:2]
df["metodo"] = df.sel + "+" + df.rut
df["logL"] = np.log(df.longitud_km)
df["bloque"] = df.instancia.astype(str) + "_" + df.radio_km.astype(str)
df["tiempo_s"] = df.tiempo_seleccion_s + df.tiempo_ruteo_s
rng = np.random.default_rng(SEMILLA)
COL_SEL = {"S1": AZUL, "S2": NARANJA, "S3": AGUAMARINA, "S4": AMARILLO}
METODOS = [f"{s}+{r}" for r in ["R2", "R1"] for s in ["S1", "S2", "S3", "S4"]]


def sec(t):
    out.append("\n" + "=" * 78 + "\n" + t + "\n" + "=" * 78)


def boot_instancias(tabla, estad, B=5000):
    """Bootstrap por conglomerados: remuestrea instancias completas (con sus 3 radios)."""
    ids = tabla.index.get_level_values("instancia").unique().to_numpy()
    grupos = {i: tabla.xs(i, level="instancia") for i in ids}
    res = []
    for _ in range(B):
        mues = rng.choice(ids, len(ids))
        res.append(estad(pd.concat([grupos[i] for i in mues])))
    return np.array(res)


# ------------------------------------------------------------------ 4.1 Descriptivo
sec("4.1 Descriptivo")
out.append(df.groupby(["n_localidades", "radio_km"]).agg(
    L_media=("longitud_km", "mean"), L_de=("longitud_km", "std"), paradas=("n_paradas", "mean"))
    .round(1).to_string())
w = df.assign(gana=df.brecha_pct < 1e-9).groupby("metodo").agg(
    media=("brecha_pct", "mean"), mediana=("brecha_pct", "median"),
    p90=("brecha_pct", lambda s: s.quantile(0.9)), pct_mejor=("gana", "mean"),
    tiempo_mediano_s=("tiempo_s", "median"))
w["pct_mejor"] *= 100
out.append(w.round(3).sort_values("media").to_string())
out.append("\nParadas medias por selección y radio:\n"
           + df[df.rut == "R1"].pivot_table(index="radio_km", columns="sel", values="n_paradas").round(2).to_string())

# ------------------------------------------------------------------ 4.2 ANOVA
sec("4.2 ANOVA factorial en bloques (log L). SC secuenciales; gl = aumento del rango de la matriz de diseño")
terminos = ["C(bloque)", "C(sel)", "C(rut)", "C(sel):C(rut)", "C(sel):C(radio_km)", "C(rut):C(radio_km)",
            "C(sel):C(n_localidades)", "C(rut):C(n_localidades)"]
y = df.logL.to_numpy()
filas, rss_prev, rank_prev = [], None, None
for k in range(len(terminos) + 1):
    f = "1" + "".join(" + " + t for t in terminos[:k])
    X = np.asarray(patsy.dmatrix(f, df))
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    rss = float(((y - X @ beta) ** 2).sum())
    rk = np.linalg.matrix_rank(X)
    if k > 0:
        filas.append(dict(fuente=terminos[k - 1], gl=rk - rank_prev, SC=rss_prev - rss))
    rss_prev, rank_prev = rss, rk
gl_res = len(y) - rank_prev
mse = rss_prev / gl_res
an = pd.DataFrame(filas)
an["CM"] = an.SC / an.gl
an["F"] = an.CM / mse
an["p"] = stats.f.sf(an.F, an.gl, gl_res)
an["eta2_parcial"] = an.SC / (an.SC + rss_prev)
an.loc[len(an)] = dict(fuente="Residual", gl=gl_res, SC=rss_prev, CM=mse, F=np.nan, p=np.nan, eta2_parcial=np.nan)
out.append(an.to_string(index=False, float_format=lambda v: f"{v:.5g}"))
out.append(f"Suma de gl = {int(an.gl.sum())} (total = n - 1 = {len(y) - 1})")
an.to_csv(R + "anova.csv", index=False)
m = smf.ols("logL ~ " + " + ".join(terminos), data=df).fit()
res = m.resid
sw = stats.shapiro(res)
out.append(f"Residuos: asimetría = {stats.skew(res):.2f}; curtosis = {stats.kurtosis(res):.2f}; "
           f"Shapiro-Wilk (n = 2160) W = {sw.statistic:.3f}, p = {sw.pvalue:.2g}")
for g in ["metodo", "radio_km", "n_localidades"]:
    bf = stats.levene(*[res[df[g] == v] for v in df[g].unique()], center="median")
    sd = res.groupby(df[g]).std()
    out.append(f"Brown-Forsythe por {g}: W = {bf.statistic:.2f}, p = {bf.pvalue:.2g}; "
               f"DE residual min/max = {sd.min():.4f}/{sd.max():.4f} (razón {sd.max() / sd.min():.2f})")

# ------------------------------------------------------------------ 4.3 Modelo mixto
sec("4.3 Modelo lineal mixto (REML): intercepto aleatorio por instancia + componente instancia x radio")
mm = smf.mixedlm("logL ~ C(sel)*C(rut) + C(radio_km) + C(n_localidades) + C(sel):C(radio_km) + C(rut):C(radio_km)",
                 df, groups=df.instancia, re_formula="1", vc_formula={"radio": "0 + C(radio_km)"}).fit(reml=True)
out.append(str(mm.summary()))
vi, vr, ve = float(mm.cov_re.iloc[0, 0]), float(mm.vcomp[0]), mm.scale
tot = vi + vr + ve
out.append(f"Varianzas: instancia = {vi:.5f} ({vi / tot:.1%}); instancia x radio = {vr:.5f} ({vr / tot:.1%}); "
           f"residual = {ve:.5f} ({ve / tot:.1%})")
ci = mm.conf_int()
fe = pd.DataFrame({"coef": mm.fe_params, "li": ci.loc[mm.fe_params.index, 0], "ls": ci.loc[mm.fe_params.index, 1],
                   "p": mm.pvalues[mm.fe_params.index]})
fe["efecto_pct"] = 100 * (np.exp(fe.coef) - 1)
fe.round(4).to_csv(R + "modelo_mixto_efectos.csv")
blup = np.array([v.iloc[0] for v in mm.random_effects.values()])
out.append(f"BLUP por instancia: n = {len(blup)}, Shapiro-Wilk p = {stats.shapiro(blup).pvalue:.3f}; "
           f"residuos del mixto: Shapiro-Wilk p = {stats.shapiro(mm.resid).pvalue:.2g}")
efecto_r2 = {r: 100 * (np.exp(mm.fe_params["C(rut)[T.R2]"] + (mm.fe_params.get(f"C(rut)[T.R2]:C(radio_km)[T.{r}]", 0)
                                                                    if r != 5 else 0)) - 1) for r in [5, 10, 15]}
out.append("Efecto de R2 frente a R1 (selección S1) por radio: "
           + "; ".join(f"r = {r}: {v:.2f} %" for r, v in efecto_r2.items()))

fig, ax = plt.subplots(2, 2, figsize=(ANCHO, 5.6))
sm.qqplot(res, line="45", fit=True, ax=ax[0, 0], markersize=2, alpha=0.5, color=AZUL)
ax[0, 1].scatter(m.fittedvalues, res, s=3, alpha=0.4, color=AZUL)
ax[0, 1].axhline(0, color=TEXTO, lw=0.8)
ax[0, 1].set_xlabel("Valor ajustado (log km)")
ax[0, 1].set_ylabel("Residuo")
sm.qqplot(mm.resid, line="45", fit=True, ax=ax[1, 0], markersize=2, alpha=0.5, color=AGUAMARINA)
sm.qqplot(blup, line="45", fit=True, ax=ax[1, 1], markersize=4, color=NARANJA)
for a in [ax[0, 0], ax[1, 0], ax[1, 1]]:
    a.set_xlabel("Cuantiles teóricos (normal)")
    a.set_ylabel("Cuantiles muestrales")
    for ln in a.get_lines()[1:]:
        ln.set_color(TEXTO)
        ln.set_linewidth(0.9)
for a, l, t_ in zip(ax.ravel(), "abcd", ["ANOVA: Q-Q de residuos", "ANOVA: residuos y ajustados",
                                        "Mixto: Q-Q de residuos", "Mixto: Q-Q de efectos de instancia"]):
    panel(a, l, t_)
plt.tight_layout()
guardar(fig, F + "supuestos_anova")

# ------------------------------------------------------------------ 4.4 No paramétricas
sec("4.4 Friedman por escenario (30 instancias distintas en cada uno) y Wilcoxon sobre promedios por instancia")
piv = df.pivot_table(index=["instancia", "radio_km"], columns="metodo", values="longitud_km")[METODOS]
meta = df.groupby(["instancia", "radio_km"]).n_localidades.first().reindex(piv.index)
filas = []
for (r, n), g in piv.groupby([piv.index.get_level_values(1), meta.values]):
    fr = stats.friedmanchisquare(*[g[c] for c in g.columns])
    rk = g.rank(axis=1).mean().sort_values()
    filas.append(dict(radio=r, n=n, chi2=round(fr.statistic, 1), p=fr.pvalue, mejor=rk.index[0],
                      rango_mejor=round(rk.iloc[0], 2), segundo=rk.index[1], rango_segundo=round(rk.iloc[1], 2)))
fri = pd.DataFrame(filas)
out.append(fri.to_string(index=False))
fri.to_csv(R + "friedman.csv", index=False)
pinst = piv.groupby(level="instancia").mean()  # n = 90 instancias independientes
pares = [("S1+R1", "S1+R2"), ("S3+R1", "S3+R2"), ("S3+R2", "S1+R2"), ("S3+R2", "S4+R2"),
         ("S1+R2", "S4+R2"), ("S3+R2", "S2+R2")]
pv = [stats.wilcoxon(pinst[a], pinst[b], zero_method="zsplit").pvalue for a, b in pares]
adj = multipletests(pv, method="holm")[1]
wil = pd.DataFrame([dict(comparacion=f"{a} - {b}", dif_media_km=(pinst[a] - pinst[b]).mean(),
                         dif_mediana_km=(pinst[a] - pinst[b]).median(),
                         pct_a_menor=100 * (pinst[a] < pinst[b]).mean(), p_holm=p)
                    for (a, b), p in zip(pares, adj)])
out.append("\nWilcoxon pareado (n = 90 instancias; longitud promedio sobre los 3 radios), Holm:\n"
           + wil.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
wil.to_csv(R + "wilcoxon.csv", index=False)

# ------------------------------------------------------------------ 4.5 Bootstrap por instancia
sec("4.5 Bootstrap por conglomerados (5.000 remuestreos de las 90 instancias)")
G = df.pivot_table(index=["instancia", "radio_km"], columns="metodo", values="brecha_pct")[METODOS]
bt = boot_instancias(G, lambda x: x.mean().to_numpy())
ic = pd.DataFrame({"media": G.mean(), "li": np.percentile(bt, 2.5, 0), "ls": np.percentile(bt, 97.5, 0)},
                  index=G.columns).sort_values("media")
out.append("Brecha media (%) con IC 95 %:\n" + ic.round(3).to_string())
ic.to_csv(R + "bootstrap_brecha.csv")
# Ahorro de R2 frente a R1 en km, por radio (promedio sobre selecciones)
ah = []
for r in [5, 10, 15]:
    sub = piv.xs(r, level="radio_km", drop_level=False)
    dif = pd.DataFrame({"d": sum(sub[f"{s}+R1"] - sub[f"{s}+R2"] for s in ["S1", "S2", "S3", "S4"]) / 4,
                        "L": sub[[f"{s}+R1" for s in ["S1", "S2", "S3", "S4"]]].mean(axis=1)})
    b_ = boot_instancias(dif, lambda x: [x.d.mean(), 100 * x.d.mean() / x.L.mean()], B=3000)
    ah.append(dict(radio=r, ahorro_km=dif.d.mean(), li_km=np.percentile(b_[:, 0], 2.5),
                   ls_km=np.percentile(b_[:, 0], 97.5), ahorro_pct=100 * dif.d.mean() / dif.L.mean(),
                   li_pct=np.percentile(b_[:, 1], 2.5), ls_pct=np.percentile(b_[:, 1], 97.5)))
ah = pd.DataFrame(ah)
out.append("Ahorro de R2 frente a R1 (km y %), IC 95 % bootstrap por instancia:\n" + ah.round(2).to_string(index=False))
ah.to_csv(R + "ahorro_ruteo.csv", index=False)
tiempo = df.groupby("metodo").tiempo_s.agg(["median", "mean", "max"])
out.append("Tiempo de cómputo (s) por método:\n" + tiempo.round(4).to_string())

# ------------------------------------------------------------------ 4.6 Perfiles
sec("4.6 Perfiles de desempeño (descriptivos)")
ratio = piv.div(piv.min(1), axis=0)
taus = np.linspace(1, 1.15, 301)
prof = pd.DataFrame({c: [(ratio[c] <= t + 1e-12).mean() for t in taus] for c in ratio.columns}, index=taus)
for t_ in [1.0, 1.02, 1.05, 1.10]:
    i = np.argmin(abs(taus - t_))
    out.append(f"rho({t_:.2f}) = " + ", ".join(f"{c}: {prof[c].iloc[i]:.2f}" for c in METODOS))

# ------------------------------------------------------------------ 4.7 H4
sec("4.7 H4: ¿el mínimo de paradas (S4) da la ruta más corta? Comparación con S3, ruteo R2")
b = df[df.rut == "R2"].pivot_table(index=["instancia", "radio_km"], columns="sel", values=["n_paradas", "longitud_km"])
dk = b["n_paradas"]["S3"] - b["n_paradas"]["S4"]
dl = b["longitud_km"]["S3"] - b["longitud_km"]["S4"]
h4 = pd.DataFrame({"dk": dk, "dl": dl, "dlp": 100 * dl / b["longitud_km"]["S4"]})
bh = boot_instancias(h4, lambda x: [(x.dl < 0).mean(), (x.dl > 0).mean(), x.dl.mean()], B=3000)
out.append(f"S3 usa {dk.mean():.2f} paradas más que S4 en promedio (más paradas en {100 * (dk > 0).mean():.1f} % de los bloques).")
out.append(f"S3 más corta que S4: {100 * (dl < 0).mean():.1f} % [IC {100 * np.percentile(bh[:, 0], 2.5):.1f}; "
           f"{100 * np.percentile(bh[:, 0], 97.5):.1f}]; S4 más corta: {100 * (dl > 0).mean():.1f} % "
           f"[{100 * np.percentile(bh[:, 1], 2.5):.1f}; {100 * np.percentile(bh[:, 1], 97.5):.1f}]; "
           f"empate: {100 * (dl == 0).mean():.1f} %. Diferencia media S3 - S4 = {dl.mean():.2f} km "
           f"[{np.percentile(bh[:, 2], 2.5):.2f}; {np.percentile(bh[:, 2], 97.5):.2f}]")
# Equivalencia (TOST): ¿la diferencia relativa S3 - S4 cabe en +/- 1 %? Unidad: instancia (n = 90).
MARGEN = 1.0
di = h4.dlp.groupby(level="instancia").mean()
t1 = stats.ttest_1samp(di, -MARGEN, alternative="greater")
t2 = stats.ttest_1samp(di, MARGEN, alternative="less")
ic90 = stats.t.interval(0.90, len(di) - 1, di.mean(), stats.sem(di))
out.append(f"TOST (n = {len(di)} instancias, margen ±{MARGEN} %): diferencia media S3 - S4 = {di.mean():.3f} %, "
           f"IC 90 % [{ic90[0]:.3f}; {ic90[1]:.3f}]; p inferior = {t1.pvalue:.2g}, p superior = {t2.pvalue:.2g}, "
           f"p TOST = {max(t1.pvalue, t2.pvalue):.2g}")
pd.DataFrame([dict(n=len(di), margen_pct=MARGEN, dif_media_pct=di.mean(), ic90_li=ic90[0], ic90_ls=ic90[1],
                   p_inferior=t1.pvalue, p_superior=t2.pvalue, p_tost=max(t1.pvalue, t2.pvalue))]).to_csv(
    R + "tost_h4.csv", index=False)
rs = stats.spearmanr(dk, dl)
out.append(f"Spearman(diferencia de paradas, diferencia de longitud) = {rs.statistic:.2f}")
lg = pd.DataFrame({"gana_S4": (b["longitud_km"]["S4"] < b["longitud_km"][["S1", "S2", "S3"]].min(1)).astype(int).values,
                   "radio": b.index.get_level_values(1), "instancia": b.index.get_level_values(0)})
lg = lg.merge(df.groupby("instancia")[["n_localidades", "clark_evans"]].first().reset_index(), on="instancia")
lr = smf.logit("gana_S4 ~ radio + n_localidades + clark_evans", data=lg).fit(
    disp=0, cov_type="cluster", cov_kwds={"groups": lg.instancia})
out.append(f"Logística P(S4 estrictamente mejor que S1, S2 y S3), errores robustos por instancia "
           f"(tasa = {lg.gana_S4.mean():.3f}):\n" + lr.summary2().tables[1].round(4).to_string())
out.append("Razones de odds: " + "; ".join(f"{k}: {np.exp(v):.3f}" for k, v in lr.params.items() if k != "Intercept"))
if os.path.exists(R + "desempate_s4.csv"):
    de = pd.read_csv(R + "desempate_s4.csv")
    out.append(f"\nSensibilidad al desempate (ruteo R2; hasta 30 cubrimientos mínimos por bloque, elegidos al azar "
               f"entre los enumerados; media {de.n_alternativas.mean():.1f} alternativas; enumeración completa en "
               f"{100 * de.enumeracion_completa.mean():.1f} % de los bloques; media de mínimos enumerados "
               f"{de.n_enumerados.mean():.1f}): rango de longitudes entre mínimos = "
               f"{(100 * (de.L_alt_max - de.L_alt_min) / de.L_alt_min).median():.1f} % (mediana); "
               f"S3 más corta que la mediana de los mínimos en {100 * de.S3_mejor_que_mediana.mean():.1f} % "
               f"y que todos ellos en {100 * de.S3_mejor_que_todas.mean():.1f} % de los bloques; "
               f"S4 con desempate más corta que la mediana de los mínimos en "
               f"{100 * (de.L_S4_desempate < de.L_alt_mediana).mean():.1f} %.")
    out.append(de.groupby("radio_km")[["n_alternativas", "S3_mejor_que_mediana", "S3_mejor_que_todas"]].mean().round(3).to_string())

# ------------------------------------------------------------------ 4.8 Ley de escala
sec("4.8 Escala de la longitud: log L = log beta + gamma log(k A); mejor ruta de cada bloque; EE robustos por instancia")
bb = df.loc[df.groupby(["instancia", "radio_km"]).longitud_km.idxmin()].copy()
bb["logkA"] = np.log(bb.n_paradas * bb.area_km2)
ms = smf.ols("np.log(longitud_km) ~ logkA", data=bb).fit(cov_type="cluster", cov_kwds={"groups": bb.instancia})
ci_ = ms.conf_int().loc["logkA"]
out.append(f"gamma = {ms.params.logkA:.3f} IC95% [{ci_[0]:.3f}; {ci_[1]:.3f}]; beta = {np.exp(ms.params.Intercept):.3f}; "
           f"R2 = {ms.rsquared:.3f}; H0: gamma = 0,5 -> z = {(ms.params.logkA - 0.5) / ms.bse.logkA:.1f}")
ms2 = smf.ols("np.log(longitud_km) ~ np.log(n_paradas) + np.log(area_km2) + clark_evans + np.log(dist_media_deposito_km)",
              data=bb).fit(cov_type="cluster", cov_kwds={"groups": bb.instancia})
out.append(ms2.summary2().tables[1].round(4).to_string() + f"\nR2 = {ms2.rsquared:.3f}")

# ------------------------------------------------------------------ 4.9 Poisson
sec("4.9 GLM Poisson para el número mínimo de paradas (S4); EE robustos por instancia")
s4 = df[(df.sel == "S4") & (df.rut == "R1")].copy()
gp = smf.glm("n_paradas ~ np.log(radio_km) + np.log(n_localidades) + np.log(area_km2) + clark_evans", data=s4,
             family=sm.families.Poisson()).fit(cov_type="cluster", cov_kwds={"groups": s4.instancia})
out.append(gp.summary2().tables[1].round(4).to_string())
out.append(f"Desvianza/gl = {gp.deviance / gp.df_resid:.3f}")
Xv = patsy.dmatrix("np.log(radio_km) + np.log(n_localidades) + np.log(area_km2) + clark_evans", s4, return_type="dataframe")
out.append("VIF: " + "; ".join(f"{c}: {variance_inflation_factor(Xv.values, i):.2f}" for i, c in enumerate(Xv.columns) if c != "Intercept"))

# ------------------------------------------------------------------ Figuras de resultados
# Figura: brecha (forest), ahorro de R2 y tiempo (dos filas para que la letra sea legible)
fig = plt.figure(figsize=(ANCHO, 5.6))
gs = fig.add_gridspec(2, 2, width_ratios=[1.3, 1], hspace=0.5, wspace=0.42)
ax = [fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])]
orden = ic.index[::-1]
for yy, mtd in enumerate(orden):
    s, r_ = mtd.split("+")
    ax[0].plot([ic.loc[mtd, "li"], ic.loc[mtd, "ls"]], [yy, yy], color=COL_SEL[s], lw=1.8)
    ax[0].plot(ic.loc[mtd, "media"], yy, "o" if r_ == "R2" else "s", color=COL_SEL[s], ms=6.5,
               mfc=COL_SEL[s] if r_ == "R2" else "white", mew=1.6)
    ax[0].text(ic.loc[mtd, "ls"] + 0.1, yy, num(ic.loc[mtd, "media"], 2), va="center", fontsize=7.5)
ax[0].set_yticks(range(len(orden)), orden)
ax[0].set_xlabel("Brecha frente al mejor del bloque (%)")
ax[0].set_xlim(0, ic.ls.max() + 0.9)
ax[0].grid(axis="y", visible=False)
ax[0].legend(handles=[plt.Line2D([], [], ls="", marker="o", color=GRIS, label="R2 (OR-Tools)"),
                      plt.Line2D([], [], ls="", marker="s", mfc="white", mec=GRIS, mew=1.6, label="R1 (2-opt)")]
             + [plt.Line2D([], [], color=c, lw=2, label=k) for k, c in COL_SEL.items()],
             loc="upper right", fontsize=7.5, ncol=1)
panel(ax[0], "a", "Brecha media e IC 95 %")
ax[1].bar(ah.radio.astype(str), ah.ahorro_km, color=AZUL, width=0.55)
ax[1].errorbar(range(3), ah.ahorro_km, yerr=[ah.ahorro_km - ah.li_km, ah.ls_km - ah.ahorro_km], fmt="none",
               ecolor=TEXTO, capsize=3, lw=0.9)
for x, (k_, p_, hi_) in enumerate(zip(ah.ahorro_km, ah.ahorro_pct, ah.ls_km)):
    ax[1].text(x, hi_ + 0.8, f"{num(k_, 1)} km ({num(p_, 1)} %)", ha="center", fontsize=7.5)
ax[1].set_ylim(0, ah.ls_km.max() * 1.3)
ax[1].set_xlabel("Radio r (km)")
ax[1].set_ylabel("km ahorrados por ruta")
ax[1].grid(axis="x", visible=False)
panel(ax[1], "b", "Ahorro de R2 frente a R1")
tm = df.groupby("metodo").tiempo_s.median().reindex(METODOS)
for yy, mtd in enumerate(tm.index[::-1]):  # puntos, no barras: el eje es logarítmico
    ax[2].plot([tm.min() / 3, tm[mtd]], [yy, yy], color=GRIS_CLARO, lw=1, zorder=1)
    ax[2].plot(tm[mtd], yy, "o" if mtd.endswith("R2") else "s", color=COL_SEL[mtd[:2]], ms=5.5,
               mfc=COL_SEL[mtd[:2]] if mtd.endswith("R2") else "white", mew=1.4, zorder=2)
ax[2].set_yticks(range(len(tm)), tm.index[::-1], fontsize=7.5)
ax[2].set_xscale("log")
ax[2].set_xlim(tm.min() / 3, tm.max() * 3)
ax[2].set_xlabel("Tiempo mediano por corrida (s, log)")
ax[2].grid(axis="y", visible=False)
panel(ax[2], "c", "Esfuerzo computacional")
guardar(fig, F + "resultados_metodos")

# Figura: perfiles de desempeño
fig, ax = plt.subplots(figsize=(ANCHO, 3.5))
for c in METODOS:
    s, r_ = c.split("+")
    ax.step(taus, prof[c], where="post", color=COL_SEL[s], ls="-" if r_ == "R2" else "--", lw=2 if r_ == "R2" else 1.4,
            label=f"{c}")
ax.axvline(1.05, color=GRIS, lw=0.8, ls=":")
ax.text(1.051, 0.05, "5 % del mejor", fontsize=7.5, color="#555555")
ax.set_xlabel(r"$\theta$ (longitud / mejor longitud del bloque)")
ax.set_ylabel(r"$\rho_m(\theta)$: proporción de bloques")
ax.set_xlim(1, 1.15)
ax.legend(ncol=2, fontsize=7.5, loc="lower right", title="Continua: R2; discontinua: R1", title_fontsize=7.5)
guardar(fig, F + "perfiles_desempeno")

# Figura: H4
fig, ax = plt.subplots(1, 2, figsize=(ANCHO, 2.9))
jit = rng.uniform(-0.15, 0.15, len(h4))
ax[0].scatter(h4.dk + jit, h4.dlp, s=12, alpha=0.6, color=AZUL, edgecolor="white", linewidth=0.3)
ax[0].axhline(0, color=TEXTO, lw=0.8)
ax[0].set_xlabel("Paradas de S3 menos paradas de S4")
ax[0].set_ylabel("Longitud de S3 frente a S4 (%)")
ax[0].set_xticks(range(int(h4.dk.max()) + 1))
ax[0].text(0.98, 0.03, f"S3 más corta: {num(100 * (dl < 0).mean(), 0)} %\nS4 más corta: {num(100 * (dl > 0).mean(), 0)} %\n"
           f"Spearman = {num(rs.statistic, 2)}", transform=ax[0].transAxes, ha="right", va="bottom", fontsize=7.5,
           bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
ax[0].set_xlabel("Paradas de S3 menos las de S4")
ax[0].set_ylabel("S3 frente a S4 (%)")
panel(ax[0], "a", "S3 frente a S4 (ruteo R2)")
if os.path.exists(R + "desempate_s4.csv"):
    de = pd.read_csv(R + "desempate_s4.csv")
    pos = 100 * (de.L_S3 - de.L_alt_mediana) / de.L_alt_mediana
    ax[1].hist(pos, bins=30, color=AGUAMARINA, edgecolor="white", linewidth=0.4)
    ax[1].axvline(0, color=TEXTO, lw=0.8)
    ax[1].set_xlabel("S3 frente a la mediana de los mínimos (%)")
    ax[1].set_ylabel("Bloques")
    ax[1].text(0.02, 0.97, f"S3 más corta en\n{num(100 * de.S3_mejor_que_mediana.mean(), 0)} % de los bloques",
               transform=ax[1].transAxes, va="top", fontsize=7.5)
    panel(ax[1], "b", "S3 frente a mínimos alternativos (R2)")
plt.tight_layout()
guardar(fig, F + "h4_paradas")

# Figura: ley de escala
fig, ax = plt.subplots(figsize=(ANCHO * 0.8, 3.6))
for r, c in zip([5, 10, 15], [AZUL, NARANJA, AGUAMARINA]):
    s = bb[bb.radio_km == r]
    ax.scatter(s.n_paradas * s.area_km2, s.longitud_km, s=14, color=c, alpha=0.75, edgecolor="white", linewidth=0.3,
               label=f"r = {r} km")
xx = np.linspace((bb.n_paradas * bb.area_km2).min(), (bb.n_paradas * bb.area_km2).max(), 100)
ax.plot(xx, np.exp(ms.params.Intercept) * xx ** ms.params.logkA, color=TEXTO, lw=1.5,
        label=r"Ajuste: $\ell \propto (kA)^{%s}$" % f"{ms.params.logkA:.3f}".replace(".", "{,}"))
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel(r"$k \cdot A$ (paradas $\times$ km$^2$, escala log)")
ax.set_ylabel("Mejor longitud del bloque (km, escala log)")
from matplotlib.ticker import FixedLocator, NullLocator
xt = [4e3, 1e4, 2e4, 5e4, 1e5]
yt = [200, 300, 400, 500, 600, 700]
ax.xaxis.set_major_locator(FixedLocator(xt))
ax.xaxis.set_minor_locator(NullLocator())
ax.set_xticklabels([num(v, 0) for v in xt])
ax.yaxis.set_major_locator(FixedLocator(yt))
ax.yaxis.set_minor_locator(NullLocator())
ax.set_yticklabels([str(v) for v in yt])
ax.legend(fontsize=8)
guardar(fig, F + "ley_escala")

open(R + "p4_modelos.txt", "w").write("\n".join(out))
print("\n".join(out))
