"""Parte 1. Análisis exploratorio y espacial de la base.

DIVIPOLA (201 centros poblados de Caldas) + REPS (sedes de salud por municipio).
Responde P1: ¿los centros poblados se distribuyen según aleatoriedad espacial completa?
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd())
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy import stats
from scipy.spatial import ConvexHull, Delaunay, cKDTree
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

from comun import BASE, SEMILLA, cargar, haversine_matrix, proyectar_km
from estilo import (ANCHO, AGUAMARINA, AZUL, GRIS, NARANJA, TEXTO, barra_escala, dibujar_municipios,
                    ejes_mapa, guardar, num, panel, plt)

R, F = BASE + "resultados/", BASE + "resultados/fig/"
os.makedirs(F, exist_ok=True)
out = []
d, reps = cargar()
D = haversine_matrix(d.latitud, d.longitud)
n = len(d)
P = proyectar_km(d.latitud.values, d.longitud.values)
iman = int(d.index[d.codigo_centro_poblado == 17001000][0])
rng = np.random.default_rng(SEMILLA)

# ---------------------------------------------------------------- 1.1 Composición
es_cm = d.tipo_centro_poblado == "CM"
out.append(f"n = {n}; cabeceras (CM) = {es_cm.sum()}; centros poblados (CP) = {(~es_cm).sum()}; "
           f"municipios = {d.codigo_municipio.nunique()}")
pm = (d.groupby(["codigo_municipio", "nombre_municipio"]).size()
      .rename("n_localidades").reset_index())
out.append("Localidades por municipio: "
           + pm.n_localidades.describe().round(2).to_string().replace("\n", "; "))

# ---------------------------------------------------------------- 1.2 Distancias
iu = np.triu_indices(n, 1)
dd = D[iu]
out.append("Distancias entre pares (km): "
           + pd.Series(dd).describe().round(2).to_string().replace("\n", "; "))
d["dist_manizales_km"] = D[iman]
out.append("Distancia a Manizales (km): "
           + pd.Series(np.delete(D[iman], iman)).describe().round(2).to_string().replace("\n", "; "))
nn = (D + np.eye(n) * 1e9).min(axis=1)
d["dist_vecino_km"] = nn
out.append("Distancia al vecino más cercano (km): "
           + pd.Series(nn).describe(percentiles=[0.25, 0.5, 0.75, 0.9]).round(3)
           .to_string().replace("\n", "; "))
sw = stats.shapiro(np.log(nn))
out.append(f"Asimetría = {stats.skew(nn):.2f}; curtosis = {stats.kurtosis(nn):.2f}; "
           f"Shapiro-Wilk log(vecino): W = {sw.statistic:.3f}, p = {sw.pvalue:.3g}")
mw = stats.mannwhitneyu(nn[es_cm], nn[~es_cm])
out.append(f"Mediana vecino CM = {np.median(nn[es_cm]):.2f}; CP = {np.median(nn[~es_cm]):.2f}; "
           f"Mann-Whitney U = {mw.statistic:.0f}, p = {mw.pvalue:.3g}")

# ---------------------------------------------------------------- 1.3 Patrón espacial
hull = ConvexHull(P)
A = hull.volume
perim = hull.area
lam = n / A
tri = Delaunay(P[hull.vertices])
V = P[hull.vertices]
aristas = list(zip(V, np.roll(V, -1, axis=0)))


def dist_borde(X):
    """Distancia de cada punto al borde de la ventana (envolvente convexa)."""
    best = np.full(len(X), np.inf)
    for a, b in aristas:
        ab = b - a
        t = np.clip(((X - a) @ ab) / (ab @ ab), 0, 1)
        best = np.minimum(best, np.linalg.norm(X - (a + t[:, None] * ab), axis=1))
    return best


def csr(m):
    """m puntos uniformes (aleatoriedad espacial completa) dentro de la ventana."""
    lo, hi = P.min(0), P.max(0)
    pts = np.empty((0, 2))
    while len(pts) < m:
        c = rng.uniform(lo, hi, (m * 3, 2))
        pts = np.vstack([pts, c[tri.find_simplex(c) >= 0]])
    return pts[:m]


def clark_evans(X):
    nnX = cKDTree(X).query(X, k=2)[0][:, 1]
    return nnX.mean() / (0.5 / np.sqrt(len(X) / A))


ts = np.arange(1, 26)


def L_borde(X):
    """L(t) de Ripley con corrección de borde por muestra reducida (border method)."""
    tr = cKDTree(X)
    b = dist_borde(X)
    lam_ = len(X) / A
    L = []
    for t in ts:
        ok = b >= t
        cuentas = np.array([len(v) - 1 for v in tr.query_ball_point(X[ok], t)])
        L.append(np.sqrt(cuentas.mean() / lam_ / np.pi))
    return np.array(L)


# Clark-Evans: prueba clásica (sin corrección) y prueba Monte Carlo en la misma ventana
ce_obs = clark_evans(P)
se = 0.26136 / np.sqrt(n * lam)
z = (nn.mean() - 0.5 / np.sqrt(lam)) / se
ce_sim = np.array([clark_evans(csr(n)) for _ in range(999)])
p_ce = (1 + (ce_sim <= ce_obs).sum()) / (999 + 1)
out.append(f"Ventana: envolvente convexa, área = {A:.0f} km2, perímetro = {perim:.0f} km; densidad = {lam:.4f}/km2")
out.append(f"Clark-Evans R = {ce_obs:.3f}; z clásico = {z:.2f}, p = {2 * stats.norm.sf(abs(z)):.2g}; "
           f"Monte Carlo (999 CSR en la ventana): media R simulado = {ce_sim.mean():.3f}, "
           f"p unilateral = {p_ce:.3f}")

# Ripley L con corrección de borde + prueba global MAD (199 simulaciones)
Lobs = L_borde(P)
sims = np.array([L_borde(csr(n)) for _ in range(199)])
dev_obs = np.max(np.abs(Lobs - ts))
dev_sim = np.max(np.abs(sims - ts), axis=1)
p_mad = (1 + (dev_sim >= dev_obs).sum()) / (199 + 1)
banda = np.quantile(dev_sim, 0.95)
lo_p, hi_p = np.percentile(sims, 2.5, 0), np.percentile(sims, 97.5, 0)
out.append(f"Ripley L(t) - t (borde corregido, t = 1..25 km): máximo = {(Lobs - ts).max():.2f} km "
           f"en t = {ts[(Lobs - ts).argmax()]} km; prueba global MAD: T = {dev_obs:.2f}, "
           f"p = {p_mad:.3f}; banda global 95 % = ±{banda:.2f} km; "
           f"fuera de la envolvente puntual en {int(((Lobs > hi_p) | (Lobs < lo_p)).sum())} de {len(ts)} t")

# ---------------------------------------------------------------- 1.4 Ward
sil = {}
for k in range(2, 9):
    lab = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(P)
    sil[k] = silhouette_score(P, lab)
    out.append(f"Ward k={k}: silueta = {sil[k]:.3f}; tamaños = {sorted(np.bincount(lab).tolist(), reverse=True)}")
# k = 2 tiene la silueta máxima (0,59) y solo separa el oriente; k = 3 (0,57) es casi igual
# y además divide el occidente en norte y sur, por eso se usa para describir el territorio.
K = 3
lab = AgglomerativeClustering(n_clusters=K, linkage="ward").fit_predict(P)
# reetiquetar de norte a sur para que los colores sean estables
orden = np.argsort([-P[lab == g, 1].mean() for g in range(K)])
d["region"] = np.argsort(orden)[lab]
reg = d.groupby("region").agg(n=("codigo_centro_poblado", "size"),
                              municipios=("nombre_municipio", lambda s: ", ".join(sorted(s.unique()))))
out.append(f"Regiones (Ward, k = {K}):\n" + reg.to_string())

# ---------------------------------------------------------------- 1.5 REPS
m = pm.merge(reps, on="codigo_municipio", how="left")
m["loc_por_sede_ese"] = m.n_localidades / m.sedes_ese
for c in ["sedes_ips", "sedes_ese"]:
    rho = stats.spearmanr(m.n_localidades, m[c])
    out.append(f"Spearman localidades vs {c}: rho = {rho.statistic:.2f}, p = {rho.pvalue:.3g} (n = {len(m)})")
out.append("Localidades por sede ESE (mayores): " + ", ".join(
    f"{a} {b:.1f}" for a, b in m.sort_values("loc_por_sede_ese", ascending=False)
    .head(6)[["nombre_municipio", "loc_por_sede_ese"]].values))
m.to_csv(R + "tabla_municipios.csv", index=False)
d.to_csv(R + "localidades_enriquecidas.csv", index=False)
pd.DataFrame({"t_km": ts, "L_menos_t": Lobs - ts, "env_inf": lo_p - ts, "env_sup": hi_p - ts}).to_csv(
    R + "ripley.csv", index=False)

# ---------------------------------------------------------------- Figuras
from scipy.stats import gaussian_kde

COL_REG = [AZUL, NARANJA, AGUAMARINA]


def fmt_p(p, nsim):
    """Valor p de Monte Carlo: si está en el mínimo posible 1/(nsim+1) se informa como cota."""
    return f"p ≤ {num(p, 3)}" if p <= 1 / (nsim + 1) + 1e-12 else f"p = {num(p, 3)}"


# Figura: mapa de localidades con densidad, municipios y regiones de Ward
fig, ax = plt.subplots(figsize=(ANCHO, 5.6))
dibujar_municipios(ax, BASE)
kde = gaussian_kde(np.vstack([d.longitud, d.latitud]), bw_method=0.25)
gx, gy = np.meshgrid(np.linspace(-75.98, -74.62, 220), np.linspace(4.70, 5.80, 220))
gz = kde(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
ax.contourf(gx, gy, gz, levels=np.linspace(gz.max() * 0.08, gz.max(), 8), cmap="Greys", alpha=0.30, zorder=1)
hv = np.r_[hull.vertices, hull.vertices[0]]
ax.plot(d.longitud.values[hv], d.latitud.values[hv], "--", color=GRIS, lw=0.9, zorder=2)
for g in range(K):
    s = d[d.region == g]
    cp, cm = s[s.tipo_centro_poblado == "CP"], s[s.tipo_centro_poblado == "CM"]
    ax.scatter(cp.longitud, cp.latitud, s=14, color=COL_REG[g], edgecolor="white", linewidth=0.4, zorder=3)
    ax.scatter(cm.longitud, cm.latitud, s=34, marker="s", color=COL_REG[g], edgecolor=TEXTO, linewidth=0.6, zorder=4)
ax.scatter(d.longitud[iman], d.latitud[iman], marker="*", s=200, color="white", edgecolor=TEXTO, zorder=5)
desp = {"MANIZALES": (-12, 6), "LA DORADA": (-6, 6), "RIOSUCIO": (-6, 5), "AGUADAS": (6, 4),
        "PENSILVANIA": (6, 4), "SAMANÁ": (6, 4), "ANSERMA": (-6, 4), "SALAMINA": (6, 4)}
for nom, (dx, dy) in desp.items():
    f = d[(d.tipo_centro_poblado == "CM") & (d.nombre_municipio.str.upper() == nom)]
    if len(f):
        ax.annotate(nom.title(), (f.longitud.iloc[0], f.latitud.iloc[0]), xytext=(dx, dy),
                    ha="right" if dx < 0 else "left", textcoords="offset points", fontsize=8, color=TEXTO,
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7), zorder=6)
ejes_mapa(ax)
barra_escala(ax, 20)
leg = [Line2D([], [], ls="", marker="o", color=COL_REG[g], label=f"Región {g + 1} ({(d.region == g).sum()} localidades)")
       for g in range(K)]
leg += [Line2D([], [], ls="", marker="s", mfc="white", mec=TEXTO, label="Cabecera municipal"),
        Line2D([], [], ls="", marker="o", mfc="white", mec=TEXTO, ms=4, label="Centro poblado"),
        Line2D([], [], ls="", marker="*", mfc="white", mec=TEXTO, ms=11, label="Manizales (base)"),
        Line2D([], [], ls="--", color=GRIS, lw=0.9, label="Envolvente convexa (ventana)")]
ax.legend(handles=leg, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3, fontsize=8)
guardar(fig, F + "mapa_regiones")

# Figura: municipios (localidades y carga por sede ESE)
fig, ax = plt.subplots(1, 2, figsize=(ANCHO, 5.2))
mm = m.sort_values("n_localidades")
ax[0].barh(mm.nombre_municipio.str.title(), mm.n_localidades, color=AZUL, height=0.7)
for y, v in enumerate(mm.n_localidades):
    ax[0].text(v + 0.3, y, str(v), va="center", fontsize=7)
ax[0].set_xlabel("Número de localidades")
ax[0].grid(axis="y", visible=False)
ax[0].tick_params(axis="y", labelsize=7.5)
panel(ax[0], "a", "Localidades por municipio")
mm = m.sort_values("loc_por_sede_ese")
col = [NARANJA if v >= 8 else GRIS for v in mm.loc_por_sede_ese]
ax[1].barh(mm.nombre_municipio.str.title(), mm.loc_por_sede_ese, color=col, height=0.7)
for y, v in enumerate(mm.loc_por_sede_ese):
    ax[1].text(v + 0.2, y, num(v, 1), va="center", fontsize=7)
ax[1].set_xlabel("Localidades por sede de ESE")
ax[1].grid(axis="y", visible=False)
ax[1].tick_params(axis="y", labelsize=7.5)
ax[1].axvline(8, color=NARANJA, lw=1, ls=":")
ax[1].legend(handles=[Line2D([], [], color=NARANJA, lw=6, label="8 o más localidades por sede"),
                      Line2D([], [], color=GRIS, lw=6, label="Menos de 8")], loc="lower right", fontsize=7.5)
panel(ax[1], "b", "Carga sobre la red pública")
plt.tight_layout()
guardar(fig, F + "localidades_municipio")

# Figura: distancias y Ripley (dos filas para que la letra sea legible)
fig = plt.figure(figsize=(ANCHO, 5.0))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], hspace=0.55, wspace=0.3)
a0, a1, a2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])
a0.hist(dd, bins=40, color=AZUL, edgecolor="white", linewidth=0.4)
a0.axvline(np.median(dd), color=TEXTO, ls="--", lw=1)
a0.set_ylim(0, a0.get_ylim()[1] * 1.12)
a0.text(np.median(dd) + 3, a0.get_ylim()[1] * 0.97, f"mediana {num(np.median(dd), 0)} km", fontsize=7.5, va="top")
a0.set_xlabel("Distancia entre pares (km)")
a0.set_ylabel("Pares")
panel(a0, "a", "Distancias entre localidades")
a1.hist(np.log10(nn), bins=25, color=AZUL, edgecolor="white", linewidth=0.4, density=True)
xs = np.linspace(np.log10(nn).min(), np.log10(nn).max(), 200)
a1.plot(xs, stats.norm.pdf(xs, np.log10(nn).mean(), np.log10(nn).std()), color=NARANJA, lw=1.8)
a1.set_ylim(0, a1.get_ylim()[1] * 1.22)
a1.text(0.03, 0.96, f"Shapiro–Wilk sobre log: p = {num(sw.pvalue, 2)}", transform=a1.transAxes, fontsize=7.5, va="top")
tk = [0.2, 0.5, 1, 2, 5, 10]
a1.set_xticks(np.log10(tk), [num(v, 1).replace(",0", "") for v in tk])
a1.set_xlabel("Vecino más cercano (km, escala log)")
a1.set_ylabel("Densidad")
panel(a1, "b", "Vecino más cercano")
a2.fill_between(ts, -banda, banda, color="#e6e6e6", label="Banda global 95 % (prueba MAD)")
a2.fill_between(ts, lo_p - ts, hi_p - ts, color="#bfbfbf", label="Envolvente puntual 95 %")
a2.plot(ts, Lobs - ts, color=NARANJA, lw=2, label="Observado")
a2.axhline(0, color=GRIS, lw=0.8)
a2.set_xlabel("Distancia t (km)")
a2.set_ylabel(r"$\hat L(t) - t$ (km)")
a2.legend(loc="upper right", fontsize=7.5, ncol=3, bbox_to_anchor=(1, 1.02))
a2.set_ylim(min(-banda, (lo_p - ts).min()) * 1.15, max(banda, (Lobs - ts).max()) * 1.35)
panel(a2, "c", f"Función L de Ripley con corrección de borde ({fmt_p(p_mad, 199)})")
guardar(fig, F + "distancias_ripley")

open(R + "p1_analisis_base.txt", "w").write("\n".join(out))
print("\n".join(out))
