"""Parte 2. Grafo de cobertura G_r (arista si la distancia es <= r) sobre los 201 centros poblados.

Para cada radio: estructura del grafo y número mínimo exacto de paradas (PLE, CP-SAT),
con Manizales como parada obligatoria. Modelo log-log del mínimo de paradas frente al radio.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd())
import networkx as nx
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse

from comun import BASE, cargar, cobertura_minima_exacta, haversine_matrix, sel_voraz
from estilo import (ANCHO, AGUAMARINA, AMARILLO, AZUL, GRIS, MAGENTA, NARANJA, TEXTO, VERDE, VIOLETA,
                    barra_escala, dibujar_municipios, ejes_mapa, guardar, num, panel, plt)

R, F = BASE + "resultados/", BASE + "resultados/fig/"
d, _ = cargar()
D = haversine_matrix(d.latitud, d.longitud)
n = len(d)
iman = int(d.index[d.codigo_centro_poblado == 17001000][0])

rows, soluciones = [], {}
for r in [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30]:
    A = (D <= r) & ~np.eye(n, dtype=bool)
    G = nx.from_numpy_array(A.astype(int))
    deg = A.sum(1)
    comps = list(nx.connected_components(G))
    ex, st = cobertura_minima_exacta(D, r, iman)
    ex0, _ = cobertura_minima_exacta(D, r, None, desempate=False)
    gr = sel_voraz(D, r, iman)
    soluciones[r] = ex
    rows.append(dict(radio_km=r, aristas=G.number_of_edges(), densidad=round(nx.density(G), 4),
                     grado_medio=round(deg.mean(), 2), grado_max=int(deg.max()),
                     aislados=int((deg == 0).sum()), componentes=len(comps),
                     comp_mayor=max(map(len, comps)), clustering=round(nx.average_clustering(G), 3),
                     k_min_exacto=len(ex), k_min_sin_deposito=len(ex0), estado=st, k_voraz=len(gr)))
t = pd.DataFrame(rows)
t["exceso_voraz_%"] = ((t.k_voraz - t.k_min_exacto) / t.k_min_exacto * 100).round(1)
t.to_csv(R + "grafo_cobertura.csv", index=False)
m = smf.ols("np.log(k_min_exacto) ~ np.log(radio_km)", data=t[t.radio_km >= 3]).fit()
b, (lo, hi) = m.params.iloc[1], m.conf_int().iloc[1]
s = (f"\nModelo log(k_min) = a + b log(r), r >= 3 km (n = {int(m.nobs)}): a = {m.params.iloc[0]:.3f}, "
     f"b = {b:.3f}, IC95% [{lo:.3f}, {hi:.3f}], R2 = {m.rsquared:.3f}; "
     f"prueba H0: b = -2 -> t = {(b + 2) / m.bse.iloc[1]:.2f}, "
     f"p = {2 * (1 - __import__('scipy').stats.t.cdf(abs((b + 2) / m.bse.iloc[1]), m.df_resid)):.2g}")
print(t.to_string() + s)
open(R + "p2_grafo.txt", "w").write(t.to_string() + s)

# ---------------------------------------------------------------- Figura: el grafo sobre el mapa
# Aristas y nodos coloreados por componente conexa (las cinco mayores; el resto en gris),
# tamaño del nodo según el grado, paradas del mínimo exacto como rombos oscuros y su zona
# cubierta en amarillo. El panel (d) amplía el núcleo Manizales-Villamaría-Chinchiná.
lat0 = d.latitud.mean()
COL_COMP = [AZUL, AGUAMARINA, VIOLETA, MAGENTA, VERDE]


def dibujar_grafo(ax, r, zoom=False):
    A = (D <= r) & ~np.eye(n, dtype=bool)
    G = nx.from_numpy_array(A.astype(int))
    deg = A.sum(1)
    comps = sorted(nx.connected_components(G), key=len, reverse=True)
    color = np.array([GRIS] * n, dtype=object)
    for c, nodos in enumerate(comps[:5]):
        if len(nodos) > 1:
            color[list(nodos)] = COL_COMP[c]
    dibujar_municipios(ax, BASE)
    for sidx in soluciones[r]:
        ax.add_patch(Ellipse((d.longitud[sidx], d.latitud[sidx]), 2 * r / 111.32 / np.cos(np.radians(lat0)),
                             2 * r / 110.57, facecolor=AMARILLO, alpha=0.16, edgecolor=AMARILLO, lw=0.6, zorder=1))
    for i, j in G.edges():
        ax.plot(d.longitud[[i, j]], d.latitud[[i, j]], color=color[i], lw=0.5 if not zoom else 0.8,
                alpha=0.45, zorder=2)
    esc = 2.2 if zoom else 1.0
    ais = deg == 0
    ax.scatter(d.longitud[~ais], d.latitud[~ais], s=esc * (5 + 0.9 * deg[~ais]), c=list(color[~ais]),
               edgecolor="white", linewidth=0.3, zorder=3)
    ax.scatter(d.longitud[ais], d.latitud[ais], s=esc * 9, facecolor="white", edgecolor=GRIS, linewidth=0.8, zorder=3)
    st_ = soluciones[r]
    ax.scatter(d.longitud[st_], d.latitud[st_], s=esc * 16, marker="D", color=TEXTO, edgecolor="white",
               linewidth=0.5, zorder=4)
    ax.scatter(d.longitud[iman], d.latitud[iman], marker="*", s=esc * 110, color="white", edgecolor=TEXTO,
               linewidth=0.8, zorder=5)
    return comps


NUCLEO = dict(lon=(-75.78, -75.38), lat=(4.88, 5.16))
fig, axs = plt.subplots(2, 2, figsize=(ANCHO, 6.0))
for ax, r, letra in zip(axs.flat[:3], [5, 10, 15], "abc"):
    fila = t[t.radio_km == r].iloc[0]
    dibujar_grafo(ax, r)
    ejes_mapa(ax)
    barra_escala(ax, 20, norte=(letra == "a"))
    panel(ax, letra, f"r = {r} km: {int(fila.k_min_exacto)} paradas, {int(fila.componentes)} componentes, "
                     f"{int(fila.aislados)} aisladas")
ax = axs[1, 1]
dibujar_grafo(ax, 5, zoom=True)
ejes_mapa(ax, **NUCLEO)
barra_escala(ax, 5, norte=False)
for cod, nom, dxy in [(17001000, "Manizales", (4, 9)), (17873000, "Villamaría", (6, -13)),
                      (17174000, "Chinchiná", (-8, -14))]:
    f = d[d.codigo_centro_poblado == cod]
    if len(f):
        ax.annotate(nom, (f.longitud.iloc[0], f.latitud.iloc[0]), xytext=dxy, textcoords="offset points",
                    ha="left" if dxy[0] > 0 else "right",
                    fontsize=7.5, bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8), zorder=6)
panel(ax, "d", "Ampliación del núcleo de Manizales, r = 5 km")
axs[0, 0].add_patch(plt.Rectangle((NUCLEO["lon"][0], NUCLEO["lat"][0]), np.ptp(NUCLEO["lon"]),  # recuadro de (d)
                                  np.ptp(NUCLEO["lat"]), fill=False, ec=TEXTO, lw=0.7, ls=":", zorder=7))
leg = [Line2D([], [], color=AZUL, lw=1.2, label="Arista: distancia ≤ r (color = componente)"),
       Line2D([], [], ls="", marker="o", color=AZUL, label="Localidad (tamaño = grado)"),
       Line2D([], [], ls="", marker="o", mfc="white", mec=GRIS, label="Localidad aislada"),
       Line2D([], [], ls="", marker="D", color=TEXTO, mec="white", label="Parada del mínimo exacto"),
       Line2D([], [], ls="", marker="o", ms=11, color=AMARILLO, alpha=0.35, label="Zona cubierta (radio r)"),
       Line2D([], [], ls="", marker="*", ms=11, mfc="white", mec=TEXTO, label="Manizales (base)")]
plt.tight_layout(rect=(0, 0.08, 1, 1), h_pad=0.6, w_pad=0.4)
fig.legend(handles=leg, loc="lower center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, 0.0))
guardar(fig, F + "grafo_mapa")

# ---------------------------------------------------------------- Figura: indicadores según r
fig = plt.figure(figsize=(ANCHO, 5.0))
gs = fig.add_gridspec(2, 2, hspace=0.55, wspace=0.32)
ax = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]
rr = np.linspace(3, 30, 100)
ax[0].plot(t.radio_km, t.k_min_exacto, "o-", color=AZUL, ms=4, label="Mínimo exacto (PLE)")
ax[0].plot(t.radio_km, t.k_voraz, "s--", color=NARANJA, ms=3.5, lw=1.3, label="Voraz (S1)")
ax[0].plot(rr, np.exp(m.params.iloc[0]) * rr ** b, color=TEXTO, lw=1, ls=":",
           label=r"Ajuste: $k \propto r^{%s}$" % f"{b:.2f}".replace(".", "{,}"))
ref = t.loc[t.radio_km == 3, "k_min_exacto"].iloc[0] * (rr / 3) ** -2
ax[0].plot(rr, ref, color=GRIS, lw=1, ls="-.", label=r"Plano uniforme: $k \propto r^{-2}$")
ax[0].set_ylim(4, 260)
ax[0].set_xscale("log")
ax[0].set_yscale("log")
ax[0].set_xticks([1, 2, 3, 5, 10, 20, 30], ["1", "2", "3", "5", "10", "20", "30"])
ax[0].set_yticks([5, 10, 20, 50, 100, 200], ["5", "10", "20", "50", "100", "200"])
ax[0].minorticks_off()
ax[0].set_xlabel("Radio r (km, escala log)")
ax[0].set_ylabel("Paradas (escala log)")
ax[0].legend(fontsize=7, loc="lower left")
panel(ax[0], "a", "Paradas para cubrir Caldas")
ax[1].plot(t.radio_km, t.componentes, "o-", color=AZUL, ms=4, label="Componentes conexas")
ax[1].plot(t.radio_km, t.aislados, "s-", color=NARANJA, ms=3.5, label="Localidades aisladas")
ax[1].set_xlabel("Radio r (km)")
ax[1].set_ylabel("Número")
ax[1].legend(fontsize=7.5)
panel(ax[1], "b", "Conectividad del grafo")
alto = t["exceso_voraz_%"] >= 20
ax[2].bar(t.radio_km.astype(str), t["exceso_voraz_%"], color=[NARANJA if v else GRIS for v in alto], width=0.7)
for x, v in enumerate(t["exceso_voraz_%"]):
    ax[2].text(x, v + 1, num(v, 0), ha="center", fontsize=7.5)
ax[2].set_xlabel("Radio r (km)")
ax[2].set_ylabel("Paradas de más (%)")
ax[2].set_ylim(0, t["exceso_voraz_%"].max() * 1.15)
ax[2].grid(axis="x", visible=False)
ax[2].legend(handles=[Line2D([], [], color=NARANJA, lw=6, label="Exceso de 20 % o más"),
                      Line2D([], [], color=GRIS, lw=6, label="Menos de 20 %")], loc="upper left", fontsize=7.5)
panel(ax[2], "c", "Exceso de la heurística voraz frente al mínimo exacto")
guardar(fig, F + "grafo_cobertura")
