"""Parte 5. Rutas sobre todo el departamento y dos casos municipales reales.

(a) Ruta S3 + OR-Tools sobre los 201 centros poblados, saliendo de Manizales.
(b) Villamaría y Marmato (los municipios con más localidades por sede de ESE), saliendo
    de su cabecera. Como son pequeños, se calcula el óptimo exacto del tour de cobertura:
    se enumeran los cubrimientos irredundantes que contienen la base (con desigualdad
    triangular, el óptimo usa uno de ellos) y cada uno se rutea con programación dinámica
    exacta (Held-Karp). Así la brecha de cada heurística se mide frente al óptimo.
"""
import itertools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd())
import numpy as np
import pandas as pd

from comun import BASE, RUTEO, SELECCION, cargar, cover_sets, haversine_matrix, ruta_ortools, sel_voraz_elim, tour_len
from adjustText import adjust_text
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse

from estilo import (ANCHO, AMARILLO, AZUL, GRIS, NARANJA, TEXTO, barra_escala, dibujar_municipios, ejes_mapa,
                    guardar, num, panel, plt)

R, F = BASE + "resultados/", BASE + "resultados/fig/"
d, _ = cargar()
out = []


def held_karp(nodos, D):
    """TSP exacto (programación dinámica) sobre nodos, empezando y terminando en nodos[0]."""
    k = len(nodos)
    if k <= 3:
        return list(nodos), tour_len(list(nodos), D)
    M = D[np.ix_(nodos, nodos)]
    C = {(1 << j, j): (M[0, j], 0) for j in range(1, k)}
    for tam in range(2, k):
        for sub in itertools.combinations(range(1, k), tam):
            mask = sum(1 << j for j in sub)
            for j in sub:
                prev = mask & ~(1 << j)
                C[(mask, j)] = min((C[(prev, i)][0] + M[i, j], i) for i in sub if i != j)
    full = (1 << k) - 2
    costo, j = min((C[(full, j)][0] + M[j, 0], j) for j in range(1, k))
    camino, mask = [], full
    while j:
        camino.append(j)
        mask, j = mask & ~(1 << j), C[(mask, j)][1]
    return [nodos[0]] + [nodos[i] for i in reversed(camino)], costo


def optimo_ctp(D, r, depot=0):
    """Óptimo exacto del CTP por enumeración de cubrimientos irredundantes."""
    n = len(D)
    C = cover_sets(D, r)
    todos = set(range(n))
    otros = [i for i in range(n) if i != depot]
    mejor, n_cub = (None, np.inf), 0
    for tam in range(0, n):
        for comb in itertools.combinations(otros, tam):
            S = (depot,) + comb
            if set().union(*[C[s] for s in S]) != todos:
                continue
            if any(set().union(*[C[s] for s in S if s != q]) == todos for q in comb):
                continue  # redundante
            n_cub += 1
            t, L = held_karp(list(S), D)
            if L < mejor[1]:
                mejor = (t, L)
    return mejor[0], mejor[1], n_cub


# ------------------------------------------------------------ (a) todo el departamento
im = int(d.index[d.codigo_centro_poblado == 17001000][0])
orden = [im] + [i for i in d.index if i != im]
s = d.loc[orden].reset_index(drop=True)
D = haversine_matrix(s.latitud, s.longitud)
lat0 = s.latitud.mean()


def zonas(ax, lon, lat, r, color=AMARILLO, alpha=0.16):
    """Círculo de cobertura de radio r km alrededor de cada parada."""
    for x, y in zip(lon, lat):
        ax.add_patch(Ellipse((x, y), 2 * r / 111.32 / np.cos(np.radians(lat0)), 2 * r / 110.57, facecolor=color,
                             alpha=alpha, edgecolor=color, lw=0.5, zorder=1))


# Las rutas del departamento usan 2.000 soluciones de búsqueda local (no 200 como el experimento):
# son tres rutas únicas de hasta 70 paradas, así que se puede gastar más cómputo en cada una.
fig, axs = plt.subplots(2, 2, figsize=(ANCHO, 5.6))
for a, r, letra in zip(axs.flat[:3], [5, 10, 15], "abc"):
    S = sel_voraz_elim(D, r, 0)
    t = ruta_ortools(S, D, 0, limite=2000)
    L = tour_len(t, D)
    out.append(f"Departamento, r = {r} km: {len(S)} paradas, {L:.1f} km")
    dibujar_municipios(a, BASE)
    xs, ys = s.longitud.values[t + [0]], s.latitud.values[t + [0]]
    zonas(a, xs[1:-1], ys[1:-1], r)
    a.scatter(s.longitud, s.latitud, s=4, color=GRIS, alpha=0.8, zorder=2)
    a.plot(xs, ys, "-", color=AZUL, lw=1.1, zorder=3)
    a.scatter(xs[1:-1], ys[1:-1], s=14, color=NARANJA, edgecolor=TEXTO, linewidth=0.4, zorder=4)
    a.scatter(s.longitud[0], s.latitud[0], marker="*", s=120, color="white", edgecolor=TEXTO, zorder=5)
    if r == 15:  # orden de visita
        for k_, (x, y) in enumerate(zip(xs[1:-1], ys[1:-1]), start=1):
            a.annotate(str(k_), (x, y), xytext=(3, 3), textcoords="offset points", fontsize=7, zorder=6,
                       bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.8))
    ejes_mapa(a)
    barra_escala(a, 20, norte=(letra == "a"))
    panel(a, letra, f"r = {r} km: {len(S)} paradas, {num(L, 0)} km")
axs[1, 1].axis("off")
axs[1, 1].legend(handles=[Line2D([], [], color=AZUL, lw=1.4, label="Ruta S3 + R2 (sale y vuelve a Manizales)"),
                          Line2D([], [], ls="", marker="o", color=NARANJA, mec=TEXTO, label="Parada"),
                          Line2D([], [], ls="", marker="o", ms=11, color=AMARILLO, alpha=0.4,
                                 label="Zona cubierta (radio r)"),
                          Line2D([], [], ls="", marker="o", color=GRIS, ms=3, label="Centro poblado"),
                          Line2D([], [], ls="", marker="*", ms=11, mfc="white", mec=TEXTO, label="Manizales (base)"),
                          Line2D([], [], ls="", marker="$7$", color=TEXTO, label="Orden de visita en (c)")],
                 loc="center", fontsize=8)
plt.tight_layout(h_pad=0.6, w_pad=0.4)
guardar(fig, F + "rutas_ejemplo")

# ------------------------------------------------------------ (b) casos municipales
filas, rutas_vm = [], {}
for cod, nombre in [(17873, "Villamaría"), (17442, "Marmato")]:
    sub = d[d.codigo_municipio == cod]
    cab = sub.index[sub.tipo_centro_poblado == "CM"][0]
    sub = sub.loc[[cab] + [i for i in sub.index if i != cab]].reset_index(drop=True)
    Dm = haversine_matrix(sub.latitud, sub.longitud)
    for r in [1, 2, 3]:
        t_opt, L_opt, n_cub = optimo_ctp(Dm, r)
        fila = dict(municipio=nombre, localidades=len(sub), radio_km=r, cubrimientos_irredundantes=n_cub,
                    paradas_optimo=len(t_opt), L_optimo_km=round(L_opt, 2))
        for sn, sf in SELECCION.items():
            S = sf(Dm, r, 0)
            for rn, rf in RUTEO.items():
                L = tour_len(rf(S, Dm), Dm)
                fila[f"{sn[:2]}+{rn[:2]}"] = round(100 * (L - L_opt) / L_opt, 2)
        filas.append(fila)
        if nombre == "Villamaría" and r == 2:
            rutas_vm = dict(sub=sub, D=Dm, opt=t_opt, s3=ruta_ortools(sel_voraz_elim(Dm, r, 0), Dm, 0), r=r)
casos = pd.DataFrame(filas)
casos.to_csv(R + "casos_municipales.csv", index=False)
out.append("Casos municipales (columnas de métodos = brecha % frente al óptimo exacto del CTP):\n" + casos.to_string(index=False))

# Figura del caso Villamaría (r = 2 km): óptimo exacto frente a S3 + R2
ETIQ_VM = {  # clave: primera + última palabra del nombre -> (dx, dy, alineación)
    "LaFloresta": (-7, 7, "right"), "Gallinazo": (0, 10, "center"), "Rioclaro": (7, 6, "left"),
    "NuevoClaro": (7, 6, "left"), "AltoCuervos": (-4, 13, "center"), "Corozal": (7, -6, "left"),
    "GranjaPaz": (0, -11, "center"), "Partidas": (-7, -4, "right"), "Miraflores": (7, -3, "left"),
}
sub, Dm = rutas_vm["sub"], rutas_vm["D"]
lon_v = (sub.longitud.min() - 0.035, sub.longitud.max() + 0.035)
lat_v = (sub.latitud.min() - 0.03, sub.latitud.max() + 0.03)
lat0 = sub.latitud.mean()
fig, ax = plt.subplots(1, 2, figsize=(ANCHO, 3.6))
for a, clave, titulo, letra in [(ax[0], "opt", "Óptimo exacto", "a"), (ax[1], "s3", "Heurística S3 + R2", "b")]:
    t = rutas_vm[clave]
    L = tour_len(t, Dm)
    dibujar_municipios(a, BASE, resaltar="17873")
    zonas(a, sub.longitud.values[t], sub.latitud.values[t], rutas_vm["r"])
    a.scatter(sub.longitud, sub.latitud, s=12, color=AZUL, zorder=2)
    xs, ys = sub.longitud.values[t + [t[0]]], sub.latitud.values[t + [t[0]]]
    a.plot(xs, ys, "-", color=TEXTO, lw=1.1, zorder=3)
    a.scatter(xs[1:-1], ys[1:-1], s=26, marker="D", color=NARANJA, edgecolor=TEXTO, linewidth=0.5, zorder=4)
    a.scatter(sub.longitud[0], sub.latitud[0], marker="*", s=150, color="white", edgecolor=TEXTO, zorder=5)
    ejes_mapa(a, lon=lon_v, lat=lat_v)
    # Etiquetas con posición fija (desplazamiento en puntos y alineación) para que no se superpongan
    for i in t[1:]:
        nom = sub.nombre_centro_poblado[i].title().replace(" - ", " -\n")
        dx, dy, ha = ETIQ_VM.get(nom.split()[0] + nom.split()[-1], (5, 5, "left"))
        a.annotate(nom, (sub.longitud[i], sub.latitud[i]), xytext=(dx, dy), textcoords="offset points",
                   ha=ha, va="center", fontsize=7, color="#333333", zorder=6, linespacing=0.95,
                   bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75))
    barra_escala(a, 2, norte=(letra == "a"))
    panel(a, letra, f"{titulo}: {len(t)} paradas, {num(L, 1)} km")
plt.tight_layout(w_pad=0.5)
guardar(fig, F + "caso_villamaria")

open(R + "p5_casos.txt", "w").write("\n".join(out))
print("\n".join(out))
