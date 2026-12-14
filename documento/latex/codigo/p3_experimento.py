"""Parte 3. Experimento factorial en bloques.

Factores: selección (4) x ruteo (2) x radio (3), aplicados a cada instancia;
tamaño (3) varía entre instancias. Cada instancia = Manizales (depósito) + n centros
poblados de Caldas elegidos al azar sin reemplazo (semilla fija). Bloque = instancia x radio.
"""
import os
import random
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd())
from comun import BASE, SELECCION, RUTEO, SEMILLA, cargar, haversine_matrix, proyectar_km, tour_len

TAMANOS = [30, 60, 90]
N_REP = int(os.environ.get("TF_N_REP", 30))  # instancias por tamaño
RADIOS = [5, 10, 15]

d, _ = cargar()
IMAN = int(d.index[d.codigo_centro_poblado == 17001000][0])
OTROS = [i for i in d.index if i != IMAN]


def rasgos(sub, D):
    """Covariables de la instancia: área, índice de Clark-Evans y dispersión."""
    P = proyectar_km(sub.latitud.values, sub.longitud.values)
    A = ConvexHull(P).volume
    n = len(sub)
    nn = (D + np.eye(n) * 1e9).min(1)
    ce = nn.mean() / (0.5 / np.sqrt(n / A))
    return dict(
        area_km2=round(A, 1),
        clark_evans=round(ce, 3),
        vecino_medio_km=round(nn.mean(), 3),
        dist_media_deposito_km=round(D[0, 1:].mean(), 2),
    )


def correr(args):
    inst, n, idx = args
    sub = d.loc[idx]
    D = haversine_matrix(sub.latitud, sub.longitud)
    base = dict(instancia=inst, n_localidades=n + 1, **rasgos(sub, D))
    rows = []
    for r in RADIOS:
        grado = ((D <= r).sum(1) - 1).mean()
        for sn, sf in SELECCION.items():
            t0 = time.perf_counter()
            S = sf(D, r, 0)
            ts = time.perf_counter() - t0
            for rn, rf in RUTEO.items():
                t1 = time.perf_counter()
                t = rf(S, D)
                tr = time.perf_counter() - t1
                cubiertas = set().union(*[set(np.where(D[s] <= r)[0]) for s in t])
                assert len(cubiertas) == len(D) and t[0] == 0 and set(t) == S
                rows.append(
                    dict(
                        base,
                        radio_km=r,
                        grado_medio_Gr=round(grado, 2),
                        seleccion=sn,
                        ruteo=rn,
                        n_paradas=len(S),
                        longitud_km=round(tour_len(t, D), 3),
                        tiempo_seleccion_s=round(ts, 4),
                        tiempo_ruteo_s=round(tr, 4),
                    )
                )
    return rows


def instancias():
    rng = random.Random(SEMILLA)
    tareas, k = [], 0
    for n in TAMANOS:
        for _ in range(N_REP):
            k += 1
            tareas.append((k, n, [IMAN] + rng.sample(OTROS, n)))
    return tareas


if __name__ == "__main__":
    with Pool(os.cpu_count()) as p:
        res = p.map(correr, instancias())
    df = pd.DataFrame([r for rr in res for r in rr])
    best = df.groupby(["instancia", "radio_km"]).longitud_km.transform("min")
    df["brecha_pct"] = ((df.longitud_km - best) / best * 100).round(3)
    df.to_csv(BASE + "resultados/corridas_ampliado.csv", index=False)
    print(len(df))
    print(df.groupby(["seleccion", "ruteo"]).brecha_pct.mean().round(2))
