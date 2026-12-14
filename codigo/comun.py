"""Funciones comunes: datos, distancias, heurísticas y modelos exactos.

Todo es determinista: CP-SAT corre con un solo hilo y semilla fija, y la búsqueda
local guiada de OR-Tools se detiene por número de soluciones (no por tiempo), de modo
que las mismas entradas producen las mismas salidas en cualquier computador.
"""
import os

import numpy as np
import pandas as pd
from ortools.constraint_solver import pywrapcp, routing_enums_pb2
from ortools.sat.python import cp_model

# Carpeta base del proyecto (contiene datos/, codigo/ y resultados/).
# Se puede cambiar con la variable de entorno TF_BASE (por ejemplo, en Colab).
BASE = os.environ.get(
    "TF_BASE", os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
)
BASE = BASE.rstrip("/") + "/"
SEMILLA = 2026
LIMITE_SOLUCIONES_GLS = 200  # criterio de parada de la búsqueda local guiada


def cargar():
    """Lee las dos bases: centros poblados (DIVIPOLA) y sedes de salud (REPS)."""
    d = pd.read_csv(BASE + "datos/divipola_centros_poblados_caldas.csv", sep=";")
    r = pd.read_csv(BASE + "datos/reps_sedes_salud_caldas_por_municipio.csv", sep=";")
    return d, r


def haversine_matrix(lat, lon):
    """Matriz de distancias geodésicas (km) con la fórmula del semiverseno."""
    lat = np.radians(np.asarray(lat, float))
    lon = np.radians(np.asarray(lon, float))
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dlon / 2) ** 2
    )
    return 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def proyectar_km(lat, lon):
    """Proyección equirectangular local a km (válida a la escala de un departamento)."""
    lat0 = np.radians(np.mean(lat))
    x = np.radians(lon) * 6371.0 * np.cos(lat0)
    y = np.radians(lat) * 6371.0
    return np.c_[x - x.mean(), y - y.mean()]


def cover_sets(D, r):
    """Para cada localidad i, el conjunto de localidades a distancia <= r."""
    return [set(np.where(D[i] <= r)[0]) for i in range(len(D))]


def _resolver(m):
    s = cp_model.CpSolver()
    s.parameters.num_workers = 1
    s.parameters.random_seed = SEMILLA
    s.parameters.max_time_in_seconds = 120
    return s, s.Solve(m)


def cobertura_minima_exacta(D, r, depot=None, desempate=True):
    """Cubrimiento de conjuntos de cardinalidad mínima (PLE resuelto con CP-SAT).

    Etapa 1: minimiza el número de paradas.
    Etapa 2 (desempate): entre las soluciones con ese número mínimo, elige la que
    minimiza la suma de distancias de las paradas al depósito, para que la elección
    entre óptimos alternativos no sea arbitraria.
    """
    n = len(D)
    A = D <= r
    m = cp_model.CpModel()
    x = [m.NewBoolVar(f"x{i}") for i in range(n)]
    for j in range(n):
        m.AddBoolOr([x[i] for i in range(n) if A[i, j]])
    if depot is not None:
        m.Add(x[depot] == 1)
    m.Minimize(sum(x))
    s, st = _resolver(m)
    sol = [i for i in range(n) if s.Value(x[i])]
    if desempate and depot is not None:
        m.Add(sum(x) == len(sol))
        costo = [int(round(D[depot, i] * 100)) for i in range(n)]
        m.Minimize(sum(c * xi for c, xi in zip(costo, x)))
        s, st2 = _resolver(m)
        sol = [i for i in range(n) if s.Value(x[i])]
    return sol, s.StatusName(st)


def nearest_neighbor(stops, D, depot=0):
    """Ruta inicial: siempre al vecino más cercano aún no visitado."""
    rest, t = set(stops) - {depot}, [depot]
    while rest:
        j = min(rest, key=lambda k: (D[t[-1], k], k))
        t.append(j)
        rest.remove(j)
    return t


def two_opt(t, D):
    """Mejora 2-opt: invierte tramos mientras se acorte la ruta."""
    t = list(t)
    improved = True
    while improved and len(t) > 3:
        improved = False
        for i in range(1, len(t) - 1):
            for j in range(i + 1, len(t)):
                a, b, c, d = t[i - 1], t[i], t[j], t[(j + 1) % len(t)]
                if D[a, c] + D[b, d] < D[a, b] + D[c, d] - 1e-9:
                    t[i : j + 1] = reversed(t[i : j + 1])
                    improved = True
    return t


def tour_len(t, D):
    """Longitud (km) del ciclo que recorre t y vuelve al inicio."""
    if len(t) <= 1:
        return 0.0
    return float(sum(D[t[i], t[(i + 1) % len(t)]] for i in range(len(t))))


def ruta_ortools(stops, D, depot=0, limite=LIMITE_SOLUCIONES_GLS):
    """TSP sobre las paradas con OR-Tools: arco más barato + búsqueda local guiada.

    Se detiene tras `limite` soluciones, lo que hace el resultado reproducible.
    """
    nodes = [depot] + sorted(s for s in stops if s != depot)
    if len(nodes) <= 3:
        return nodes
    M = (D[np.ix_(nodes, nodes)] * 1000).round().astype(int)
    man = pywrapcp.RoutingIndexManager(len(nodes), 1, 0)
    rt = pywrapcp.RoutingModel(man)
    cb = rt.RegisterTransitCallback(
        lambda i, j: int(M[man.IndexToNode(i), man.IndexToNode(j)])
    )
    rt.SetArcCostEvaluatorOfAllVehicles(cb)
    p = pywrapcp.DefaultRoutingSearchParameters()
    p.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    p.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    )
    p.solution_limit = limite
    p.time_limit.seconds = 600  # solo como salvaguarda; no se alcanza
    sol = rt.SolveWithParameters(p)
    i = rt.Start(0)
    t = []
    while not rt.IsEnd(i):
        t.append(nodes[man.IndexToNode(i)])
        i = sol.Value(rt.NextVar(i))
    return t


# ---- Selección de paradas (todas incluyen el depósito 0) ----
def sel_voraz(D, r, depot=0):
    """S1: agrega la localidad que cubre más localidades aún sin cubrir."""
    C = cover_sets(D, r)
    S = {depot}
    unc = set(range(len(D))) - C[depot]
    while unc:
        j = max(range(len(D)), key=lambda k: (len(C[k] & unc), -D[depot, k], -k))
        S.add(j)
        unc -= C[j]
    return S


def sel_razon(D, r, depot=0):
    """S2: inserta en la ruta la localidad con mayor razón cobertura nueva / km extra."""
    C = cover_sets(D, r)
    t = [depot]
    unc = set(range(len(D))) - C[depot]
    while unc:
        best = None
        for k in range(len(D)):
            g = len(C[k] & unc)
            if g == 0 or k in t:
                continue
            for p in range(len(t)):
                a, b = t[p], t[(p + 1) % len(t)]
                cost = D[a, k] + D[k, b] - (D[a, b] if len(t) > 1 else 0)
                sc = g / (cost + 1e-6)
                if best is None or sc > best[0]:
                    best = (sc, k, p)
        _, k, p = best
        t.insert(p + 1, k)
        unc -= C[k]
    return set(t)


def sel_voraz_elim(D, r, depot=0):
    """S3: parte de S1 y elimina paradas redundantes (su cobertura la dan otras)."""
    C = cover_sets(D, r)
    S = sel_voraz(D, r, depot)
    allv = set(range(len(D)))
    changed = True
    while changed:
        changed = False
        orden = sorted(
            S - {depot}, key=lambda k: (-min(D[k, s] for s in S if s != k), k)
        )
        for k in orden:
            if set().union(*[C[s] for s in S if s != k]) >= allv:
                S.remove(k)
                changed = True
                break
    return S


def sel_exacta(D, r, depot=0):
    """S4: número mínimo de paradas (PLE) con desempate por cercanía al depósito."""
    S, st = cobertura_minima_exacta(D, r, depot)
    return set(S)


SELECCION = {
    "S1_voraz": sel_voraz,
    "S2_razon": sel_razon,
    "S3_voraz_elim": sel_voraz_elim,
    "S4_PLE_minima": sel_exacta,
}
RUTEO = {
    "R1_vecino_2opt": lambda S, D: two_opt(nearest_neighbor(S, D, 0), D),
    "R2_ortools_GLS": lambda S, D: ruta_ortools(S, D, 0),
}
