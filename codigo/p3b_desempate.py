"""Parte 3b. ¿El resultado de H4 depende de cuál cubrimiento mínimo se elige?

Para cada bloque (instancia x radio) se enumeran los cubrimientos de cardinalidad mínima
(hasta 1.000; la enumeración es completa en el 39,6 % de los bloques), se eligen al azar
hasta 30 de ellos (semilla fija) y cada uno se rutea con R2 (OR-Tools, el mejor ruteo).
Se compara la distribución de longitudes con la ruta de S3 + R2 y con S4 (desempate) + R2.
Elegir al azar evita que el resultado dependa del orden en que CP-SAT encuentra soluciones.
"""
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd())
import numpy as np
import pandas as pd
from ortools.sat.python import cp_model

from comun import BASE, SEMILLA, RUTEO, cobertura_minima_exacta, haversine_matrix, sel_voraz_elim, tour_len
from p3_experimento import RADIOS, d, instancias

MAX_ENUM = 1000  # tope de cubrimientos mínimos enumerados por bloque
MUESTRA = 30  # cubrimientos que se rutean por bloque


class Coleccion(cp_model.CpSolverSolutionCallback):
    def __init__(self, x, limite):
        super().__init__()
        self.x, self.limite, self.sols = x, limite, []

    def on_solution_callback(self):
        self.sols.append([i for i, v in enumerate(self.x) if self.Value(v)])
        if len(self.sols) >= self.limite:
            self.StopSearch()


def alternativas(D, r, k):
    n = len(D)
    A = D <= r
    m = cp_model.CpModel()
    x = [m.NewBoolVar(f"x{i}") for i in range(n)]
    for j in range(n):
        m.AddBoolOr([x[i] for i in range(n) if A[i, j]])
    m.Add(x[0] == 1)
    m.Add(sum(x) == k)
    s = cp_model.CpSolver()
    s.parameters.enumerate_all_solutions = True
    s.parameters.num_workers = 1
    s.parameters.random_seed = SEMILLA
    s.parameters.max_time_in_seconds = 60
    cb = Coleccion(x, MAX_ENUM)
    s.Solve(m, cb)
    return cb.sols


def correr(args):
    inst, n, idx = args
    sub = d.loc[idx]
    D = haversine_matrix(sub.latitud, sub.longitud)
    R2 = RUTEO["R2_ortools_GLS"]
    filas = []
    for r in RADIOS:
        s4 = cobertura_minima_exacta(D, r, 0)[0]
        todas = alternativas(D, r, len(s4))
        rng = np.random.default_rng([SEMILLA, inst, r])  # azar reproducible por bloque
        idx_m = rng.choice(len(todas), min(MUESTRA, len(todas)), replace=False)
        alts = [todas[i] for i in sorted(idx_m)]
        L = np.array([tour_len(R2(set(a), D), D) for a in alts])
        L3 = tour_len(R2(sel_voraz_elim(D, r, 0), D), D)
        L4 = tour_len(R2(set(s4), D), D)
        filas.append(dict(instancia=inst, n_localidades=n + 1, radio_km=r, n_enumerados=len(todas),
                          enumeracion_completa=len(todas) < MAX_ENUM, n_alternativas=len(alts),
                          L_S3=L3, L_S4_desempate=L4, L_alt_min=L.min(), L_alt_mediana=np.median(L),
                          L_alt_max=L.max(), S3_mejor_que_mediana=L3 < np.median(L),
                          S3_mejor_que_todas=L3 < L.min()))
    return filas


if __name__ == "__main__":
    with Pool(os.cpu_count()) as p:
        res = p.map(correr, instancias())
    df = pd.DataFrame([f for ff in res for f in ff])
    df.to_csv(BASE + "resultados/desempate_s4.csv", index=False)
    print(df.describe().round(3).to_string())
