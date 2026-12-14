"""Parte 0. Descarga y preparación de los datos desde datos.gov.co (API Socrata).

- DIVIPOLA, centros poblados (DANE), conjunto xaxy-8nri: filtro codigo_departamento = '17' (Caldas).
- REPS, sedes de prestadores (Ministerio de Salud), conjunto c36g-9fc2: conteo de sedes de Caldas
  por municipio, clase de prestador y condición de ESE; luego se agrega por municipio.
- Marco Geoestadístico Nacional 2025 (DANE), capa de municipios: polígonos de los 27
  municipios de Caldas, simplificados a unos 200 m. Solo se usan para dibujar los mapas.

Requiere conexión a datos.gov.co. Si no hay conexión, el análisis usa los archivos ya
guardados en datos/ (son el resultado exacto de estas consultas, hechas el 12 y 13 de
diciembre de 2026).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd())
import pandas as pd
import requests

from comun import BASE

API = "https://www.datos.gov.co/resource/"
MGN = ("https://geoportal.dane.gov.co/mparcgis/rest/services/MGN2025/Serv_CapasMGN_2025/"
       "FeatureServer/317/query")


def socrata(conjunto, consulta):
    r = requests.get(API + conjunto + ".json", params={"$query": consulta}, timeout=60)
    r.raise_for_status()
    return pd.DataFrame(r.json())


def divipola():
    d = socrata("xaxy-8nri", "SELECT codigo_municipio, nombre_municipio, codigo_centro_poblado, "
                "nombre_centro_poblado, tipo_centro_poblado, longitud, latitud "
                "WHERE codigo_departamento = '17' ORDER BY codigo_centro_poblado LIMIT 5000")
    for c in ["longitud", "latitud"]:  # la API usa coma decimal
        d[c] = d[c].str.replace(",", ".").astype(float)
    return d


def reps():
    g = socrata("c36g-9fc2", "SELECT municipiosede, claseprestador, ese, count(*) AS n "
                "WHERE departamentodededesc = 'Caldas' GROUP BY municipiosede, claseprestador, ese "
                "ORDER BY municipiosede, claseprestador, ese LIMIT 5000")
    g["n"] = g.n.astype(int)
    return g


def agregar_reps(g):
    return (g.groupby("municipiosede")
            .apply(lambda x: pd.Series(dict(
                sedes_total=x.n.sum(),
                sedes_ips=x.n[x.claseprestador.str.contains("IPS")].sum(),
                sedes_ese=x.n[x.ese == "SI"].sum(),
                sedes_prof_indep=x.n[x.claseprestador == "Profesional Independiente"].sum())))
            .reset_index().rename(columns={"municipiosede": "codigo_municipio"}))


def municipios_mgn():
    """Polígonos de los municipios de Caldas (MGN 2025), simplificados a 0,002 grados (unos 200 m)."""
    q = dict(where="DPTO_CCDGO='17'", outFields="MPIO_CDPMP,MPIO_CNMBRE", returnGeometry="true",
             maxAllowableOffset=0.002, geometryPrecision=4, outSR=4326, f="json")
    r = requests.get(MGN, params=q, timeout=120)
    r.raise_for_status()
    feats = []
    for f in r.json()["features"]:
        feats.append({"type": "Feature", "properties": f["attributes"],
                      "geometry": {"type": "Polygon", "coordinates": f["geometry"]["rings"]}})
    return {"type": "FeatureCollection", "name": "municipios_caldas_mgn2025", "features": feats}


if __name__ == "__main__":
    d = divipola()
    d.to_csv(BASE + "datos/divipola_centros_poblados_caldas.csv", sep=";", index=False)
    g = reps()
    g.to_csv(BASE + "datos/reps_caldas_consulta_agrupada.csv", sep=";", index=False)
    agregar_reps(g).to_csv(BASE + "datos/reps_sedes_salud_caldas_por_municipio.csv", sep=";", index=False)
    import json
    with open(BASE + "datos/municipios_caldas_mgn2025.geojson", "w", encoding="utf8") as f:
        json.dump(municipios_mgn(), f, ensure_ascii=False)
    print(len(d), "centros poblados;", g.n.sum(), "sedes REPS en Caldas")
