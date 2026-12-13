# Análisis estadístico de heurísticas para rutas de cobertura de unidades móviles de salud en Caldas

**Trabajo final · Especialización en Estadística (énfasis en Ciencia de Datos)**
Universidad Nacional de Colombia, sede Manizales · Facultad de Ciencias Exactas y Naturales
Autor: **Jabes Esteban Monroy Becerra** · diciembre de 2026

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JabesMonroy/Analisis-estadistico-de-heuristicas-para-rutas-de-cobertura-de-unidades-moviles-de-salud-en-Caldas/blob/main/cuaderno/Trabajo_final_CTP_Caldas.ipynb)

📄 Documento completo: [`documento/Trabajo_final_CTP_Caldas.pdf`](documento/Trabajo_final_CTP_Caldas.pdf)

---

## ¿De qué trata?

Una unidad móvil de salud sale de una base y debe dejar a **toda** localidad a no más de *r* kilómetros de alguna parada. ¿Qué paradas elegir y en qué orden visitarlas para que el recorrido sea lo más corto posible? Este es el **problema del tour de cobertura** (CTP, *Covering Tour Problem*).

El trabajo lo estudia con datos reales de Caldas, Colombia:

- **201 centros poblados** del departamento (DIVIPOLA, DANE).
- **Sedes de prestadores de salud** por municipio (REPS, Ministerio de Salud y Protección Social).

## Preguntas y resultados principales

| Pregunta | Método | Resultado |
|---|---|---|
| P1. ¿Las localidades están repartidas al azar? | Índice de Clark–Evans con prueba Monte Carlo | No: están agrupadas (R = 0,81; p ≤ 0,001). |
| ¿Cuántas paradas se necesitan para cubrir el departamento? | Programación entera (mínimo exacto) | 67 paradas con r = 5 km y 13 con r = 15 km. Ampliar el radio rinde cada vez menos. |
| P2. ¿Influyen la selección de paradas y el ruteo en la longitud? | ANOVA factorial en bloques (2 160 corridas) y prueba de Friedman | Sí. El ruteo pesa más (η²ₚ = 0,33) que la selección (η²ₚ = 0,08). |
| P3. ¿El efecto depende del radio y del tamaño? | Interacciones del ANOVA | Sí: el buen ruteo ahorra 3,7 % (18,2 km) con r = 5 km y 1,1 % con 15 km. |
| P4. ¿El mínimo de paradas da la ruta más corta? | Wilcoxon pareado y prueba de equivalencia (TOST) | No necesariamente: la heurística voraz con eliminación (S3) es equivalente al mínimo exacto desempatado y queda a menos de 3,1 % del óptimo en seis casos municipales. |

Los análisis complementarios (función L de Ripley, conglomerados de Ward, modelo lineal mixto, perfiles de desempeño, ley de escala y modelo de Poisson) están en el anexo A del documento.

## Métodos comparados

| Código | Selección de paradas |
|---|---|
| S1 | Voraz: agrega la localidad que cubre más localidades sin cubrir |
| S2 | Inserción por razón: cobertura nueva por kilómetro adicional |
| S3 | Voraz con eliminación de paradas redundantes |
| S4 | Mínimo exacto de paradas (CP-SAT) con desempate por cercanía a la base |

| Código | Ruteo |
|---|---|
| R1 | Vecino más cercano + 2-opt |
| R2 | Arco más barato + búsqueda local guiada (OR-Tools) |

## Estructura del repositorio

```
├── codigo/                  Guiones de Python, en orden de ejecución
│   ├── comun.py             Datos, distancias, heurísticas S1–S4 y R1–R2, óptimo exacto
│   ├── estilo.py            Estilo común de las figuras
│   ├── p0_descarga_datos.py Descarga desde la API de datos.gov.co (opcional)
│   ├── p1_analisis_base.py  Descriptivo, Clark–Evans, Ripley, regiones, Spearman
│   ├── p2_grafo_cobertura.py Grafo de cobertura y mínimo de paradas por radio
│   ├── p3_experimento.py    Experimento factorial (2 160 corridas)
│   ├── p3b_desempate.py     Sensibilidad de P4 a la elección del mínimo
│   ├── p4_modelos.py        ANOVA, Friedman, Wilcoxon, bootstrap, TOST y complementarios
│   └── p5_casos_reales.py   Rutas departamentales y óptimo exacto en Villamaría y Marmato
├── cuaderno/                Cuaderno de Jupyter/Colab con todo el análisis explicado paso a paso
├── datos/                   Datos de entrada (ya descargados)
├── resultados/              Tablas CSV, salidas de texto y figuras (fig/)
├── documento/               PDF del trabajo y fuentes en LaTeX
├── requirements.txt         Versiones exactas de los paquetes
└── LICENSE
```

## Cómo reproducir los resultados

### Opción 1: Google Colab (sin instalar nada)

Pulse el botón **Abrir en Colab** de arriba y ejecute *Entorno de ejecución → Ejecutar todas*. El cuaderno trae los datos y las corridas del experimento ya calculadas, y tarda unos 5 minutos. Reproduce el cuerpo del documento; los análisis complementarios del anexo A se reproducen con los guiones de `codigo/`.

### Opción 2: en su computador

Requiere Python 3.13.

```bash
git clone https://github.com/JabesMonroy/Analisis-estadistico-de-heuristicas-para-rutas-de-cobertura-de-unidades-moviles-de-salud-en-Caldas.git
cd Analisis-estadistico-de-heuristicas-para-rutas-de-cobertura-de-unidades-moviles-de-salud-en-Caldas
python -m venv .venv
source .venv/bin/activate          # En Windows: .venv\Scripts\activate
pip install -r requirements.txt

cd codigo
python p1_analisis_base.py
python p2_grafo_cobertura.py
python p3_experimento.py           # el paso más largo
python p3b_desempate.py
python p4_modelos.py
python p5_casos_reales.py
```

Los resultados se escriben en `resultados/`. `p0_descarga_datos.py` solo es necesario si se quieren volver a descargar los datos; los archivos de `datos/` son el resultado exacto de esas consultas (12 y 13 de diciembre de 2026).

**Todo es determinista:** semillas fijas, CP-SAT con un solo hilo y búsqueda local detenida por número de soluciones (no por tiempo). Con las versiones de `requirements.txt` se obtienen exactamente las cifras del documento.

### Compilar el documento

```bash
cd documento/latex
latexmk -pdf main.tex              # pdflatex + biber (biblatex-apa)
```

## Fuentes de datos

| Fuente | Conjunto | Enlace |
|---|---|---|
| DANE | DIVIPOLA – Códigos de cabeceras y centros poblados | https://www.datos.gov.co/d/xaxy-8nri |
| Ministerio de Salud y Protección Social | Registro Especial de Prestadores de Servicios de Salud (REPS) | https://www.datos.gov.co/d/c36g-9fc2 |
| DANE | Marco Geoestadístico Nacional 2025, municipios (solo para los mapas) | https://geoportal.dane.gov.co |

Los datos son de las entidades que los publican y se redistribuyen aquí solo para reproducir el análisis.

## Licencia

El código se publica bajo la licencia MIT (ver [`LICENSE`](LICENSE)). El documento y las figuras son autoría de Jabes Esteban Monroy Becerra. El escudo de la Universidad Nacional de Colombia pertenece a la Universidad.

## Cómo citar

Monroy Becerra, J. E. (2026). *Análisis estadístico de heurísticas para rutas de cobertura de unidades móviles de salud en Caldas* [Trabajo final de especialización, Universidad Nacional de Colombia, sede Manizales].
