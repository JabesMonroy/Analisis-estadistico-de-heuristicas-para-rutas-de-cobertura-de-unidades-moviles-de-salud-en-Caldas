"""Estilo común de las figuras.

Decisiones de formato (para que las figuras se lean igual que el documento):
- Tipografía con serifa tipo Times, como la del texto (Liberation Serif o Times New Roman).
- Coma decimal en ejes y anotaciones (norma del español), mediante `num()`
  y un formateador de ejes que se aplica al guardar.
- Cada figura se dibuja a su tamaño final (ANCHO = ancho del texto en LaTeX),
  así la letra impresa queda entre 8 y 10 pt.
- Sin título general dentro de la imagen: el título va en el documento (APA 7).
- Paleta categórica validada para daltonismo.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon
from matplotlib.ticker import ScalarFormatter

AZUL, NARANJA, AGUAMARINA, AMARILLO = "#257de0", "#f47230", "#00b894", "#f2a600"
MAGENTA, VERDE, VIOLETA, ROJO = "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"
GRIS, GRIS_CLARO, TEXTO = "#8c8c8c", "#d9d9d9", "#191919"
CATEG = [AZUL, NARANJA, AGUAMARINA, AMARILLO, MAGENTA, VERDE, VIOLETA, ROJO]

ANCHO = 6.3  # pulgadas: ancho del bloque de texto del documento (16 cm)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Liberation Serif", "Times New Roman", "TeX Gyre Termes", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.titleweight": "normal",
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.edgecolor": "#666666",
        "axes.labelcolor": TEXTO,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.6,
        "xtick.color": "#444444",
        "ytick.color": "#444444",
        "legend.frameon": False,
        "legend.fontsize": 8,
        "lines.linewidth": 1.6,
        "axes.axisbelow": True,
        "axes.unicode_minus": True,
        "savefig.bbox": "tight",
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
    }
)


def num(x, dec=1, miles=True):
    """Número con coma decimal y espacio fino para los miles: 1234.5 -> '1 234,5'."""
    s = f"{x:,.{dec}f}" if miles else f"{x:.{dec}f}"
    return s.replace(",", "\u2009").replace(".", ",")


class FormatoComa(ScalarFormatter):
    """Formateador de ejes que escribe la coma decimal."""

    def __call__(self, x, pos=None):
        return super().__call__(x, pos).replace(".", ",")


def _coma_en_ejes(fig):
    for ax in fig.axes:
        for eje in (ax.xaxis, ax.yaxis):
            if type(eje.get_major_formatter()) is ScalarFormatter:
                eje.set_major_formatter(FormatoComa())


def guardar(fig, ruta_sin_ext):
    """Guarda en PDF (vectorial, para LaTeX) y PNG (vista rápida) con coma decimal."""
    _coma_en_ejes(fig)
    fig.savefig(ruta_sin_ext + ".pdf")
    fig.savefig(ruta_sin_ext + ".png", dpi=200)
    plt.close(fig)


def panel(ax, letra, texto=None):
    """Rótulo «(a)» del panel, con un subtítulo breve opcional."""
    rotulo = f"({letra})" + (f" {texto}" if texto else "")
    ax.set_title(rotulo, loc="left", fontsize=9, pad=4)


# --------------------------------------------------------------------------
# Cartografía: límites municipales del Marco Geoestadístico Nacional (DANE)
# --------------------------------------------------------------------------
def municipios(base):
    """Polígonos simplificados de los 27 municipios de Caldas (MGN 2025, DANE)."""
    with open(os.path.join(base, "datos", "municipios_caldas_mgn2025.geojson"), encoding="utf8") as f:
        return json.load(f)["features"]


def dibujar_municipios(ax, base, relleno="#f6f6f6", borde="#a6a6a6", resaltar=None):
    """Dibuja los municipios; `resaltar` (código DANE) se pinta con borde oscuro."""
    for ft in municipios(base):
        res = resaltar is not None and ft["properties"]["MPIO_CDPMP"] == resaltar
        for anillo in ft["geometry"]["coordinates"]:
            ax.add_patch(Polygon(anillo, closed=True, facecolor="#eeeeee" if res else relleno,
                                 edgecolor="#555555" if res else borde, lw=0.9 if res else 0.5, zorder=0))


def ejes_mapa(ax, lon=(-75.98, -74.62), lat=(4.70, 5.80)):
    """Encuadre de un mapa con la proporción correcta a esa latitud y sin ejes."""
    ax.set_xlim(*lon)
    ax.set_ylim(*lat)
    ax.set_aspect(1 / np.cos(np.radians(np.mean(lat))))
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def barra_escala(ax, km=20, x=0.04, y=0.05, norte=True):
    """Barra de escala en km (abajo a la izquierda) y flecha de norte (arriba a la derecha)."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    lat = (y0 + y1) / 2
    lx, ly = x0 + x * (x1 - x0), y0 + y * (y1 - y0)
    dlon = km / (111.32 * np.cos(np.radians(lat)))
    ax.plot([lx, lx + dlon], [ly, ly], color=TEXTO, lw=2.2, solid_capstyle="butt", zorder=8)
    ax.text(lx + dlon / 2, ly + 0.015 * (y1 - y0), f"{km} km", ha="center", va="bottom", fontsize=7.5, zorder=8)
    if norte:
        nx, ny = x0 + 0.04 * (x1 - x0), y0 + 0.83 * (y1 - y0)
        ax.annotate("N", xy=(nx, ny + 0.10 * (y1 - y0)), xytext=(nx, ny), ha="center", va="top", fontsize=8,
                    arrowprops=dict(arrowstyle="-|>", color=TEXTO, lw=1), zorder=8)
