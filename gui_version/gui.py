# app_stab_2fig.py
# GUI Streamlit : deux figures interactives pour l'analyse générale de stabilité.
# Dépendances: streamlit, numpy, matplotlib, + tes fonctions dans stab_fnc.py
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from libs import stab_fnc

import io
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# Fonctions utilisateur (adapter le chemin si besoin)
from libs.stab_fnc import (
    evaluate_stab_ImEx222,
    evaluate_stab_ImEx232,
)

# ---------- Helpers ----------

def binary_region(R):
    """|R|<=1 -> 0 ; |R|>1 -> 1 (nouveau tableau)."""
    out = np.zeros_like(R, dtype=np.uint8)
    out[np.abs(R) > 1] = 1
    return out

def make_grid(xmin, xmax, ymin, ymax, ntps):
    """Grille complexe Z = X + iY à partir de bornes et ntps."""
    xr = np.linspace(xmin, xmax, ntps)
    yi = 1j * np.linspace(ymin, ymax, ntps)
    X, Y = np.meshgrid(xr, yi)
    Z = X + Y
    return xr, yi, X, Y, Z

def plot_contour(ax, X, Y, Rbin, edge_color, fill_color=(1, 0, 0, .12), lw=2):
    """Zone + frontière, sans annotation sur la courbe."""
    ax.contourf(X, Y, Rbin, levels=1, colors=[(1, 1, 1, 0), fill_color])
    ax.contour(X, Y, Rbin, levels=1, colors=[edge_color], linewidths=lw)
    ax.grid(which="both", color="k")

def parse_list(text):
    """'a, b, c' -> [float,...] ; ignore les items invalides."""
    if not text.strip():
        return []
    vals = []
    for p in text.split(","):
        p = p.strip()
        try:
            vals.append(float(p))
        except ValueError:
            pass
    return vals

METHODS = {
    "ImEx222": evaluate_stab_ImEx222,
    "ImEx232": evaluate_stab_ImEx232,
}

PALETTE = [
    (0, 0, 1, 1.0),
    (0, 1, 0, 1.0),
    (1, 0, 0, 1.0),
    (1, 0, 1, 1.0),
    (0, .5, 1, 1.0),
    (1, .5, 0, 1.0),
]

# ---------- UI ----------

st.set_page_config(page_title="Stabilité ImEx — 2 figures", layout="wide")
st.title("Analyse de stabilité ImEx — deux figures")

# Paramètres globaux des grilles
st.sidebar.header("Grilles")
ntps = st.sidebar.slider("Résolution par axe (ntps)", 100, 1200, 600, step=50)
dpi  = st.sidebar.slider("DPI", 100, 400, 250, step=50)
alpha_fill = st.sidebar.slider("Opacité remplissage", 0.0, 1.0, 0.12, step=0.02)
lw = st.sidebar.slider("Épaisseur contours", 0.5, 5.0, 2.0, step=0.5)

# Bornes Z_E
st.sidebar.subheader("Bornes Z_E")
ze1, ze2 = st.sidebar.columns(2)
with ze1: Z_E_xmin = st.number_input("min réel", value=-20.0, key="ze_xmin")
with ze2: Z_E_xmax = st.number_input("max réel", value=2.0, key="ze_xmax")
ze3, ze4 = st.sidebar.columns(2)
with ze3: Z_E_ymin = st.number_input("min imag", value=-20.0, key="ze_ymin")
with ze4: Z_E_ymax = st.number_input("max imag", value=20.0, key="ze_ymax")

# Bornes Z_I
st.sidebar.subheader("Bornes Z_I")
zi1, zi2 = st.sidebar.columns(2)
with zi1: Z_I_xmin = st.number_input("min réel", value=-20.0, key="zi_xmin")
with zi2: Z_I_xmax = st.number_input("max réel", value=2.0, key="zi_xmax")
zi3, zi4 = st.sidebar.columns(2)
with zi3: Z_I_ymin = st.number_input("min imag", value=-20.0, key="zi_ymin")
with zi4: Z_I_ymax = st.number_input("max imag", value=20.0, key="zi_ymax")

# Listes des valeurs fixées
st.sidebar.header("Valeurs fixées")
c1, c2 = st.sidebar.columns(2)
with c1:
    Z_alt_I_txt = st.text_input("Z_I (liste de réels)", "-0.5, -1.0, -2.0", key="zi_list")
with c2:
    Z_alt_E_txt = st.text_input("Z_E (liste de réels)", "-0.5, -1.0, -2.0", key="ze_list")
Z_alt_I_base = parse_list(Z_alt_I_txt)
Z_alt_E_base = parse_list(Z_alt_E_txt)

# Grilles
Z_E_real, Z_E_im, Z_E_r_grid, Z_E_i_grid, Z_E_grid = make_grid(
    Z_E_xmin, Z_E_xmax, Z_E_ymin, Z_E_ymax, ntps
)
Z_I_real, Z_I_im, Z_I_r_grid, Z_I_i_grid, Z_I_grid = make_grid(
    Z_I_xmin, Z_I_xmax, Z_I_ymin, Z_I_ymax, ntps
)

# ---------- Figure A (gauche) ----------

st.subheader("Figure A")
cfgA = st.columns(4)
with cfgA[0]:
    methA = st.selectbox("Méthode (A)", list(METHODS.keys()), index=0, key="methA")
with cfgA[1]:
    zi_imag_A = st.checkbox("Fixer Z_I imaginaire pur (A)", value=False, key="zi_imag_A")
with cfgA[2]:
    ze_imag_A = st.checkbox("Fixer Z_E imaginaire pur (A)", value=False, key="ze_imag_A")
with cfgA[3]:
    pass

figA, axA = plt.subplots(1, 2, figsize=(20, 12), constrained_layout=True, dpi=dpi)

# Panel A1 : plan Z_E avec Z_I fixé (réel ou imaginaire)
legend_A1 = []
for idx, zI in enumerate(Z_alt_I_base):
    color = PALETTE[idx % len(PALETTE)]
    zI_eff = 1j*zI if zi_imag_A else zI
    R = METHODS[methA](Z_E_grid, zI_eff)
    Rbin = binary_region(R)
    plot_contour(axA[0], Z_E_real, np.imag(Z_E_im), Rbin,
                 edge_color=color, fill_color=(1, 0, 0, alpha_fill), lw=lw)
    lab = fr"$Z_I={zI:.2f}j$" if zi_imag_A else fr"$Z_I={zI:.2f}$"
    legend_A1.append(Line2D([0],[0], color=color, lw=lw, label=lab))

axA[0].set_title(f"{methA} — plan $Z_E$")
axA[0].set_xlabel('real$(z_E)$'); axA[0].set_ylabel('im$(z_E)$')
axA[0].legend(handles=legend_A1, title="$Z_I$ fixé", loc="upper left")

# Panel A2 : plan Z_I avec Z_E fixé (réel ou imaginaire)
legend_A2 = []
for idx, zE in enumerate(Z_alt_E_base):
    color = PALETTE[idx % len(PALETTE)]
    zE_eff = 1j*zE if ze_imag_A else zE
    R = METHODS[methA](zE_eff, Z_I_grid)
    Rbin = binary_region(R)
    plot_contour(axA[1], Z_I_real, np.imag(Z_I_im), Rbin,
                 edge_color=color, fill_color=(1, 0, 0, alpha_fill), lw=lw)
    lab = fr"$Z_E={zE:.2f}j$" if ze_imag_A else fr"$Z_E={zE:.2f}$"
    legend_A2.append(Line2D([0],[0], color=color, lw=lw, label=lab))

axA[1].set_title(f"{methA} — plan $Z_I$")
axA[1].set_xlabel('real$(z_I)$'); axA[1].set_ylabel('im$(z_I)$')
axA[1].legend(handles=legend_A2, title="$Z_E$ fixé", loc="upper left")

st.pyplot(figA)
bufA_png = io.BytesIO(); figA.savefig(bufA_png, format="png", dpi=dpi, bbox_inches="tight")
st.download_button("Télécharger Figure A (PNG)", data=bufA_png.getvalue(),
                   file_name="figure_A.png", mime="image/png")
bufA_pdf = io.BytesIO(); figA.savefig(bufA_pdf, format="pdf", bbox_inches="tight")
st.download_button("Télécharger Figure A (PDF)", data=bufA_pdf.getvalue(),
                   file_name="figure_A.pdf", mime="application/pdf")

# ---------- Figure B (droite) ----------

st.subheader("Figure B")
cfgB = st.columns(4)
with cfgB[0]:
    methB = st.selectbox("Méthode (B)", list(METHODS.keys()), index=1, key="methB")
with cfgB[1]:
    zi_imag_B = st.checkbox("Fixer Z_I imaginaire pur (B)", value=False, key="zi_imag_B")
with cfgB[2]:
    ze_imag_B = st.checkbox("Fixer Z_E imaginaire pur (B)", value=False, key="ze_imag_B")
with cfgB[3]:
    pass

figB, axB = plt.subplots(1, 2, figsize=(20, 12), constrained_layout=True, dpi=dpi)

# Panel B1 : plan Z_E avec Z_I fixé
legend_B1 = []
for idx, zI in enumerate(Z_alt_I_base):
    color = PALETTE[idx % len(PALETTE)]
    zI_eff = 1j*zI if zi_imag_B else zI
    R = METHODS[methB](Z_E_grid, zI_eff)
    Rbin = binary_region(R)
    plot_contour(axB[0], Z_E_real, np.imag(Z_E_im), Rbin,
                 edge_color=color, fill_color=(1, 0, 0, alpha_fill), lw=lw)
    lab = fr"$Z_I={zI:.2f}j$" if zi_imag_B else fr"$Z_I={zI:.2f}$"
    legend_B1.append(Line2D([0],[0], color=color, lw=lw, label=lab))

axB[0].set_title(f"{methB} — plan $Z_E$")
axB[0].set_xlabel('real$(z_E)$'); axB[0].set_ylabel('im$(z_E)$')
axB[0].legend(handles=legend_B1, title="$Z_I$ fixé", loc="upper left")

# Panel B2 : plan Z_I avec Z_E fixé
legend_B2 = []
for idx, zE in enumerate(Z_alt_E_base):
    color = PALETTE[idx % len(PALETTE)]
    zE_eff = 1j*zE if ze_imag_B else zE
    R = METHODS[methB](zE_eff, Z_I_grid)
    Rbin = binary_region(R)
    plot_contour(axB[1], Z_I_real, np.imag(Z_I_im), Rbin,
                 edge_color=color, fill_color=(1, 0, 0, alpha_fill), lw=lw)
    lab = fr"$Z_E={zE:.2f}j$" if ze_imag_B else fr"$Z_E={zE:.2f}$"
    legend_B2.append(Line2D([0],[0], color=color, lw=lw, label=lab))

axB[1].set_title(f"{methB} — plan $Z_I$")
axB[1].set_xlabel('real$(z_I)$'); axB[1].set_ylabel('im$(z_I)$')
axB[1].legend(handles=legend_B2, title="$Z_E$ fixé", loc="upper left")

st.pyplot(figB)
bufB_png = io.BytesIO(); figB.savefig(bufB_png, format="png", dpi=dpi, bbox_inches="tight")
st.download_button("Télécharger Figure B (PNG)", data=bufB_png.getvalue(),
                   file_name="figure_B.png", mime="image/png")
bufB_pdf = io.BytesIO(); figB.savefig(bufB_pdf, format="pdf", bbox_inches="tight")
st.download_button("Télécharger Figure B (PDF)", data=bufB_pdf.getvalue(),
                   file_name="figure_B.pdf", mime="application/pdf")
