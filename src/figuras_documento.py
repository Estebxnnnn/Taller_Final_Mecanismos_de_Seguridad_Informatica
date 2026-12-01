"""
figuras_documento.py - Genera las figuras de la Sección VI (Discusión de
Resultados) del documento, con su misma numeración, a partir de los
resultados que producen los demás módulos.

  Fig. 6  Matrices de confusión (Random Forest frente a reglas estáticas)
  Fig. 7  Sensibilidad por variante de ataque
  Fig. 8  Detección de variantes no vistas en el entrenamiento
  Fig. 9  Distribución acumulada del tiempo hasta la contención
  Fig. 10 Pronóstico a 24 h frente a lo observado (7 días de prueba)

Salida: resultados/figuras/documento/figNN_*.pdf (vectorial, la que se inserta
en el documento) y .png (vista previa). Requiere haber ejecutado antes
entrenamiento_deteccion.py, pipeline.py y pronostico.py.
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager as fm
from matplotlib.patches import Patch  # noqa: F401  (disponible para leyendas)
from sklearn.metrics import confusion_matrix

from config import (CLASES, CSV_FEATURES, DIR_DATA, DIR_FIG_DOC, DIR_RESULTADOS, FEATURES,
                    MODELO_DETECCION)
from reglas_baseline import clasificar_reglas

# Tipografía serif con métricas de Times New Roman, como el documento
for f in fm.findSystemFonts():
    if "LiberationSerif" in f:
        fm.fontManager.addfont(f)
FUENTE = "Liberation Serif" if any("Liberation Serif" == x.name for x in fm.fontManager.ttflist) else "serif"
plt.rcParams.update({"font.family": FUENTE, "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42})
AZ, GR, GO, RO = "#1f4e9c", "#9aa3ad", "#3d4450", "#b23a3a"
ANCHO_COL, ANCHO_PAG = 3.4, 7.0          # pulgadas: una columna / ancho completo
ETIQ = ["Normal", "Supl. PPPoE", "PMKID"]
NOMBRE = {"hijack": "Secuestro Session-ID", "rogue_ac": "Concentrador falso",
          "onu_clone": "Clonación de ONU", "padi_flood": "Inundación PADI",
          "sigiloso_wan": "Sigilosa (PPPoE)", "rapido": "Solicitud rápida",
          "multi_bssid": "Barrido multi-BSSID", "sigiloso_wifi": "Sigilosa (WiFi)"}


def guardar(fig, nombre):
    fig.savefig(DIR_FIG_DOC / f"{nombre}.pdf")
    fig.savefig(DIR_FIG_DOC / f"{nombre}.png", dpi=200)
    plt.close(fig)
    print(f"[figuras] {nombre}")


def fig06_matrices():
    df = pd.read_csv(CSV_FEATURES)
    te = df.loc[pd.read_csv(DIR_DATA / "indices_prueba.csv").idx.values]
    y = te.etiqueta.values
    p_rf = joblib.load(MODELO_DETECCION).predict(te[FEATURES])
    p_rg = clasificar_reglas(te[FEATURES])
    fig, axs = plt.subplots(1, 2, figsize=(ANCHO_COL, 1.75))
    for ax, p, t in ((axs[0], p_rf, "(a) Random Forest"), (axs[1], p_rg, "(b) Reglas estáticas")):
        cm = confusion_matrix(y, p, labels=CLASES)
        n = cm / cm.sum(1, keepdims=True)
        ax.imshow(n, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=7.5,
                        color="white" if n[i, j] > .5 else "black")
        ax.set_xticks(range(3), ETIQ, fontsize=6.5)
        ax.set_yticks(range(3), ETIQ if ax is axs[0] else [""] * 3, fontsize=6.5)
        ax.set_title(t, fontsize=8); ax.set_xlabel("Clase predicha", fontsize=7)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
    axs[0].set_ylabel("Clase real", fontsize=7)
    fig.tight_layout(pad=0.3, w_pad=0.6)
    guardar(fig, "fig06_matrices_confusion")


def fig07_variantes():
    v = pd.read_csv(DIR_RESULTADOS / "recall_por_variante.csv").set_index("variante")
    orden = ["sigiloso_wan", "rogue_ac", "hijack", "onu_clone", "padi_flood",
             "sigiloso_wifi", "rapido", "multi_bssid"]
    v = v.loc[orden]
    fig, ax = plt.subplots(figsize=(ANCHO_COL, 2.3))
    yy = np.arange(len(v))[::-1]
    ax.barh(yy + 0.19, v.recall_rf * 100, 0.38, color=AZ, label="Random Forest")
    ax.barh(yy - 0.19, v.recall_reglas * 100, 0.38, color=GR, label="Reglas estáticas")
    for k, (a, b) in enumerate(zip(v.recall_rf, v.recall_reglas)):
        ax.text(a * 100 + 1, yy[k] + 0.19, f"{a * 100:.0f}", va="center", fontsize=6.5)
        ax.text(b * 100 + 1, yy[k] - 0.19, f"{b * 100:.0f}", va="center", fontsize=6.5, color=GO)
    ax.set_yticks(yy, [NOMBRE[i] for i in v.index]); ax.set_xlim(0, 112)
    ax.set_xlabel("Sensibilidad (%)")
    ax.axhline(2.5, color="#bbbbbb", lw=0.6, ls="--")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2)
    fig.tight_layout(pad=0.3)
    guardar(fig, "fig07_sensibilidad_por_variante")


def fig08_no_vistas():
    L = pd.read_csv(DIR_RESULTADOS / "generalizacion_variantes_no_vistas.csv").set_index("variante_no_vista")
    orden = ["onu_clone", "padi_flood", "rogue_ac", "hijack", "sigiloso_wan",
             "rapido", "multi_bssid", "sigiloso_wifi"]
    L = L.loc[orden]
    M = L[["detectada_como_ataque", "isolation_forest_detecta", "hibrido_detecta",
           "reglas_detectada"]].values * 100
    fig, ax = plt.subplots(figsize=(ANCHO_COL, 2.55))
    ax.imshow(M, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=7,
                    color="white" if M[i, j] > 55 else "black")
    ax.set_xticks(range(4), ["Random\nForest", "Isolation\nForest", "Híbrido\nRF + IF", "Reglas\nestáticas"])
    ax.xaxis.tick_top(); ax.set_yticks(range(len(L)), [NOMBRE[i] for i in L.index])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0); ax.axhline(4.5, color="white", lw=2)
    fig.tight_layout(pad=0.3)
    guardar(fig, "fig08_variantes_no_vistas")


def fig09_tiempo_respuesta():
    t = pd.read_csv(DIR_RESULTADOS / "tiempo_respuesta_detalle.csv")
    n = len(t)
    fig, ax = plt.subplots(figsize=(ANCHO_COL, 2.0))
    for col, c, lab, ls in (("t_ia_s", AZ, "Asistida por IA", "-"), ("t_reglas_s", GO, "Reglas estáticas", "--"),
                            ("t_manual_s", RO, "Manual", ":")):
        s = np.sort(t[col].values) / 60
        ax.plot(s, np.arange(1, n + 1) / n * 100, color=c, lw=1.3, ls=ls, label=lab)
    ax.set_xscale("log"); ax.axvline(2, color="#bbbbbb", lw=0.6)
    ax.text(2.15, 4, "2 min", fontsize=6.5, color=GO)
    ax.set_xlabel("Tiempo hasta la contención (min, escala logarítmica)")
    ax.set_ylabel("Ataques contenidos (%)")
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(0.0, 0.62)); ax.set_ylim(0, 102)
    fig.tight_layout(pad=0.3)
    guardar(fig, "fig09_tiempo_respuesta")


def fig10_pronostico():
    d = pd.read_csv(DIR_RESULTADOS / "pronostico_prueba_detalle.csv", parse_dates=["timestamp"])
    fig, axs = plt.subplots(1, 2, figsize=(ANCHO_PAG, 1.95))
    for ax, (seg, tit) in zip(axs, (("PPPoE/GPON", "(a) PPPoE/GPON"), ("WiFi (PMKID)", "(b) WiFi (PMKID)"))):
        s = d[d.segmento == seg].reset_index(drop=True)
        h = np.arange(len(s))
        ax.bar(h, s.real, width=1.0, color="#d5d9de", label="Observado")
        ax.plot(h, s["LSTM"], color=AZ, lw=1.1, label="LSTM")
        ax.plot(h, s["ARIMA"], color=GO, lw=0.9, ls="--", label="ARIMA")
        if "Oráculo (λ real)" in s:
            ax.plot(h, s["Oráculo (λ real)"], color=RO, lw=0.8, ls=":", label="Oráculo (λ real)")
        ax.set_xticks(range(0, len(s) + 1, 24), [f"d{k + 1}" if k < len(s) // 24 else ""
                                                  for k in range(len(s) // 24 + 1)])
        ax.set_xlim(-1, len(s)); ax.set_title(tit, fontsize=8.5); ax.set_ylabel("Ataques por hora")
        ax.set_xlabel("Día del conjunto de prueba")
    axs[1].legend(frameon=False, ncol=2, loc="upper right", fontsize=7)
    fig.tight_layout(pad=0.6, w_pad=1.2)
    guardar(fig, "fig10_pronostico")


if __name__ == "__main__":
    fig06_matrices(); fig07_variantes(); fig08_no_vistas(); fig09_tiempo_respuesta(); fig10_pronostico()
    print("[figuras] ->", DIR_FIG_DOC)
