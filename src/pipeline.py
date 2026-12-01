"""
pipeline.py - Flujo de trabajo integrado (Sección V-G).

  (1) captura continua -> (2) extracción de características -> (3) detección
  en tiempo casi real -> (4) si es ataque: mitigación + registro en el
  histórico -> (5) el pronóstico se recalcula de forma asíncrona a partir
  del histórico (pronostico.py).

Este script reproduce los pasos 3-4 sobre la línea de tiempo completa del
laboratorio (data/eventos_features.csv), en orden cronológico, y además
evalúa el criterio 2 del proyecto: reducción del tiempo de respuesta de la
mitigación asistida por IA frente a reglas estáticas y respuesta manual.
"""
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import CSV_FEATURES, CSV_HISTORICO, DIR_DATA, DIR_FIGURAS, DIR_RESULTADOS, SEMILLA
from inferencia_deteccion import Detector
from mitigacion import LOG_ALERTAS, LOG_COMANDOS, MotorMitigacion
from reglas_baseline import clasificar_reglas

plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False})
rng = np.random.default_rng(SEMILLA)

# Supuestos de tiempos del laboratorio (segundos) – ver documento, Sección VI-D
VENTANA_CAPTURA = 60          # rotación de PCAP / ventana de agregación
EJECUCION_CMD = (0.2, 1.5)    # accel-cmd / ebtables / hostapd_cli
MANUAL_DETECCION_MEDIANA = 25 * 60
MANUAL_DETECCION_SIGMA = 0.6
MANUAL_ACCION = (3 * 60, 10 * 60)


def ejecutar_flujo():
    for f in (LOG_ALERTAS, LOG_COMANDOS):
        f.unlink(missing_ok=True)
    df = pd.read_csv(CSV_FEATURES, parse_dates=["timestamp"]).sort_values("timestamp")
    det = Detector()
    motor = MotorMitigacion()

    t0 = time.perf_counter()
    pred = det.clasificar(df)
    lat_det_ms = (time.perf_counter() - t0) / len(df) * 1000

    t1 = time.perf_counter()
    decisiones = []
    for r in pred.itertuples(index=False):
        reg = r._asdict()
        ev = motor.procesar(reg, r.prediccion, r.confianza, bool(r.anomalia),
                            ahora=r.timestamp.timestamp())
        decisiones.append(ev["accion"] if ev else "ninguna")
    lat_mit_ms = (time.perf_counter() - t1) / len(df) * 1000
    pred["accion"] = decisiones

    hist = pred[pred.prediccion != "normal"][["timestamp", "mac_origen", "segmento_wifi", "prediccion",
                                               "confianza", "accion", "etiqueta"]]
    hist.to_csv(CSV_HISTORICO, index=False)
    pred.to_csv(DIR_DATA / "predicciones_linea_tiempo.csv", index=False)
    resumen = {
        "registros_procesados": int(len(df)),
        "latencia_deteccion_ms_por_registro": round(lat_det_ms, 4),
        "latencia_motor_mitigacion_ms_por_registro": round(lat_mit_ms, 4),
        "acciones": pd.Series(decisiones).value_counts().to_dict(),
        "alertas_por_prioridad": pd.Series([a["prioridad"] for a in motor.acciones]).value_counts().to_dict(),
        "recomendacion_rotacion_psk": motor.psk_rotacion_recomendada,
        "eventos_en_historico": int(len(hist)),
    }
    print(json.dumps(resumen, indent=2, ensure_ascii=False))
    return pred, resumen, (lat_det_ms + lat_mit_ms) / 1000


def evaluar_tiempo_respuesta(pred, lat_s):
    """Criterio 2: tiempo hasta la contención para cada ataque del conjunto de prueba."""
    idx_te = pd.read_csv(DIR_DATA / "indices_prueba.csv").idx.values
    df = pd.read_csv(CSV_FEATURES, parse_dates=["timestamp"])
    te = df.loc[idx_te]
    ataques = te[te.etiqueta != "normal"]
    p = pred.set_index(pred.index).loc[ataques.index]
    reglas = clasificar_reglas(ataques)
    n = len(ataques)

    espera = rng.uniform(0, VENTANA_CAPTURA, n)
    ejec = rng.uniform(*EJECUCION_CMD, n)
    manual = rng.lognormal(np.log(MANUAL_DETECCION_MEDIANA), MANUAL_DETECCION_SIGMA, n) + rng.uniform(*MANUAL_ACCION, n)
    auto = espera + lat_s + ejec

    ia_ok = (p.prediccion.values == ataques.etiqueta.values) & (p.confianza.values >= 0.85)
    ia_alerta = (p.prediccion.values != "normal") | p.anomalia.values
    # Si la IA sólo alerta (confianza media o anomalía) el operador actúa rápido sobre la alerta
    t_ia = np.where(ia_ok, auto, np.where(ia_alerta, espera + rng.uniform(*MANUAL_ACCION, n), manual))
    t_reglas = np.where(reglas == ataques.etiqueta.values, auto, manual)
    t_manual = manual

    filas = []
    for nombre, t in (("Mitigación asistida por IA", t_ia), ("Reglas estáticas", t_reglas),
                      ("Respuesta manual", t_manual)):
        filas.append({"esquema": nombre, "ataques": n,
                      "MTTR_media_s": round(float(t.mean()), 1),
                      "mediana_s": round(float(np.median(t)), 1),
                      "p90_s": round(float(np.quantile(t, 0.9)), 1),
                      "contenidos_<2min_%": round(float((t < 120).mean() * 100), 1)})
    res = pd.DataFrame(filas)
    res.to_csv(DIR_RESULTADOS / "tiempo_respuesta.csv", index=False)
    pd.DataFrame({"idx": ataques.index, "clase": ataques.etiqueta.values,
                  "t_ia_s": t_ia.round(3), "t_reglas_s": t_reglas.round(3),
                  "t_manual_s": t_manual.round(3)}).to_csv(
        DIR_RESULTADOS / "tiempo_respuesta_detalle.csv", index=False)
    print(res.to_string(index=False))

    fig, ax = plt.subplots(figsize=(7, 3.6))
    for (nombre, t), c in zip((("Mitigación asistida por IA", t_ia), ("Reglas estáticas", t_reglas),
                               ("Respuesta manual", t_manual)), ("#2563eb", "#9ca3af", "#dc2626")):
        s = np.sort(t) / 60
        ax.plot(s, np.arange(1, n + 1) / n, color=c, lw=1.6, label=nombre)
    ax.set_xscale("log"); ax.set_xlabel("Tiempo hasta la contención (min, escala log)")
    ax.set_ylabel("Fracción de ataques contenidos"); ax.axvline(2, ls=":", color="#6b7280", lw=0.8)
    ax.set_title("Función de distribución del tiempo de respuesta"); ax.legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(DIR_FIGURAS / "diag_tiempo_respuesta.png"); plt.close(fig)
    return res


if __name__ == "__main__":
    pred, resumen, lat = ejecutar_flujo()
    res = evaluar_tiempo_respuesta(pred, lat)
    resumen["tiempo_respuesta"] = res.to_dict(orient="records")
    json.dump(resumen, open(DIR_RESULTADOS / "metricas_mitigacion.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
