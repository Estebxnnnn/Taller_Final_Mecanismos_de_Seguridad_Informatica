"""
pronostico.py - Módulo de pronóstico basado en IA (Secciones IV-F y V-F).

1. Agrega el histórico de ataques confirmados por el detector en conteos por
   hora y por segmento (PPPoE/GPON y WiFi).
2. Divide la serie en entrenamiento (primeros 28 días) y prueba (últimos 7).
3. Evalúa con origen móvil (rolling origin): cada día de prueba se pronostican
   las 24 h siguientes usando sólo datos anteriores a ese día.
     - ARIMA (orden elegido por AIC, re-ajustado cada día)  -> línea base
     - LSTM de una capa (entrenada con el período de entrenamiento)
     - Referencias ingenuas: estacional (misma hora del día anterior) y
       perfil horario medio.
4. Métricas: MAE y RMSE horarios, MAE del total diario, exactitud del nivel de
   riesgo (bajo/medio/alto) y aciertos en las 6 horas de mayor riesgo.
5. Emite el pronóstico de las próximas 24 h como nivel de riesgo para el panel.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import CSV_HISTORICO, DIR_FIGURAS, DIR_RESULTADOS
from modelos_series import ARIMA, PronosticadorLSTM

plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False})
DIAS_PRUEBA = 7
SEGMENTOS = {"pppoe_spoof": "PPPoE/GPON", "pmkid": "WiFi (PMKID)"}
COL = {"Real": "#111827", "ARIMA": "#2563eb", "LSTM": "#d97706",
       "Ingenuo estacional": "#9ca3af", "Perfil horario": "#16a34a"}


def series_horarias():
    h = pd.read_csv(CSV_HISTORICO, parse_dates=["timestamp"])
    h = h[h.prediccion.isin(SEGMENTOS) & (h.confianza >= 0.6)]
    ini = h.timestamp.min().floor("D")
    fin = h.timestamp.max().ceil("D") - pd.Timedelta(hours=1)
    idx = pd.date_range(ini, fin, freq="h")
    return {c: h[h.prediccion == c].set_index("timestamp").resample("h").size()
            .reindex(idx, fill_value=0).astype(float) for c in SEGMENTOS}


def niveles(valores, q50, q85):
    return np.where(valores >= q85, "alto", np.where(valores >= q50, "medio", "bajo"))


def evaluar(serie, nombre_seg):
    corte = len(serie) - DIAS_PRUEBA * 24
    train = serie.iloc[:corte]
    q50, q85 = np.quantile(train, 0.5), np.quantile(train, 0.85)
    if q85 <= q50:
        q85 = q50 + 1
    arima0 = ARIMA.seleccionar(train.values)
    lstm = PronosticadorLSTM(n_h=16, epocas=60, semilla=1).fit(train)
    perfil = train.groupby([train.index.day_of_week >= 5, train.index.hour]).mean()

    preds = {k: [] for k in ("ARIMA", "LSTM", "Ingenuo estacional", "Perfil horario")}
    for d in range(DIAS_PRUEBA):
        t0 = corte + d * 24
        hist = serie.iloc[:t0]
        dia = serie.index[t0:t0 + 24]
        preds["ARIMA"].append(ARIMA(arima0.p, 0, arima0.q, arima0.s).fit(hist.values).pronosticar(24))
        preds["LSTM"].append(lstm.pronosticar(24, historia=hist))
        preds["Ingenuo estacional"].append(hist.values[-24:])
        preds["Perfil horario"].append(np.array([perfil.loc[(ts.day_of_week >= 5, ts.hour)] for ts in dia]))
    real = serie.iloc[corte:].values
    preds = {k: np.concatenate(v) for k, v in preds.items()}
    # Oráculo: intensidad real del simulador x tasa de detección observada.
    # No es un modelo: es la cota inferior de error alcanzable dada la
    # aleatoriedad (Poisson) de los conteos.
    ruta = CSV_HISTORICO.with_name("intensidad_real.csv")
    if ruta.exists():
        lam = pd.read_csv(ruta, parse_dates=["timestamp"])
        lam = lam[lam.segmento == ("wan" if nombre_seg.startswith("PPPoE") else "wifi")].set_index("timestamp")["lambda"]
        tasa = train.sum() / lam.reindex(train.index).sum()
        preds["Oráculo (λ real)"] = lam.reindex(serie.index[corte:]).values * tasa

    met = {}
    nivel_real = niveles(real, q50, q85)
    for k, p in preds.items():
        err = p - real
        nivel_p = niveles(p, q50, q85)
        top_hits = []
        for d in range(DIAS_PRUEBA):
            s = slice(d * 24, d * 24 + 24)
            top_hits.append(len(set(np.argsort(-p[s])[:6]) & set(np.argsort(-real[s])[:6])) / 6)
        alto_r, alto_p = nivel_real == "alto", nivel_p == "alto"
        met[k] = {
            "MAE_horario": round(float(np.abs(err).mean()), 4),
            "RMSE_horario": round(float(np.sqrt((err ** 2).mean())), 4),
            "MAE_total_diario": round(float(np.abs(p.reshape(-1, 24).sum(1) - real.reshape(-1, 24).sum(1)).mean()), 3),
            "exactitud_nivel_riesgo": round(float((nivel_p == nivel_real).mean()), 4),
            "recall_horas_alto_riesgo": round(float(alto_p[alto_r].mean()) if alto_r.any() else float("nan"), 4),
            "precision_horas_alto_riesgo": round(float(alto_r[alto_p].mean()) if alto_p.any() else float("nan"), 4),
            "aciertos_top6_horas": round(float(np.mean(top_hits)), 4),
        }
    info = {"segmento": nombre_seg, "orden_arima": repr(arima0), "backend_arima": arima0.backend,
            "backend_lstm": lstm.backend, "umbral_medio": float(q50), "umbral_alto": float(q85),
            "perdida_lstm_final": round(float(lstm.hist[-1]), 5), "metricas": met}
    return info, preds, real, serie.index[corte:], arima0, lstm, (q50, q85)


def main():
    series = series_horarias()
    resumen, panel, detalle = {}, {}, []
    fig, axs = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for ax, (clase, nombre) in zip(axs, SEGMENTOS.items()):
        info, preds, real, idx, arima0, lstm, (q50, q85) = evaluar(series[clase], nombre)
        resumen[nombre] = info
        d = pd.DataFrame({"timestamp": idx, "segmento": nombre, "real": real})
        for k, v in preds.items():
            d[k] = np.round(v, 4)
        detalle.append(d)
        print(f"\n[pronostico] {nombre}: {info['orden_arima']} ({info['backend_arima']}), LSTM {info['backend_lstm']}")
        print(pd.DataFrame(info["metricas"]).T.to_string())

        ax.plot(idx, real, color=COL["Real"], lw=1.1, label="Real")
        for k in ("ARIMA", "LSTM"):
            ax.plot(idx, preds[k], color=COL[k], lw=1.2, label=k)
        ax.axhline(q85, ls=":", color="#dc2626", lw=0.8)
        ax.text(idx[0], q85 + 0.1, " umbral riesgo alto", color="#dc2626", fontsize=7)
        ax.set_title(f"{nombre}: ataques/hora – pronóstico 24 h con origen móvil (7 días de prueba)")
        ax.set_ylabel("ataques / hora"); ax.legend(ncol=3, fontsize=7.5, frameon=False, loc="upper right")

        # Pronóstico operativo de las próximas 24 h (modelo con menor MAE horario)
        mejor = min(("ARIMA", "LSTM"), key=lambda k: info["metricas"][k]["MAE_horario"])
        s = series[clase]
        f = (ARIMA(arima0.p, 0, arima0.q, arima0.s).fit(s.values).pronosticar(24) if mejor == "ARIMA"
             else lstm.pronosticar(24, historia=s))
        horas = pd.date_range(s.index[-1] + pd.Timedelta(hours=1), periods=24, freq="h")
        niv = niveles(f, q50, q85)
        total = float(f.sum())
        q_diario = np.quantile(s.resample("D").sum(), [0.5, 0.85])
        panel[nombre] = {
            "modelo": mejor,
            "ataques_esperados_24h": round(total, 1),
            "nivel_riesgo_24h": "alto" if total >= q_diario[1] else "medio" if total >= q_diario[0] else "bajo",
            "ventanas_alto_riesgo": [h.strftime("%Y-%m-%d %H:00") for h, n in zip(horas, niv) if n == "alto"],
            "por_hora": [{"hora": h.strftime("%Y-%m-%d %H:00"), "esperado": round(float(v), 2), "nivel": n}
                         for h, v, n in zip(horas, f, niv)],
        }
    fig.tight_layout(); fig.savefig(DIR_FIGURAS / "diag_pronostico_series.png"); plt.close(fig)

    # Mapa de calor hora x día de la semana (histórico) -> estacionalidad
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.2))
    dias = ["lun", "mar", "mié", "jue", "vie", "sáb", "dom"]
    for ax, (clase, nombre) in zip(axs, SEGMENTOS.items()):
        s = series[clase]
        m = s.groupby([s.index.day_of_week, s.index.hour]).mean().unstack()
        im = ax.imshow(m.values, aspect="auto", cmap="YlOrRd")
        ax.set_yticks(range(7), dias); ax.set_xticks(range(0, 24, 3)); ax.set_xlabel("hora del día")
        ax.set_title(f"{nombre}: media de ataques por hora"); fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout(); fig.savefig(DIR_FIGURAS / "diag_estacionalidad.png"); plt.close(fig)

    # Barras de error
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, (nombre, info) in zip(axs, resumen.items()):
        mm = pd.DataFrame(info["metricas"]).T[["MAE_horario", "RMSE_horario"]]
        mm.plot.bar(ax=ax, color=["#2563eb", "#93c5fd"], rot=0)
        ax.set_title(nombre); ax.tick_params(axis="x", labelsize=7); ax.legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(DIR_FIGURAS / "diag_errores_pronostico.png"); plt.close(fig)

    json.dump(resumen, open(DIR_RESULTADOS / "metricas_pronostico.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    pd.concat(detalle).to_csv(DIR_RESULTADOS / "pronostico_prueba_detalle.csv", index=False)
    json.dump(panel, open(DIR_RESULTADOS / "riesgo_proximas_24h.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("\n=== PANEL DE RIESGO – PRÓXIMAS 24 H ===")
    for nombre, p in panel.items():
        print(f"  {nombre:14s} riesgo {p['nivel_riesgo_24h'].upper():5s} | ~{p['ataques_esperados_24h']} ataques "
              f"esperados ({p['modelo']}) | ventanas alto riesgo: "
              f"{', '.join(v[-5:] for v in p['ventanas_alto_riesgo']) or 'ninguna'}")


if __name__ == "__main__":
    main()
