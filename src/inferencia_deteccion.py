"""
inferencia_deteccion.py - Script de inferencia del módulo de detección (Sección V-D).

Carga el Random Forest y el Isolation Forest serializados y clasifica cada
registro nuevo del módulo de extracción como normal / pppoe_spoof / pmkid,
añadiendo la confianza y la marca de anomalía.

Uso:
  python inferencia_deteccion.py --entrada data/nuevos.csv --salida data/predicciones.csv
"""
import argparse

import joblib
import numpy as np
import pandas as pd

from config import CLASES, FEATURES, MODELO_DETECCION


class Detector:
    def __init__(self):
        self.rf = joblib.load(MODELO_DETECCION)
        self.iso = joblib.load(MODELO_DETECCION.with_name("modelo_anomalias.pkl"))
        self.orden = [list(self.rf.classes_).index(c) for c in CLASES]

    def clasificar(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[FEATURES].astype(float)
        proba = self.rf.predict_proba(X)[:, self.orden]
        out = df.copy()
        out["prediccion"] = np.array(CLASES)[proba.argmax(1)]
        out["confianza"] = proba.max(1).round(4)
        for k, c in enumerate(CLASES):
            out[f"p_{c}"] = proba[:, k].round(4)
        out["anomalia"] = self.iso.predict(X) == -1
        return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--entrada", required=True)
    ap.add_argument("--salida", required=True)
    a = ap.parse_args()
    res = Detector().clasificar(pd.read_csv(a.entrada))
    res.to_csv(a.salida, index=False)
    print(res["prediccion"].value_counts().to_string())
