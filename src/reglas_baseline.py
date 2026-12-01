"""
reglas_baseline.py - Detector basado en reglas estáticas (línea base).

Representa el enfoque tradicional por firmas/umbrales fijos con el que se
compara el módulo de IA (Sección IV-A y criterio de evaluación 2 de la Sección IV-H).
Los umbrales equivalen a las reglas de lab/suricata/pppoe_pmkid.rules.
"""
import numpy as np
import pandas as pd


def clasificar_reglas(df: pd.DataFrame) -> np.ndarray:
    pred = np.array(["normal"] * len(df), dtype=object)
    wan = df["segmento_wifi"] == 0
    wifi = ~wan
    r_wan = wan & (
        (df["tasa_padi_min"] > 20)                 # inundación PADI
        | (df["n_ac_distintos"] >= 3)              # varios AC ofreciendo servicio
        | (df["onu_serial_dup"] > 0)               # serial ONU duplicado
        | ((df["session_id_reuso"] > 0) & (df["padt_sin_sesion"] > 0))
    )
    r_wifi = wifi & (
        (df["tasa_assoc_min"] > 10)                # ráfaga de asociaciones
        & (df["ratio_m1_sin_m2"] > 0.8)            # M1 sin respuesta
    ) | (wifi & (df["n_bssid_objetivo"] >= 5))
    pred[r_wan.values] = "pppoe_spoof"
    pred[r_wifi.values] = "pmkid"
    return pred
