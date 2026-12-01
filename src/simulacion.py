"""
simulacion.py - Generación de datos de laboratorio a nivel de características.

Produce el archivo data/eventos_features.csv con el mismo esquema que genera
extraccion_caracteristicas.py a partir de capturas reales (tshark), de forma
que todo el pipeline (detección -> mitigación -> pronóstico) pueda ejecutarse
y evaluarse de manera reproducible sin hardware PON ni interfaces WiFi.

Cada registro representa una ventana de 60 s agregada por MAC de origen.
Se modelan:
  * Tráfico legítimo con patrón diurno (más actividad de día) y casos
    "difíciles" que suelen generar falsos positivos en sistemas de reglas:
    tormentas de reconexión tras un corte, redundancia de concentradores,
    clientes WiFi con señal débil, MAC aleatorias de teléfonos modernos.
  * Varias variantes de cada ataque (Sección IV-C: "múltiples variaciones
    del ataque ... con el fin de evitar el sobreajuste"), incluidas variantes
    sigilosas de baja tasa.
  * Una intensidad de ataque con estacionalidad horaria/semanal y campañas
    esporádicas, que es la señal que debe aprender el módulo de pronóstico.

Los valores son sintéticos y están inspirados en el comportamiento descrito
en RFC 2516, IEEE 802.11i y la literatura citada; NO son capturas reales.
"""
import argparse
import numpy as np
import pandas as pd

from config import CSV_FEATURES, FEATURES, SEMILLA

rng = np.random.default_rng(SEMILLA)


def _mac(local_admin=False):
    b = rng.integers(0, 256, 6)
    b[0] = (b[0] & 0xFC) | (0x02 if local_admin else 0x00)
    return ":".join(f"{x:02x}" for x in b)


def _base(seg_wifi):
    r = dict.fromkeys(FEATURES, 0.0)
    r["segmento_wifi"] = float(seg_wifi)
    return r


# ----------------------------------------------------------------- WAN normal
def wan_normal():
    r = _base(0)
    caso = rng.random()
    padi = rng.poisson(1.2) + 1
    n_ac = 1
    if caso < 0.06:                       # tormenta de reconexión tras corte
        padi = rng.integers(6, 25)
    if rng.random() < 0.07:               # laboratorio con AC redundante
        n_ac = 2
    r["tasa_padi_min"] = padi
    r["n_ac_distintos"] = n_ac
    r["tasa_pado_min"] = padi * n_ac * rng.uniform(0.85, 1.0)
    r["ratio_pads_padi"] = np.clip(rng.normal(0.93, 0.08) / (1 + 0.15 * (padi > 5) * padi / 10), 0, 1)
    r["padt_sin_sesion"] = float(rng.random() < 0.01)          # PADT tardío legítimo
    r["session_id_reuso"] = float(rng.random() < 0.015)        # reinicio del AC
    r["delta_t_ms"] = max(5, rng.lognormal(7.2, 0.6) / (1 + (padi > 5) * 3))
    r["onu_serial_dup"] = 0.0
    r["delta_potencia_db"] = abs(rng.normal(0, 0.35)) + (rng.random() < 0.03) * rng.uniform(1, 2.5)  # conector sucio
    return r, _mac(False)


# --------------------------------------------------------- WAN suplantación
def wan_ataque():
    r = _base(0)
    v = rng.choice(["rogue_ac", "hijack", "onu_clone", "padi_flood", "sigiloso"],
                   p=[0.28, 0.24, 0.18, 0.15, 0.15])
    padi = rng.poisson(1.5) + 1
    r["n_ac_distintos"] = 1
    r["ratio_pads_padi"] = np.clip(rng.normal(0.8, 0.15), 0, 1)
    r["delta_t_ms"] = rng.lognormal(6.5, 0.8)
    r["delta_potencia_db"] = abs(rng.normal(0, 0.4))
    if v == "rogue_ac":                     # concentrador falso responde PADO
        r["n_ac_distintos"] = rng.integers(2, 4)
        r["tasa_pado_min"] = padi * r["n_ac_distintos"] * rng.uniform(1.0, 3.0)
        r["delta_t_ms"] = rng.lognormal(4.0, 0.8)       # responde más rápido
    elif v == "hijack":                     # secuestro de Session-ID
        r["session_id_reuso"] = 1.0
        r["padt_sin_sesion"] = float(rng.random() < 0.7)
        r["tasa_pado_min"] = padi
    elif v == "onu_clone":                  # clonación de serial ONU (GPON)
        r["onu_serial_dup"] = 1.0
        r["delta_potencia_db"] = rng.uniform(1.2, 4.5)
        r["tasa_pado_min"] = padi
    elif v == "padi_flood":
        padi = rng.integers(25, 220)
        r["tasa_pado_min"] = padi * rng.uniform(0.2, 0.9)
        r["ratio_pads_padi"] = rng.uniform(0.0, 0.1)
        r["delta_t_ms"] = rng.uniform(2, 60)
    else:                                   # variante sigilosa: un solo indicio débil
        r["tasa_pado_min"] = padi * rng.uniform(1.0, 1.6)
        if rng.random() < 0.5:
            r["n_ac_distintos"] = 2
        else:
            r["session_id_reuso"] = 1.0
        r["delta_t_ms"] = rng.lognormal(6.0, 0.9)
        v = "sigiloso_wan"
    r["tasa_padi_min"] = padi
    return r, _mac(rng.random() < 0.3), v


# ---------------------------------------------------------------- WiFi normal
def wifi_normal():
    r = _base(1)
    debil = rng.random() < 0.08            # cliente con señal débil / roaming
    r["tasa_assoc_min"] = rng.poisson(0.6) + 1 + (rng.integers(2, 7) if debil else 0)
    r["ratio_m1_sin_m2"] = rng.uniform(0.3, 0.9) if debil else abs(rng.normal(0.02, 0.04))
    r["pmkid_en_m1"] = float(rng.random() < 0.35)   # AP con caché PMKSA activa
    r["t_assoc_desassoc_ms"] = rng.uniform(800, 6000) if debil else rng.lognormal(11.5, 0.9)
    r["mac_local_admin"] = float(rng.random() < 0.45)  # MAC aleatoria de móviles
    r["n_bssid_objetivo"] = 1 + float(rng.random() < 0.1)
    r["auth_completas"] = rng.integers(0, 2) if debil else rng.integers(1, 3)
    return r, _mac(bool(r["mac_local_admin"]))


# --------------------------------------------------------- WiFi solicitud PMKID
def wifi_ataque():
    r = _base(1)
    v = rng.choice(["rapido", "multi_bssid", "sigiloso"], p=[0.5, 0.3, 0.2])
    r["pmkid_en_m1"] = 1.0
    r["auth_completas"] = 0
    r["mac_local_admin"] = float(rng.random() < 0.7)
    if v == "rapido":
        r["tasa_assoc_min"] = rng.integers(4, 60)
        r["ratio_m1_sin_m2"] = rng.uniform(0.85, 1.0)
        r["t_assoc_desassoc_ms"] = rng.uniform(20, 800)
        r["n_bssid_objetivo"] = rng.integers(1, 3)
    elif v == "multi_bssid":
        r["tasa_assoc_min"] = rng.integers(3, 30)
        r["ratio_m1_sin_m2"] = rng.uniform(0.8, 1.0)
        r["t_assoc_desassoc_ms"] = rng.uniform(50, 1500)
        r["n_bssid_objetivo"] = rng.integers(3, 16)
    else:
        r["tasa_assoc_min"] = rng.integers(1, 4)
        r["ratio_m1_sin_m2"] = rng.uniform(0.6, 1.0)
        r["t_assoc_desassoc_ms"] = rng.uniform(300, 5000)
        r["n_bssid_objetivo"] = 1
        v = "sigiloso_wifi"
    return r, _mac(bool(r["mac_local_admin"])), v


# ------------------------------------------------------------- línea de tiempo
def intensidad_ataque(ts, segmento):
    """Intensidad esperada de ataques por hora (con estacionalidad)."""
    h, dow = ts.hour, ts.day_of_week
    nocturno = 1.0 + 1.6 * np.exp(-((h - 2) % 24) ** 2 / 8) if segmento == "wan" \
        else 1.0 + 1.3 * np.exp(-((h - 22) % 24 - 0) ** 2 / 6)
    fin_semana = 1.35 if dow >= 5 else 1.0
    base = 0.9 if segmento == "wan" else 0.7
    return base * nocturno * fin_semana


def generar(dias=56, inicio="2026-09-01"):
    horas = pd.date_range(inicio, periods=dias * 24, freq="h")
    # campañas: días con actividad elevada (p. ej. un atacante persistente)
    campanas = {s: set(rng.choice(dias, size=dias // 6, replace=False)) for s in ("wan", "wifi")}
    filas, lambdas = [], []
    for i, ts in enumerate(horas):
        dia = i // 24
        diurno = 0.55 + 0.45 * np.sin((ts.hour - 8) / 24 * 2 * np.pi) ** 2 * (8 <= ts.hour <= 23)
        for seg, f_norm, f_att in (("wan", wan_normal, wan_ataque), ("wifi", wifi_normal, wifi_ataque)):
            n_norm = rng.poisson(14 * diurno + 3)
            lam = intensidad_ataque(ts, seg) * (2.5 if dia in campanas[seg] else 1.0)
            n_att = rng.poisson(lam)
            lambdas.append({"timestamp": ts, "segmento": seg, "lambda": lam})
            for _ in range(n_norm):
                r, mac = f_norm()
                r.update(timestamp=ts + pd.Timedelta(seconds=int(rng.integers(0, 3600))),
                         mac_origen=mac, etiqueta="normal", variante="legitimo")
                filas.append(r)
            for _ in range(n_att):
                r, mac, v = f_att()
                r.update(timestamp=ts + pd.Timedelta(seconds=int(rng.integers(0, 3600))),
                         mac_origen=mac, etiqueta="pppoe_spoof" if seg == "wan" else "pmkid",
                         variante=v)
                filas.append(r)
    df = pd.DataFrame(filas).sort_values("timestamp").reset_index(drop=True)
    cols = ["timestamp", "mac_origen"] + FEATURES + ["etiqueta", "variante"]
    df = df[cols]
    for c in FEATURES:
        df[c] = df[c].astype(float).round(4)
    # Intensidad real λ(t) usada por el simulador: sólo para calcular el
    # "oráculo" (cota inferior de error) en la evaluación del pronóstico.
    pd.DataFrame(lambdas).to_csv(CSV_FEATURES.with_name("intensidad_real.csv"), index=False)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--dias", type=int, default=56)
    ap.add_argument("--salida", default=str(CSV_FEATURES))
    a = ap.parse_args()
    df = generar(a.dias)
    df.to_csv(a.salida, index=False)
    print(f"[simulacion] {len(df)} registros -> {a.salida}")
    print(df["etiqueta"].value_counts().to_string())
    print(df.groupby("etiqueta")["variante"].value_counts().to_string())
