"""
extraccion_caracteristicas.py - Módulo de extracción de características
(Sección V-C del documento).

Entrada: exportaciones por campos de tshark (TSV) generadas por
lab/captura.sh a partir de los PCAP rotados cada 60 s:

  WAN  : tshark -r X.pcap -Y pppoed -T fields -E separator=/t -E header=y \
         -e frame.time_epoch -e eth.src -e eth.dst -e pppoed.code \
         -e pppoed.session_id -e pppoed.tags.ac_name
  WIFI : tshark -r X.pcap -Y "wlan.fc.type_subtype in {0x00 0x0b 0x0c 0x0a} or eapol" \
         -T fields -E separator=/t -E header=y \
         -e frame.time_epoch -e wlan.sa -e wlan.da -e wlan.bssid \
         -e wlan.fc.type_subtype -e eapol.keydes.key_info -e wlan.rsn.ie.pmkid

  (Para GPON, la OLT exporta un log de registro de ONU en CSV:
   timestamp,onu_serial,pon_port,rx_power_dbm  -> --onu-log)

Salida: CSV con el vector de características común (config.FEATURES),
una fila por (ventana de 60 s, MAC de origen). Es la entrada común de los
módulos de detección y pronóstico.

Dos rutas de entrada equivalentes (Sección V-C del documento):
  * PCAP leído con pyshark (--pcap-wan / --pcap-wifi);
  * exportación por campos de tshark (--wan / --wifi), que no requiere
    pyshark en la sonda y es la que usa lab/captura.sh.
"""
import argparse
import pandas as pd
import numpy as np

from config import FEATURES

VENTANA = "60s"
PADI, PADO, PADR, PADS, PADT = 0x09, 0x07, 0x19, 0x65, 0xA7
ST_AUTH, ST_ASSOC_REQ, ST_DISASSOC, ST_DEAUTH = 0x0b, 0x00, 0x0a, 0x0c


def _local_admin(mac):
    try:
        return float(int(str(mac).split(":")[0], 16) & 0x02 != 0)
    except ValueError:
        return 0.0


def _vacio(seg_wifi, mac, ts):
    r = dict.fromkeys(FEATURES, 0.0)
    r.update(segmento_wifi=float(seg_wifi), mac_origen=mac, timestamp=ts)
    return r


# ------------------------------------------------------------------ PPPoE/GPON
def features_wan(df, onu_log=None):
    df = df.rename(columns={"frame.time_epoch": "t", "eth.src": "src", "eth.dst": "dst",
                            "pppoed.code": "code", "pppoed.session_id": "sid"})
    df["t"] = pd.to_datetime(df["t"].astype(float), unit="s")
    df["code"] = df["code"].apply(lambda x: int(str(x), 0))
    df["sid"] = df["sid"].apply(lambda x: int(str(x), 0) if pd.notna(x) else 0)
    df["win"] = df["t"].dt.floor(VENTANA)

    # Session-ID -> MAC cliente legítimo (aprendido de PADS)
    dueño_sid, filas = {}, []
    for win, g in df.groupby("win"):
        pado = g[g.code == PADO]
        for mac, gc in g[g.code.isin([PADI, PADR, PADT])].groupby("src"):
            r = _vacio(0, mac, win)
            n_padi = (gc.code == PADI).sum()
            ofertas = pado[pado.dst.isin([mac, "ff:ff:ff:ff:ff:ff"])]
            pads = g[(g.code == PADS) & (g.dst == mac)]
            r["tasa_padi_min"] = n_padi
            r["tasa_pado_min"] = len(ofertas)
            r["n_ac_distintos"] = ofertas.src.nunique()
            r["ratio_pads_padi"] = len(pads) / max(n_padi, 1)
            for sid in pads.sid:
                if sid in dueño_sid and dueño_sid[sid] != mac:
                    r["session_id_reuso"] = 1.0
                dueño_sid[sid] = mac
            padt = gc[gc.code == PADT]
            r["padt_sin_sesion"] = float(any(dueño_sid.get(s, mac) != mac for s in padt.sid))
            dt = gc.t.sort_values().diff().dt.total_seconds().dropna() * 1000
            r["delta_t_ms"] = float(dt.mean()) if len(dt) else 60000.0
            filas.append(r)

    out = pd.DataFrame(filas)
    if onu_log is not None and len(out):
        onu = pd.read_csv(onu_log, parse_dates=["timestamp"])
        onu["win"] = onu.timestamp.dt.floor(VENTANA)
        dup = onu.groupby(["win", "onu_serial"]).pon_port.nunique().reset_index()
        dup = dup[dup.pon_port > 1].groupby("win").size()
        base = onu.groupby("onu_serial").rx_power_dbm.median()
        onu["delta"] = (onu.rx_power_dbm - onu.onu_serial.map(base)).abs()
        dpot = onu.groupby("win").delta.max()
        out["onu_serial_dup"] = out.timestamp.map(dup).fillna(0).clip(0, 1)
        out["delta_potencia_db"] = out.timestamp.map(dpot).fillna(0)
    return out


# ------------------------------------------------------------------------ WiFi
def features_wifi(df):
    df = df.rename(columns={"frame.time_epoch": "t", "wlan.sa": "sa", "wlan.da": "da",
                            "wlan.bssid": "bssid", "wlan.fc.type_subtype": "st",
                            "eapol.keydes.key_info": "ki", "wlan.rsn.ie.pmkid": "pmkid"})
    df["t"] = pd.to_datetime(df["t"].astype(float), unit="s")
    df["st"] = df["st"].apply(lambda x: int(str(x), 0) if pd.notna(x) else -1)
    df["ki"] = df["ki"].apply(lambda x: int(str(x), 0) if pd.notna(x) else 0)
    df["win"] = df["t"].dt.floor(VENTANA)
    # Mensajes EAPOL-Key: M1 = ACK sin MIC ; M2 = MIC sin ACK ni Install
    df["m1"] = (df.ki & 0x0080 != 0) & (df.ki & 0x0100 == 0)
    df["m2"] = (df.ki & 0x0100 != 0) & (df.ki & 0x0080 == 0) & (df.ki & 0x0040 == 0)
    df["m4"] = (df.ki & 0x0100 != 0) & (df.ki & 0x0200 != 0) & (df.ki & 0x0080 == 0)

    filas = []
    for win, g in df.groupby("win"):
        clientes = g[g.st.isin([ST_AUTH, ST_ASSOC_REQ]) & (g.sa != g.bssid)].sa.unique()
        for mac in clientes:
            gc = g[(g.sa == mac) | (g.da == mac)]
            r = _vacio(1, mac, win)
            m1 = gc[gc.m1 & (gc.da == mac)]
            m2 = gc[gc.m2 & (gc.sa == mac)]
            r["tasa_assoc_min"] = int(((gc.sa == mac) & (gc.st == ST_ASSOC_REQ)).sum())
            r["ratio_m1_sin_m2"] = max(0.0, 1 - len(m2) / len(m1)) if len(m1) else 0.0
            r["pmkid_en_m1"] = float(m1.pmkid.notna().mean()) if len(m1) else 0.0
            ini = gc[(gc.sa == mac) & (gc.st == ST_ASSOC_REQ)].t
            fin = gc[gc.st.isin([ST_DISASSOC, ST_DEAUTH])].t
            r["t_assoc_desassoc_ms"] = float((fin.max() - ini.min()).total_seconds() * 1000) \
                if len(ini) and len(fin) else 60000.0
            r["mac_local_admin"] = _local_admin(mac)
            r["n_bssid_objetivo"] = gc[gc.sa == mac].bssid.nunique()
            r["auth_completas"] = int((gc.m4 & (gc.sa == mac)).sum())
            filas.append(r)
    return pd.DataFrame(filas)


# ---------------------------------------------------------------- pyshark
CAMPOS_WAN = ["frame.time_epoch", "eth.src", "eth.dst", "pppoed.code",
              "pppoed.session_id", "pppoed.tags.ac_name"]
CAMPOS_WIFI = ["frame.time_epoch", "wlan.sa", "wlan.da", "wlan.bssid",
               "wlan.fc.type_subtype", "eapol.keydes.key_info", "wlan.rsn.ie.pmkid"]
FILTROS = {"wan": "pppoed",
           "wifi": "wlan.fc.type_subtype in {0x00 0x0a 0x0b 0x0c} or eapol"}


def _campo_pyshark(pkt, nombre):
    """Busca un campo por su nombre de tshark en cualquier capa del paquete."""
    if nombre == "frame.time_epoch":
        return float(pkt.sniff_timestamp)
    for capa in pkt.layers:
        campos = getattr(capa, "_all_fields", {})
        if nombre in campos:
            v = campos[nombre]
            return getattr(v, "show", v) if not isinstance(v, str) else v
    return None


def tabla_desde_pcap(ruta, segmento):
    """Lee un PCAP con pyshark (Sección V-C) y devuelve una tabla con las mismas
    columnas que la exportación por campos de tshark, de modo que ambas
    entradas comparten features_wan()/features_wifi()."""
    import pyshark  # dependencia opcional, solo necesaria para esta ruta
    campos = CAMPOS_WAN if segmento == "wan" else CAMPOS_WIFI
    cap = pyshark.FileCapture(str(ruta), display_filter=FILTROS[segmento],
                              keep_packets=False, use_json=False)
    filas = [{c: _campo_pyshark(p, c) for c in campos} for p in cap]
    cap.close()
    return pd.DataFrame(filas, columns=campos)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wan", help="TSV de tshark (-T fields) del segmento WAN")
    ap.add_argument("--wifi", help="TSV de tshark (-T fields) del segmento WiFi")
    ap.add_argument("--pcap-wan", help="PCAP del segmento WAN (lectura con pyshark)")
    ap.add_argument("--pcap-wifi", help="PCAP del segmento WiFi (lectura con pyshark)")
    ap.add_argument("--onu-log", help="CSV de registro de ONU exportado por la OLT")
    ap.add_argument("--salida", required=True)
    a = ap.parse_args()
    partes = []
    if a.wan:
        partes.append(features_wan(pd.read_csv(a.wan, sep="\t"), a.onu_log))
    if a.wifi:
        partes.append(features_wifi(pd.read_csv(a.wifi, sep="\t")))
    if a.pcap_wan:
        partes.append(features_wan(tabla_desde_pcap(a.pcap_wan, "wan"), a.onu_log))
    if a.pcap_wifi:
        partes.append(features_wifi(tabla_desde_pcap(a.pcap_wifi, "wifi")))
    out = pd.concat(partes, ignore_index=True)[["timestamp", "mac_origen"] + FEATURES]
    out.to_csv(a.salida, index=False)
    print(f"[extraccion] {len(out)} registros -> {a.salida}")
