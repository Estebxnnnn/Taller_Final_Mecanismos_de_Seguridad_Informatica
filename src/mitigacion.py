"""
mitigacion.py - Módulo de mitigación asistido por IA (Secciones IV-E y V-E).

Motor de decisión que traduce la clase predicha y su confianza en una acción
de contención proporcional al riesgo:

  clase          confianza        acción
  -------------  ---------------  -----------------------------------------------
  pppoe_spoof    >= 0.85          terminar sesión PPPoE (accel-cmd) + bloqueo MAC
                                  temporal (ebtables) + desactivar ONU si hay
                                  serial duplicado + alerta prioridad ALTA
  pppoe_spoof    0.60 - 0.85      alerta prioridad MEDIA (sin bloqueo)
  pmkid          >= 0.85          MAC a la lista de denegación temporal del AP
                                  (hostapd deny_acl) + alerta ALTA
                                  si el AP acumula >= N intentos en 24 h ->
                                  recomendación de rotar PSK / migrar a WPA3-SAE
  pmkid          0.60 - 0.85      alerta MEDIA
  anomalia (IF)  -                alerta BAJA para revisión humana
  normal         -                sin acción

Adaptativo: la duración del bloqueo se duplica con cada reincidencia de la
misma MAC (15 min -> 30 -> 60 ... máx. 24 h) y los bloqueos expiran solos.

En MODO_SIMULACION los comandos sólo se registran (no se ejecutan), para
poder evaluar el laboratorio sin equipos reales.
"""
import json
import subprocess
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field

import pandas as pd

from config import (ACCEL_CMD, DIR_LOGS, DURACION_BLOQUEO_S, EBTABLES, HOSTAPD_CLI, MODO_SIMULACION,
                    OLT_DESACTIVAR_ONU,
                    UMBRAL_CONFIANZA_ALERTA, UMBRAL_CONFIANZA_BLOQUEO)

LOG_ALERTAS = DIR_LOGS / "alertas.jsonl"
LOG_COMANDOS = DIR_LOGS / "comandos_mitigacion.log"
UMBRAL_ROTACION_PSK = 20          # intentos PMKID contra el AP en 24 h
DURACION_MAX_S = 24 * 3600


@dataclass
class MotorMitigacion:
    simulacion: bool = MODO_SIMULACION
    bloqueos: dict = field(default_factory=dict)            # mac -> (expira epoch, clase)
    reincidencias: dict = field(default_factory=lambda: defaultdict(int))
    pmkid_24h: deque = field(default_factory=deque)
    psk_rotacion_recomendada: bool = False
    acciones: list = field(default_factory=list)

    # ------------------------------------------------------------ utilidades
    def _ejecutar(self, cmd, ahora):
        with open(LOG_COMANDOS, "a", encoding="utf-8") as f:
            f.write(f"{pd.Timestamp(ahora, unit='s')}  {'[SIM] ' if self.simulacion else ''}{cmd}\n")
        if not self.simulacion:
            subprocess.run(cmd, shell=True, check=False, timeout=10)

    def _alerta(self, ahora, prioridad, clase, mac, conf, accion, extra=None):
        ev = {"timestamp": str(pd.Timestamp(ahora, unit="s")), "prioridad": prioridad,
              "clase": clase, "mac": mac, "confianza": round(float(conf), 4), "accion": accion}
        if extra:
            ev.update(extra)
        with open(LOG_ALERTAS, "a", encoding="utf-8") as f:
            f.write(json.dumps(ev, ensure_ascii=False) + "\n")
        self.acciones.append(ev)
        return ev

    def _duracion(self, mac):
        self.reincidencias[mac] += 1
        return min(DURACION_BLOQUEO_S * 2 ** (self.reincidencias[mac] - 1), DURACION_MAX_S)

    def expirar(self, ahora):
        for mac, (exp, clase) in list(self.bloqueos.items()):
            if ahora >= exp:
                del self.bloqueos[mac]
                if clase == "pppoe_spoof":
                    self._ejecutar(f"{EBTABLES} -D FORWARD -s {mac} -j DROP", ahora)
                else:
                    self._ejecutar(f"{HOSTAPD_CLI} deny_acl DEL_MAC {mac}", ahora)

    # ------------------------------------------------------------ decisión
    def procesar(self, registro: dict, clase: str, confianza: float, anomalia=False, ahora=None):
        ahora = ahora if ahora is not None else time.time()
        self.expirar(ahora)
        mac = registro.get("mac_origen", "00:00:00:00:00:00")

        if clase == "normal":
            if anomalia:
                return self._alerta(ahora, "BAJA", "anomalia", mac, confianza,
                                    "revision_manual")
            return None
        if mac in self.bloqueos:
            return None   # ya contenido

        if confianza < UMBRAL_CONFIANZA_ALERTA:
            return self._alerta(ahora, "BAJA", clase, mac, confianza, "registro")
        if confianza < UMBRAL_CONFIANZA_BLOQUEO:
            return self._alerta(ahora, "MEDIA", clase, mac, confianza, "alerta_admin")

        dur = self._duracion(mac)
        self.bloqueos[mac] = (ahora + dur, clase)
        if clase == "pppoe_spoof":
            self._ejecutar(f"{ACCEL_CMD} terminate csid {mac} hard", ahora)
            self._ejecutar(f"{EBTABLES} -A FORWARD -s {mac} -j DROP", ahora)
            if registro.get("onu_serial_dup", 0) > 0:
                self._ejecutar(OLT_DESACTIVAR_ONU.format(mac=mac), ahora)
            return self._alerta(ahora, "ALTA", clase, mac, confianza,
                                "terminar_sesion+bloqueo_mac", {"bloqueo_s": dur})

        # pmkid
        self._ejecutar(f"{HOSTAPD_CLI} deny_acl ADD_MAC {mac}", ahora)
        self.pmkid_24h.append(ahora)
        while self.pmkid_24h and ahora - self.pmkid_24h[0] > 86400:
            self.pmkid_24h.popleft()
        extra = {"bloqueo_s": dur}
        if len(self.pmkid_24h) >= UMBRAL_ROTACION_PSK and not self.psk_rotacion_recomendada:
            self.psk_rotacion_recomendada = True
            extra["recomendacion"] = ("rotar la PSK (20 o más caracteres aleatorios), deshabilitar la "
                                      "caché PMKSA y habilitar WPA3-SAE: aplicar "
                                      "lab/hostapd/hostapd_endurecido.conf")
        return self._alerta(ahora, "ALTA", clase, mac, confianza, "deny_acl_temporal", extra)
