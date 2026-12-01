"""
config.py - Parámetros globales del proyecto.

Detección, Mitigación y Pronóstico de Ataques en Redes de Acceso WAN
(PPPoE/GPON) y Redes Inalámbricas WiFi (PMKID) mediante Inteligencia Artificial.
"""
import sys
from pathlib import Path

# En Windows la consola puede no admitir algunos caracteres (p. ej. "λ"):
# se reemplazan en lugar de detener la ejecución.
for _flujo in (sys.stdout, sys.stderr):
    try:
        _flujo.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass

RAIZ = Path(__file__).resolve().parent.parent
DIR_DATA = RAIZ / "data"
DIR_MODELOS = RAIZ / "modelos"
DIR_RESULTADOS = RAIZ / "resultados"
DIR_FIGURAS = DIR_RESULTADOS / "figuras" / "diagnostico"   # figuras auxiliares de cada módulo
DIR_FIG_DOC = DIR_RESULTADOS / "figuras" / "documento"    # Fig. 6-10 del documento
DIR_LOGS = DIR_RESULTADOS / "logs"

for d in (DIR_DATA, DIR_MODELOS, DIR_RESULTADOS, DIR_FIGURAS, DIR_FIG_DOC, DIR_LOGS):
    d.mkdir(parents=True, exist_ok=True)

SEMILLA = 42

# Archivos de intercambio entre módulos (entrada común = CSV, Sección V-C)
CSV_FEATURES = DIR_DATA / "eventos_features.csv"
CSV_HISTORICO = DIR_DATA / "historico_eventos.csv"
MODELO_DETECCION = DIR_MODELOS / "modelo_deteccion.pkl"

# Clases del problema de clasificación (Listado 1 del documento)
CLASES = ["normal", "pppoe_spoof", "pmkid"]

# Vector de características común a ambos segmentos.
# Las variables que no aplican a un segmento se dejan en 0.
FEATURES = [
    "segmento_wifi",          # 0 = WAN/Acceso (PPPoE/GPON), 1 = WiFi
    # --- PPPoE / GPON (ventana de 60 s, por MAC de origen) ---
    "tasa_padi_min",          # tramas PADI por minuto
    "tasa_pado_min",          # tramas PADO observadas por minuto
    "n_ac_distintos",         # concentradores (AC) distintos que ofrecen servicio
    "ratio_pads_padi",        # sesiones confirmadas / solicitudes
    "padt_sin_sesion",        # PADT para Session-ID no asociado a esa MAC
    "session_id_reuso",       # Session-ID ya visto con otra MAC
    "delta_t_ms",             # intervalo medio entre eventos de control
    "onu_serial_dup",         # número de serie ONU duplicado (GPON)
    "delta_potencia_db",      # variación de potencia óptica recibida en la OLT
    # --- WiFi (ventana de 60 s, por MAC solicitante) ---
    "tasa_assoc_min",         # solicitudes Auth/Assoc por minuto
    "ratio_m1_sin_m2",        # EAPOL M1 enviados por el AP sin respuesta M2
    "pmkid_en_m1",            # proporción de M1 con PMKID en el RSN IE
    "t_assoc_desassoc_ms",    # tiempo medio entre asociación y abandono
    "mac_local_admin",        # bit "localmente administrada" (MAC aleatoria)
    "n_bssid_objetivo",       # BSSID distintos contactados por la misma MAC
    "auth_completas",         # 4-way handshakes completados en la ventana
]

# Umbrales del motor de mitigación (Secciones IV-E y V-E, Tabla V)
UMBRAL_CONFIANZA_BLOQUEO = 0.85   # acción de contención automática
UMBRAL_CONFIANZA_ALERTA = 0.60    # sólo alerta al administrador
DURACION_BLOQUEO_S = 900          # bloqueo temporal (15 min)

# Laboratorio: plan de direccionamiento (Tabla II del documento)
# Las acciones de mitigación viajan SIEMPRE por la red de gestión 10.99.0.0/24,
# separada de los segmentos donde está el adversario (Sección V-B).
IP_GESTION_AC = "10.99.0.1"      # Access Concentrator (accel-ppp)
IP_GESTION_AP = "10.99.0.2"      # Punto de acceso (hostapd)
IP_GESTION_OLT = "10.99.0.3"     # OLT emulada
IP_SONDA = "10.99.0.5"
IP_SERVIDOR_IA = "10.99.0.10"

# Comandos de contención (Tabla V). accel-cmd habla con la CLI TCP de accel-ppp;
# ebtables y hostapd_cli se ejecutan en el equipo correspondiente vía SSH.
ACCEL_CMD = f"accel-cmd -H {IP_GESTION_AC} -p 2001"
SSH_AC = f"ssh -o BatchMode=yes lab@{IP_GESTION_AC}"
SSH_AP = f"ssh -o BatchMode=yes lab@{IP_GESTION_AP}"
EBTABLES = f"{SSH_AC} sudo ebtables"
HOSTAPD_CLI = f"{SSH_AP} sudo hostapd_cli -i wlan0"
# Desactivación de una ONU con serial duplicado. La sintaxis depende del
# fabricante de la OLT o del emulador usado: esta plantilla DEBE adaptarse
# al equipo real del laboratorio. {mac} se reemplaza por la MAC detectada.
OLT_DESACTIVAR_ONU = f"ssh -o BatchMode=yes lab@{IP_GESTION_OLT} desactivar_onu --mac {{mac}}"

MODO_SIMULACION = True  # True = no ejecuta comandos reales, solo los registra
