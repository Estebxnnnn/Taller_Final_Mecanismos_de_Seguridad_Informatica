#!/usr/bin/env bash
# captura.sh - Sonda de captura (Sección V-C).
# Captura continua con tshark en ring buffer de 60 s por segmento y exporta
# cada archivo cerrado a TSV de campos para extraccion_caracteristicas.py.
#
# Uso:  sudo ./captura.sh sonda-eth1 wlan1mon /var/lab/capturas
#   sonda-eth1: destino del SPAN de la VLAN 10 (ver lab/topologia/mininet_topologia.py)
#   wlan1mon  : interfaz inalámbrica de la sonda en modo monitor (segmento WiFi)
set -euo pipefail
IF_WAN=${1:-sonda-eth1}; IF_WIFI=${2:-wlan1mon}; DIR=${3:-/var/lab/capturas}
SRC="$(cd "$(dirname "$0")/../src" && pwd)"
mkdir -p "$DIR"/{wan,wifi,tsv}

# 1) Captura continua, archivos rotados cada 60 s (se conservan 120 = 2 h)
tshark -i "$IF_WAN"  -f "pppoed or pppoes" -b duration:60 -b files:120 -w "$DIR/wan/wan.pcapng"  -q &
tshark -i "$IF_WIFI" -f "type mgt or ether proto 0x888e" -b duration:60 -b files:120 \
       -w "$DIR/wifi/wifi.pcapng" -q &

# 2) Procesa cada archivo cuando tshark lo cierra
procesar() {
  local f=$1 seg=$2 out="$DIR/tsv/$(basename "$1").tsv"
  if [[ $seg == wan ]]; then
    tshark -r "$f" -Y pppoed -T fields -E separator=/t -E header=y \
      -e frame.time_epoch -e eth.src -e eth.dst -e pppoed.code -e pppoed.session_id \
      -e pppoed.tags.ac_name > "$out"
    python3 "$SRC/extraccion_caracteristicas.py" --wan "$out" --salida "$out.features.csv"
  else
    tshark -r "$f" -Y "wlan.fc.type_subtype in {0x00 0x0a 0x0b 0x0c} or eapol" \
      -T fields -E separator=/t -E header=y \
      -e frame.time_epoch -e wlan.sa -e wlan.da -e wlan.bssid -e wlan.fc.type_subtype \
      -e eapol.keydes.key_info -e wlan.rsn.ie.pmkid > "$out"
    python3 "$SRC/extraccion_caracteristicas.py" --wifi "$out" --salida "$out.features.csv"
  fi
  python3 "$SRC/inferencia_deteccion.py" --entrada "$out.features.csv" --salida "$out.pred.csv"
}

inotifywait -m -e close_write --format '%w%f' "$DIR/wan" "$DIR/wifi" | while read -r f; do
  case "$f" in */wan/*) procesar "$f" wan ;; */wifi/*) procesar "$f" wifi ;; esac
done
