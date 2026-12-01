# Detección, Mitigación y Pronóstico de Ataques en Redes de Acceso WAN (PPPoE/GPON) y WiFi (PMKID) mediante IA

Prototipo de laboratorio que implementa el documento del proyecto
(`docs/Avance_Proyecto_Mecanismos_de_Seguridad_COMPLETO_con_Discusion.pdf`).
Pipeline: **captura → extracción de características → detección (IA) → mitigación (IA) / pronóstico (IA)**.

## Ejecución rápida

```bash
pip install numpy pandas scikit-learn joblib matplotlib   # obligatorias
./run_all.sh            # ~2 min: datos, detección, mitigación, pronóstico, figuras y pruebas
```

En Windows, ejecutar en orden desde `src/`: `simulacion.py`, `entrenamiento_deteccion.py`,
`pipeline.py`, `pronostico.py`, `figuras_documento.py` y luego `python ../tests/test_pipeline.py`.

`statsmodels`, `tensorflow` y `pyshark` son opcionales (ver `requirements.txt`). Si están
instalados se usan automáticamente; si no, ARIMA y LSTM usan las implementaciones de respaldo
en NumPy (Sección V-F). **Las cifras del documento se obtuvieron con las implementaciones NumPy.**
Con la semilla fija (42) se reproducen exactamente todas las métricas del documento; solo los
tiempos de cómputo (por ejemplo, 7,4 µs por registro de inferencia) varían según el equipo.

## Correspondencia con el documento

### Objetivos específicos (Sección II)

| Objetivo | Dónde se cumple |
|---|---|
| 1. Entorno de laboratorio con dos segmentos aislados | `lab/topologia/mininet_topologia.py`, `lab/accel-ppp/`, `lab/hostapd/` |
| 2. Extracción de características en formato tabular común | `src/extraccion_caracteristicas.py`, `lab/captura.sh` |
| 3. Modelos supervisados y de anomalías | `src/entrenamiento_deteccion.py`, `src/inferencia_deteccion.py` |
| 4. Motor de mitigación asistido por IA | `src/mitigacion.py` |
| 5. Pronóstico ARIMA / LSTM con nivel de riesgo a 24 h | `src/pronostico.py`, `src/modelos_series.py` |
| 6. Evaluación frente a reglas estáticas y respuesta manual | `src/reglas_baseline.py`, `src/pipeline.py`, `resultados/` |

### Sección V. Diseño e implementación

| Subsección / elemento | Archivo |
|---|---|
| V-A Arquitectura (Fig. 1, Tabla I) | `run_all.sh` y módulos de `src/`; comunicación solo por archivos |
| V-B Topología (Fig. 2, Tabla II) | `lab/topologia/mininet_topologia.py` (un Open vSwitch con VLAN 10, 20 y 99, y SPAN de la VLAN 10 hacia la sonda); direcciones en `src/config.py` |
| V-B Medidas preventivas | `lab/accel-ppp/accel-ppp.conf`; `lab/hostapd/hostapd.conf` (perfil base) y `hostapd_endurecido.conf` (rotación de PSK, sin caché PMKSA, WPA2/WPA3-SAE, 802.11w) |
| V-C Captura y extracción (Tabla III, Fig. 3) | `lab/captura.sh` (tshark rotado cada 60 s + disparo automático); `src/extraccion_caracteristicas.py` (entrada PCAP con pyshark `--pcap-wan/--pcap-wifi`, o exportación de tshark `--wan/--wifi`; registro de la OLT `--onu-log`) |
| V-D Detección (Listado 1, Tabla IV) | `src/entrenamiento_deteccion.py` (80/20, VC de 5 particiones, RF, árbol, SVM, MLP, Isolation Forest, híbrido) y `src/inferencia_deteccion.py` |
| V-E Mitigación (Tabla V, Fig. 4) | `src/mitigacion.py`: umbrales 0,85 / 0,60; `accel-cmd`, `ebtables` y `hostapd_cli` por la red de gestión; bloqueo 15 min × 2^(k−1); recomendación de PSK con ≥ 20 intentos en 24 h; modo simulación |
| V-F Pronóstico (Tabla VI) | `src/pronostico.py`, `src/modelos_series.py` |
| V-G Flujo integrado (Fig. 5) | `src/pipeline.py` |
| V-H Estructura del software (Tabla VII) | este repositorio; parámetros comunes en `src/config.py` |

### Sección VI. Discusión de resultados

| Elemento del documento | Archivo que lo produce |
|---|---|
| VI-A Condiciones experimentales | `src/simulacion.py` → `data/eventos_features.csv` |
| Tabla VIII y Fig. 6, 7 | `resultados/comparacion_modelos.csv`, `recall_por_variante.csv`, `metricas_deteccion.json` |
| Fig. 8 (variantes no vistas) | `resultados/generalizacion_variantes_no_vistas.csv` |
| Tabla IX y Fig. 9 (tiempo de respuesta) | `resultados/tiempo_respuesta.csv`, `tiempo_respuesta_detalle.csv`, `metricas_mitigacion.json` |
| Tabla X y Fig. 10 (pronóstico) | `resultados/metricas_pronostico.json`, `pronostico_prueba_detalle.csv`, `riesgo_proximas_24h.json` |
| Figuras 6 a 10 | `src/figuras_documento.py` → `resultados/figuras/documento/` (PDF vectorial y PNG) |

Las figuras 1 y 2 y las fuentes TikZ de las figuras 3, 4 y 5 están en `docs/diagramas/`
(compilar con `xelatex figNN_*.tex`). `resultados/figuras/diagnostico/` contiene figuras
auxiliares de cada módulo que no aparecen en el documento (curvas ROC, estacionalidad, etc.).

## Estructura

```
src/          módulos del pipeline (Tabla VII)
lab/          configuración del laboratorio: accel-ppp, hostapd, captura, topología Mininet
tests/        6 pruebas: extracción (TSV y pyshark), reglas y motor de mitigación
data/         datos generados y predicciones          modelos/   modelos serializados (joblib)
resultados/   métricas, registros de alertas/comandos y figuras
docs/         documento (con y sin discusión) y diagramas
```

## Notas de alcance

* Los datos son **sintéticos a nivel de características** (Sección VI-A); el módulo de extracción
  está listo para capturas reales y se verifica con muestras de tráfico legítimo en `tests/`.
* El proyecto **no incluye herramientas para ejecutar los ataques**. La reproducción controlada
  que menciona la metodología (hcxdumptool, hashcat) debe hacerse con autorización y en red aislada.
* `MODO_SIMULACION = True` (en `src/config.py`) registra los comandos de mitigación en
  `resultados/logs/comandos_mitigacion.log` sin ejecutarlos. Para usarlos contra equipos reales,
  configurar el acceso SSH a la red de gestión y adaptar `OLT_DESACTIVAR_ONU` a la sintaxis
  de la OLT o del emulador usado.
* La topología Mininet, las configuraciones de accel-ppp/hostapd y la lectura con pyshark no se
  ejecutaron contra equipos o capturas reales en este entorno (la ruta pyshark se prueba con un
  objeto simulado que entrega los mismos campos que tshark).
