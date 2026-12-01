#!/usr/bin/env bash
# Ejecuta el pipeline completo del laboratorio de punta a punta (semilla fija = 42).
set -euo pipefail
cd "$(dirname "$0")/src"
echo "== 1/6 Generación de datos de laboratorio (características)      =="; python3 simulacion.py
echo "== 2/6 Detección: entrenamiento y comparación de modelos (V-D)   =="; python3 entrenamiento_deteccion.py
echo "== 3/6 Flujo integrado: detección -> mitigación -> histórico (V-G) =="; python3 pipeline.py
echo "== 4/6 Pronóstico ARIMA / LSTM y nivel de riesgo (V-F)           =="; python3 pronostico.py
echo "== 5/6 Figuras de la Discusión de Resultados (Fig. 6-10)          =="; python3 figuras_documento.py
echo "== 6/6 Pruebas unitarias                                         =="; python3 ../tests/test_pipeline.py
echo "Listo. Resultados en ../resultados/ ; figuras del documento en ../resultados/figuras/documento/"
