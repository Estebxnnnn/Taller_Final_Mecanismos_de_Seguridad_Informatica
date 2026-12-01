"""Pruebas básicas: python3 -m pytest tests/  (o python3 tests/test_pipeline.py)"""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from extraccion_caracteristicas import features_wan, features_wifi  # noqa
import tempfile  # noqa: E402
import mitigacion  # noqa: E402
from mitigacion import MotorMitigacion  # noqa

# Las pruebas escriben sus registros en un directorio temporal para no
# mezclarse con los registros del pipeline en resultados/logs/.
_TMP = Path(tempfile.mkdtemp(prefix="pruebas_mitigacion_"))
mitigacion.LOG_ALERTAS = _TMP / "alertas.jsonl"
mitigacion.LOG_COMANDOS = _TMP / "comandos_mitigacion.log"
from reglas_baseline import clasificar_reglas  # noqa

AQUI = Path(__file__).parent


def test_extraccion_wan_legitimo():
    f = features_wan(pd.read_csv(AQUI / "muestra_wan_legitimo.tsv", sep="\t"))
    assert len(f) == 2
    assert (f.n_ac_distintos == 1).all() and (f.session_id_reuso == 0).all()
    assert (f.ratio_pads_padi == 1).all()


def test_extraccion_wifi_legitimo():
    f = features_wifi(pd.read_csv(AQUI / "muestra_wifi_legitimo.tsv", sep="\t"))
    assert len(f) == 1
    r = f.iloc[0]
    assert r.auth_completas == 1 and r.ratio_m1_sin_m2 == 0 and r.pmkid_en_m1 == 0


def test_reglas_no_marcan_trafico_legitimo():
    f = features_wan(pd.read_csv(AQUI / "muestra_wan_legitimo.tsv", sep="\t"))
    assert (clasificar_reglas(f) == "normal").all()


def test_motor_mitigacion_umbral_y_reincidencia():
    m = MotorMitigacion(simulacion=True)
    reg = {"mac_origen": "02:00:00:00:00:99"}
    assert m.procesar(reg, "pppoe_spoof", 0.70, ahora=0)["prioridad"] == "MEDIA"
    a = m.procesar(reg, "pppoe_spoof", 0.95, ahora=1)
    assert a["prioridad"] == "ALTA" and a["bloqueo_s"] == 900
    assert m.procesar(reg, "pppoe_spoof", 0.95, ahora=2) is None          # ya bloqueada
    b = m.procesar(reg, "pppoe_spoof", 0.95, ahora=1000)                   # expiró -> reincide
    assert b["bloqueo_s"] == 1800                                          # duración duplicada
    assert m.procesar(reg, "normal", 0.99, ahora=5000) is None


def test_desbloqueo_segun_segmento(tmp_path=None):
    """Al expirar, cada bloqueo se retira solo del equipo donde se aplicó."""
    m = MotorMitigacion(simulacion=True)
    m.procesar({"mac_origen": "02:00:00:00:00:01"}, "pppoe_spoof", 0.95, ahora=0)
    m.procesar({"mac_origen": "02:00:00:00:00:02"}, "pmkid", 0.95, ahora=0)
    antes = open(mitigacion.LOG_COMANDOS, encoding="utf-8").read().count("\n")
    m.expirar(10_000)
    nuevas = open(mitigacion.LOG_COMANDOS, encoding="utf-8").read().splitlines()[antes:]
    assert any("ebtables -D" in l and "02:00:00:00:00:01" in l for l in nuevas)
    assert any("DEL_MAC 02:00:00:00:00:02" in l for l in nuevas)
    assert not any("DEL_MAC 02:00:00:00:00:01" in l for l in nuevas)
    assert not any("ebtables -D" in l and "02:00:00:00:00:02" in l for l in nuevas)


def test_lectura_pcap_con_pyshark_simulado():
    """La ruta pyshark produce las mismas características que la ruta TSV.
    Se sustituye pyshark por un objeto simulado que entrega los mismos campos."""
    import types
    import extraccion_caracteristicas as ex
    tsv = pd.read_csv(AQUI / "muestra_wan_legitimo.tsv", sep="\t", dtype=str)

    class Campo:
        def __init__(self, v): self.show = v

    class Capa:
        def __init__(self, campos): self._all_fields = campos

    class Paquete:
        def __init__(self, fila):
            self.sniff_timestamp = fila["frame.time_epoch"]
            self.layers = [Capa({k: Campo(v) for k, v in fila.items()
                                 if k != "frame.time_epoch" and isinstance(v, str)})]

    class FileCapture:
        def __init__(self, *a, **k): self.p = [Paquete(f) for _, f in tsv.iterrows()]
        def __iter__(self): return iter(self.p)
        def close(self): pass

    sys.modules["pyshark"] = types.SimpleNamespace(FileCapture=FileCapture)
    try:
        via_pcap = ex.features_wan(ex.tabla_desde_pcap("x.pcap", "wan"))
    finally:
        del sys.modules["pyshark"]
    via_tsv = ex.features_wan(pd.read_csv(AQUI / "muestra_wan_legitimo.tsv", sep="\t"))
    cols = [c for c in via_tsv.columns if c not in ("timestamp", "mac_origen")]
    assert (via_pcap[cols].values == via_tsv[cols].values).all()


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("OK", n)
