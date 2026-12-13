"""Werkzeug `tools/qeb_make_tables.py`: der Vergleich im `--check` nimmt Zeiten und die daraus folgende Live-Grenze `live_n` aus (sie schwankt unter Rechnerlast; Fund der Aussagenprüfung)."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _werkzeug():
    spec = importlib.util.spec_from_file_location("qeb_make_tables_fuer_test", ROOT / "tools" / "qeb_make_tables.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_live_n_und_zeiten_gehoeren_nicht_zum_vergleich():
    w = _werkzeug()
    alt = {"faelle": [{"n": 8, "zeit_max": 1.9, "beste_min": 22}], "live_n": 10, "zeitprobe": [{"zeit_median": 5.7}]}
    neu = {"faelle": [{"n": 8, "zeit_max": 7.5, "beste_min": 22}], "live_n": 8, "zeitprobe": [{"zeit_median": 9.1}]}  # Rechner unter Last: andere Zeiten, daraus anderes live_n
    assert w.ohne_zeit(alt) == w.ohne_zeit(neu) == {"faelle": [{"n": 8, "beste_min": 22}]}


def test_messwerte_gehoeren_weiter_zum_vergleich():
    w = _werkzeug()
    alt = {"faelle": [{"n": 8, "beste_min": 22}], "live_n": 10}
    neu = {"faelle": [{"n": 8, "beste_min": 23}], "live_n": 10}
    assert w.ohne_zeit(alt) != w.ohne_zeit(neu)  # eine echte Abweichung eines Messwerts wird weiter gemeldet


def test_eingefrorene_datei_hat_live_n_aber_das_werkzeug_vergleicht_es_nicht():
    d = json.loads((ROOT / "qeb_eingefroren.json").read_text(encoding="utf-8"))
    assert d["heuristik_seeds"]["live_n"] == 10
    assert "live_n" not in json.dumps(_werkzeug().ohne_zeit(d["heuristik_seeds"]))
