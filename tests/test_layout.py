"""Layout (DEMO-PLAYBOOK §2): fester Kopf, Schnellstart oben in der Seitenleiste (drei Auswahllisten, eine je Experiment), zustandslose Anzeige des aktiven Presets.

Die Anzeige ist zustandslos: `aktives_preset` vergleicht jeden Regler der Gruppe mit dem Preset. Der Test unten stellt sicher, dass jeder Regler der Seitenleiste in
SETTING_SPECS steht: sonst bliebe das Preset trotz Änderung angezeigt."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import qeb_presets as P

APP = str(Path(__file__).resolve().parent.parent / "app.py")
REGLER_ARTEN = ("slider", "number_input", "select_slider", "selectbox", "radio", "toggle", "checkbox", "text_input")


def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _regler(at, key):
    for art in REGLER_ARTEN:
        try:
            return getattr(at.sidebar, art)(key=key)
        except KeyError:
            continue
    raise AssertionError(f"Regler {key} steht nicht in der Seitenleiste")


def test_voreinstellungen_stehen_in_der_seitenleiste_und_nicht_im_hauptbereich():
    at = _app()
    for gruppe in P.GRUPPEN:
        assert at.sidebar.selectbox(key=P.sel_key(gruppe))
        with pytest.raises(KeyError):
            at.main.selectbox(key=P.sel_key(gruppe))


def test_titel_steht_im_festen_kopf():
    at = _app()
    assert "st-key-kopf" in " ".join(h.proto.body for h in at.get("html"))
    assert at.title[0].value


def test_beim_start_zeigt_jede_auswahlliste_eigene_einstellung_oder_ein_passendes_preset():
    """Die Standardwerte (M = 2, n = 8 usw.) entsprechen höchstens einer Voreinstellung; die Liste zeigt sie dann, sonst „eigene Einstellung“."""
    at = _app()
    for gruppe, g in P.GRUPPEN.items():
        angezeigt = at.sidebar.selectbox(key=P.sel_key(gruppe)).value
        assert angezeigt in (P.EIGENE, *g["presets"])
    assert at.sidebar.selectbox(key=P.sel_key("hw")).value == "K8 in C2 (Dreieckskonstruktion)"  # Standard von Experiment 1 ist diese Voreinstellung


@pytest.mark.parametrize("gruppe", list(P.GRUPPEN))
def test_gewaehltes_preset_setzt_alle_regler_und_bleibt_im_naechsten_lauf_angezeigt(gruppe):
    at = _app()
    g = P.GRUPPEN[gruppe]
    name = list(g["presets"])[-1]
    at.sidebar.selectbox(key=P.sel_key(gruppe)).select(name).run()
    assert not at.exception
    for key in g["schluessel"]:
        erwartet = g["presets"][name].get(key, P.SETTING_SPECS[key].default)
        wert = _regler(at, key).value
        assert wert == erwartet or abs(float(wert) - float(erwartet)) < 1e-9, key
    at.run()
    assert at.sidebar.selectbox(key=P.sel_key(gruppe)).value == name


def test_jeder_regler_der_seitenleiste_steht_in_setting_specs():
    at = _app()
    schluessel = {w.key for art in REGLER_ARTEN for w in getattr(at.sidebar, art) if w.key and not w.key.startswith("preset_")}
    fehlt = schluessel - set(P.SETTING_SPECS)
    assert not fehlt, f"Regler {sorted(fehlt)} fehlen in SETTING_SPECS: ihre Änderung hebt das angezeigte Preset nicht auf"
    assert set(P.SETTING_SPECS) <= schluessel, "ein Regler aus SETTING_SPECS fehlt in der Seitenleiste"


@pytest.mark.parametrize("state_key", list(P.SETTING_SPECS))
def test_jede_aenderung_eines_reglers_hebt_die_anzeige_auf(state_key):
    at = _app()
    gruppe = next(g for g, d in P.GRUPPEN.items() if state_key in d["schluessel"])
    name = list(P.GRUPPEN[gruppe]["presets"])[0]
    at.sidebar.selectbox(key=P.sel_key(gruppe)).select(name).run()
    assert at.sidebar.selectbox(key=P.sel_key(gruppe)).value == name
    spec = P.SETTING_SPECS[state_key]
    regler = _regler(at, state_key)
    if regler.proto.disabled:  # nur bei Clique (Graph-Nummer) bzw. Clique, Pfad, Kanten (Zufalls-Seed der Aufgabe) gesperrt: dort kann der Nutzer ihn nicht ändern
        assert state_key in ("h_graph", "k_seed")
        return
    if isinstance(regler.value, bool):
        neu = not regler.value
    elif spec.options is not None:
        neu = next(o for o in spec.options if o != regler.value)
    else:
        neu = spec.hi if regler.value != spec.hi else spec.lo
    regler.set_value(neu).run()
    assert not at.exception
    angezeigt = at.sidebar.selectbox(key=P.sel_key(gruppe)).value
    assert angezeigt != name  # die alte Voreinstellung ist nicht mehr angezeigt; eine andere nur, wenn die Regler genau ihr entsprechen (K8 → n = 10 ist K10)
    if angezeigt != P.EIGENE:
        preset = P.GRUPPEN[gruppe]["presets"][angezeigt]
        for k in P.GRUPPEN[gruppe]["schluessel"]:
            wert, soll = _regler(at, k).value, preset.get(k, P.SETTING_SPECS[k].default)
            assert wert == soll or (not isinstance(soll, (str, bool)) and abs(float(wert) - float(soll)) < 1e-9), k
