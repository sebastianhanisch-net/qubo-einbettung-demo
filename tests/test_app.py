"""End-to-end Smoke-Test via Streamlits AppTest: lädt app.py mit den Standardeinstellungen, wählt jede Voreinstellung, klickt jeden Knopf, fährt jeden Regler an seine Grenzen und
prüft, dass kein Python-Fehler auftritt (insbesondere StreamlitDuplicateElementId bei st.plotly_chart ohne key= und StreamlitAPIException bei Reglern mit berechneten Grenzen)."""
import os

import pytest
from streamlit.testing.v1 import AppTest

import qeb_constants as C

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))  # unter Last (parallele Läufe) reichen 180 s nicht immer; Umgebungsvariable zum Anpassen
AUTOPLAY_MARKER = "▶"  # Auto-Play-Knöpfe (Animation mit sleep) im Smoke-Test auslassen


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_app_loads_without_exception():
    at = _fresh_app()
    assert at.title and "Minor Embedding" in at.title[0].value
    assert len(at.tabs) == 4


def test_every_enabled_button_click_does_not_raise():
    labels = [(b.label, b.proto.disabled) for b in _fresh_app().button]
    assert labels, "keine Knöpfe gefunden"
    for index, (label, disabled) in enumerate(labels):
        if AUTOPLAY_MARKER in label or disabled:
            continue
        at = _fresh_app()
        at.button[index].click().run(timeout=TIMEOUT)
        assert not at.exception, (label, [str(e) for e in at.exception])


def test_every_slider_at_its_min_and_max_does_not_raise():
    sliders = [(s.label, s.proto.disabled) for s in _fresh_app().slider]
    assert sliders, "keine Regler gefunden"
    for index, (label, disabled) in enumerate(sliders):
        if disabled:  # gesperrte Regler kann der Nutzer nicht ändern
            continue
        for edge in ("min", "max"):
            at = _fresh_app()
            slider = at.slider[index]
            value = slider.min if edge == "min" else slider.max
            if isinstance(slider.value, int):
                value = int(value)
            slider.set_value(value).run(timeout=TIMEOUT)
            assert not at.exception, (label, edge, [str(e) for e in at.exception])


def test_graph_nummer_und_seed_an_den_grenzen_wenn_sie_freigegeben_sind():
    for g in (C.GRAPH_MIN, C.GRAPH_MAX):
        at = _fresh_app()
        at.sidebar.selectbox(key="h_art").select("g50").run(timeout=TIMEOUT)
        at.sidebar.slider(key="h_graph").set_value(g).run(timeout=TIMEOUT)
        assert not at.exception, (g, [str(e) for e in at.exception])
    for seed in (0, C.SEED_MAX):
        at = _fresh_app()
        at.sidebar.selectbox(key="k_fam").select("pm").run(timeout=TIMEOUT)
        at.sidebar.number_input(key="k_seed").set_value(seed).run(timeout=TIMEOUT)
        at.sidebar.number_input(key="h_seed").set_value(seed).run(timeout=TIMEOUT)
        assert not at.exception, (seed, [str(e) for e in at.exception])


@pytest.mark.parametrize("gruppe,namen", [("hw", list(C.PRESETS_HW)), ("h", list(C.PRESETS_H)), ("k", list(C.PRESETS_K))])
def test_jede_voreinstellung_laeuft_ohne_fehler(gruppe, namen):
    assert namen, f"Gruppe {gruppe} hat keine Voreinstellungen"
    for name in namen:
        at = _fresh_app()
        at.sidebar.selectbox(key=f"preset_{gruppe}").select(name).run(timeout=TIMEOUT)
        assert not at.exception, (gruppe, name, [str(e) for e in at.exception])
        assert at.sidebar.selectbox(key=f"preset_{gruppe}").value == name


def test_jedes_verdikt_ist_sichtbar():
    at = _fresh_app()
    assert any("K8 passt in C2" in m.value and "22 Qubits" in m.value for m in at.success)
    assert any("Zufalls-Seed 0, 10 Neustarts" in m.value and "nicht minorminer" in m.value for m in at.info)
    assert any("r* = 3,00" in m.value for m in at.warning)  # Standard: K7, r = 2,0 unterhalb von r*
    assert not at.error


def test_n_gleich_acht_rechnet_erst_auf_knopfdruck():
    at = _fresh_app()
    at.sidebar.slider(key="k_n").set_value(8).run(timeout=TIMEOUT)
    assert not at.exception
    knoepfe = [b for b in at.button if b.key == "k_acht_knopf"]
    assert len(knoepfe) == 1  # noch nicht gerechnet
    knoepfe[0].click().run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    assert not [b for b in at.button if b.key == "k_acht_knopf"]
    assert any("22" in m.label or "22" in str(m.value) for m in at.metric)


def test_seed_und_graph_regler_sind_bei_der_clique_gesperrt():
    at = _fresh_app()
    assert at.sidebar.slider(key="h_graph").proto.disabled  # Standard: Clique
    at.sidebar.selectbox(key="h_art").select("g25").run(timeout=TIMEOUT)
    assert not at.sidebar.slider(key="h_graph").proto.disabled
    assert at.sidebar.number_input(key="k_seed").proto.disabled  # Standard: Max-Cut auf der Clique, keine Zufallsinstanz
    at.sidebar.selectbox(key="k_fam").select("qubo").run(timeout=TIMEOUT)
    assert not at.sidebar.number_input(key="k_seed").proto.disabled


def test_ansicht_m_gleich_16_n_gleich_64_ist_schnell_und_fehlerfrei():
    at = _fresh_app()
    at.sidebar.slider(key="hw_M").set_value(16).run(timeout=TIMEOUT)
    at.sidebar.slider(key="hw_n").set_value(64).run(timeout=TIMEOUT)
    assert not at.exception
    assert any("1086" in t.value for t in at.success)


def test_permalink_wird_auf_die_reglergrenzen_begrenzt():
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
    at.query_params["m"] = "99"
    at.query_params["kr"] = "-3"
    at.query_params["l"] = "7"
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    assert at.sidebar.slider(key="hw_M").value == C.M_MAX
    assert at.sidebar.slider(key="k_r").value == C.R_MIN
    assert at.sidebar.radio(key="hw_L").value == C.DEFAULT_L  # 7 ist keine Auswahl: Standard bleibt
