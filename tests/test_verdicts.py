"""Verdikte (reine Funktionen): jede Klasse, jede Voreinstellung, Ton (success/info/warning/error) und die Pflichtangaben im Text."""
import pytest

import qeb_constants as C
import qeb_evaluation as EV

ARTEN_OK = {"success", "info", "warning", "error"}


def _ok(v):
    kind, text = v[0], v[1]
    assert kind in ARTEN_OK and isinstance(text, str) and text
    assert "Quantenvorteil" not in text and "trägt" not in text and "tragen" not in text and "Schwanz" not in text
    return kind, text


# ------------------------------------------------------------------------------------------------------------ Experiment 1
def test_verdict_chimera_zaehlung_bestaetigt_und_herstellerangabe():
    kind, text = _ok(EV.verdict_chimera(EV.hardware(16, 4)))
    assert kind == "success" and "2048 Qubits" in text and "6016 Koppler" in text and "Herstellerangabe" in text and "King u. a. 2017" in text
    kind, text = _ok(EV.verdict_chimera(EV.hardware(3, 4)))
    assert kind == "success" and "72 Qubits" in text and "192 Koppler" in text and "zweiten Fassung" in text


def test_verdict_chimera_widerspruch_wird_laut():
    info = dict(EV.hardware(2, 4))
    info["formel_ok"] = False
    assert EV.verdict_chimera(info)[0] == "error"
    info = dict(EV.hardware(2, 4))
    info["zweite_fassung_ok"] = False
    assert EV.verdict_chimera(info)[0] == "error"


def test_verdict_clique_konstruktion_mit_verhaeltnis():
    kind, text = _ok(EV.verdict_clique(EV.clique_in_chimera(2, 4, 8, True)))
    assert kind == "success" and "22 Qubits" in text and "16 Qubits" in text and "1,38" in text and "Zähler" in text
    kind, text = _ok(EV.verdict_clique(EV.clique_in_chimera(16, 4, 64, True)))
    assert "1086" in text and "1024" in text and "1,06" in text


def test_verdict_clique_beschnitten_kleiner_als_konstruktion_hinweis():
    kind, text = _ok(EV.verdict_clique(EV.clique_in_chimera(3, 4, 10, True)))
    assert "beschnittene K12-Konstruktion" in text and "kein Verfahren" in text


def test_verdict_clique_c1_k5_passt_k6_nicht_k4_sechs_qubits():
    k5 = _ok(EV.verdict_clique(EV.clique_in_chimera(1, 4, 5, True)))
    assert k5[0] == "success" and "8 Qubits" in k5[1] and "96" in k5[1]
    k6 = _ok(EV.verdict_clique(EV.clique_in_chimera(1, 4, 6, True)))
    assert k6[0] == "warning" and "passt nicht" in k6[1] and "keine" in k6[1]
    k4 = _ok(EV.verdict_clique(EV.clique_in_chimera(1, 4, 4, True)))
    assert "6 Qubits (beschnitten)" in k4[1] and "als kleinste 6 Qubits" in k4[1] and "Gradschranke nicht scharf: 6 gegen Schranke 4" in k4[1]


def test_verdict_clique_k9_in_c2_eingefroren_und_darueber_keine_aussage():
    kind, text = _ok(EV.verdict_clique(EV.clique_in_chimera(2, 4, 9, True)))
    assert kind == "info" and "Eingefrorene Messung" in text and "nicht minorminer" in text
    kind, text = _ok(EV.verdict_clique(EV.clique_in_chimera(2, 4, 12, True)))
    assert kind == "info" and "Keine Aussage" in text


def test_verdict_clique_n_gleich_eins():
    kind, text = _ok(EV.verdict_clique(EV.clique_in_chimera(1, 4, 1, True)))
    assert "passt in C1" in text and "1 Qubit (" in text and "1 Qubits" not in text


# ------------------------------------------------------------------------------------------------------------ Experiment 2
@pytest.mark.parametrize("preset", list(C.PRESETS_H))
def test_verdict_heuristik_jede_voreinstellung_nennt_seed_neustarts_und_einordnung(preset):
    p = C.PRESETS_H[preset]
    h = EV.heuristik_aufruf(p["h_art"], p["h_n"], p["h_graph"], p["h_neustarts"], p["h_seed"])
    kind, text = _ok(EV.verdict_heuristik(h))
    assert f"Zufalls-Seed {p['h_seed']}" in text and f"{p['h_neustarts']} Neustarts" in text
    assert "nicht abgestimmt" in text and "nicht minorminer" in text
    assert "Über 30 Zufalls-Seeds" in text  # eingefrorene Streuung steht dabei, wenn mit 10 Neustarts gerechnet wurde


def test_verdict_heuristik_klassen_aus_bekannten_aufrufen():
    k8 = EV.verdict_heuristik(EV.heuristik_aufruf("clique", 8, 0, 10, 0))
    assert k8[0] == "info" and "Heuristik gleich" in k8[1] and "22 Qubits" in k8[1] and "gleich 30 von 30" in k8[1]
    k10 = EV.verdict_heuristik(EV.heuristik_aufruf("clique", 10, 0, 10, 0))
    assert k10[0] == "success" and "Heuristik kleiner (-3 Qubits)" in k10[1]
    assert "35 Qubits" in k10[1] and "38 Qubits" in k10[1] and "kleiner 28" in k10[1]
    k9 = EV.verdict_heuristik(EV.heuristik_aufruf("clique", 9, 0, 10, 0))
    assert k9[0] == "info" and "keine Dreieckskonstruktion" in k9[1] and "26 Qubits" in k9[1]


def test_verdict_heuristik_groesser_und_keine_gueltige():
    base = EV.heuristik_aufruf("clique", 8, 0, 3, 99)
    groesser = dict(base, heuristik=base["konstruktion"] + 2, klasse="größer", neustarts=3)
    kind, text = _ok(EV.verdict_heuristik(groesser))
    assert "Heuristik größer (+2" in text and "nicht minorminer" in text and "Über 30" not in text
    keine = dict(base, heuristik=None, klasse="keine", erfolge=0)
    kind, text = _ok(EV.verdict_heuristik(keine))
    assert kind == "warning" and "Erfolge 0 von" in text and "nicht, dass es keine Einbettung gibt" in text


def test_verdict_heuristik_ohne_30_seed_zeile_bei_anderen_neustarts():
    text = EV.verdict_heuristik(EV.heuristik_aufruf("clique", 8, 0, 3, 0))[1]
    assert "Über 30 Zufalls-Seeds" not in text


# ------------------------------------------------------------------------------------------------------------ Experiment 3
def test_verdict_kette_alle_faelle():
    assert EV.verdict_kette(1.0, 0.0, 0, False, False, True)[0] == "info"                                               # e = 0
    assert "Keine Kette nötig" in EV.verdict_kette(1.0, 0.0, 0, False, False, True)[1]
    k, t = EV.verdict_kette(1.0, 1.0, 2, True, False, True, 8)                                                          # Gleichstand
    assert k == "info" and "Gleichstand" in t
    k, t = EV.verdict_kette(2.0, 1.0, 2, True, True, True, 6, 6, 2.0)                                                   # darüber
    assert k == "success" and "alle 6 Grundzustände" in t and "Preis" in t and "höchstens linear" in t
    k, t = EV.verdict_kette(0.5, 1.0, 2, False, False, True, 2, 2)                                                      # darunter, alle richtig
    assert k == "info" and "alle 2" in t and "Das Dekodierte ist optimal, die Kette hält nicht" in t
    k, t = EV.verdict_kette(0.5, 1.0, 2, False, False, False, 10, 6)                                                    # darunter, nicht alle
    assert k == "warning" and "4 von 10" in t


def test_verdict_kette_r_stern_null_bei_r_null_ist_kein_gleichstand():
    k, t = EV.verdict_kette(0.0, 0.0, 2, True, True, True, 3)
    assert k == "success" and "r = 0 gleich r* = 0" in t and "Gleichstand" not in t


def test_verdict_kette_satzverletzung_wird_als_fehler_gemeldet():
    assert EV.verdict_kette(2.0, 1.0, 2, True, False, True, 6)[0] == "error"      # oberhalb, aber nicht alle unversehrt
    assert EV.verdict_kette(0.5, 1.0, 2, True, False, True, 6)[0] == "error"      # unterhalb, aber einer unversehrt
    assert EV.verdict_kette(1.0, 1.0, 2, False, False, True, 6)[0] == "error"     # Gleichstand ohne unversehrten


@pytest.mark.parametrize("n,rs", [(4, 1.0), (5, 4 / 3), (6, 2.0), (7, 3.0), (8, 3.0)])
def test_verdict_kette_cliquen_rasterpunkte(n, rs):
    """Jeder Rasterpunkt (81 Punkte) der Cliquen K4 bis K8: das Verdikt passt zur Lage von r gegen r* (Gleichstand nur, wenn r* auf dem Raster liegt)."""
    a =EV.kette_analyse("clique", n, 0)
    for r in a["gitter"]:
        art, text, pt = EV.verdict_kette_punkt(a, r)
        assert art != "error", (n, r, text)
        if r > rs + 1e-9:
            assert art == "success"
        elif abs(r - rs) < 1e-9:
            assert "Gleichstand" in text
        else:
            assert art in ("info", "warning") and pt["n_intact"] == 0
