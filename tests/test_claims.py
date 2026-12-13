"""Die Zahlen der Befunde-Tabelle der README und der App-Texte, die diese Tests nennen, werden hier aus der eingefrorenen Messdatei qeb_eingefroren.json (tools/qeb_make_tables.py,
Mess-Seeds ab 100000) oder aus den Modulen neu bestimmt und mit dem Text verglichen. NICHT getestet sind die Plan-Zahlen im README-Abschnitt „Befunde und Korrekturen gegenüber dem Plan“
(Vormessung V4). Zeiten und Gleichstände der Plattform stehen nur als Bänder (nie als Einzelwert) in den Aussagen.

Einheiten: Qubits (Summe der Kettenlängen); „Instanzen“ = Aufgaben mit mindestens einer Kettenkante; „Zufalls-Seeds“ = Aufrufe der Heuristik mit Zufalls-Seed 0 bis 29."""
import json
import re
from pathlib import Path

import pytest

import qeb_evaluation as EV
from qeb_chimera import chimera
from qeb_clique import clique_kanten, konstruktion
from qeb_heuristik import fall, suche
from qeb_kette import eval_r

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
D = json.loads((ROOT / "qeb_eingefroren.json").read_text(encoding="utf-8"))


def _seeds_fall(art, n, graph):
    return next(z for z in D["heuristik_seeds"]["faelle"] if z["art"] == art and z["n"] == n and z["graph"] == graph)


def prozent(x, nenner):
    return f"{100 * x / nenner:.1f} %".replace(".", ",")


# ------------------------------------------------------------------------------------------------------------ Hardware und Konstruktion
def test_hardware_zahlen():
    h = EV.hardware(16, 4)
    assert (h["qubits"], h["koppler"]) == (2048, 6016)
    assert "2048 Qubits und 6016 Koppler" in README


def test_dreieckskonstruktion_verhaeltnis_faellt_von_1_5_auf_1_06():
    z = EV.tabelle_dreieck(4)
    v = [r["beschnitten"] / r["schranke"] for r in z]
    assert (z[0]["beschnitten"], z[0]["schranke"], round(v[0], 2)) == (6, 4, 1.5)
    assert (z[15]["beschnitten"], z[15]["schranke"], round(v[15], 2)) == (1086, 1024, 1.06)
    assert all(a >= b - 1e-12 for a, b in zip(v, v[1:]))  # monoton fallend: nur dann steht „fällt“ in der README
    assert all(r["gueltig"] for r in z)
    k8 = z[1]
    assert (k8["beschnitten"], k8["schranke"]) == (22, 16) and round(22 / 16, 2) == 1.38
    for s in ("22 Qubits", "Schranke 16", "1,38", "1086", "1024", "1,06", "von 1,50 (M = 1) auf 1,06 (M = 16"):
        assert s in README, s


def test_c1_k4_k5_k6_zahlen():
    for n, qubits, anzahl in ((4, 6, 1656), (5, 8, 96), (6, None, 0)):
        info = EV.clique_in_chimera(1, 4, n, True)
        assert info["aufzaehlung"]["anzahl"] == anzahl and info["aufzaehlung"]["qubits_min"] == qubits
    for s in ("1656", "96 Aufteilungen", "keine Einbettung"):
        assert s in README, s


# ------------------------------------------------------------------------------------------------------------ Heuristik
def test_k8_auf_c2_gleich_in_30_von_30():
    z = _seeds_fall("clique", 8, 0)
    assert z["klassen"] == {"gleich": 30} and (z["konstruktion"], z["schranke"]) == (22, 16)
    assert "K8 auf C2" in README and "30 von 30 Zufalls-Seeds gleich" in README


def test_k10_auf_c3_kleiner_28_gleich_1_groesser_1():
    z = _seeds_fall("clique", 10, 0)
    assert z["klassen"] == {"kleiner": 28, "gleich": 1, "größer": 1}
    assert (z["konstruktion"], z["konstruktion_laengste"], z["seed0"]["beste"], z["seed0"]["laengste"], z["seed0"]["erfolge"]) == (38, 4, 35, 5, 9)
    assert z["stabil_seed0"] and z["zahl_seed0"] == 28
    for s in ("28 von 30", "35 gegen 38", "längste Kette 5 gegen 4"):
        assert s in README, s


def test_k9_auf_c2_hat_keine_konstruktion_und_die_heuristik_findet_26():
    z = _seeds_fall("clique", 9, 0)
    assert z["konstruktion"] is None and z["klassen"] == {"gefunden": 30} and (z["seed0"]["beste"], z["seed0"]["erfolge"]) == (26, 5)
    # nicht in jedem Zufalls-Seed 26: über 30 Zufalls-Seeds 26 bis 28, Median 26 (qeb_seeds.txt: „beste Qubits 26/26.0/28“)
    assert (z["beste_min"], z["beste_median"], z["beste_max"], z["schranke"]) == (26, 26.0, 28, 18)
    assert "K9 auf C2" in README and "in allen 30 Zufalls-Seeds eine Einbettung, mit 26 bis 28 Qubits (Median 26; Schranke 18)" in README
    assert "im Zufalls-Seed 0 sind es 26 Qubits, und 5 von 10 Neustarts gelingen" in README
    assert "in jedem Zufalls-Seed" not in README


def test_zufallsgraphen_der_voreinstellungen_kleiner_in_30_von_30():
    for art, n, g in (("g50", 8, 0), ("g50", 8, 1), ("g50", 8, 2), ("g25", 10, 0), ("g25", 10, 1), ("g25", 10, 2), ("g50", 10, 0), ("g50", 10, 1), ("g50", 10, 2)):
        z = _seeds_fall(art, n, g)
        assert z["klassen"] == {"kleiner": 30}, (art, n, g)
        assert z["stabil_seed0"]
    assert "neun Zufallsgraphen" in README and "30 von 30" in README


def test_zufallsgraphen_32_graphen_28_kleiner_1_gleich_3_groesser():
    zz = D["heuristik_zufall"]
    assert (len(zz["zellen"]), zz["kleiner"], zz["gleich"], zz["groesser"], zz["ohne_erfolg"]) == (32, 28, 1, 3, 0)
    groesser = [(z["n"], z["art"]) for z in zz["zellen"] if z["beste"] is not None and z["beste"] > z["konstruktion"]]
    assert sorted(groesser) == [(16, "g50"), (20, "g50"), (20, "g50")]
    gleich = [(z["n"], z["art"], z["graph"]) for z in zz["zellen"] if z["beste"] == z["konstruktion"]]
    assert gleich == [(8, "g25", 0)]
    assert "28 kleiner, 1 gleich, 3 größer" in README
    for z in zz["zellen"]:
        assert z["beste"] >= z["schranke"]
    # Abstände und Erfolge der drei „größer“ (README: +2, +5 und +1 Qubits, je nur 3 gültige von 10 Neustarts)
    abstand = sorted(z["beste"] - z["konstruktion"] for z in zz["zellen"] if z["beste"] > z["konstruktion"])
    assert abstand == [1, 2, 5] and all(z["erfolge"] == 3 for z in zz["zellen"] if z["beste"] > z["konstruktion"])
    assert "+2, +5 und +1 Qubits" in README and "je nur 3 gültige von 10 Neustarts" in README
    assert "Dünne Graphen" not in README  # G(n; 0,5) ist nicht dünn: die Zeile heißt „Zufallsgraphen (Dichte 0,25 und 0,5)?“
    assert "Zufallsgraphen (Dichte 0,25 und 0,5)?" in README
    assert all(z["art"] in ("g25", "g50") for z in zz["zellen"]) and len(zz["zellen"]) == 4 * 2 * 4  # 4 Graphen je (n, Dichte), nur Zufalls-Seed 0
    assert "nur Zufalls-Seed 0" in README


def test_laengste_ketten_und_gesamtlaengen_stehen_so_in_readme_und_app():
    """README und App: längste Kette der Heuristik bei 32 Zufallsgraphen in 16 Fällen länger, 9 gleich, 7 kürzer; K16 9 bis 12 gegen 5; K12 und K16 in allen fünf Zufalls-Seeds größer."""
    zz = D["heuristik_zufall"]["zellen"]
    laenger = sum(1 for z in zz if z["laengste_beste"] > z["konstruktion_laengste"])
    gleich = sum(1 for z in zz if z["laengste_beste"] == z["konstruktion_laengste"])
    kuerzer = sum(1 for z in zz if z["laengste_beste"] < z["konstruktion_laengste"])
    assert (laenger, gleich, kuerzer) == (16, 9, 7)
    c = {z["n"]: z for z in D["heuristik_cliquen"]}
    lang16 = [s["laengste_beste"] for s in c[16]["seeds"]]
    assert (min(lang16), max(lang16), c[16]["konstruktion_laengste"]) == (9, 12, 5)
    assert all(c[n]["groesser"] == 5 and len(c[n]["seeds"]) == 5 for n in (12, 16))
    app = (ROOT / "app.py").read_text(encoding="utf-8")
    for s in ("in 16 Fällen länger, in 9 gleich, in 7 kürzer", "K16: 9 bis 12 gegen 5"):
        assert s in README and s in app, s
    assert "bei den Cliquen K12 und K16 immer längere" in app and "K10 (28 von 30)" in README
    assert "findet oft kürzere Gesamtlängen, aber" not in app


def test_cliquen_n_gleich_4m_ab_k12_verliert_die_heuristik():
    c = {z["n"]: z for z in D["heuristik_cliquen"]}
    assert (c[8]["gleich"], c[8]["kleiner"], c[8]["groesser"]) == (5, 0, 0)
    for n, konstr, lo, hi in ((12, 46, 47, 54), (16, 78, 90, 114)):
        bs = [s["beste"] for s in c[n]["seeds"]]
        assert c[n]["konstruktion"] == konstr and (min(bs), max(bs)) == (lo, hi)
        assert c[n]["groesser"] == 5 and c[n]["kleiner"] == 0 and c[n]["gleich"] == 0
    assert c[20]["konstruktion"] == 118 and (c[20]["groesser"], c[20]["ohne_erfolg"], len(c[20]["seeds"])) == (1, 2, 3)
    assert [s["beste"] for s in c[20]["seeds"] if s["beste"]] == [154]
    assert (c[13]["konstruktion"], c[13]["ohne_erfolg"], len(c[13]["seeds"])) == (None, 1, 3)
    for s in ("47 bis 54 gegen 46", "90 bis 114 gegen 78", "154 gegen 118", "2 von 3"):
        assert s in README, s


def test_zeitgrenze_live_n_ist_10():
    hs = D["heuristik_seeds"]
    assert hs["live_n"] == 10
    zp = {z["art"]: z for z in hs["zeitprobe"]}
    assert zp["clique"]["zeit_max"] > 5.0  # n = 12 ohne Spielraum: nur eingefroren (Messrechner; Zeiten hängen vom Rechner ab)
    assert "n ≤ 10" in README


def test_frische_rechnung_stimmt_mit_der_datei_fuer_schnelle_faelle():
    """Die Module liefern für die schnellen Fälle der Datei dieselben Werte (die langsamen prüft `tools/qeb_make_tables.py --check`)."""
    for art, n, g in (("g25", 10, 0), ("g50", 8, 1), ("g25", 10, 1)):
        z = _seeds_fall(art, n, g)
        f = fall(art, n, g)
        beste = []
        for s in range(30):
            r = suche(f["graph"], n, f["kanten"], 10, s, 100000, f["M"], g)
            beste.append(r["beste"][0] if r["beste"] else None)
        assert (min(beste), max(beste)) == (z["beste_min"], z["beste_max"])
        assert f["konstruktion"]["qubits"] == z["konstruktion"] and f["schranke"] == z["schranke"]


# ------------------------------------------------------------------------------------------------------------ Kettenstärke
def test_cliquen_k4_bis_k8_schwellen():
    erw = {4: (6, 2, 2, 1.0), 5: (12, 7, 3, 4 / 3), 6: (16, 10, 3, 2.0), 7: (19, 12, 3, 3.0), 8: (22, 14, 3, 3.0)}
    for c in D["kette"]["cliquen"]:
        nq, e, lang, rs = erw[c["n"]]
        assert (c["nq"], c["e"], c["lang"]) == (nq, e, lang) and c["r_stern"] == pytest.approx(rs, abs=1e-6)
        assert c["ocean"] >= c["r_stern"]
    k7 = next(c for c in D["kette"]["cliquen"] if c["n"] == 7)
    assert (k7["r_dek"], round(k7["r_stern"], 2)) == (2.01, 3.0)
    for s in ("K7: 2,01 gegen 3,00", "r\\* = 1, 4/3, 2, 3, 3"):
        assert s in README, s


def test_karte_599_instanzen():
    k = EV.karte_zahlen()
    assert (k["n_instanzen"], k["n_ohne_kette"]) == (599, 1)
    assert (k["frueh"], k["spaet"], k["schwelle"], k["dek_undef"]) == (191, 0, 408, 0)
    assert prozent(191, 599) == "31,9 %" and round(k["median_d"], 3) == 0.008
    assert k["r1_ueber_1"] == 109
    assert (k["ocean_ok"], round(k["ocean_min_quot"], 2)) == (597, 0.88)
    for s in ("599 Instanzen", "191 von 599", "31,9 %", "109 von 599", "597 von 599", "0,88", "408"):
        assert s in README, s


def test_karte_je_familie_und_r_gleich_1():
    k = EV.karte_zahlen()
    alle = {z["fam"]: z for z in k["zeilen"] if z["n"] is None}
    RS = k["RS"]
    j1, j15, j4 = RS.index(1.0), RS.index(1.5), RS.index(4.0)
    assert [(alle[f]["m"], alle[f]["intakt"][j1]) for f in ("maxcut", "qubo", "pm")] == [(120, 24), (239, 208), (240, 53)]
    assert sum(alle[f]["intakt"][j1] for f in alle) == 285 and sum(alle[f]["intakt"][j15] for f in alle) == 518 and sum(alle[f]["intakt"][j4] for f in alle) == 599
    assert [(alle[f]["frueh"]) for f in ("maxcut", "qubo", "pm")] == [23, 122, 46]
    assert [alle[f]["ueber1"] for f in ("maxcut", "qubo", "pm")] == [24, 31, 54]
    for s in ("24 von 120", "208 von 239", "53 von 240", "285 von 599", "518 von 599", "122 von 239", "46 von 240", "23 von 120"):
        assert s in README, s
    # r* = 1 genau (Gleichstand): 205 Instanzen, bei r = 1 nicht alle Grundzustände unversehrt; 109 über 1, 285 darunter (die 285 sind die bei r = 1 unversehrten)
    inst = [z for z in D["kette"]["instanzen"] if z["e"] > 0]
    gleich1 = [z for z in inst if abs(z["r_stern"] - 1) <= 1e-9]
    assert len(gleich1) == k["r1_gleich_1"] == 205 and all(z["intakt"][j1] == 0 for z in gleich1)
    assert sum(1 for z in inst if z["r_stern"] < 1 - 1e-9) == 285 and 109 + 205 + 285 == 599
    assert "und bei 205 genau bei 1 (Gleichstand: nicht alle Grundzustände unversehrt)" in README
    assert "bei {kz['r1_gleich_1']} genau bei 1" in (ROOT / "app.py").read_text(encoding="utf-8")
    # Familienanteile des Kippens vor r*: QUBO 51 %, ±1-Spinglas und Max-Cut je 19 %, Faktor 2,66 (die Zeile hieß früher „kein Faktor 2: kein Familienverdikt“, das war falsch)
    anteil = {f: alle[f]["frueh"] / alle[f]["m"] for f in alle}
    assert [round(100 * anteil[f]) for f in ("qubo", "pm", "maxcut")] == [51, 19, 19]
    assert round(anteil["qubo"] / anteil["maxcut"], 2) == 2.66 and anteil["qubo"] / max(anteil["pm"], anteil["maxcut"]) > 2.0
    for s in ("QUBO 122 von 239 (51 %)", "±1-Spinglas 46 von 240 (19 %)", "Max-Cut 23 von 120 (19 %)", "Faktor 2,66", "etwa 2,7-mal so oft", "Die Ursache ist nicht untersucht"):
        assert s in README, s
    for alt in ("kein Faktor 2", "Familienverdikt", "Familienaufteilung hat sich verschoben"):
        assert alt not in README, alt


def test_r_stern_null_bei_51_karteninstanzen_und_satz_nur_fuer_positives_r_stern():
    inst = [z for z in D["kette"]["instanzen"] if z["e"] > 0]
    assert sum(1 for z in inst if z["r_stern"] == 0) == 51
    assert "(für r\\* > 0)" in README and "51 von 599 Karteninstanzen" in README
    assert "für $r^* > 0$" in (ROOT / "app.py").read_text(encoding="utf-8")


def test_duenne_erweiterung_n_9_bis_12_ist_eine_auswahl():
    du = D["kette"]["duenn"]
    assert len(du) == 40 and all(z["e"] > 0 for z in du)
    import statistics

    assert round(statistics.median(z["r_stern"] for z in du), 2) == 0.34 and max(z["r_stern"] for z in du) == pytest.approx(2.0)
    assert sorted({z["lang"] for z in du}) == [2, 3, 4]
    RS = D["kette"]["RS"]
    assert sum(z["intakt"][RS.index(1.5)] for z in du) == 38 and sum(z["intakt"][RS.index(4.0)] for z in du) == 40
    assert max(z["nq"] for z in du) <= 22
    for s in ("40 von 80", "38 von 40"):
        assert s in README, s


def test_spreizung_verhaeltnis_hoechstens_2():
    sp = [z["spreiz_8_4"] for z in D["kette"]["instanzen"] if z["e"] > 0]
    assert len(sp) == 599 and max(sp) <= 2.0 + 1e-9 and round(min(sp), 2) == 1.68
    assert "höchstens 2" in README


def test_zufallsinstanzen_der_voreinstellungen_stehen_im_fenster_und_haben_die_behaupteten_eigenschaften():
    fen = D["kette"]["fenster"]
    for fam, seed in (("maxcut", 1), ("qubo", 0), ("pm", 2)):
        a = EV.kette_analyse(fam, 7, seed)
        assert fen[fam]["lo"] <= a["r_stern"] <= fen[fam]["hi"], fam
    spin = EV.kette_analyse("pm", 7, 2)
    assert spin["r_dek"] <= 0.05  # „gebrochene Grundzustände dekodieren hier schon bei kleinem r richtig“ (Hilfetext der Voreinstellung)
    pfad = EV.kette_analyse("pfad", 5, 0)
    assert (pfad["r_stern"], pfad["kettenkanten"]) == (0.0, 2)
    p = eval_r(pfad["ph"], pfad["kl"], 0.05)
    assert p["all_intact"]  # „jedes r über 0 hält sie“: bei der kleinsten Rasterstufe


def test_voreinstellungs_cliquen_der_kette_verdikte():
    """Von Hand aus dem Plan (pre): K4 Gleichstand bei 1,0; K5 bei r = 1 gebrochen; K6 bei 1,5 teils falsch; K7 bei 2,5 gebrochen und richtig; K8 bei 1,0 richtig."""
    import qeb_constants as C

    erwartet = {"K4 bei r = r* (Gleichstand)": "Gleichstand", "K5 unterhalb von r*": "kein Grundzustand ist unversehrt", "K6 unterhalb von r*": "nicht zu einem logischen Optimum",
                "K7: gebrochen und trotzdem richtig": "aber alle", "K8 (rechnet auf Knopfdruck)": "aber alle"}
    for name, teil in erwartet.items():
        p = C.PRESETS_K[name]
        a = EV.kette_analyse(p["k_fam"], p["k_n"], p["k_seed"])
        art, text, _ = EV.verdict_kette_punkt(a, p["k_r"])
        assert teil in text, (name, text)
        assert art != "error"


# ------------------------------------------------------------------------------------------------------------ Zahlen in den Texten der App
def test_zahlen_in_den_app_texten_stimmen_mit_den_konstanten_der_module():
    import inspect

    import qeb_constants as C
    import qeb_heuristik
    import qeb_kette

    app = (ROOT / "app.py").read_text(encoding="utf-8")
    assert qeb_heuristik.RUNDEN == 120 and "120 Runden" in app and "120 Runden" in README
    assert qeb_kette.MAX_QUBITS == 22 and "höchstens 22 Qubits" in app and "höchstens 22 Qubits" in README
    assert "1{,}414" in app and "1.414" in inspect.getsource(qeb_kette.ocean_default_r) and "1,414" in README
    assert C.K_N_LIVE == 7 and C.K_N_MAX == 8 and "n = 8" in app
    assert C.HEURISTIK_N_MAX == 10 and "Live bis n = 10" in app
    h = EV.hardware(16, 4)
    assert (h["qubits"], h["koppler"]) == (2048, 6016) and "C16 mit 2048 Qubits und 6016 Kopplern" in app
    assert C.M_MAX == 16 and C.M_ZEICHNUNG == 6 and C.M_ZWEITE_FASSUNG == 8


# ------------------------------------------------------------------------------------------------------------ Verfahren der Messung
def test_messreihe_und_seeds_stehen_in_der_datei():
    assert D["meta"]["mess_reihe"] == 100000 and D["meta"]["n_seeds"] == 30
    assert "ab 100000" in README
    # es gibt im Code keine Abstimm-Seeds (die Konstante MESS_REIHE sagt es ausdrücklich); die README darf keine behaupten
    assert "Abstimm-Seeds ab" not in README and "es gibt keine Abstimm-Seeds (nichts wird abgestimmt)" in README
    for datei in ROOT.glob("*.py"):
        assert "9000" not in datei.read_text(encoding="utf-8"), datei.name


def test_readme_behauptet_nicht_mehr_als_getestet_ist():
    """Die README sagt nicht „jede Zahl wird getestet“: getestet sind die Zahlen der Befunde-Tabelle, die Plan-Zahlen nicht (und diese sind als solche benannt)."""
    assert "Jede Zahl wird" not in README and "jede Zahl dieser README" not in README
    assert "was eine Zeile nicht nennt, ist nicht getestet" in README
    assert "Plan-Zahlen in diesem Abschnitt sind in keinem Test enthalten" in README
    # jeder in der Tabelle genannte Testname existiert wirklich in dieser Datei
    namen = set(re.findall(r"`(test_[a-z0-9_]+)`", README))
    quelle = Path(__file__).read_text(encoding="utf-8") + (ROOT / "tests" / "test_oracle_qubo_einbettung.py").read_text(encoding="utf-8")
    for n in namen:
        assert f"def {n}(" in quelle, n


def test_c1_aufteilungen_nach_qubitzahl_k4_k5():
    k4 = EV.clique_in_chimera(1, 4, 4, True)["aufzaehlung"]
    k5 = EV.clique_in_chimera(1, 4, 5, True)["aufzaehlung"]
    assert k4["anzahl"] == 1656 and k4["nach_qubits"] == {6: 288, 7: 768, 8: 600}  # kleinste Aufteilungen mit 6 Qubits: 288 von 1656
    assert k5["anzahl"] == 96 and k5["nach_qubits"] == {8: 96}
    assert "die kleinsten mit 6 Qubits, 288 davon" in README and "alle mit 8 Qubits" in README


def test_hersteller_aussagen_in_app_und_voreinstellungen_sind_eingeschraenkt():
    import qeb_constants as C

    app = (ROOT / "app.py").read_text(encoding="utf-8")
    assert "Der größte gebaute Hersteller-Chip" not in app
    assert "größte gebaute Chimera-Chip (C16, 2000Q-Generation, 2048 Qubits)" in app and "Advantage mit Pegasus-Topologie: 5640 gefertigte Qubits laut Herstellerdokumentation" in app
    assert "vor Veröffentlichung am Original prüfen" in app.split("Pegasus-Topologie: 5640")[1][:160]
    hilfe = C.PRESETS_H_HILFE["K8 auf C2"]
    assert "scharf" not in hilfe and "füllt C2 gerade aus (22 Qubits, Gradschranke 16)" in hilfe and "ob 22 das Minimum ist, ist nicht belegt" in hilfe


def test_karte_text_nennt_die_gitterweite_statt_eines_medians():
    app = (ROOT / "app.py").read_text(encoding="utf-8")
    assert "innerhalb der Gitterweite 0,01 der Dekodierschwelle" in app and "Median der Differenz" not in app


def test_konstruktion_der_cliquen_gegen_gradschranke_fuer_alle_n_bis_4m():
    for M in (2, 3, 4):
        g = chimera(M, 4)
        for n in range(2, 4 * M + 1):
            k = konstruktion(g, M, 4, n, True)
            assert k["gueltig"] and (k["schranke"] is None or k["qubits"] >= k["schranke"])
            assert len(clique_kanten(n)) == n * (n - 1) // 2
