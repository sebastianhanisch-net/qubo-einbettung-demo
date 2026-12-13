"""Kettenstärke: Handbeispiel K3 auf einem 4-Kreis (handbeispiele_04), Satz über r* (oberhalb alle unversehrt, darunter keiner), Intakt-Identität, Spreizung, Randfälle."""
import math

import numpy as np
import pytest

import qeb_evaluation as EV
from qeb_chimera import Zielgraph
from qeb_instanzen import Inst, paar_instanz
from qeb_kette import MAX_QUBITS, analysiere, build_phys, eval_r, ocean_default_r, r_dekodier, r_stern, sammle_klassen

KETTEN_K3 = [[0, 1], [2], [3]]  # logisch 0 → {q0, q1}, 1 → {q2}, 2 → {q3}; Kettenkoppler q0-q1


def _k3(g, feld=0.0):
    A = np.ones((3, 3)) - np.eye(3)
    inst = Inst("maxcut", 3, A, np.array([feld, 0.0, 0.0]), 0.0, {})
    ph = build_phys(inst, KETTEN_K3, g)
    return inst, ph, sammle_klassen(ph)


def test_k3_auf_dem_vierkreis_r_stern_ist_eins(vierzyklus):
    """Von Hand: unversehrt E = −1 − J_c, gebrochen E = −3 + J_c; Gleichheit bei J_c = 1."""
    _, ph, kl = _k3(vierzyklus)
    assert r_stern(ph, kl) == pytest.approx(1.0)
    assert (ph.e, ph.nq) == (1, 4)
    assert kl.n_log_gs == 6 and kl.elog_min == -1.0


def test_k3_gleichstand_bei_r_stern_sechs_plus_zwei(vierzyklus):
    _, ph, kl = _k3(vierzyklus)
    p = eval_r(ph, kl, 1.0)
    assert (p["n_gs"], p["n_intact"]) == (8, 6)  # 6 unversehrte und 2 gebrochene zugleich
    assert p["any_intact"] and not p["all_intact"]


def test_k3_unterhalb_alle_gebrochen_aber_richtig_dekodiert(vierzyklus):
    _, ph, kl = _k3(vierzyklus)
    p = eval_r(ph, kl, 0.5)
    assert p["n_gs"] == 2 and p["n_intact"] == 0 and p["n_dec"] == 2 and p["all_dec"]  # Gleichstand → +1 und → −1: beide dekodieren zu einem logischen Optimum
    assert eval_r(ph, kl, 0.95)["n_intact"] == 0


def test_k3_oberhalb_alle_unversehrt_luecke_und_spreizung(vierzyklus):
    _, ph, kl = _k3(vierzyklus)
    p = eval_r(ph, kl, 2.0)
    assert (p["n_gs"], p["n_intact"]) == (6, 6)
    assert p["luecke"] == pytest.approx(2.0)  # unversehrt −3, bester gebrochener −3 + 2 = −1
    assert p["spreizung"] == pytest.approx(2.0)  # J_c / kleinster Koeffizient = 2 / 1
    for r, sp in ((4.0, 4.0), (8.0, 8.0)):
        assert eval_r(ph, kl, r)["spreizung"] == pytest.approx(sp)
        assert eval_r(ph, kl, r)["n_gs"] == 6 and eval_r(ph, kl, r)["all_intact"]  # oberhalb von r* ändert r nur den Preis


def test_k3_mit_feld_r_stern_drei_viertel(vierzyklus):
    """Feld 1/2 auf Spin 0, gleichmäßig auf die zwei Qubits der Kette (je 1/4): unversehrt X_min = −3/2, gebrochen −3; Gleichheit bei J_c = 3/4."""
    _, ph, kl = _k3(vierzyklus, feld=0.5)
    assert r_stern(ph, kl) == pytest.approx(0.75)


def test_ocean_voreinstellung_fuer_k3():
    A = np.ones((3, 3)) - np.eye(3)
    inst = Inst("maxcut", 3, A, np.zeros(3), 0.0, {})
    assert ocean_default_r(inst) == pytest.approx(1.414 * 1.0 * math.sqrt(2), abs=1e-3)


# ------------------------------------------------------------------------------------------------------------ Satz über r* an Zufallsinstanzen
@pytest.mark.parametrize("fam", ["maxcut", "qubo", "pm"])
def test_satz_oberhalb_alle_unversehrt_unterhalb_keiner_unversehrt(fam):
    """Je Familie 24 Instanzen (n = 5, 6): bei r* + 0,02 sind alle Grundzustände unversehrt, bei r* − 0,02 keiner; gleich bei r* mindestens einer unversehrt und einer gebrochen."""
    gezaehlt = 0
    for s in range(24):
        n = 5 + s % 2
        a = analysiere(paar_instanz(fam, n, s))
        if a["kettenkanten"] == 0:
            continue
        rs = a["r_stern"]
        if rs > 0:
            gezaehlt += 1
            assert eval_r(a["ph"], a["kl"], rs + 0.02)["all_intact"], (fam, n, s)
            assert eval_r(a["ph"], a["kl"], max(rs - 0.02, 0.0))["n_intact"] == 0, (fam, n, s)
            gl = eval_r(a["ph"], a["kl"], rs)
            assert gl["any_intact"] and not gl["all_intact"], (fam, n, s)
    assert gezaehlt >= 10


def test_zweihundert_zufallsinstanzen_satz_oberhalb_und_unterhalb():
    """200 Zufallsinstanzen (n = 4 bis 6, alle Familien): der Satz an r* ± 0,01 (r* > 0,01)."""
    prufungen = 0
    for s in range(200):
        fam = ("maxcut", "qubo", "pm")[s % 3]
        n = 4 + (s // 3) % 3
        a = analysiere(paar_instanz(fam, n, 1000 + s))
        rs = a["r_stern"]
        if a["kettenkanten"] == 0 or rs <= 0.011:
            continue
        prufungen += 1
        assert eval_r(a["ph"], a["kl"], rs + 0.01)["all_intact"], (fam, n, s)
        assert not eval_r(a["ph"], a["kl"], rs - 0.01)["any_intact"], (fam, n, s)
    assert prufungen >= 100


def test_intakt_identitaet_dekodierter_zustand_hat_die_logische_energie():
    """Für jeden unversehrten Grundzustand ist die physische Aufgabenenergie X gleich der logischen Energie des dekodierten Zustands: darum liegt bei unversehrten Grundzuständen das logische Optimum vor."""
    for s in range(12):
        a = analysiere(paar_instanz("qubo", 6, s))
        if a["kettenkanten"] == 0:
            continue
        p = eval_r(a["ph"], a["kl"], a["r_stern"] + 0.5)
        assert p["all_intact"] and p["all_dec"]
        assert p["E0"] == pytest.approx(a["kl"].elog_min - (a["r_stern"] + 0.5) * a["ph"].maxJ * a["ph"].e, abs=1e-6)


def test_spreizung_bei_acht_hoechstens_doppelt_so_gross_wie_bei_vier():
    """Oberhalb von r* (Grundzustände bei r = 4 und r = 8): Spreizung(8) ÷ Spreizung(4) ≤ 2, genauer = 2 sobald J_c der größte Koeffizient ist."""
    for fam in ("maxcut", "pm", "qubo"):
        for s in range(6):
            a = analysiere(paar_instanz(fam, 6, s))
            if a["kettenkanten"] == 0:
                continue
            s4 = eval_r(a["ph"], a["kl"], 4.0)["spreizung"]
            s8 = eval_r(a["ph"], a["kl"], 8.0)["spreizung"]
            assert s8 / s4 <= 2.0 + 1e-9


def test_dekodieren_ist_in_r_nicht_monoton_k7():
    """K7 (19 Qubits, r* = 3): bei r = 2,5 sind alle Grundzustände gebrochen und doch alle richtig dekodiert; bei r = 1,5 nicht alle richtig. Die Dekodierschwelle ist 2,01."""
    a = EV.kette_analyse("clique", 7, 0)
    assert a["qubits"] == 19 and a["kettenkanten"] == 12 and a["r_stern"] == pytest.approx(3.0)
    p25, p15 = eval_r(a["ph"], a["kl"], 2.5), eval_r(a["ph"], a["kl"], 1.5)
    assert p25["n_intact"] == 0 and p25["all_dec"]
    assert not p15["all_dec"]
    assert a["r_dek"] == pytest.approx(2.01)
    assert r_dekodier(a["ph"], a["kl"]) == pytest.approx(2.01)


@pytest.mark.parametrize("n,qubits,kanten,laengste,r_st", [(4, 6, 2, 2, 1.0), (5, 12, 7, 3, 4 / 3), (6, 16, 10, 3, 2.0), (8, 22, 14, 3, 3.0)])
def test_max_cut_cliquen_k4_bis_k8(n, qubits, kanten, laengste, r_st):
    a = EV.kette_analyse("clique", n, 0)
    assert (a["qubits"], a["kettenkanten"], a["laengste"]) == (qubits, kanten, laengste)
    assert a["r_stern"] == pytest.approx(r_st, abs=1e-6)


# ------------------------------------------------------------------------------------------------------------ Randfälle
def test_ohne_kettenkante_ist_r_stern_null():
    a = EV.kette_analyse("paare", 4, 0)
    assert a["kettenkanten"] == 0 and a["r_stern"] == 0.0


def test_pfad_hat_kettenkanten_aber_r_stern_null():
    a = EV.kette_analyse("pfad", 5, 0)
    assert a["kettenkanten"] == 2 and a["r_stern"] == 0.0


def test_mehr_als_22_qubits_werden_abgelehnt(c2):
    A = np.ones((8, 8)) - np.eye(8)
    inst = Inst("maxcut", 8, A, np.zeros(8), 0.0, {})
    from qeb_clique import known_embedding

    ch = known_embedding(c2, 2, 8, inst.kanten(), 4, prune=False)  # roh 24 Qubits
    assert sum(len(c) for c in ch) == 24 > MAX_QUBITS
    with pytest.raises(ValueError):
        build_phys(inst, ch, c2)


def test_logische_kante_ohne_koppler_wird_abgelehnt(vierzyklus):
    A = np.ones((3, 3)) - np.eye(3)
    inst = Inst("maxcut", 3, A, np.zeros(3), 0.0, {})
    with pytest.raises(ValueError):
        build_phys(inst, [[0], [2], [1]], vierzyklus)  # q0 und q2 sind nicht benachbart


def test_nicht_ganzzahlige_skalierung_wird_abgelehnt(vierzyklus):
    A = np.zeros((3, 3))
    A[0, 1] = A[1, 0] = 1.0 / 13.0
    inst = Inst("maxcut", 3, A, np.zeros(3), 0.0, {})
    with pytest.raises(ValueError):
        build_phys(inst, KETTEN_K3, vierzyklus)


def test_zielgraph_ohne_kanten_ist_gueltig():
    g = Zielgraph(3, [])
    assert g.maxdeg == 0
