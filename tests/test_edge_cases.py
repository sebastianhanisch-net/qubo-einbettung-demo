"""Randfälle: M = 1, n = 1 und 2, Graph ohne Kanten, n > 4M, Gleichstand bei J_c = r*, mehr als 22 Qubits, Randwerte der Regler."""
import numpy as np
import pytest

import qeb_constants as C
import qeb_evaluation as EV
from qeb_chimera import Zielgraph
from qeb_clique import beide_pruefer, clique_kanten, konstruktion, known_embedding, lower_bound
from qeb_heuristik import fall, suche
from qeb_instanzen import Inst
from qeb_kette import build_phys, eval_r, r_stern, sammle_klassen


def test_m_gleich_1_alle_l():
    for L in (2, 3, 4):
        h = EV.hardware(1, L)
        assert (h["qubits"], h["koppler"], h["hoechster_grad"]) == (2 * L, L * L, L)
        assert h["formel_ok"] and h["zweite_fassung_ok"]


def test_n_gleich_1_und_2_in_c1(c1):
    info1 = EV.clique_in_chimera(1, 4, 1, True)
    assert info1["qubits"] == 1 and EV.verdict_clique(info1)[0] in ("success", "info")
    info2 = EV.clique_in_chimera(1, 4, 2, True)
    assert info2["qubits"] == 2 and info2["gueltig"]
    assert beide_pruefer(c1, 2, clique_kanten(2), info2["ketten"])


def test_n_gleich_1_hat_keine_schranke_und_keine_kante(c1):
    assert lower_bound(c1, 1, []) == 1
    assert konstruktion(c1, 1, 4, 1)["gueltig"]


def test_konstruktion_ausserhalb_des_bereichs_wird_abgelehnt(c1):
    with pytest.raises(ValueError):
        known_embedding(c1, 1, 5, clique_kanten(5), 4)
    with pytest.raises(ValueError):
        known_embedding(c1, 1, 0, [], 4)


def test_graph_ohne_kanten_braucht_n_qubits(c2):
    r = suche(c2, 5, [], 3, 0, C.MESS_REIHE, 2)
    assert r["erfolge"] == 3 and r["beste"][0] == 5 and r["beste"][1] == 1


def test_hardware_bis_aufzaehlung_sind_gesperrt_fuer_grosse_zielgraphen():
    info = EV.clique_in_chimera(2, 4, 5, True)
    assert info["aufzaehlung"] is None and info["modus"] == "konstruktion"


def test_n_ueber_4m_ist_keine_konstruktion_und_ab_4m_plus_2_keine_aussage():
    assert EV.clique_in_chimera(2, 4, 9, True)["modus"] == "eingefroren"
    assert EV.clique_in_chimera(2, 4, 10, True)["modus"] == "keine_aussage"
    assert EV.clique_in_chimera(3, 4, 13, True)["modus"] == "eingefroren"
    assert EV.clique_in_chimera(16, 4, 64, True)["modus"] == "konstruktion"


def test_n_ueber_qubitzahl_in_c1_aufzaehlung_null_einbettungen():
    info = EV.clique_in_chimera(1, 2, 5, True)  # L = 2: 4 Qubits, K5 hat keine Chance
    assert info["aufzaehlung"]["anzahl"] == 0
    assert EV.verdict_clique(info)[0] == "warning"


def test_gleichstand_bei_jc_gleich_r_stern_ist_exakt(vierzyklus):
    A = np.ones((3, 3)) - np.eye(3)
    inst = Inst("maxcut", 3, A, np.zeros(3), 0.0, {})
    ph = build_phys(inst, [[0, 1], [2], [3]], vierzyklus)
    kl = sammle_klassen(ph)
    rs = r_stern(ph, kl)
    assert eval_r(ph, kl, rs)["n_tied"] >= 0
    gl = eval_r(ph, kl, rs)
    assert gl["any_intact"] and not gl["all_intact"]
    assert eval_r(ph, kl, rs + 1e-3)["all_intact"] and not eval_r(ph, kl, rs - 1e-3)["any_intact"]


def test_r_gleich_null_ist_erlaubt():
    a = EV.kette_analyse("clique", 4, 0)
    p = EV.kette_punkt(a, 0.0)
    assert p["n_intact"] <= p["n_gs"] and p["n_gs"] >= 1


def test_zielgraph_mit_isoliertem_qubit_und_ohne_kanten():
    g = Zielgraph(2, [])
    assert g.maxdeg == 0 and gradverteilung_leer(g) == {0: 2}


def gradverteilung_leer(g):
    from qeb_chimera import gradverteilung

    return gradverteilung(g)


def test_fall_regler_extreme():
    for art in C.ARTEN:
        for n in (C.HEURISTIK_N_MIN, C.HEURISTIK_N_MAX):
            for gnr in (C.GRAPH_MIN, C.GRAPH_MAX):
                f = fall(art, n, gnr)
                assert f["schranke"] is None or f["schranke"] >= 0
                assert f["M"] >= 1


def test_kette_familien_randwerte():
    for fam in C.FAMILIEN:
        for n in (C.K_N_MIN, C.K_N_LIVE):
            a = EV.kette_analyse(fam, n, 0)
            assert a["gitter"][0] == C.R_MIN and a["gitter"][-1] == C.R_MAX
            for r in (C.R_MIN, C.R_MAX):
                art, text, pt = EV.verdict_kette_punkt(a, r)
                assert art != "error", (fam, n, r, text)


def test_dichte_graphen_mehr_als_22_qubits_in_c2_werden_nicht_aufgezaehlt():
    """K8 roh hat 24 Qubits: die Kettenstärke-Ansicht rechnet nur die beschnittene Einbettung (22)."""
    a = EV.kette_analyse("clique", 8, 0)
    assert a["qubits"] == 22
