"""Instanzen (gegen qeb_model, die Kopie von isq_model) und die eigene Einbettungs-Heuristik: Wiederholung der V4-Werte, Schranke, Prüfer, Klassen."""
import numpy as np

import qeb_constants as C
import qeb_evaluation as EV
import qeb_model as MD
from qeb_chimera import chimera
from qeb_clique import beide_pruefer, clique_kanten, lower_bound
from qeb_heuristik import ARTEN, embed, fall, klasse, suche
from qeb_instanzen import Inst, make_maxcut, make_pm, make_qubo, paar_instanz, qubo_energie, seed_of, zufallsgraph


# ------------------------------------------------------------------------------------------------------------ Instanzen
def test_seed_of_eingefroren_und_reihenfolge():
    assert seed_of() == 0x1234567
    assert seed_of(1, 2) != seed_of(2, 1) and seed_of(1, 2) != seed_of(1, 3)
    assert seed_of(100000, 3, 6, 52, 0) == seed_of(100000, 3, 6, 52, 0)


def test_maxcut_gegen_modell_kopie_isq_model():
    """Unabhängiger Rechenweg: qeb_model.maxcut_qubo (E = −Schnitt) und die Ising-Energie F = Σ_Kanten s_i s_j hängen über F = m + 2E zusammen."""
    inst = make_maxcut(7, 0.5, seed_of(100000, 3, 7, 52, 3))
    kanten = inst.kanten()
    Q = MD.maxcut_qubo(7, [(i, j, 1) for i, j in kanten])
    E = MD.energien_qubo(Q)
    S = np.array([[1 if (k >> i) & 1 else -1 for i in range(7)] for k in range(2**7)])
    assert np.allclose(inst.F(S), len(kanten) + 2 * E)


def test_qubo_ising_umrechnung_f_gleich_vier_e():
    inst = make_qubo(6, 0.5, seed_of(100000, 3, 6, 50, 1))
    X = np.array([[(k >> i) & 1 for i in range(6)] for k in range(2**6)])
    assert np.allclose(inst.F(2 * X - 1), 4 * qubo_energie(inst, X))
    Qm = np.diag(inst.meta["diag"]) + np.triu(inst.meta["a"], 1)
    assert np.allclose(MD.energien_qubo(Qm), qubo_energie(inst, X))


def test_pm_hat_genau_m_kanten_mit_vorzeichen_eins():
    inst = make_pm(8, 14, seed_of(100000, 3, 8, 51, 0))
    werte = inst.A[np.triu_indices(8, 1)]
    assert np.count_nonzero(werte) == 14 and set(np.abs(werte[werte != 0])) == {1.0}


def test_clique_ist_vollstaendig_und_verbraucht_keine_zufallszahl():
    for n in (3, 6):
        assert len(make_maxcut(n, 1.0, 1).kanten()) == n * (n - 1) // 2
        assert zufallsgraph(n, 1.0, 5) == clique_kanten(n)


def test_paar_instanz_ist_reproduzierbar():
    for fam in ("maxcut", "pm", "qubo", "clique"):
        a, b = paar_instanz(fam, 6, 3), paar_instanz(fam, 6, 3)
        assert np.array_equal(a.A, b.A) and np.array_equal(a.g, b.g)


def test_max_kopplung_ist_einheit_der_kettenstaerke():
    assert make_maxcut(5, 1.0, 1).max_kopplung() == 1.0
    assert paar_instanz("qubo", 6, 0).max_kopplung() > 1.0


# ------------------------------------------------------------------------------------------------------------ Heuristik
def test_v4_werte_seed_0_werden_wiederholt():
    """Zufalls-Seed 0 der Messreihe 100000: dieselben Werte wie die Vormessung V4 (an04): K8 auf C2 22 Qubits, längste Kette 3, 8 von 10; K10 auf C3 35 Qubits, 9 von 10."""
    f = fall("clique", 8)
    r = suche(f["graph"], 8, f["kanten"], 10, 0, C.MESS_REIHE, f["M"])
    assert (r["beste"][0], r["beste"][1], r["erfolge"]) == (22, 3, 8)
    f = fall("clique", 10)
    r = suche(f["graph"], 10, f["kanten"], 10, 0, C.MESS_REIHE, f["M"])
    assert (r["beste"][0], r["beste"][1], r["erfolge"]) == (35, 5, 9)
    assert f["konstruktion"]["qubits"] == 38


def test_k9_in_c2_hat_keine_konstruktion_aber_die_heuristik_findet_eine():
    f = fall("clique", 9)
    assert f["M"] == 2 and f["konstruktion"] is None and f["schranke"] == 18
    r = suche(f["graph"], 9, f["kanten"], 10, 0, C.MESS_REIHE, f["M"])
    assert (r["beste"][0], r["beste"][1], r["erfolge"]) == (26, 4, 5)
    assert beide_pruefer(f["graph"], 9, f["kanten"], r["beste"][2])


def test_heuristik_nie_unter_der_gradschranke():
    for art in ("clique", "g25", "g50"):
        for n in (6, 8, 10):
            for gnr in (0, 1, 2, 3) if art != "clique" else (0,):
                f = fall(art, n, gnr)
                r = suche(f["graph"], n, f["kanten"], 3, 0, C.MESS_REIHE, f["M"], gnr)
                for q, _ in r["liste"]:
                    assert q >= f["schranke"], (art, n, gnr)


def test_jede_gefundene_einbettung_besteht_beide_pruefer():
    f = fall("g50", 8, 1)
    r = suche(f["graph"], 8, f["kanten"], 5, 7, C.MESS_REIHE, f["M"], 1)
    assert r["erfolge"] == 5
    for q, ll, ch in [r["beste"]]:
        assert beide_pruefer(f["graph"], 8, f["kanten"], ch)
        assert q == sum(len(c) for c in ch) and ll == max(len(c) for c in ch)


def test_gleicher_zufalls_seed_gleiche_antwort_anderer_seed_kann_abweichen():
    f = fall("clique", 8)
    a = suche(f["graph"], 8, f["kanten"], 3, 5, C.MESS_REIHE, f["M"])
    b = suche(f["graph"], 8, f["kanten"], 3, 5, C.MESS_REIHE, f["M"])
    assert a["liste"] == b["liste"]


def test_k6_passt_nicht_in_c1_heuristik_ohne_erfolg(c1):
    r = suche(c1, 6, clique_kanten(6), 5, 0, C.MESS_REIHE, 1)
    assert r["erfolge"] == 0 and r["beste"] is None


def test_embed_gibt_none_oder_gueltige_einbettung(c1):
    ch = embed(c1, 5, clique_kanten(5), 123)
    assert ch is None or beide_pruefer(c1, 5, clique_kanten(5), ch)


def test_fall_zielgraph_regel():
    assert fall("clique", 8)["M"] == 2 and fall("clique", 9)["M"] == 2 and fall("clique", 10)["M"] == 3
    assert fall("clique", 5)["M"] == 1 and fall("g25", 9)["M"] == 3
    assert set(ARTEN) == set(C.ARTEN)
    k = fall("clique", 4)
    assert k["konstruktion"]["qubits"] == 6 and k["schranke"] == 4


def test_klassen_alle_fuenf():
    assert klasse(None, 22) == "keine" and klasse(26, None) == "gefunden"
    assert klasse(20, 22) == "kleiner" and klasse(22, 22) == "gleich" and klasse(23, 22) == "größer"


def test_aufruf_liefert_alle_felder():
    h = EV.heuristik_aufruf("clique", 8, 0, 3, 0)
    for k in ("schranke", "konstruktion", "heuristik", "klasse", "erfolge", "zeit", "heuristik_ketten", "konstruktion_ketten"):
        assert k in h
    assert h["schranke"] == lower_bound(chimera(2, 4), 8, clique_kanten(8)) == 16


def test_inst_dataclass_energie_dreieck():
    inst = Inst("maxcut", 3, np.ones((3, 3)) - np.eye(3), np.zeros(3), 0.0, {})
    S = np.array([[1, 1, 1], [1, 1, -1]])
    assert list(inst.F(S)) == [3.0, -1.0]
