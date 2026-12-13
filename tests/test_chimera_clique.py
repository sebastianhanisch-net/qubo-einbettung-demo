"""Hardwaregraph und Clique-Einbettung: Handwerte (handbeispiele_04), Formeln, zweite Fassung der Definition, beide Prüfer, Gradschranke, Aufzählung in C1."""
import itertools

import pytest

import qeb_evaluation as EV
from qeb_aufzaehlung import alle_clique_einbettungen
from qeb_chimera import Zielgraph, chimera, chimera_kanten, chimera_kanten_praedikat, gradverteilung, ist_zweigeteilt, verify2, zaehlung
from qeb_clique import beide_pruefer, clique_kanten, konstruktion, known_embedding, lower_bound, prune_chains, triangle_chains, verify


# ------------------------------------------------------------------------------------------------------------ Handwerte (Zählung)
def test_c1_c2_c3_von_hand():
    """C1: 8 Qubits, 16 Koppler (K4,4), jedes Qubit Grad 4. C2: 32 Qubits, 64 + 8 + 8 = 80 Koppler, höchster Grad 5. C3: 72 Qubits, 144 + 48 = 192 Koppler, 24 Qubits mit Grad 6."""
    h1, h2, h3 = EV.hardware(1, 4), EV.hardware(2, 4), EV.hardware(3, 4)
    assert (h1["qubits"], h1["koppler"], h1["hoechster_grad"], h1["grad"]) == (8, 16, 4, {4: 8})
    assert (h2["qubits"], h2["koppler"], h2["hoechster_grad"]) == (32, 80, 5)
    assert (h3["qubits"], h3["koppler"], h3["hoechster_grad"], h3["grad"][6]) == (72, 192, 6, 24)


def test_c16_gleich_herstellerangabe():
    h = EV.hardware(16, 4)
    assert (h["qubits"], h["koppler"], h["hoechster_grad"]) == (2048, 6016, 6)
    assert h["hersteller"]["qubits"] == 2048 and h["hersteller"]["koppler"] == 6016
    assert h["zweite_fassung_ok"] is None  # über M = 8 läuft die zweite Fassung live nicht


@pytest.mark.parametrize("L", [2, 3, 4])
def test_formeln_fuer_m_1_bis_16(L):
    for M in range(1, 17):
        n, kanten = chimera_kanten(M, L)
        assert n == 2 * L * M * M
        assert len(kanten) == L * L * M * M + 2 * L * M * (M - 1)
        assert zaehlung(M, L)["qubits"] == n and zaehlung(M, L)["koppler"] == len(kanten)


@pytest.mark.parametrize("L", [2, 3, 4])
def test_hoechster_grad_und_zahl(L):
    for M in range(1, 9):
        g = chimera(M, L)
        z = zaehlung(M, L)
        grad = gradverteilung(g)
        hoechst = L if M == 1 else (L + 1 if M == 2 else L + 2)
        assert g.maxdeg == hoechst == z["hoechster_grad"]
        assert grad[hoechst] == z["hoechster_zahl"] == (2 * L * M * M if M <= 2 else 2 * L * M * (M - 2))


def test_erzeuger_gleich_praedikat_ueber_alle_paare():
    for L in (2, 3, 4):
        for M in range(1, 9 if L == 4 else 6):
            assert set(chimera(M, L).edges) == chimera_kanten_praedikat(M, L), (M, L)


def test_chimera_ist_zweigeteilt():
    for M in (1, 2, 5):
        assert ist_zweigeteilt(chimera(M, 4))
    assert not ist_zweigeteilt(Zielgraph(3, [(0, 1), (1, 2), (0, 2)]))


# ------------------------------------------------------------------------------------------------------------ Konstruktion
def test_k8_in_c2_von_hand():
    """K8 in C2: roh 4M(M+1) = 24 Qubits, beschnitten 22; Gradschranke n·⌈(n−3)/4⌉ = 8·2 = 16; Verhältnis 22/16."""
    g = chimera(2, 4)
    roh = konstruktion(g, 2, 4, 8, beschnitten=False)
    besch = konstruktion(g, 2, 4, 8, beschnitten=True)
    assert (roh["qubits"], besch["qubits"], besch["schranke"], besch["laengste"]) == (24, 22, 16, 3)
    assert besch["verhaeltnis"] == 22 / 16 and besch["gueltig"] and roh["gueltig"]


def test_k64_in_c16():
    k = konstruktion(chimera(16, 4), 16, 4, 64, beschnitten=True)
    assert (k["qubits"], k["schranke"], k["laengste"]) == (1086, 1024, 17) and k["gueltig"]
    assert round(k["verhaeltnis"], 3) == 1.061


def test_schranke_fuer_cliquen_ist_n_mal_aufgerundet():
    """Jeder Knoten von K_n hat Grad n − 1: Schranke n · ⌈(n − 3)/(Δ − 2)⌉ (hier Δ = 6 ab M = 3, also n · ⌈(n − 3)/4⌉)."""
    for M in range(3, 9):
        n = 4 * M
        assert lower_bound(chimera(M, 4), n, clique_kanten(n)) == n * -(-(n - 3) // 4)
    assert lower_bound(chimera(2, 4), 8, clique_kanten(8)) == 8 * -(-(8 - 3) // 3) == 16


def test_konstruktion_ueber_der_schranke_und_gueltig_fuer_alle_m_und_l():
    for L in (2, 3, 4):
        for M in range(1, 9):
            g = chimera(M, L)
            k = konstruktion(g, M, L, L * M, beschnitten=True)
            assert k["gueltig"]
            assert k["schranke"] is None or k["qubits"] >= k["schranke"]
            roh = konstruktion(g, M, L, L * M, beschnitten=False)
            assert roh["qubits"] == L * M * (M + 1)  # L·M Ketten zu je M + 1 Qubits
            assert k["qubits"] in (roh["qubits"], roh["qubits"] - 2)


def test_beschneiden_aendert_keine_gueltigkeit():
    g = chimera(3, 4)
    le = clique_kanten(10)
    ch = known_embedding(g, 3, 10, le, 4, prune=False)
    assert beide_pruefer(g, 10, le, ch) and beide_pruefer(g, 10, le, prune_chains(g, ch, le))


# ------------------------------------------------------------------------------------------------------------ zwei Prüfer
def test_pruefer_erkennen_dieselben_fehler(c1):
    le = clique_kanten(4)
    gut = [[0, 4], [1, 5], [2], [7]]  # a0b0, a1b1, a2, b3
    assert verify(c1, 4, le, gut) and verify2(c1, 4, le, gut)
    fehler_faelle = {
        "überlappende Ketten": [[0, 4], [4, 1], [2], [7]],
        "nicht zusammenhängende Kette": [[0, 1], [4, 5], [2], [7]],
        "fehlender Koppler (zwei Qubits derselben Seite)": [[0], [1], [4, 5], [6, 7]],
        "leere Kette": [[0, 4], [], [2], [7]],
    }
    for name, ch in fehler_faelle.items():
        a, b = verify(c1, 4, le, ch), verify2(c1, 4, le, ch)
        assert a is False and b is False, name


def test_pruefer_beide_stimmen_auf_zufallseinbettungen_ueberein():
    """Beide Prüfer gegeneinander auf 300 zufälligen (meist ungültigen) Aufteilungen in C1: sie dürfen nie verschieden urteilen."""
    import random

    rnd = random.Random(12345)
    g = chimera(1, 4)
    le = clique_kanten(4)
    gueltig = 0
    for _ in range(300):
        zuordnung = [rnd.randrange(-1, 4) for _ in range(8)]
        ch = [[q for q in range(8) if zuordnung[q] == v] for v in range(4)]
        a, b = verify(g, 4, le, ch), verify2(g, 4, le, ch)
        assert a == b
        gueltig += a
    assert gueltig > 0


# ------------------------------------------------------------------------------------------------------------ Aufzählung in C1
def test_aufzaehlung_c1_k4_k5_k6(c1):
    k4, k5, k6 = (alle_clique_einbettungen(c1, n) for n in (4, 5, 6))
    assert (k4["qubits_min"], k4["anzahl"]) == (6, 1656)  # K4 braucht 6 Qubits, obwohl die Gradschranke nur 4 verlangt
    assert (k5["qubits_min"], k5["anzahl"]) == (8, 96)
    assert (k6["anzahl"], k6["qubits_min"]) == (0, None)
    assert lower_bound(c1, 4, clique_kanten(4)) == 4


def test_aufzaehlung_beste_einbettung_ist_gueltig(c1):
    for n in (3, 4, 5):
        auf = alle_clique_einbettungen(c1, n)
        assert beide_pruefer(c1, n, clique_kanten(n), auf["beste"])
        assert sum(len(c) for c in auf["beste"]) == auf["qubits_min"]


def test_aufzaehlung_gegen_brute_force_c1_k3(c1):
    """Unabhängig: alle Zuordnungen der 8 Qubits zu {unbenutzt, 0, 1, 2}; gezählt werden die gültigen, bis auf die Namen der Ketten (÷ 3! für die drei Ketten)."""
    le = clique_kanten(3)
    gueltig = 0
    for z in itertools.product(range(-1, 3), repeat=8):
        ch = [[q for q in range(8) if z[q] == v] for v in range(3)]
        if all(ch) and verify(c1, 3, le, ch):
            gueltig += 1
    assert alle_clique_einbettungen(c1, 3)["anzahl"] * 6 == gueltig


def test_aufzaehlung_lehnt_zu_grossen_graphen_ab():
    with pytest.raises(ValueError):
        alle_clique_einbettungen(chimera(2, 4), 4)


def test_dreieckskonstruktion_ketten_sind_disjunkt():
    for M in (1, 2, 5):
        ch = triangle_chains(M, 4)
        assert len(ch) == 4 * M
        alle = [q for c in ch for q in c]
        assert len(alle) == len(set(alle))
