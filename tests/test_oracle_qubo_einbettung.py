"""Orakel-Test qubo-einbettung-demo: die Kettenstärke-Schwelle r* gegen eine unabhängige Aufzählung mit exakten Brüchen (fractions).

Das Orakel kennt weder die Klassenformel noch die Skalierung K des Moduls: Es rechnet das physische Modell aus der Definition neu auf (Felder gleichmäßig auf die Kette,
jede logische Kopplung gleichmäßig auf alle Koppler zwischen den Ketten, Kettenkopplung −J_c·s_a·s_b), zählt alle 2^Qubits Zustände mit Brüchen und sucht die Schwelle durch
Absuchen eines J_c-Gitters der Weite 1/60 (r* = 4/3 und 3 liegen darauf). Verglichen wird (a) die Zahl der Grundzustände und der unversehrten bei mehreren r mit eval_r,
(b) das kleinste Gitter-J_c ohne Gleichstand mit r* des Moduls, (c) die Handbeispiele von Hand. Zweites Orakel für die Einbettung: networkx (Minor-Prüfung), wenn vorhanden.
"""
import itertools
from fractions import Fraction as Fr

import numpy as np
import pytest

from qeb_instanzen import paar_instanz
from qeb_kette import analysiere, eval_r


def _physisch(inst, ketten, g):
    """Unabhängig aufgebautes Modell: Qubit-Liste, Felder, Kopplungen (Fractions), Kettenkanten."""
    qs = sorted(q for c in ketten for q in c)
    pos = {q: i for i, q in enumerate(qs)}
    h = [Fr(0)] * len(qs)
    for v, c in enumerate(ketten):
        for q in c:
            h[pos[q]] += Fr(inst.g[v]).limit_denominator(1000) / len(c)
    J = {}
    for a in range(inst.n):
        for b in range(a + 1, inst.n):
            w = Fr(inst.A[a, b]).limit_denominator(1000)
            if w == 0:
                continue
            paare = [(pos[x], pos[y]) for x in ketten[a] for y in ketten[b] if y in g.adjset[x]]
            for p, q in paare:
                J[(min(p, q), max(p, q))] = J.get((min(p, q), max(p, q)), Fr(0)) + w / len(paare)
    kk = [(pos[x], pos[y]) for c in ketten for x in c for y in c if x < y and y in g.adjset[x]]
    return qs, h, J, kk, pos


def _alle_zustaende(inst, ketten, g):
    """Liste (X, P, unversehrt, dekodiert-optimal) über alle 2^nq Zustände, mit Brüchen."""
    qs, h, J, kk, pos = _physisch(inst, ketten, g)
    nq = len(qs)
    const = Fr(inst.const).limit_denominator(1000)
    gl = [Fr(inst.g[v]).limit_denominator(1000) for v in range(inst.n)]
    A = [[Fr(inst.A[a, b]).limit_denominator(1000) for b in range(inst.n)] for a in range(inst.n)]
    log_e = {}
    for s in itertools.product((1, -1), repeat=inst.n):
        log_e[s] = const + sum(gl[v] * s[v] for v in range(inst.n)) + sum(A[a][b] * s[a] * s[b] for a in range(inst.n) for b in range(a + 1, inst.n))
    emin = min(log_e.values())
    zeilen = []
    for s in itertools.product((1, -1), repeat=nq):
        X = const + sum(h[i] * s[i] for i in range(nq)) + sum(w * s[p] * s[q] for (p, q), w in J.items())
        P = sum(s[p] * s[q] for p, q in kk)
        heil = all(len({s[pos[q]] for q in c}) == 1 for c in ketten)
        dek = tuple((1 if sum(s[pos[q]] for q in c) >= 0 else -1) for c in ketten)  # Mehrheit, Gleichstand → +1
        zeilen.append((X, P, heil, log_e[dek] == emin))
    return zeilen, len(kk)


def _grundzustaende(zeilen, Jc):
    best = min(X - Jc * P for X, P, _, _ in zeilen)
    return [z for z in zeilen if z[0] - Jc * z[1] == best]


@pytest.mark.parametrize("fam,n,s", [("maxcut", 5, 0), ("pm", 5, 1), ("qubo", 5, 2), ("clique", 5, 0), ("clique", 4, 0)])
def test_grundzustaende_und_unversehrte_gegen_bruchrechnung(fam, n, s):
    inst = paar_instanz(fam, n, s)
    a = analysiere(inst)
    if a["kettenkanten"] == 0:
        pytest.skip("keine Kette")
    zeilen, e = _alle_zustaende(inst, a["ketten"], a["graph"])
    maxj = max(abs(Fr(x).limit_denominator(1000)) for x in np.abs(inst.A).ravel())
    for r in (Fr(0), Fr(1, 2), Fr(1), Fr(3, 2), Fr(5, 2), Fr(4)):
        gs = _grundzustaende(zeilen, r * maxj)
        p = eval_r(a["ph"], a["kl"], float(r))
        assert p["n_gs"] == len(gs), (fam, n, s, r)
        assert p["n_intact"] == sum(1 for z in gs if z[2]), (fam, n, s, r)
        assert p["n_dec"] == sum(1 for z in gs if z[3]), (fam, n, s, r)


@pytest.mark.parametrize("fam,n,s", [("maxcut", 5, 0), ("pm", 5, 1), ("qubo", 5, 2), ("pm", 6, 2), ("clique", 5, 0)])
def test_r_stern_aus_dem_kleinsten_gitter_ohne_klassenformel(fam, n, s):
    """Kleinstes Gitter-J_c (Weite 1/60 in Einheiten von max|J|), bei dem alle Grundzustände unversehrt sind und es für alle größeren so bleibt, darf r* höchstens um ein Gitter überschreiten."""
    inst = paar_instanz(fam, n, s)
    a = analysiere(inst)
    if a["kettenkanten"] == 0:
        pytest.skip("keine Kette")
    zeilen, e = _alle_zustaende(inst, a["ketten"], a["graph"])
    maxj = max(abs(Fr(x).limit_denominator(1000)) for x in np.abs(inst.A).ravel())
    schritt = Fr(1, 60)
    erster = None
    for i in range(0, 60 * 6 + 1):
        r = i * schritt
        if all(z[2] for z in _grundzustaende(zeilen, r * maxj)):
            erster = r
            break
    assert erster is not None
    rs = Fr(a["r_stern"]).limit_denominator(100000)
    # unterhalb des Gitterpunkts gab es einen gebrochenen Grundzustand (oder Gleichstand), oberhalb sind alle unversehrt
    assert rs <= erster < rs + schritt + Fr(1, 10**6) or rs == 0, (fam, n, s, float(rs), float(erster))


def test_handbeispiel_k3_vierkreis_mit_bruechen(vierzyklus):
    from qeb_instanzen import Inst

    inst = Inst("maxcut", 3, np.ones((3, 3)) - np.eye(3), np.zeros(3), 0.0, {})
    zeilen, e = _alle_zustaende(inst, [[0, 1], [2], [3]], vierzyklus)
    assert e == 1
    gs1 = _grundzustaende(zeilen, Fr(1))
    assert len(gs1) == 8 and sum(1 for z in gs1 if z[2]) == 6
    gs2 = _grundzustaende(zeilen, Fr(2))
    assert len(gs2) == 6 and all(z[2] for z in gs2)
    assert len(_grundzustaende(zeilen, Fr(1, 2))) == 2 and not any(z[2] for z in _grundzustaende(zeilen, Fr(1, 2)))


def test_einbettungen_sind_minoren_nach_networkx():
    """Unabhängiges Orakel für die Prüfer: die Ketten werden zu einem Graphen zusammengezogen (networkx); der Minor muss alle logischen Kanten enthalten."""
    nx = pytest.importorskip("networkx")
    from qeb_chimera import chimera
    from qeb_clique import clique_kanten, known_embedding

    for M, n in ((1, 4), (2, 8), (2, 6), (3, 12), (3, 10)):
        g = chimera(M, 4)
        ch = known_embedding(g, M, n, clique_kanten(n), 4, prune=True)
        G = nx.Graph(list(g.edges))
        for c in ch:
            assert nx.is_connected(G.subgraph(c))
        assert len({q for c in ch for q in c}) == sum(len(c) for c in ch)
        for a, b in clique_kanten(n):
            assert any(G.has_edge(x, y) for x in ch[a] for y in ch[b]), (M, n, a, b)
