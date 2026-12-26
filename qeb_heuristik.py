"""Eigene, einfache Heuristik für Minor-Einbettungen auf Zielgraphen (Chimera), nicht abgestimmt und nicht minorminer.

Vereinfacht, in Anlehnung an Cai, Macready und Roy (arXiv:1406.2741, 2014): jeden logischen Knoten der Reihe nach neu setzen, indem ein Wurzel-Qubit mit
kleinster Summe gewichteter kürzester Wege (Dijkstra) zu den Ketten seiner schon gesetzten Nachbarn gesucht wird; mehrfach belegte Qubits werden teurer (Faktor 3 je Belegung, dazu
eine eigene Verlaufsstrafe), in Runden wiederholt, bis keine Überlappung mehr bleibt; danach drei Verbesserungsdurchgänge und Abschneiden unnötiger Blätter.
Abweichungen von Cai u. a.: dort wiegt ein Qubit D^(Zahl der Ketten darauf) (D = Durchmesser des Hardwaregraphen), und Pfad-Qubits, die nur auf einem Weg liegen, gehen an die Nachbarkette;
hier wiegt es (1 + Verlaufsstrafe) · 3^Belegung, und alle Pfad-Qubits gehen an die neue Kette.
Die Zahl der Runden ist 120, nichts ist abgestimmt: Aussagen über diese Heuristik gelten für genau diese Einstellung. Zufall nur über `SplitMix64` (plattformfest).
"""
from __future__ import annotations

import time

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from qeb_chimera import Zielgraph, chimera
from qeb_clique import beide_pruefer, known_embedding
from qeb_instanzen import seed_of, zufallsgraph
from qeb_rng import SplitMix64

RUNDEN = 120
BASIS = 3.0
VERBESSERUNGEN = 3


def _abstaende(g: Zielgraph, kosten: np.ndarray, quellen):
    """Kürzeste gewichtete Wege von der Menge `quellen` (Kosten des Qubits beim Betreten)."""
    daten = kosten[g.cols]
    G = csr_matrix((daten, g.cols, g.indptr), shape=(g.nq, g.nq))
    d, pred, _ = dijkstra(G, directed=True, indices=list(quellen), return_predecessors=True, min_only=True)
    return d, pred


def _zusammenhaengend(g: Zielgraph, menge: set[int]) -> bool:
    start = next(iter(menge))
    besucht, stapel = {start}, [start]
    while stapel:
        x = stapel.pop()
        for y in g.adj[x]:
            if y in menge and y not in besucht:
                besucht.add(y)
                stapel.append(y)
    return besucht == menge


def embed(g: Zielgraph, nlog: int, ledges, seed: int, runden: int = RUNDEN) -> list[list[int]] | None:
    """Ein Lauf der Heuristik: Ketten (Liste von Qubit-Listen) oder None, wenn nach `runden` Runden noch Überlappung bleibt oder ein Knoten nicht setzbar ist."""
    rng = SplitMix64(seed)
    nq = g.nq
    nb = [[] for _ in range(nlog)]
    for a, b in ledges:
        nb[a].append(b)
        nb[b].append(a)
    chains: list = [None] * nlog
    belegt = np.zeros(nq, dtype=np.int64)
    verlauf = np.zeros(nq)

    def setze(v, nur_freie=False):
        gesetzt = [u for u in nb[v] if chains[u] is not None]
        if nur_freie:
            kosten = np.where(belegt > 0, 1e6, 1.0)
        else:
            kosten = (1.0 + verlauf) * BASIS ** belegt.astype(np.float64)
        if not gesetzt:
            frei = np.flatnonzero(belegt == belegt.min())
            return [int(frei[rng.below(len(frei))])]
        dists, preds = [], []
        for u in gesetzt:
            d, pred = _abstaende(g, kosten, chains[u])
            dists.append(d)
            preds.append(pred)
        summe = np.sum(dists, axis=0) + kosten
        summe = np.where(np.isfinite(summe), summe, np.inf)
        m = summe.min()
        if not np.isfinite(m):
            return None
        kandidaten = np.flatnonzero(summe <= m + 1e-9)
        wurzel = int(kandidaten[rng.below(len(kandidaten))])
        kette = {wurzel}
        for u, pred in zip(gesetzt, preds):
            x = wurzel
            cu = set(chains[u])
            while x not in cu and pred[x] >= 0:
                kette.add(x)
                x = int(pred[x])
        return sorted(kette)

    reihenfolge = list(range(nlog))
    for _ in range(runden):
        rng.shuffle(reihenfolge)
        for v in reihenfolge:
            if chains[v] is not None:
                for q in chains[v]:
                    belegt[q] -= 1
                chains[v] = None
            kette = setze(v)
            if kette is None:
                return None
            chains[v] = kette
            for q in kette:
                belegt[q] += 1
        if belegt.max() <= 1:
            break
        verlauf += (belegt > 1)
    if belegt.max() > 1:
        return None
    for _ in range(VERBESSERUNGEN):
        besser = False
        rng.shuffle(reihenfolge)
        for v in reihenfolge:
            alt = chains[v]
            for q in alt:
                belegt[q] -= 1
            chains[v] = None
            neu = setze(v, nur_freie=True)
            if neu is not None and len(neu) < len(alt) and all(belegt[q] == 0 for q in neu):
                chains[v] = neu
                besser = True
            else:
                chains[v] = alt
            for q in chains[v]:
                belegt[q] += 1
        if not besser:
            break
    for v in range(nlog):
        geaendert = True
        while geaendert and len(chains[v]) > 1:
            geaendert = False
            chs = set(chains[v])
            for q in list(chains[v]):
                rest = chs - {q}
                if not _zusammenhaengend(g, rest):
                    continue
                if all(any(y in set(chains[u]) for x in rest for y in g.adj[x]) for u in nb[v]):
                    chains[v] = sorted(rest)
                    chs = rest
                    geaendert = True
                    break
    return chains


def suche(g: Zielgraph, n: int, ledges, neustarts: int, zufalls_seed: int, mess_reihe: int, M: int, graph_nr: int = 0, runden: int = RUNDEN) -> dict:
    """Ein „Aufruf“ der Demo: `neustarts` Läufe mit Zufalls-Seed `zufalls_seed` (Läufe r = 0 .. neustarts − 1, Seed seed_of(mess_reihe + Zufalls-Seed, 2, n, M, graph_nr, r)).
    Jede gefundene Einbettung läuft durch beide Prüfer (Uneinigkeit = AssertionError). Rückgabe: erfolge (Zahl), neustarts, beste (Qubits, längste Kette, Ketten) oder None,
    liste ((Qubits, längste Kette) je Erfolg), zeit (Sekunden, nur zur Anzeige: hängt vom Rechner ab)."""
    erfolge = []
    t0 = time.perf_counter()
    for r in range(neustarts):
        ch = embed(g, n, ledges, seed_of(mess_reihe + zufalls_seed, 2, n, M, graph_nr, r), runden)
        if ch is not None and beide_pruefer(g, n, ledges, ch):
            laengen = [len(c) for c in ch]
            erfolge.append((int(sum(laengen)), int(max(laengen)), ch))
    zeit = time.perf_counter() - t0
    beste = min(erfolge, key=lambda e: (e[0], e[1])) if erfolge else None
    return {"erfolge": len(erfolge), "neustarts": neustarts, "beste": beste, "liste": [(q, ll) for q, ll, _ in erfolge], "zeit": zeit}


ARTEN = {"clique": None, "g25": 0.25, "g50": 0.5}  # Graphart → Kantenwahrscheinlichkeit (None: vollständiger Graph)


def fall(art: str, n: int, graph_nr: int = 0) -> dict:
    """Aufgabe der Falle „Eine eigene Heuristik reicht“: Graphart ('clique', 'g25' = G(n; 0,25), 'g50' = G(n; 0,5)), n, Graph-Nummer (nur Zufallsgraphen).
    Ziel ist der kleinste Chimera-Graph, in dem die Dreieckskonstruktion für n Knoten läuft, C_{⌈n/4⌉}; Ausnahme Cliquen mit n = 4M + 1: dort C_M (K₉ in C₂, K₁₃ in C₃: keine Konstruktion,
    nur die Heuristik kann es versuchen). Rückgabe: M, Zielgraph, Kanten, Seed des Graphen, Konstruktion (dict oder None) und Schranke."""
    from qeb_clique import clique_kanten, lower_bound

    M = max(1, -(-n // 4))
    if art == "clique" and n % 4 == 1 and n > 1:
        M = (n - 1) // 4
    g = chimera(M, 4)
    p = ARTEN[art]
    gs = None if p is None else seed_of(100000, 1, n, int(round(p * 100)), graph_nr)
    kanten = clique_kanten(n) if p is None else zufallsgraph(n, p, gs)
    konstr = None
    if n <= 4 * M:
        ch = known_embedding(g, M, n, kanten, 4, prune=True)
        konstr = {"qubits": sum(len(c) for c in ch), "laengste": max(len(c) for c in ch), "ketten": ch, "gueltig": beide_pruefer(g, n, kanten, ch)}
    return {"art": art, "n": n, "M": M, "graph": g, "kanten": kanten, "graph_seed": gs, "konstruktion": konstr, "schranke": lower_bound(g, n, kanten)}


def klasse(beste_qubits: int | None, konstruktion_qubits: int | None) -> str:
    """Klasse eines Aufrufs gegen die Konstruktion: 'keine' (kein gültiger Lauf), 'gefunden' (es gibt keine Konstruktion), 'kleiner', 'gleich', 'größer'."""
    if beste_qubits is None:
        return "keine"
    if konstruktion_qubits is None:
        return "gefunden"
    if beste_qubits < konstruktion_qubits:
        return "kleiner"
    return "gleich" if beste_qubits == konstruktion_qubits else "größer"
