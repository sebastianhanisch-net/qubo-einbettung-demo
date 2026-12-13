"""Chimera-Graph C_{M,M,L} aus der Definition, Zählformeln und ein zweiter, unabhängiger Prüfer für Einbettungen.

Definition (Boothby, King, Roy, arXiv:1507.04774, Stufe T, vor Veröffentlichung am Original zu prüfen): Qubit (x, y, u, k), x, y ∈ 0..M−1, u ∈ {0, 1} (0 waagerecht, 1 senkrecht),
k ∈ 0..L−1. Koppler: in der Zelle jedes (x,y,0,k₁) mit jedem (x,y,1,k₂) (K_{L,L}); (x,y,0,k) ~ (x+1,y,0,k); (x,y,1,k) ~ (x,y+1,1,k).
Es gibt zwei Fassungen: den Erzeuger `chimera_kanten` (Schleifen, Qubit-Nummer `cidx`) und `chimera_kanten_praedikat` (ein Prädikat über alle Knotenpaare der Koordinaten); die Tests
vergleichen beide. Alles ist ein selbst gebauter, idealisierter Graph ohne Ausfälle, kein Nachbau eines Geräts.
"""
from __future__ import annotations

import numpy as np

# Herstellerangabe (kein eigenes Messergebnis): C_16 mit L = 4 hat 2048 Qubits und 6016 Koppler (King u. a., arXiv:1701.04579, 2017, Stufe T). Die Demo rechnet dieselben Zahlen aus der Definition.
HERSTELLER_C16 = {"qubits": 2048, "koppler": 6016, "quelle": "King u. a. 2017 (arXiv:1701.04579, gelesen: Teile, Stufe T)"}


def cidx(M: int, L: int, x: int, y: int, u: int, k: int) -> int:
    """Nummer des Qubits (x, y, u, k)."""
    return ((y * M + x) * 2 + u) * L + k


def cdecode(M: int, L: int, q: int) -> tuple[int, int, int, int]:
    """Koordinaten (x, y, u, k) zur Qubit-Nummer."""
    k = q % L
    q //= L
    u = q % 2
    q //= 2
    return q % M, q // M, u, k


def chimera_kanten(M: int, L: int = 4) -> tuple[int, list[tuple[int, int]]]:
    """Erzeuger: (Zahl der Qubits, Kantenliste mit a < b). Kein Kantenpaar doppelt."""
    ed = []
    for y in range(M):
        for x in range(M):
            for k1 in range(L):
                for k2 in range(L):
                    ed.append((cidx(M, L, x, y, 0, k1), cidx(M, L, x, y, 1, k2)))
            for k in range(L):
                if x + 1 < M:
                    ed.append((cidx(M, L, x, y, 0, k), cidx(M, L, x + 1, y, 0, k)))
                if y + 1 < M:
                    ed.append((cidx(M, L, x, y, 1, k), cidx(M, L, x, y + 1, 1, k)))
    return 2 * L * M * M, [(min(a, b), max(a, b)) for a, b in ed]


def chimera_kanten_praedikat(M: int, L: int = 4) -> set[tuple[int, int]]:
    """Zweite Fassung: jedes Paar von Koordinaten wird gegen das Prädikat „benachbart“ geprüft (O(Qubits²), nur für kleine M gedacht)."""
    qs = [(x, y, u, k) for y in range(M) for x in range(M) for u in (0, 1) for k in range(L)]

    def benachbart(a, b):
        (x1, y1, u1, k1), (x2, y2, u2, k2) = a, b
        if (x1, y1) == (x2, y2) and u1 != u2:
            return True
        if u1 == u2 == 0 and y1 == y2 and k1 == k2 and abs(x1 - x2) == 1:
            return True
        return bool(u1 == u2 == 1 and x1 == x2 and k1 == k2 and abs(y1 - y2) == 1)

    idx = {q: cidx(M, L, *q) for q in qs}
    return {(min(idx[a], idx[b]), max(idx[a], idx[b])) for i, a in enumerate(qs) for b in qs[i + 1:] if benachbart(a, b)}


class Zielgraph:
    """Hardwaregraph mit Nachbarlisten, Nachbarmengen und Kantenmenge."""

    def __init__(self, nq: int, edges):
        self.nq = nq
        self.edges = [(min(a, b), max(a, b)) for a, b in edges]
        self.adj: list[list[int]] = [[] for _ in range(nq)]
        for u, v in self.edges:
            self.adj[u].append(v)
            self.adj[v].append(u)
        for lst in self.adj:
            lst.sort()
        self.adjset = [set(a) for a in self.adj]
        self.deg = np.array([len(a) for a in self.adj], dtype=np.int64)
        self.maxdeg = int(self.deg.max()) if nq else 0
        rows = np.array([u for u, v in self.edges] + [v for u, v in self.edges], dtype=np.int64)
        cols = np.array([v for u, v in self.edges] + [u for u, v in self.edges], dtype=np.int64)
        order = np.lexsort((cols, rows))
        self.rows, self.cols = rows[order], cols[order]
        self.indptr = np.concatenate([[0], np.cumsum(np.bincount(self.rows, minlength=nq))])
        self.M = None
        self.L = None


def chimera(M: int, L: int = 4) -> Zielgraph:
    """C_{M,M,L} als Zielgraph (M ≥ 1, L ≥ 1)."""
    nq, ed = chimera_kanten(M, L)
    g = Zielgraph(nq, ed)
    g.M, g.L = M, L
    return g


def zaehlung(M: int, L: int = 4) -> dict:
    """Formeln: Qubits 2LM², Koppler L²M² + 2LM(M−1), höchster Grad (L+2 ab M ≥ 3, L+1 bei M = 2, L bei M = 1), Zahl der Qubits mit höchstem Grad: 2LM(M−2) ab M ≥ 3, sonst alle."""
    qubits = 2 * L * M * M
    koppler = L * L * M * M + 2 * L * M * (M - 1)
    hoechster = L + (2 if M >= 3 else (1 if M == 2 else 0))
    hoechster_zahl = 2 * L * M * (M - 2) if M >= 3 else qubits  # M = 1, 2: alle Qubits haben den (gleichen) höchsten Grad
    return {"qubits": qubits, "koppler": koppler, "hoechster_grad": hoechster, "hoechster_zahl": hoechster_zahl}


def gradverteilung(g: Zielgraph) -> dict[int, int]:
    """Grad → Zahl der Qubits."""
    werte, zahlen = np.unique(g.deg, return_counts=True)
    return {int(w): int(z) for w, z in zip(werte, zahlen)}


def ist_zweigeteilt(g: Zielgraph) -> bool:
    """Zweifärbbar? (Suche über Nachbarlisten, ohne die Koordinaten zu benutzen. Chimera ist zweigeteilt; eine Färbung ist (x + y + u) mod 2.)"""
    farbe: dict[int, int] = {}
    for s in range(g.nq):
        if s in farbe:
            continue
        farbe[s] = 0
        todo = [s]
        while todo:
            v = todo.pop()
            for w in g.adj[v]:
                if w not in farbe:
                    farbe[w] = 1 - farbe[v]
                    todo.append(w)
                elif farbe[w] == farbe[v]:
                    return False
    return True


def verify2(g: Zielgraph, nlog: int, ledges, chains) -> bool:
    """Zweiter Prüfer (Kantenmenge statt Nachbarlisten): Ketten nichtleer, disjunkt, zusammenhängend, jede logische Kante hat einen Koppler zwischen den Ketten.
    Arbeitet über die Kantenmenge des Zielgraphen und die Besitzer-Abbildung, nicht über Nachbarlisten wie `qeb_clique.verify`."""
    if len(chains) != nlog:
        return False
    es = set(g.edges)
    besitzer: dict[int, int] = {}
    for v, ch in enumerate(chains):
        if not ch:
            return False
        for q in ch:
            if q in besitzer or not 0 <= q < g.nq:
                return False
            besitzer[q] = v
    for ch in chains:
        gesehen = {ch[0]}
        todo = [ch[0]]
        while todo:
            a = todo.pop()
            for b in ch:
                if b not in gesehen and (min(a, b), max(a, b)) in es:
                    gesehen.add(b)
                    todo.append(b)
        if len(gesehen) != len(ch):
            return False
    paare = set()
    for a, b in es:
        if a in besitzer and b in besitzer and besitzer[a] != besitzer[b]:
            paare.add((min(besitzer[a], besitzer[b]), max(besitzer[a], besitzer[b])))
    return all((min(a, b), max(a, b)) in paare for a, b in ledges)
