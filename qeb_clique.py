"""Dreieckskonstruktion (K_{L·M} in C_{M,M,L}), Beschneiden, Gradschranke und der erste Prüfer für Minor-Einbettungen.

Minor-Einbettung: je logischem Knoten eine Kette (zusammenhängende Qubitmenge), Ketten disjunkt, je logischer Kante mindestens ein Koppler zwischen den Ketten.
Zähleinheit überall: Qubits = Summe der Kettenlängen; daneben die längste Kette.
Die Konstruktion ist die bekannte „Dreieck“-Einbettung mit Ketten der Länge M + 1 (Choi 2011, TRIAD; Boothby, King, Roy, arXiv:1507.04774; vgl. Klymko u. a., arXiv:1210.8395);
die Zuordnung der Positionen ist hier selbst hergeleitet und wird von zwei Prüfern bestätigt (`verify` hier, `qeb_chimera.verify2`).
"""
from __future__ import annotations

from qeb_chimera import Zielgraph, cidx, verify2


def triangle_chains(M: int, L: int = 4) -> list[list[int]]:
    """Ketten der Clique K_{L·M} in C_M: logischer Knoten v = i·L + k hat das senkrechte Stück (x = i, y = 0..i, u = 1, k) und das waagerechte Stück (x = i..M−1, y = i, u = 0, k);
    beide treffen sich in der Zelle (i, i) über einen Koppler der Zelle. Jede Kette hat M + 1 Qubits."""
    chains = []
    for i in range(M):
        for k in range(L):
            ch = [cidx(M, L, i, y, 1, k) for y in range(i + 1)] + [cidx(M, L, x, i, 0, k) for x in range(i, M)]
            chains.append(sorted(ch))
    return chains


def verify(g: Zielgraph, nlog: int, ledges, chains) -> bool:
    """Erster Prüfer (Nachbarlisten): Ketten nichtleer, paarweise disjunkt, zusammenhängend, und jede logische Kante hat einen Koppler zwischen den Ketten."""
    if len(chains) != nlog:
        return False
    besitzer: dict[int, int] = {}
    for v, ch in enumerate(chains):
        if not ch:
            return False
        for q in ch:
            if q in besitzer or not 0 <= q < g.nq:
                return False
            besitzer[q] = v
    for ch in chains:
        chs = set(ch)
        stapel = [next(iter(chs))]
        besucht = {stapel[0]}
        while stapel:
            x = stapel.pop()
            for y in g.adj[x]:
                if y in chs and y not in besucht:
                    besucht.add(y)
                    stapel.append(y)
        if besucht != chs:
            return False
    sets = [set(c) for c in chains]
    return all(any(y in sets[b] for x in chains[a] for y in g.adj[x]) for a, b in ledges)


def beide_pruefer(g: Zielgraph, nlog: int, ledges, chains) -> bool:
    """True, wenn beide Prüfer ja sagen; sagen sie Verschiedenes, ist das ein Fehler im Code (AssertionError)."""
    a, b = verify(g, nlog, ledges, chains), verify2(g, nlog, ledges, chains)
    assert a == b, "die beiden Prüfer sind uneinig"
    return a


def prune_chains(g: Zielgraph, chains, ledges) -> list[list[int]]:
    """Entfernt aus jeder Kette Qubits (kleinste Nummer zuerst), solange die Kette zusammenhängend bleibt und jede logische Kante noch einen Koppler behält.
    Eigener Schritt dieser Demo, nicht Teil der Quelle: das Ergebnis ist gültig, aber nicht als kleinstmöglich bewiesen."""
    n = len(chains)
    nb = [[] for _ in range(n)]
    for a, b in ledges:
        nb[a].append(b)
        nb[b].append(a)
    chains = [sorted(c) for c in chains]
    for v in range(n):
        geaendert = True
        while geaendert and len(chains[v]) > 1:
            geaendert = False
            for q in list(chains[v]):
                rest = [x for x in chains[v] if x != q]
                rs = set(rest)
                besucht, stapel = {rest[0]}, [rest[0]]
                while stapel:
                    x = stapel.pop()
                    for y in g.adj[x]:
                        if y in rs and y not in besucht:
                            besucht.add(y)
                            stapel.append(y)
                if besucht != rs:
                    continue
                if all(any(y in set(chains[u]) for x in rest for y in g.adj[x]) for u in nb[v]):
                    chains[v] = rest
                    geaendert = True
                    break
    return chains


def known_embedding(g: Zielgraph, M: int, n: int, ledges, L: int = 4, prune: bool = True) -> list[list[int]]:
    """Dreieckskonstruktion für n ≤ L·M Knoten (logischer Knoten v bekommt Kette v), optional beschnitten. Für n < L·M ist das KEIN Spezialverfahren:
    es sind die ersten n Ketten der K_{L·M}-Konstruktion."""
    if not 1 <= n <= L * M:
        raise ValueError("Dreieckskonstruktion nur für 1 <= n <= L*M")
    ch = triangle_chains(M, L)[:n]
    return prune_chains(g, ch, ledges) if prune else ch


def clique_kanten(n: int) -> list[tuple[int, int]]:
    """Alle Paare i < j."""
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


def lower_bound(g: Zielgraph, nlog: int, ledges) -> int | None:
    """Untere Schranke aus dem Grad: Qubits ≥ Σ_v max(1, ⌈(d_v − 2)/(Δ − 2)⌉), Δ = höchster Grad des Zielgraphen.
    Beweis: eine Kette aus ℓ Qubits hat höchstens (Δ − 2)·ℓ + 2 ausgehende Kanten, weil ℓ − 1 innere Kanten je zwei Grad verbrauchen.
    Bei Δ ≤ 2 gibt es keine Schranke dieser Form (Rückgabe None), wenn ein Knoten Grad ≥ 3 hat, passt der Graph dort nie (dann ebenfalls None)."""
    d = [0] * nlog
    for a, b in ledges:
        d[a] += 1
        d[b] += 1
    D = g.maxdeg
    if D <= 2:
        return None
    return int(sum(max(1, -(-(x - 2) // (D - 2))) for x in d))


def konstruktion(g: Zielgraph, M: int, L: int, n: int, beschnitten: bool = True) -> dict:
    """Konstruktion K_n in C_{M,M,L} mit allen Kennzahlen; n muss ≤ L·M sein. Rückgabe: ketten, qubits, laengste, schranke, verhaeltnis (Zähler: Qubits der Konstruktion,
    Nenner: Schranke), gueltig (beide Prüfer)."""
    le = clique_kanten(n)
    ch = known_embedding(g, M, n, le, L, prune=beschnitten)
    q = sum(len(c) for c in ch)
    lb = lower_bound(g, n, le)
    return {"ketten": ch, "qubits": q, "laengste": max(len(c) for c in ch), "schranke": lb,
            "verhaeltnis": (q / lb) if lb else None, "gueltig": beide_pruefer(g, n, le, ch)}
