"""Alle Einbettungen einer Clique K_n in einen sehr kleinen Zielgraphen (höchstens 8 Qubits, also C₁ mit L ≤ 4) durch vollständige Aufzählung.

Jedes Qubit ist unbenutzt, in einer vorhandenen Kette oder beginnt eine neue (Restricted-Growth-Zählung: jede Aufteilung genau einmal, bis auf die Namen der Ketten; das gilt nur für
Cliquen, deren Knoten austauschbar sind). Gültigkeit prüft `qeb_clique.verify`. Größere Zielgraphen werden abgelehnt (ValueError), nicht versucht.
"""
from __future__ import annotations

from qeb_chimera import Zielgraph
from qeb_clique import clique_kanten, verify

MAX_QUBITS_AUFZAEHLUNG = 8


def alle_clique_einbettungen(g: Zielgraph, n: int) -> dict:
    """Zahl der gültigen Aufteilungen von K_n in g, kleinste Qubitzahl (None, wenn keine), eine Einbettung mit dieser Qubitzahl und die Zahl der Aufteilungen je Qubitzahl (`nach_qubits`)."""
    if g.nq > MAX_QUBITS_AUFZAEHLUNG:
        raise ValueError(f"Aufzählung nur bis {MAX_QUBITS_AUFZAEHLUNG} Qubits (C₁); dieser Zielgraph hat {g.nq}")
    if n < 1:
        raise ValueError("n >= 1")
    le = clique_kanten(n)
    ergebnis = {"anzahl": 0, "qubits_min": None, "beste": None, "nach_qubits": {}}

    def rek(q, bloecke):
        if q == g.nq:
            if len(bloecke) == n:
                ketten = [sorted(b) for b in bloecke]
                if verify(g, n, le, ketten):
                    ergebnis["anzahl"] += 1
                    tot = sum(len(b) for b in ketten)
                    ergebnis["nach_qubits"][tot] = ergebnis["nach_qubits"].get(tot, 0) + 1
                    if ergebnis["qubits_min"] is None or tot < ergebnis["qubits_min"]:
                        ergebnis["qubits_min"] = tot
                        ergebnis["beste"] = ketten
            return
        rek(q + 1, bloecke)
        for b in bloecke:
            b.append(q)
            rek(q + 1, bloecke)
            b.pop()
        if len(bloecke) < n:
            bloecke.append([q])
            rek(q + 1, bloecke)
            bloecke.pop()

    rek(0, [])
    return ergebnis
