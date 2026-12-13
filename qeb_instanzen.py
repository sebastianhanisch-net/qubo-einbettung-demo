"""Erfundene logische Instanzen im Ising-Modell, ganzzahlig, mit dem Zufallsgenerator der Demo (SplitMix64, `qeb_rng`).

Modell (immer ganzzahlig):  F(s) = const + g · s + Σ_{i<j} A_ij s_i s_j,  s_i ∈ {−1, +1}, minimieren. Spin s = 1 − 2b (Bit b = 1 ↔ s = −1); QUBO-Variable x = (1 + s)/2.
Die Erzeuger folgen der Ziehungsreihenfolge des Stücks „Matrix“ der Linie (je Paar i < j erst `random() < p`, dann das Gewicht), sind aber eigene Funktionen dieser Demo
(`tests/test_instanzen.py` friert die ersten Werte ein). Alle Instanzen sind erfunden; keine Kulisse, keine echten Daten.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from qeb_rng import MASK, SplitMix64


def seed_of(*teile: int) -> int:
    """Zufalls-Seed aus ganzzahligen Teilen (SplitMix64-Mischung, plattformfest): Messreihe, Größe, Dichte, laufende Nummer usw."""
    s = 0x1234567
    for t in teile:
        s = SplitMix64((s * 1000003 + int(t)) & MASK).next_u64()
    return s


@dataclass
class Inst:
    """Logisches Ising-Problem: A symmetrisch mit Diagonale 0, g Felder, const Konstante; `fam` benennt die Familie, `meta` hält Erzeugerangaben."""

    fam: str
    n: int
    A: np.ndarray
    g: np.ndarray
    const: float
    meta: dict = field(default_factory=dict)

    def kanten(self) -> list[tuple[int, int]]:
        """Logische Kanten (Paare i < j mit A_ij ≠ 0), aufsteigend."""
        return [(a, b) for a in range(self.n) for b in range(a + 1, self.n) if self.A[a, b] != 0]

    def F(self, S: np.ndarray) -> np.ndarray:
        """Energie für eine Spinmatrix S (m, n) mit Einträgen ±1."""
        S = np.asarray(S, dtype=np.float64)
        if S.ndim == 1:
            S = S[None, :]
        return self.const + S @ self.g + 0.5 * np.einsum("ij,ij->i", S @ self.A, S)

    def max_kopplung(self) -> float:
        """Größter Betrag einer Kopplung (nur A, ohne Felder): die Einheit der Kettenstärke."""
        return float(np.abs(self.A).max()) if self.n > 1 else 0.0


def _zufallszahl_ohne_null(rng: SplitMix64, amp: int) -> int:
    """Ganzzahl aus {−amp, …, −1, 1, …, amp}, gleichverteilt."""
    k = rng.below(2 * amp)
    return k - amp if k < amp else k - amp + 1


def make_maxcut(n: int, p: float, seed: int) -> Inst:
    """Max-Cut auf G(n, p) mit Gewicht 1: Kopplung A_ij = 1 (antiferromagnetisch), kein Feld. p = 1 ergibt die Clique K_n."""
    rng = SplitMix64(seed)
    A = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            if p >= 1.0 or rng.random() < p:
                A[i, j] = A[j, i] = 1.0
    return Inst("maxcut", n, A, np.zeros(n), 0.0, {"p": p, "seed": seed})


def make_qubo(n: int, d: float, seed: int, amp: int = 100) -> Inst:
    """Zufalls-QUBO min Σ a_ii x_i + Σ_{i<j} a_ij x_i x_j mit ganzzahligen Werten in ±(1..amp); Diagonale immer besetzt, Nebendiagonale mit Wahrscheinlichkeit d.
    Ising-Fassung (mit F = 4 E, ganzzahlig): g_i = 2 a_ii + Σ_j a_ij, A_ij = a_ij, const = 2 Σ a_ii + Σ_{i<j} a_ij."""
    rng = SplitMix64(seed)
    diag = np.array([_zufallszahl_ohne_null(rng, amp) for _ in range(n)], dtype=np.float64)
    a = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < d:
                a[i, j] = a[j, i] = _zufallszahl_ohne_null(rng, amp)
    g = 2 * diag + a.sum(axis=1)
    const = 2 * diag.sum() + np.triu(a, 1).sum()
    return Inst("qubo", n, a, g, float(const), {"d": d, "seed": seed, "diag": diag, "a": a})


def qubo_energie(inst: Inst, X: np.ndarray) -> np.ndarray:
    """Ursprüngliche QUBO-Energie E(x) für x ∈ {0,1}; unabhängig von der Ising-Umrechnung (Prüfer der Umrechnung: F = 4 E)."""
    diag, a = inst.meta["diag"], inst.meta["a"]
    X = np.asarray(X, dtype=np.float64)
    return X @ diag + 0.5 * np.einsum("ij,ij->i", X @ a, X)


def make_pm(n: int, m: int, seed: int) -> Inst:
    """±1-Spinglas: genau m Kanten (gleichverteilt ohne Zurücklegen), Kopplungen ±1, kein Feld."""
    rng = SplitMix64(seed)
    paare = [(i, j) for i in range(n) for j in range(i + 1, n)]
    rng.shuffle(paare)
    A = np.zeros((n, n))
    for u, v in paare[:m]:
        J = 1.0 if rng.below(2) == 0 else -1.0
        A[u, v] = A[v, u] = -J
    return Inst("randpm", n, A, np.zeros(n), 0.0, {"seed": seed, "edges": m})


def zufallsgraph(n: int, p: float, seed: int) -> list[tuple[int, int]]:
    """Kanten von G(n, p) (p ≥ 1: Clique); nur für die Einbettungsmessung, ohne Gewichte."""
    if p >= 1.0:
        return [(i, j) for i in range(n) for j in range(i + 1, n)]
    rng = SplitMix64(seed)
    return [(i, j) for i in range(n) for j in range(i + 1, n) if rng.random() < p]


def paar_instanz(familie: str, n: int, seed: int) -> Inst:
    """Instanz der Kettenstärke-Ansicht: 'clique' (Max-Cut auf K_n), 'maxcut' (G(n; 0,5)), 'pm' (±1-Spinglas, Dichte 0,5), 'qubo' (Dichte 0,5)."""
    if familie == "clique":
        return make_maxcut(n, 1.0, 1)
    fid = {"maxcut": 52, "pm": 51, "qubo": 50}[familie]
    s = seed_of(100000, 3, n, fid, seed)
    if familie == "maxcut":
        return make_maxcut(n, 0.5, s)
    if familie == "qubo":
        return make_qubo(n, 0.5, s)
    return make_pm(n, max(1, int(round(0.5 * n * (n - 1) / 2))), s)
