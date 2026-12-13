"""Kettenstärke: das physische Ising-Modell einer Einbettung, exakte Aufzählung über Klassen und die Schwelle r*.

Modell (physisch): E(s) = X(s) − J_c · P(s) mit
  X(s) = const + Σ_q hx_q s_q + Σ_{Kopplerpaare} Jx_pq s_p s_q   (logisches Problem auf die Ketten verteilt),
  P(s) = Σ_{Kettenkanten} s_a s_b                                 (Summe der Kettenkanten-Produkte, e = Zahl der Kettenkanten, größter Wert P = e).
Felder gleichmäßig auf die Qubits der Kette, jede logische Kopplung gleichmäßig auf alle Koppler zwischen den beiden Ketten; Kettenkopplung −J_c s_a s_b, J_c = r · max|J_ij|
(nur die Kopplungen, nicht die Felder). Eine Kette ist unversehrt, wenn alle ihre Kettenkanten erfüllt sind; alle Ketten unversehrt ⇔ P = e.
Dekodieren: Mehrheitsentscheid je Kette, Gleichstand → +1.

Satz (aus der Definition, durch Aufzählung geprüft): x₁(P) sei das kleinste X unter den Zuständen mit Kettensumme P. Dann ist
  r* = max_{P<e} (x₁(e) − x₁(P)) / (e − P) / max|J|   (und 0, wenn e = 0 oder das Maximum negativ ist)
die Schwelle: oberhalb von r* sind **alle** Grundzustände unversehrt, bei r* gibt es unversehrte und gebrochene zugleich, darunter **keinen** unversehrten.
Gilt je Instanz und je Einbettung; hier nur für die beschnittene Dreieckseinbettung gemessen. Aufzählung über alle 2^Qubits Zustände, höchstens `MAX_QUBITS` Qubits.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from qeb_chimera import Zielgraph, chimera
from qeb_clique import beide_pruefer, known_embedding
from qeb_instanzen import Inst

K = 27720          # Skalierung (kleinstes gemeinsames Vielfaches von 1..12): alle Koeffizienten werden ganzzahlig, Gleichstände exakt
MAX_QUBITS = 22    # Aufzählung über 2^22 Zustände (n = 8: etwa 3 s)
TOL = 1e-6         # Toleranz in skalierten Energien (ganzzahlig, Gleitkommafehler liegen darunter)
CHUNK = 1 << 16


class Phys:
    """Physisches Modell einer Einbettung (Daten, keine Methoden)."""


def build_phys(inst: Inst, chains, g: Zielgraph) -> Phys:
    """Physisches Modell aus logischer Instanz, Ketten (Qubit-Nummern des Zielgraphen) und Zielgraph. Prüft, dass die Skalierung K alle Koeffizienten ganzzahlig macht."""
    n = inst.n
    qs = sorted({q for c in chains for q in c})
    if len(qs) > MAX_QUBITS:
        raise ValueError(f"{len(qs)} Qubits: die Aufzählung rechnet höchstens {MAX_QUBITS}")
    pos = {q: i for i, q in enumerate(qs)}
    nq = len(qs)
    hx = np.zeros(nq)
    for v, c in enumerate(chains):
        for q in c:
            hx[pos[q]] = inst.g[v] / len(c)
    Jx = np.zeros((nq, nq))
    for a in range(n):
        for b in range(a + 1, n):
            if inst.A[a, b] == 0:
                continue
            paare = [(pos[x], pos[y]) for x in chains[a] for y in g.adj[x] if y in set(chains[b])]
            if not paare:
                raise ValueError("logische Kante ohne Koppler zwischen den Ketten")
            for p, q in paare:
                Jx[p, q] += inst.A[a, b] / len(paare)
                Jx[q, p] += inst.A[a, b] / len(paare)
    ea, eb = [], []
    for c in chains:
        cs = set(c)
        for x in c:
            for y in g.adj[x]:
                if y in cs and x < y:
                    ea.append(pos[x])
                    eb.append(pos[y])
    ph = Phys()
    ph.n, ph.nq, ph.hx, ph.Jx, ph.const = n, nq, hx, Jx, float(inst.const)
    ph.ea, ph.eb, ph.e = np.array(ea, dtype=int), np.array(eb, dtype=int), len(ea)
    ph.chains = [[pos[q] for q in c] for c in chains]
    ph.inst = inst
    ph.maxJ = inst.max_kopplung()
    for arr in (hx * K, Jx * K, np.array([ph.const * K])):
        if not np.allclose(arr, np.rint(arr), atol=1e-6):
            raise ValueError("Skalierung nicht ganzzahlig")
    # Koeffizienten für die Spreizung (größter ÷ kleinster Betrag): ohne die Kettenkopplung
    co = list(np.abs(hx[hx != 0]))
    iu = np.triu_indices(nq, 1)
    co += list(np.abs(Jx[iu][Jx[iu] != 0]))
    ph.koeff_max = max(co) if co else 0.0
    ph.koeff_min = min(co) if co else 0.0
    return ph


def zustaende(n: int, lo: int, hi: int) -> np.ndarray:
    """Spinmatrix (hi−lo, n) der Zustände lo..hi−1; Bit i der Zustandsnummer = 1 ⇔ s_i = −1."""
    z = np.arange(lo, hi, dtype=np.int64)
    bits = (z[:, None] >> np.arange(n, dtype=np.int64)[None, :]) & 1
    return (1 - 2 * bits).astype(np.float64)


def dekodiere(ph: Phys, ids: np.ndarray):
    """Mehrheitsentscheid je Kette (Gleichstand → +1) für die Zustandsnummern `ids`. Rückgabe (logische Spins (k, n), Zahl der Ketten mit Gleichstand (k,), unversehrt (k,))."""
    bits = (ids[:, None] >> np.arange(ph.nq, dtype=np.int64)[None, :]) & 1
    S = (1 - 2 * bits).astype(np.float64)
    Ls = np.empty((len(ids), ph.n))
    gleich = np.zeros(len(ids), dtype=int)
    heil = np.ones(len(ids), dtype=bool)
    for v, c in enumerate(ph.chains):
        summe = S[:, c].sum(axis=1)
        Ls[:, v] = np.where(summe >= 0, 1.0, -1.0)
        gleich += (summe == 0)
        heil &= np.all(S[:, c] == S[:, [c[0]]], axis=1)
    return Ls, gleich, heil


@dataclass
class Klassen:
    """Je Wert P der Kettensumme: kleinstes X (x1), zweitkleinster verschiedener X-Wert (x2), Zahl der Zustände mit x1 und was davon unversehrt / optimal dekodiert / mit Gleichstand ist.
    Die Zustände mit kleinstem X je Klasse enthalten **alle** Grundzustände für jedes J_c ≥ 0."""

    pv: np.ndarray
    x1: np.ndarray
    x2: np.ndarray
    n: np.ndarray
    n_dec: np.ndarray
    n_tied: np.ndarray
    n_intact: np.ndarray
    elog_min: float
    n_log_gs: int
    gap_log: float


def sammle_klassen(ph: Phys) -> Klassen:
    """Aufzählung über alle 2^nq Zustände in Blöcken; Ergebnis: `Klassen`. Dauer wächst mit 2^nq (22 Qubits: einige Sekunden)."""
    hxs, Jxs, c0 = ph.hx * K, ph.Jx * K, ph.const * K
    cls: dict[int, dict] = {}
    for lo in range(0, 1 << ph.nq, CHUNK):
        hi = min(lo + CHUNK, 1 << ph.nq)
        S = zustaende(ph.nq, lo, hi)
        X = np.rint(c0 + S @ hxs + 0.5 * np.einsum("ij,ij->i", S @ Jxs, S))
        P = np.rint((S[:, ph.ea] * S[:, ph.eb]).sum(axis=1)).astype(np.int64) if ph.e else np.zeros(hi - lo, dtype=np.int64)
        ids = np.arange(lo, hi, dtype=np.int64)
        for pw in np.unique(P):
            msk = P == pw
            xs, ii = X[msk], ids[msk]
            m1 = xs.min()
            sel = ii[xs == m1]
            rest = xs[xs > m1]
            x2n = rest.min() if rest.size else math.inf
            c = cls.get(int(pw))
            if c is None:
                cls[int(pw)] = {"x1": m1, "x2": x2n, "ids": [sel]}
            elif m1 < c["x1"]:
                c["x2"] = min(c["x1"], x2n)
                c["x1"], c["ids"] = m1, [sel]
            elif m1 == c["x1"]:
                c["x2"] = min(c["x2"], x2n)
                c["ids"].append(sel)
            else:
                c["x2"] = min(c["x2"], m1, x2n)
    Elog = ph.inst.F(zustaende(ph.n, 0, 1 << ph.n))
    elog_min = float(Elog.min())
    stufen = np.unique(np.round(Elog, 9))
    pvs = sorted(cls)
    zeilen = {k: [] for k in ("x1", "x2", "n", "n_dec", "n_tied", "n_intact")}
    for pw in pvs:
        c = cls[pw]
        ids = np.concatenate(c["ids"])
        Ls, gleich, heil = dekodiere(ph, ids)
        optimal = np.abs(ph.inst.F(Ls) - elog_min) < 1e-9
        zeilen["x1"].append(float(c["x1"]))
        zeilen["x2"].append(float(c["x2"]))
        zeilen["n"].append(len(ids))
        zeilen["n_dec"].append(int(optimal.sum()))
        zeilen["n_tied"].append(int((gleich > 0).sum()))
        zeilen["n_intact"].append(int(heil.sum()))
    return Klassen(np.array(pvs, dtype=np.int64), np.array(zeilen["x1"]), np.array(zeilen["x2"]), np.array(zeilen["n"], dtype=np.int64),
                   np.array(zeilen["n_dec"], dtype=np.int64), np.array(zeilen["n_tied"], dtype=np.int64), np.array(zeilen["n_intact"], dtype=np.int64),
                   elog_min, int(np.sum(np.abs(Elog - elog_min) < 1e-9)), float(stufen[1] - stufen[0]) if len(stufen) > 1 else math.nan)


def eval_r(ph: Phys, kl: Klassen, r: float) -> dict:
    """Kennzahlen bei J_c = r · max|J|: Zahl der Grundzustände, unversehrt, optimal dekodiert, mit Gleichstand, Energielücke (in Einheiten der Energie ohne Skalierung), Spreizung."""
    Jc = r * ph.maxJ * K
    E = kl.x1 - Jc * kl.pv
    E0 = E.min()
    gs = np.abs(E - E0) <= TOL
    n_gs = int(kl.n[gs].sum())
    n_heil = int(kl.n_intact[gs].sum())
    n_dec = int(kl.n_dec[gs].sum())
    kand = list(E[~gs])
    zweite = kl.x2 - Jc * kl.pv
    kand += [x for x in zweite if math.isfinite(x)]
    kand = [x for x in kand if x > E0 + TOL]
    luecke = (min(kand) - E0) / K if kand else math.nan
    mx = max(ph.koeff_max, r * ph.maxJ if (ph.e and r > 0) else 0.0)
    mn = ph.koeff_min
    if ph.e and r > 0:
        mn = min(mn, r * ph.maxJ) if mn > 0 else r * ph.maxJ
    return {"r": r, "E0": float(E0 / K), "n_gs": n_gs, "n_intact": n_heil, "n_dec": n_dec, "n_tied": int(kl.n_tied[gs].sum()),
            "frac_intact": n_heil / n_gs, "frac_dec": n_dec / n_gs, "all_intact": n_heil == n_gs, "any_intact": n_heil > 0,
            "all_dec": n_dec == n_gs, "any_dec": n_dec > 0, "luecke": luecke, "spreizung": (mx / mn) if mn > 0 else math.nan,
            "luecke_rel": (luecke / mx) if (math.isfinite(luecke) and mx > 0) else math.nan}


def r_stern(ph: Phys, kl: Klassen) -> float:
    """Exakte Schwelle r* in Einheiten von max|J|: max_{P<e} (x1(e) − x1(P)) / (e − P), nach unten durch 0 begrenzt; 0 bei e = 0 oder max|J| = 0."""
    e = ph.e
    if e == 0 or ph.maxJ == 0:
        return 0.0
    xe = float(kl.x1[kl.pv == e][0])
    best = max([(xe - float(x)) / (e - int(p)) for p, x in zip(kl.pv, kl.x1) if p < e] + [0.0])
    return best / (ph.maxJ * K)


def r_dekodier(ph: Phys, kl: Klassen, schritt: float = 0.01) -> float | None:
    """Dekodierschwelle: kleinstes r auf dem Gitter `schritt`, ab dem für **alle** größeren Gitter-r jeder Grundzustand zu einem logischen Optimum dekodiert.
    Dekodieren ist in r nicht monoton: ‚ab dem für alle größeren‘ ist die Definition, nicht ‚zum ersten Mal‘. Oberhalb von r* sind alle Grundzustände unversehrt und dekodieren
    optimal (Satz), darum genügt das Gitter bis zwei Schritte über r*; None, falls es dort nicht stimmt (würde den Satz widerlegen)."""
    bis = int(math.ceil(r_stern(ph, kl) / schritt - 1e-9)) + 2
    rs = np.arange(0, bis + 1) * schritt
    ok = np.array([eval_r(ph, kl, float(r))["all_dec"] for r in rs])
    if not ok[-1]:
        return None
    idx = len(ok) - 1
    while idx > 0 and ok[idx - 1]:
        idx -= 1
    return float(round(rs[idx], 10))


def ocean_default_r(inst: Inst) -> float:
    """Voreinstellung der Hersteller-Software (Ocean, `uniform_torque_compensation`) nach der Dokumentation, Stufe S, nicht am Original geprüft:
    1,414 · RMS(quadratische Koeffizienten) · √(mittlerer Grad), hier in Einheiten von max|J|. Nan, wenn es keine Kopplung gibt."""
    iu = np.triu_indices(inst.n, 1)
    q = inst.A[iu]
    q = q[q != 0]
    if len(q) == 0:
        return math.nan
    grad = (inst.A != 0).sum(axis=1).mean()
    return 1.414 * float(np.sqrt(np.mean(q ** 2))) * math.sqrt(grad) / float(np.abs(q).max())


def analysiere(inst: Inst) -> dict:
    """Beschnittene Dreieckseinbettung von `inst` in C_{⌈n/4⌉} (L = 4), physisches Modell, Klassen, r*, Dekodierschwelle. Hebt ValueError bei mehr als MAX_QUBITS Qubits."""
    n = inst.n
    M = max(1, -(-n // 4))
    g = chimera(M, 4)
    le = inst.kanten()
    ch = known_embedding(g, M, n, le, 4, prune=True)
    if not beide_pruefer(g, n, le, ch):
        raise AssertionError("Einbettung ungültig")
    ph = build_phys(inst, ch, g)
    kl = sammle_klassen(ph)
    return {"ph": ph, "kl": kl, "ketten": ch, "M": M, "graph": g, "qubits": ph.nq, "kettenkanten": ph.e, "laengste": max(len(c) for c in ch),
            "r_stern": r_stern(ph, kl), "r_dek": r_dekodier(ph, kl), "ocean": ocean_default_r(inst)}


def raster(schritt: float = 0.05, bis: float = 4.0) -> list[float]:
    """Das Gitter des Reglers r: 0, 0,05, …, 4,0 (81 Punkte); auf zwei Stellen gerundet, damit Vergleiche mit r* stabil sind."""
    return [round(i * schritt, 2) for i in range(int(round(bis / schritt)) + 1)]
