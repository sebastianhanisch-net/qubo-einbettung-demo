"""Kennzahlen, Rechenwege der drei Experimente und die Verdikte (reine Funktionen mit allen Fällen).

Verdikte: `verdict_chimera`, `verdict_clique`, `verdict_heuristik`, `verdict_kette` geben `(Art, Text)` zurück, die App ruft `getattr(st, Art)(Text)`. Die Zahlen im Text kommen aus der Rechnung,
aus benannten Konstanten (Regel „27 von 30“, 120 Runden) oder aus der eingefrorenen Tabelle `qeb_eingefroren.json` (erzeugt von tools/qeb_make_tables.py, Mess-Seeds ab 100000).
"""
from __future__ import annotations

import json
import math
import os
import statistics
from functools import lru_cache

import numpy as np

import qeb_constants as C
from qeb_aufzaehlung import MAX_QUBITS_AUFZAEHLUNG, alle_clique_einbettungen
from qeb_chimera import HERSTELLER_C16, chimera, chimera_kanten_praedikat, gradverteilung, ist_zweigeteilt, zaehlung
from qeb_clique import konstruktion
from qeb_heuristik import fall, klasse, suche
from qeb_instanzen import Inst, paar_instanz
from qeb_kette import analysiere, eval_r, raster

JSON_PFAD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "qeb_eingefroren.json")


def de(x: float, nd: int = 2) -> str:
    """Zahl mit Dezimalkomma für Texte."""
    return f"{x:.{nd}f}".replace(".", ",")


@lru_cache(maxsize=1)
def lade_eingefroren() -> dict:
    """Die eingefrorenen Messreihen (Datei `qeb_eingefroren.json`)."""
    with open(JSON_PFAD, encoding="utf-8") as f:
        return json.load(f)


# ------------------------------------------------------------------------------------------------------------------------ Experiment 1: Hardwaregraph und Clique
@lru_cache(maxsize=64)
def hardware(M: int, L: int) -> dict:
    """Zählung des Chimera-Graphen aus dem Erzeuger, aus der Formel und (bis M = 8) aus der zweiten Fassung (Prädikat über alle Paare)."""
    g = chimera(M, L)
    z = zaehlung(M, L)
    grad = gradverteilung(g)
    zweite = None
    if M <= C.M_ZWEITE_FASSUNG:
        zweite = set(g.edges) == chimera_kanten_praedikat(M, L)
    return {"M": M, "L": L, "graph": g, "qubits": g.nq, "koppler": len(g.edges), "hoechster_grad": g.maxdeg, "formel": z, "grad": grad,
            "formel_ok": (g.nq == z["qubits"] and len(g.edges) == z["koppler"] and g.maxdeg == z["hoechster_grad"] and grad.get(g.maxdeg, 0) == z["hoechster_zahl"]),
            "zweite_fassung_ok": zweite, "zweigeteilt": ist_zweigeteilt(g),
            "hersteller": HERSTELLER_C16 if (M == 16 and L == 4) else None}


@lru_cache(maxsize=4)
def tabelle_dreieck(L: int = 4, bis: int = C.M_MAX) -> list[dict]:
    """K_{L·M} in C_M für M = 1..bis: Qubits roh und beschnitten, längste Kette, Gradschranke, Verhältnisse (Zähler Qubits der Konstruktion, Nenner Schranke)."""
    zeilen = []
    for M in range(1, bis + 1):
        g = chimera(M, L)
        roh = konstruktion(g, M, L, L * M, beschnitten=False)
        besch = konstruktion(g, M, L, L * M, beschnitten=True)
        zeilen.append({"M": M, "n": L * M, "roh": roh["qubits"], "beschnitten": besch["qubits"], "laengste": roh["laengste"], "schranke": roh["schranke"],
                       "verh_roh": roh["verhaeltnis"], "verh_beschnitten": besch["verhaeltnis"], "gueltig": roh["gueltig"] and besch["gueltig"]})
    return zeilen


def clique_in_chimera(M: int, L: int, n: int, beschnitten: bool) -> dict:
    """Wo passt K_n in C_{M,M,L}? Modus 'konstruktion' (n ≤ L·M), 'aufzaehlung' (C₁, höchstens 8 Qubits), 'eingefroren' (K_{4M+1}: Heuristik aus der Tabelle), sonst 'keine_aussage'."""
    g = hardware(M, L)["graph"]
    info = {"M": M, "L": L, "n": n, "beschnitten": beschnitten, "modus": "keine_aussage", "ketten": None, "qubits": None, "laengste": None, "schranke": None, "verhaeltnis": None, "gueltig": None,
            "aufzaehlung": None, "eingefroren": None, "hoechster_grad": g.maxdeg}
    if n <= L * M:
        k = konstruktion(g, M, L, n, beschnitten)
        info.update(modus="konstruktion", ketten=k["ketten"], qubits=k["qubits"], laengste=k["laengste"], schranke=k["schranke"], verhaeltnis=k["verhaeltnis"], gueltig=k["gueltig"])
    else:
        info["schranke"] = None
    if g.nq <= MAX_QUBITS_AUFZAEHLUNG:
        if n > g.nq:
            auf = {"anzahl": 0, "qubits_min": None, "beste": None}
        else:
            auf = alle_clique_einbettungen(g, n)
        info["aufzaehlung"] = auf
        if info["modus"] != "konstruktion":
            info["modus"] = "aufzaehlung"
            if auf["beste"]:
                info.update(ketten=auf["beste"], qubits=auf["qubits_min"], laengste=max(len(c) for c in auf["beste"]))
    elif n == L * M + 1 and L == 4:
        for z in lade_eingefroren()["heuristik_cliquen"]:
            if z["n"] == n and z["M"] == M:
                info.update(modus="eingefroren", eingefroren=z)
    return info


def verdict_chimera(info: dict) -> tuple[str, str]:
    """Verdikt zum Hardwaregraphen (`hardware`): Zählung gleich Formel und zweiter Fassung; Herstellerangabe daneben, wenn es sie für diese Größe gibt."""
    M, L = info["M"], info["L"]
    kopf = f"C{M} mit L = {L}: {info['qubits']} Qubits, {info['koppler']} Koppler, höchster Grad {info['hoechster_grad']}"
    if not info["formel_ok"] or info["zweite_fassung_ok"] is False:
        return "error", f"WIDERSPRUCH: {kopf}; die Zählung des Erzeugers stimmt nicht mit der Formel oder mit der zweiten Fassung überein."
    zweite = "bestätigt von der zweiten Fassung (Prädikat über alle Qubit-Paare)" if info["zweite_fassung_ok"] else f"zweite Fassung nicht live gerechnet (nur bis M = {C.M_ZWEITE_FASSUNG})"
    text = f"{kopf}; gerechnet aus der Definition, gleich den Formeln 2LM² und L²M² + 2LM(M − 1), {zweite}."
    if info["hersteller"]:
        h = info["hersteller"]
        gleich = h["qubits"] == info["qubits"] and h["koppler"] == info["koppler"]
        text += f" Herstellerangabe daneben: {h['qubits']} Qubits und {h['koppler']} Koppler ({h['quelle']}), {'gleiche' if gleich else 'ABWEICHENDE'} Zahlen."
        if not gleich:
            return "error", "WIDERSPRUCH: " + text
    return "success", text


def verdict_clique(info: dict) -> tuple[str, str]:
    """Verdikt zur Clique K_n in C_{M,M,L}: Konstruktion mit Verhältnis zur Gradschranke, Aufzählung in C₁, eingefrorene Heuristik bei K_{4M+1}, sonst „keine Aussage“."""
    M, L, n = info["M"], info["L"], info["n"]
    modus = info["modus"]
    if modus == "konstruktion":
        if not info["gueltig"]:
            return "error", f"WIDERSPRUCH: die Konstruktion für K{n} in C{M} besteht die Prüfer nicht."
        roh = "beschnitten" if info["beschnitten"] else "roh"
        text = f"K{n} passt in C{M} (L = {L}): {info['qubits']} {'Qubit' if info['qubits'] == 1 else 'Qubits'} ({roh}), längste Kette {info['laengste']}; beide Prüfer bestätigen die Einbettung. "
        if info["schranke"] is None:
            text += f"Eine Gradschranke gibt es hier nicht (höchster Grad {info['hoechster_grad']} ≤ 2)."
        else:
            text += (f"Die Gradschranke verlangt mindestens {info['schranke']} {'Qubit' if info['schranke'] == 1 else 'Qubits'}; Verhältnis {info['qubits']} ÷ {info['schranke']} = {de(info['verhaeltnis'], 2)} "
                     f"(Zähler: Qubits der Konstruktion, Nenner: Schranke).")
        if 1 < n < L * M:
            text += f" Das ist die auf n = {n} beschnittene K{L * M}-Konstruktion, kein Verfahren für diese kleinere Aufgabe: kleiner geht eventuell."
        auf = info["aufzaehlung"]
        if auf is not None and auf["qubits_min"] is not None:
            text += f" Die Aufzählung aller Einbettungen in C{M} findet als kleinste {auf['qubits_min']} {'Qubit' if auf['qubits_min'] == 1 else 'Qubits'}."
            if info["schranke"] is not None and auf["qubits_min"] > info["schranke"]:
                text += f" In C{M} ist die Gradschranke nicht scharf: {auf['qubits_min']} gegen Schranke {info['schranke']}."
        return "success", text
    if modus == "aufzaehlung":
        auf = info["aufzaehlung"]
        if auf["anzahl"] == 0:
            grund = f" ({n} Ketten brauchen mindestens {n} der {2 * L} Qubits)" if n > 2 * L else ""
            return "warning", (f"K{n} passt nicht in C{M} (L = {L}): die Aufzählung aller Einbettungen in {2 * L} Qubits findet keine{grund}. "
                               + ("Beweis von Hand für K6 in C1: sechs Ketten in acht Qubits verlangen mindestens vier Ketten aus einem einzigen Qubit; "
                                  "zwei einzelne Qubits derselben Seite sind nie benachbart, also sind höchstens zwei Einzelketten paarweise benachbart." if (n == 6 and L == 4) else ""))
        return "success", (f"K{n} passt in C{M} (L = {L}), obwohl es keine Dreieckskonstruktion dafür gibt (n > {L * M}): die Aufzählung aller Einbettungen findet {auf['anzahl']} Aufteilungen "
                           f"(bis auf die Namen der Ketten), die kleinste hat {auf['qubits_min']} Qubits, längste Kette {info['laengste']}.")
    if modus == "eingefroren":
        z = info["eingefroren"]
        bestes = [s["beste"] for s in z["seeds"] if s["beste"] is not None]
        return "info", (f"K{n} in C{M}: keine Dreieckskonstruktion (n > 4M). Eingefrorene Messung der eigenen Heuristik (nicht minorminer, nicht abgestimmt, {z['neustarts']} Neustarts je Aufruf): "
                        f"in {len(bestes)} von {len(z['seeds'])} Zufalls-Seeds ein gültiger Lauf, beste Qubitzahl {min(bestes) if bestes else '-'} (Schranke {z['schranke']}). Live rechnet diese Ansicht das nicht: "
                        f"Experiment 2 enthält die Heuristik.")
    if n == 1:
        return "info", "K1 braucht ein einzelnes Qubit."
    return "info", (f"K{n} in C{M} (L = {L}): keine Dreieckskonstruktion (n > {L * M}), und es gibt dafür weder eine Aufzählung noch eine gemessene Heuristik. Keine Aussage, ob K{n} dort passt "
                    f"(für n > {L * M + 1} wurde nichts gemessen).")


# ------------------------------------------------------------------------------------------------------------------------ Experiment 2: Heuristik gegen Konstruktion
def heuristik_aufruf(art: str, n: int, graph_nr: int, neustarts: int, zufalls_seed: int) -> dict:
    """Ein Aufruf der Falle: `neustarts` Läufe der Heuristik mit dem Zufalls-Seed, gegen Konstruktion und Gradschranke. Live nur bis C.HEURISTIK_N_MAX gedacht."""
    f = fall(art, n, graph_nr)
    r = suche(f["graph"], n, f["kanten"], neustarts, zufalls_seed, C.MESS_REIHE, f["M"], graph_nr)
    konstr = f["konstruktion"]
    kq = konstr["qubits"] if konstr else None
    beste = r["beste"]
    return {"art": art, "n": n, "graph_nr": graph_nr, "neustarts": neustarts, "zufalls_seed": zufalls_seed, "M": f["M"], "kanten": len(f["kanten"]), "schranke": f["schranke"],
            "konstruktion": kq, "konstruktion_laengste": konstr["laengste"] if konstr else None, "konstruktion_ketten": konstr["ketten"] if konstr else None,
            "erfolge": r["erfolge"], "heuristik": beste[0] if beste else None, "heuristik_laengste": beste[1] if beste else None, "heuristik_ketten": beste[2] if beste else None,
            "klasse": klasse(beste[0] if beste else None, kq), "zeit": r["zeit"], "graph": f["graph"]}


def eingefrorener_fall(art: str, n: int, graph_nr: int) -> dict | None:
    """Zeile der 30-Seed-Tabelle zu (Graphart, n, Graph-Nummer), oder None, wenn es dazu keine gibt."""
    for z in lade_eingefroren()["heuristik_seeds"]["faelle"]:
        if z["art"] == art and z["n"] == n and z["graph"] == graph_nr:
            return z
    return None


def verdict_heuristik(h: dict) -> tuple[str, str]:
    """Verdikt der Falle „Eine eigene Heuristik reicht“ für einen Aufruf `h` (aus `heuristik_aufruf`): kleiner, gleich, größer, keine gültige Einbettung, keine Konstruktion (gefunden).
    Nennt immer Zufalls-Seed, Neustarts, „nicht abgestimmt, nicht minorminer“ und, wenn es für diese Aufgabe die 30-Seed-Tabelle gibt und mit 10 Neustarts gerechnet wurde, die Klassen über 30 Zufalls-Seeds."""
    n, M, R, s = h["n"], h["M"], h["neustarts"], h["zufalls_seed"]
    aufgabe = {"clique": f"K{n}", "g25": f"G({n}; 0,25) Graph {h['graph_nr']}", "g50": f"G({n}; 0,5) Graph {h['graph_nr']}"}[h["art"]]
    kopf = f"{aufgabe} auf C{M}, Zufalls-Seed {s}, {R} Neustarts"
    schluss = " Die Heuristik ist nicht abgestimmt (120 Runden) und nicht minorminer; ob eine Kette hält, ist nicht gemessen."
    zusatz = ""
    z = eingefrorener_fall(h["art"], n, h["graph_nr"]) if R == 10 else None
    if z:
        kl = z["klassen"]
        teile = ", ".join(f"{k} {v}" for k, v in sorted(kl.items(), key=lambda kv: -kv[1]))
        top = max(kl, key=lambda k: kl[k])
        zusatz = (f" Über 30 Zufalls-Seeds (eingefroren, 10 Neustarts): {teile} von 30; "
                  f"{'stabil' if kl[top] >= 27 else 'seedabhängig'} (Regel: häufigste Klasse in mindestens 27 von 30).")
    if h["heuristik"] is None:
        return "warning", f"{kopf}: kein gültiger Lauf (Erfolge 0 von {R}). Das heißt nicht, dass es keine Einbettung gibt." + (
            f" Die beschnittene Konstruktion braucht {h['konstruktion']} Qubits." if h["konstruktion"] is not None else "") + zusatz + schluss
    lauf = f"Heuristik {h['heuristik']} Qubits (längste Kette {h['heuristik_laengste']}, Erfolge {h['erfolge']} von {R})"
    if h["konstruktion"] is None:
        return "info", (f"{kopf}: {lauf}; für n > 4M gibt es keine Dreieckskonstruktion, die Heuristik fand eine Einbettung. Gradschranke: mindestens {h['schranke']} Qubits." + zusatz + schluss)
    unterschied = h["heuristik"] - h["konstruktion"]
    vergleich = {"kleiner": f"Heuristik kleiner ({unterschied:+d} Qubits)", "gleich": "Heuristik gleich", "größer": f"Heuristik größer ({unterschied:+d} Qubits)"}[h["klasse"]]
    text = (f"{kopf}: {lauf} gegen beschnittene Dreieckskonstruktion {h['konstruktion']} Qubits (längste Kette {h['konstruktion_laengste']}), Gradschranke {h['schranke']}: {vergleich}."
            f" Zähleinheit Qubits, beste gültige Einbettung der {R} Neustarts.")
    if h["art"] != "clique" or n < 4 * M:
        text += " Die Konstruktion ist hier die auf n Knoten beschnittene K" + f"{4 * M}-Konstruktion, kein Verfahren für diese Aufgabe."
    return ("success" if h["klasse"] == "kleiner" else "info"), text + zusatz + schluss


# ------------------------------------------------------------------------------------------------------------------------ Experiment 3: Kettenstärke
def kette_instanz(familie: str, n: int, seed: int) -> Inst:
    """Instanz der Kettenstärke-Ansicht (Familien siehe `qeb_instanzen.paar_instanz`, dazu 'pfad' und 'paare' als Randfälle)."""
    if familie == "pfad":
        A = np.zeros((n, n))
        for i in range(n - 1):
            A[i, i + 1] = A[i + 1, i] = 1.0
        return Inst("pfad", n, A, np.zeros(n), 0.0, {})
    if familie == "paare":
        A = np.zeros((n, n))
        for i in range(0, n - 1, 2):
            A[i, i + 1] = A[i + 1, i] = 1.0
        return Inst("paare", n, A, np.zeros(n), 0.0, {})
    return paar_instanz(familie, n, seed)


def kette_analyse(familie: str, n: int, seed: int) -> dict:
    """Analyse der Instanz der Kettenstärke-Ansicht: Einbettung, Klassen (Aufzählung), r*, Dekodierschwelle, Kurve über das Gitter des Reglers."""
    inst = kette_instanz(familie, n, seed)
    a = analysiere(inst)
    gitter = raster()
    ev = [eval_r(a["ph"], a["kl"], r) for r in gitter]
    a.update(inst=inst, gitter=gitter, kurve_intakt=[x["frac_intact"] for x in ev], kurve_dek=[x["frac_dec"] for x in ev], auswertung=ev)
    return a


def kette_punkt(a: dict, r: float) -> dict:
    """Kennzahlen bei dem gewählten r (auf dem Gitter oder dazwischen)."""
    return eval_r(a["ph"], a["kl"], r)


def verdict_kette(r: float, r_stern: float, e: int, any_intact: bool, all_intact: bool, all_dec: bool, n_gs: int = 0, n_dec: int = 0, spreizung: float | None = None) -> tuple[str, str]:
    """Verdikt der Kettenstärke bei der Wahl r: keine Kette nötig; Gleichstand (r = r*); alle unversehrt (r > r*); kein Grundzustand unversehrt (r < r*), mit der Zahl der richtig dekodierten.
    Gilt je Punkt: das Dekodieren ist in r nicht monoton. Widerspruch zum Satz (r < r* mit unversehrtem Grundzustand usw.) wird als Fehler gemeldet."""
    if e == 0:
        return "info", "Keine Kette nötig: jeder logische Knoten bekommt ein einzelnes Qubit, die Kettenstärke spielt für diese Instanz keine Rolle (r* = 0)."
    if abs(r - r_stern) < 1e-9:
        if any_intact and not all_intact:
            return "info", (f"Gleichstand bei r = r* = {de(r_stern, 2)}: unversehrte und gebrochene Grundzustände sind zugleich Grundzustand ({n_gs} Grundzustände insgesamt). "
                            f"Jedes größere r macht alle unversehrt, jedes kleinere keinen.")
        if r_stern < 1e-9 and all_intact:
            return "success", (f"r = 0 gleich r* = 0: schon ohne Kettenkopplung sind alle {n_gs} Grundzustände unversehrt (die unversehrten Zustände haben strikt die kleinste Aufgabenenergie). "
                               f"Jede Kettenstärke über 0 ändert daran nichts.")
        return "error", f"WIDERSPRUCH: bei r = r* müsste es unversehrte und gebrochene Grundzustände geben (unversehrt: {any_intact}, alle unversehrt: {all_intact})."
    if r > r_stern:
        if not all_intact:
            return "error", f"WIDERSPRUCH: oberhalb von r* = {de(r_stern, 2)} müssten alle Grundzustände unversehrt sein."
        preis = f" Preis: die Spreizung (größter ÷ kleinster Koeffizientenbetrag) ist hier {de(spreizung, 1)}; sie wächst mit r höchstens linear." if spreizung is not None and math.isfinite(spreizung) else ""
        return "success", f"r = {de(r, 2)} liegt über r* = {de(r_stern, 2)}: alle {n_gs} Grundzustände sind unversehrt. Ein größeres r ändert daran nichts, es kostet nur Skala." + preis
    if any_intact:
        return "error", f"WIDERSPRUCH: unterhalb von r* = {de(r_stern, 2)} dürfte kein Grundzustand unversehrt sein."
    if all_dec:
        return "info", (f"r = {de(r, 2)} liegt unter r* = {de(r_stern, 2)}: kein Grundzustand ist unversehrt, aber alle {n_gs} dekodieren per Mehrheitsentscheid zu einem logischen Optimum. "
                        f"Das Dekodierte ist optimal, die Kette hält nicht.")
    return "warning", (f"r = {de(r, 2)} liegt unter r* = {de(r_stern, 2)}: kein Grundzustand ist unversehrt, und {n_gs - n_dec} von {n_gs} dekodieren per Mehrheitsentscheid nicht zu einem logischen Optimum.")


def verdict_kette_punkt(a: dict, r: float) -> tuple[str, str, dict]:
    """Verdikt samt Kennzahlen für die Analyse `a` bei r."""
    pt = kette_punkt(a, r)
    art, text = verdict_kette(r, a["r_stern"], a["kettenkanten"], pt["any_intact"], pt["all_intact"], pt["all_dec"], pt["n_gs"], pt["n_dec"], pt["spreizung"])
    return art, text, pt


# ------------------------------------------------------------------------------------------------------------------------ Karte der Kettenstärke (eingefroren)
def karte_zahlen(daten: dict | None = None) -> dict:
    """Aggregate der eingefrorenen Kettenstärke-Messung (Zähleinheit Instanzen mit mindestens einer Kettenkante): Quantile von r*, Anteile unversehrt/dekodiert je r, Dekodierschwelle."""
    d = (daten or lade_eingefroren())["kette"]
    inst = [z for z in d["instanzen"] if z["e"] > 0]
    RS = d["RS"]
    out = {"n_instanzen": len(inst), "n_ohne_kette": len(d["instanzen"]) - len(inst), "RS": RS}
    TOL = 0.011
    diffs = [(z, z["r_dek"] - z["r_stern"]) for z in inst if z["r_dek"] is not None]
    out["frueh"] = sum(1 for _, x in diffs if x < -TOL)
    out["spaet"] = sum(1 for _, x in diffs if x > TOL)
    out["schwelle"] = sum(1 for _, x in diffs if abs(x) <= TOL)
    out["median_d"] = statistics.median(x for _, x in diffs)
    out["dek_undef"] = sum(1 for z in inst if z["r_dek"] is None)
    out["r1_ueber_1"] = sum(1 for z in inst if z["r_stern"] > 1 + 1e-9)
    out["r1_gleich_1"] = sum(1 for z in inst if abs(z["r_stern"] - 1) <= 1e-9)
    out["ocean_ok"] = sum(1 for z in inst if z["ocean"] is not None and z["ocean"] >= z["r_stern"] - 1e-9)
    quot = [z["ocean"] / z["r_stern"] for z in inst if z["r_stern"] > 0 and z["ocean"] is not None]
    out["ocean_min_quot"] = min(quot)
    zeilen = []
    for fam in ("maxcut", "qubo", "pm"):
        for n in (6, 7, 8, None):
            sub = [z for z in inst if z["fam"] == fam and (n is None or z["n"] == n)]
            if not sub:
                continue
            rs = np.array([z["r_stern"] for z in sub])
            q = np.percentile(rs, [0, 25, 50, 75, 100])
            zeilen.append({"fam": fam, "n": n, "m": len(sub), "quantile": [float(x) for x in q], "ueber1": int(sum(1 for x in rs if x > 1 + 1e-9)),
                           "intakt": [int(sum(z["intakt"][j] for z in sub)) for j in range(len(RS))], "dek": [int(sum(z["dek"][j] for z in sub)) for j in range(len(RS))],
                           "frueh": int(sum(1 for z in sub if z["r_dek"] is not None and z["r_dek"] - z["r_stern"] < -TOL))})
    out["zeilen"] = zeilen
    sp = [z["spreiz_8_4"] for z in inst if z["spreiz_8_4"] is not None]
    out["spreiz"] = (min(sp), statistics.median(sp), max(sp), len(sp))
    return out
