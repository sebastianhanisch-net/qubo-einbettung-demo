"""Erzeuger der eingefrorenen Tabellen `qeb_eingefroren.json` (Messreihen der Demo, Mess-Seeds ab 100000, keine Abstimm-Seeds: nichts wird abgestimmt).

Aufruf (aus dem Demo-Ordner, immer mit vollem Pfad des Test-venv und `< /dev/null`):
  qeb_make_tables.py --teil kette|seeds|zufall|cliquen [--teil ...]    rechnet die Teile neu und schreibt sie in die JSON-Datei (Protokoll nach tools/messprotokoll/)
  qeb_make_tables.py --check [--teil ...]                              rechnet neu und vergleicht mit der Datei (Zeiten und die daraus folgende Live-Grenze live_n ausgenommen); Exit-Code 1 bei Abweichung
Ein Rechenprozess, `OMP_NUM_THREADS=1`. Gesamtdauer aller Teile auf einem belasteten Rechner: einige Minuten je Teil (kette ≈ 4 min, seeds ≈ 5 min, zufall ≈ 4 min, cliquen ≈ 6 min).

VORAB FESTGELEGT (vor dem ersten Lauf, Entscheidungsregeln):
  * Heuristik: eigene Dijkstra-Heuristik (qeb_heuristik, Runden 120), nicht minorminer, nicht abgestimmt. Zähleinheit Qubits (Summe der Kettenlängen), beste gültige Einbettung von R Neustarts.
    Jede Einbettung (Heuristik und Konstruktion) läuft durch beide Prüfer (Uneinigkeit zählt als Fehler); Qubits nie unter der Gradschranke (sonst Fehler).
  * Klassen je Aufruf gegen die beschnittene Dreieckskonstruktion: kleiner / gleich / größer / keine (kein gültiger Lauf); bei n = 4M + 1 „gefunden“ (keine Konstruktion).
  * Rauschregel R2 (je Voreinstellung über 30 Zufalls-Seeds): ein Verdikt ist „stabil“, wenn die angezeigte Klasse (Zufalls-Seed 0) in mindestens 27 von 30 Zufalls-Seeds vorkommt, sonst „seedabhängig“.
  * Live-Grenze R3: größtes n, dessen Voreinstellungen (10 Neustarts) auf diesem Rechner alle ≤ 5 s je Aufruf brauchen (Cloud 2- bis 3-mal langsamer: Spinner mit Zeitangabe). Eine Zahl.
  * Kettenstärke: je Instanz r* exakt (Satz), geprüft durch Aufzählung bei r* ± 0,02: oberhalb alle Grundzustände unversehrt, unterhalb keiner (sonst Fehler). Dekodierschwelle auf dem Gitter 0,01.
    Klassen der Dekodierschwelle: „früh“ d = r_dek − r* < −0,011; „an der Schwelle“ |d| ≤ 0,011; „spät“ d > 0,011. Zähleinheit Instanzen, nie Paare (Instanz, r).
  * Voreinstellungen der Kettenstärke (Zufallsfamilien, n = 7, Dichte 0,5): die erste Instanz (Zufalls-Seed 0, 1, 2, …) mit r* im Fenster Familienmedian ± 0,25 (Median über die Karte), ohne Kettenkante nicht zulässig.
Kein Annealer, keine Hardware, kein Rauschen. Alle Instanzen erfunden.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time

import numpy as np

HIER = os.path.dirname(os.path.abspath(__file__))
WURZEL = os.path.dirname(HIER)
sys.path.insert(0, WURZEL)

from qeb_chimera import chimera  # noqa: E402
from qeb_clique import known_embedding  # noqa: E402
from qeb_heuristik import fall, klasse, suche  # noqa: E402
from qeb_instanzen import Inst, make_maxcut, make_pm, make_qubo, seed_of  # noqa: E402
from qeb_kette import MAX_QUBITS, analysiere, eval_r  # noqa: E402

JSON_PFAD = os.path.join(WURZEL, "qeb_eingefroren.json")
LOG_DIR = os.path.join(HIER, "messprotokoll")
MESS = 100000                      # Mess-Seeds ab 100000
RS = [0.25, 0.5, 1.0, 1.5, 2.0, 4.0, 8.0]
N_SEEDS = 30
FENSTER = 0.25

zeilen: list[str] = []
fehler = 0
pruefungen = 0


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    zeilen.append(s)


def check(bed, msg):
    global fehler, pruefungen
    pruefungen += 1
    if not bed:
        fehler += 1
        p("FEHLER:", msg)


def runde(x, k=9):
    return None if x is None else (round(float(x), k) if math.isfinite(float(x)) else None)


# ---------------------------------------------------------------------------------------------------------------- Heuristik: Cliquen (Teil „cliquen“)
CLIQUEN = ((8, 20, 5), (9, 20, 5), (12, 20, 5), (13, 20, 3), (16, 20, 5), (20, 10, 3))  # (n, Neustarts, Zufalls-Seeds)


def teil_cliquen():
    p(f"# Cliquen K_n: eigene Heuristik (Runden 120) gegen die beschnittene Dreieckskonstruktion; je n mehrere Zufalls-Seeds s (Mess-Seed {MESS} + s), Neustarts je Aufruf")
    ergebnis = []
    for n, neustarts, nseeds in CLIQUEN:
        f = fall("clique", n)
        g, M, le, kq = f["graph"], f["M"], f["kanten"], f["konstruktion"]
        check(kq is None or kq["gueltig"], f"Konstruktion ungültig K{n}")
        seeds = []
        for s in range(nseeds):
            r = suche(g, n, le, neustarts, s, MESS, M)
            if r["beste"]:
                check(r["beste"][0] >= f["schranke"], f"Gradschranke unterschritten K{n} s={s}")
            q = [x[0] for x in r["liste"]]
            seeds.append({"s": s, "erfolge": r["erfolge"], "beste": r["beste"][0] if r["beste"] else None, "laengste_beste": r["beste"][1] if r["beste"] else None,
                          "median": statistics.median(q) if q else None, "kleinste_laengste": min((x[1] for x in r["liste"]), default=None), "zeit": round(r["zeit"], 1)})
            p(f"K{n} auf C{M} s={s}: Erfolge {r['erfolge']}/{neustarts}, beste Qubits {seeds[-1]['beste']} (längste Kette {seeds[-1]['laengste_beste']}), Median {seeds[-1]['median']}; "
              f"Konstruktion {kq['qubits'] if kq else 'keine'}; Schranke {f['schranke']}; Zeit {r['zeit']:.0f} s")
        beste = [x["beste"] for x in seeds if x["beste"] is not None]
        ergebnis.append({"n": n, "M": M, "neustarts": neustarts, "konstruktion": kq["qubits"] if kq else None, "konstruktion_laengste": kq["laengste"] if kq else None,
                         "schranke": f["schranke"], "seeds": seeds,
                         "kleiner": sum(1 for b in beste if kq and b < kq["qubits"]), "gleich": sum(1 for b in beste if kq and b == kq["qubits"]),
                         "groesser": sum(1 for b in beste if kq and b > kq["qubits"]), "ohne_erfolg": len(seeds) - len(beste)})
    return ergebnis


# ---------------------------------------------------------------------------------------------------------------- Heuristik: Zufallsgraphen (Teil „zufall“)
def teil_zufall():
    p(f"# Zufallsgraphen G(n, p): n = 8, 12, 16, 20; p = 0,25 und 0,5; je 4 Graphen, 10 Neustarts, Zufalls-Seed 0 (Mess-Seed {MESS}); Ziel C_⌈n/4⌉; Konstruktion = beschnittene K_4M-Dreieckskonstruktion")
    zellen = []
    for n in (8, 12, 16, 20):
        for art in ("g25", "g50"):
            kleiner = gleich = groesser = ohne = 0
            verh = []
            for gnr in range(4):
                f = fall(art, n, gnr)
                g, M, le, kq = f["graph"], f["M"], f["kanten"], f["konstruktion"]
                check(kq["gueltig"], f"Konstruktion ungültig G{n} {art} {gnr}")
                r = suche(g, n, le, 10, 0, MESS, M, gnr)
                z = {"n": n, "art": art, "graph": gnr, "kanten": len(le), "konstruktion": kq["qubits"], "konstruktion_laengste": kq["laengste"], "schranke": f["schranke"],
                     "erfolge": r["erfolge"], "beste": r["beste"][0] if r["beste"] else None, "laengste_beste": r["beste"][1] if r["beste"] else None,
                     "kleinste_laengste": min((x[1] for x in r["liste"]), default=None), "zeit": round(r["zeit"], 1)}
                if r["beste"]:
                    check(r["beste"][0] >= f["schranke"], f"Gradschranke unterschritten G{n} {art} {gnr}")
                    k = klasse(r["beste"][0], kq["qubits"])
                    kleiner += k == "kleiner"
                    gleich += k == "gleich"
                    groesser += k == "größer"
                    verh.append(r["beste"][0] / kq["qubits"])
                else:
                    ohne += 1
                zellen.append(z)
                p(f"n={n} {art} Graph {gnr} ({len(le)} Kanten): Erfolge {z['erfolge']}/10, beste {z['beste']} (längste {z['laengste_beste']}); Konstruktion {kq['qubits']} (längste {kq['laengste']}); Schranke {f['schranke']}; Zeit {r['zeit']:.0f} s")
            p(f"ZELLE n={n} {art}: kleiner in {kleiner}, gleich in {gleich}, größer in {groesser}, ohne Erfolg in {ohne} von 4 Graphen; Median Verhältnis (Zähler Heuristik, Nenner Konstruktion) "
              f"{statistics.median(verh) if verh else float('nan'):.2f}")
    k = sum(1 for z in zellen if z["beste"] is not None and z["beste"] < z["konstruktion"])
    gl = sum(1 for z in zellen if z["beste"] is not None and z["beste"] == z["konstruktion"])
    gr = sum(1 for z in zellen if z["beste"] is not None and z["beste"] > z["konstruktion"])
    oe = sum(1 for z in zellen if z["beste"] is None)
    p(f"ALLE ZELLEN: kleiner in {k}, gleich in {gl}, größer in {gr}, ohne Erfolg in {oe} von {len(zellen)} Graphen")
    lang_h = sorted({z["laengste_beste"] for z in zellen if z["laengste_beste"]})
    lang_k = sorted({z["konstruktion_laengste"] for z in zellen})
    p(f"längste Kette im besten Lauf: Heuristik {lang_h}; Konstruktion {lang_k}")
    return {"zellen": zellen, "kleiner": k, "gleich": gl, "groesser": gr, "ohne_erfolg": oe}


# ---------------------------------------------------------------------------------------------------------------- Heuristik: Zufalls-Seeds (Teil „seeds“)
VOREINST = (("clique", 8, 0), ("clique", 9, 0), ("clique", 10, 0),
            ("g50", 8, 0), ("g50", 8, 1), ("g50", 8, 2),
            ("g25", 10, 0), ("g25", 10, 1), ("g25", 10, 2),
            ("g50", 10, 0), ("g50", 10, 1), ("g50", 10, 2))


def teil_seeds():
    p(f"# Voreinstellungen der Falle: je 30 Zufalls-Seeds s = 0..29 (Mess-Seed {MESS} + s), 10 Neustarts, Runden 120; Klassen gegen die beschnittene Dreieckskonstruktion")
    faelle = []
    tmax_n: dict[int, float] = {}
    for art, n, gnr in VOREINST:
        f = fall(art, n, gnr)
        g, M, le, kq = f["graph"], f["M"], f["kanten"], f["konstruktion"]
        kqq = kq["qubits"] if kq else None
        check(kq is None or kq["gueltig"], f"Konstruktion ungültig {art}{n}")
        res = [suche(g, n, le, 10, s, MESS, M, gnr) for s in range(N_SEEDS)]
        beste = [r["beste"][0] if r["beste"] else None for r in res]
        for b in beste:
            check(b is None or b >= f["schranke"], f"Gradschranke unterschritten {art}{n}")
        kl = [klasse(b, kqq) for b in beste]
        zaehl = {c: kl.count(c) for c in sorted(set(kl))}
        zeiten = [r["zeit"] for r in res]
        tmax_n[n] = max(tmax_n.get(n, 0.0), max(zeiten))
        bq = [b for b in beste if b is not None]
        r0 = res[0]
        fall_d = {"art": art, "n": n, "graph": gnr, "M": M, "kanten": len(le), "konstruktion": kqq, "konstruktion_laengste": kq["laengste"] if kq else None, "schranke": f["schranke"],
                  "klassen": zaehl, "klasse_seed0": kl[0], "stabil_seed0": zaehl[kl[0]] >= 27, "zahl_seed0": zaehl[kl[0]],
                  "beste_min": min(bq) if bq else None, "beste_median": statistics.median(bq) if bq else None, "beste_max": max(bq) if bq else None,
                  "seed0": {"erfolge": r0["erfolge"], "beste": beste[0], "laengste": r0["beste"][1] if r0["beste"] else None},
                  "zeit_median": round(statistics.median(zeiten), 2), "zeit_max": round(max(zeiten), 2)}
        faelle.append(fall_d)
        p(f"{art} n={n} Graph {gnr} ({len(le)} Kanten) auf C{M}: Konstruktion {kqq}; Schranke {f['schranke']}; Klassen {zaehl}; Zufalls-Seed 0: {kl[0]} ({beste[0]} Qubits, "
          f"längste Kette {fall_d['seed0']['laengste']}, Erfolge {r0['erfolge']}/10), {zaehl[kl[0]]} von 30 gleich: {'stabil' if fall_d['stabil_seed0'] else 'seedabhängig'}; "
          f"beste Qubits {fall_d['beste_min']}/{fall_d['beste_median']}/{fall_d['beste_max']}; Zeit je Aufruf Median {fall_d['zeit_median']:.2f} s, Maximum {fall_d['zeit_max']:.2f} s")
    p("# Zeitprobe n = 12 (5 Zufalls-Seeds, 10 Neustarts)")
    zeitprobe = []
    for art, gnr in (("clique", 0), ("g50", 0)):
        f = fall(art, 12, gnr)
        res = [suche(f["graph"], 12, f["kanten"], 10, s, MESS, f["M"], gnr) for s in range(5)]
        zt = [r["zeit"] for r in res]
        tmax_n[12] = max(tmax_n.get(12, 0.0), max(zt))
        zeitprobe.append({"art": art, "n": 12, "erfolge": [r["erfolge"] for r in res], "zeit_median": round(statistics.median(zt), 2), "zeit_max": round(max(zt), 2)})
        p(f"{art} n=12: Zeit je Aufruf Median {statistics.median(zt):.2f} s, Maximum {max(zt):.2f} s; Erfolge {[r['erfolge'] for r in res]}")
    live_n = 0
    for n in sorted(tmax_n):
        if tmax_n[n] <= 5.0:
            live_n = n
        else:
            break
    p("REGEL R3: Maximum der Zeit je Aufruf nach n: " + ", ".join(f"n={n}: {t:.2f} s" for n, t in sorted(tmax_n.items())))
    p(f"ENTSCHEIDUNG R3: Live-Grenze n <= {live_n} (Maximum <= 5 s auf diesem Rechner)")
    return {"faelle": faelle, "zeitprobe": zeitprobe, "live_n": live_n}


# ---------------------------------------------------------------------------------------------------------------- Kettenstärke (Teile „kette“)
def kette_instanz(fam: str, n: int, d: float, i: int) -> Inst:
    fid = {"maxcut": 1, "qubo": 2, "pm": 3}[fam]
    s = seed_of(MESS, 4, fid, n, int(round(d * 100)), i)
    if fam == "maxcut":
        return make_maxcut(n, d, s)
    if fam == "qubo":
        return make_qubo(n, d, s)
    return make_pm(n, max(1, int(round(d * n * (n - 1) / 2))), s)


def zeile_kette(fam, d, n, i, a):
    """Kompakter Datensatz einer Instanz aus der Analyse; prüft K1 (Schwelle von beiden Seiten)."""
    ph, kl, rstar = a["ph"], a["kl"], a["r_stern"]
    if ph.e > 0:
        check(eval_r(ph, kl, rstar + 0.02)["all_intact"], f"K1 oberhalb r* ({fam} n={n} d={d} i={i}): nicht alle Grundzustände unversehrt")
        if rstar - 0.02 > 0:
            check(not eval_r(ph, kl, rstar - 0.02)["any_intact"], f"K1 unterhalb r* ({fam} n={n} d={d} i={i}): unversehrter Grundzustand")
    ev = [eval_r(ph, kl, r) for r in RS]
    e4, e8 = ev[RS.index(4.0)], ev[RS.index(8.0)]
    return {"fam": fam, "d": d, "n": n, "i": i, "nq": a["qubits"], "e": a["kettenkanten"], "lang": a["laengste"], "r_stern": runde(rstar), "r_dek": runde(a["r_dek"], 6),
            "ocean": runde(a["ocean"], 6), "log_gs": kl.n_log_gs, "intakt": [int(x["all_intact"]) for x in ev], "dek": [int(x["all_dec"]) for x in ev],
            "spreiz_8_4": runde(e8["spreizung"] / e4["spreizung"]) if ph.e and math.isfinite(e8["spreizung"]) and math.isfinite(e4["spreizung"]) else None,
            "luecke_rel_8_4": runde(e8["luecke_rel"] / e4["luecke_rel"]) if ph.e and math.isfinite(e8["luecke_rel"]) and math.isfinite(e4["luecke_rel"]) and e4["luecke_rel"] else None,
            "luecke_diff_8_4": runde(e8["luecke"] - e4["luecke"]) if ph.e and math.isfinite(e8["luecke"]) and math.isfinite(e4["luecke"]) else None,
            "zeit": round(a["zeit"], 2)}


def teil_kette():
    p(f"# Kettenstärke exakt (Aufzählung über 2^Qubits ≤ 22): Familien Max-Cut G(n; 0,5), Zufalls-QUBO und ±1-Spinglas (Dichte 0,5 und 1,0), n = 6, 7, 8, je 40 Instanzen; Mess-Seed {MESS}")
    zeilen_k = []
    for fam, dichten in (("maxcut", (0.5,)), ("qubo", (0.5, 1.0)), ("pm", (0.5, 1.0))):
        for d in dichten:
            for n in (6, 7, 8):
                for i in range(40):
                    inst = kette_instanz(fam, n, d, i)
                    if not np.any(inst.A):
                        continue
                    t0 = time.perf_counter()
                    a = analysiere(inst)
                    a["zeit"] = time.perf_counter() - t0
                    zeilen_k.append(zeile_kette(fam, d, n, i, a))
                zz = [z for z in zeilen_k if z["fam"] == fam and z["d"] == d and z["n"] == n and z["e"] > 0]
                p(f"ZELLE {fam} d={d} n={n}: {len(zz)} Instanzen mit Kettenkante; r* Median {statistics.median(z['r_stern'] for z in zz):.2f}, Maximum {max(z['r_stern'] for z in zz):.2f}")
    cliquen = []
    for n in range(4, 9):
        a = analysiere(make_maxcut(n, 1.0, 1))
        t = zeile_kette("maxcut", 1.0, n, 0, {**a, "zeit": 0.0})
        t["clique"] = True
        cliquen.append(t)
        p(f"CLIQUE Max-Cut K{n}: Qubits {a['qubits']}, Kettenkanten {a['kettenkanten']}, längste Kette {a['laengste']}, r* = {a['r_stern']:.3f}, r_dek = {a['r_dek']}, Ocean {a['ocean']:.2f}")
    duenn = []
    p("# Dünne Erweiterung n = 9 bis 12 (Dichte 0,25; nur Instanzen mit beschnittener Einbettung ≤ 22 Qubits: AUSWAHL)")
    for fam in ("maxcut", "qubo"):
        fid = {"maxcut": 1, "qubo": 2}[fam]
        for n in (9, 10, 11, 12):
            passt = gesamt = 0
            for i in range(10):
                s = seed_of(MESS, 5, fid, n, 25, i)
                inst = make_maxcut(n, 0.25, s) if fam == "maxcut" else make_qubo(n, 0.25, s)
                if not np.any(inst.A):
                    continue
                gesamt += 1
                M = max(1, -(-n // 4))
                g = chimera(M, 4)
                ch = known_embedding(g, M, n, inst.kanten(), 4, prune=True)
                nq = sum(len(c) for c in ch)
                if nq > MAX_QUBITS:
                    continue
                passt += 1
                a = analysiere(inst)
                a["zeit"] = 0.0
                z = zeile_kette(fam, 0.25, n, i, a)
                duenn.append(z)
            p(f"{fam} d=0.25 n={n}: {passt} von {gesamt} Instanzen passen mit <= {MAX_QUBITS} Qubits (Auswahl!)")
    # Fenster-Auswahl der Voreinstellungen (Regel vorab, siehe Kopf): Familienmedian über die Karte, erste Instanz im Fenster
    fenster = {}
    for fam in ("maxcut", "qubo", "pm"):
        rs = [z["r_stern"] for z in zeilen_k if z["fam"] == fam and z["e"] > 0]
        med = statistics.median(rs)
        fenster[fam] = {"median": runde(med, 4), "lo": runde(med - FENSTER, 4), "hi": runde(med + FENSTER, 4)}
        p(f"Familie {fam}: Median r* {med:.3f} über {len(rs)} Instanzen mit Kettenkante; Fenster [{med - FENSTER:.3f}, {med + FENSTER:.3f}]")
    return {"instanzen": zeilen_k, "cliquen": cliquen, "duenn": duenn, "fenster": fenster, "RS": RS}


TEILE = {"kette": teil_kette, "seeds": teil_seeds, "zufall": teil_zufall, "cliquen": teil_cliquen}
SCHLUESSEL = {"kette": "kette", "seeds": "heuristik_seeds", "zufall": "heuristik_zufall", "cliquen": "heuristik_cliquen"}


RECHNERABHAENGIG = ("live_n",)  # folgt aus gemessenen Zeiten (Regel R3), ändert sich unter Rechnerlast und gehört nicht zum Vergleich


def ohne_zeit(x):
    """Rekursiv alle Schlüssel entfernen, die mit „zeit“ beginnen, und die aus Zeiten abgeleiteten (`RECHNERABHAENGIG`): beides hängt vom Rechner ab und gehört nicht zum Vergleich."""
    if isinstance(x, dict):
        return {k: ohne_zeit(v) for k, v in x.items() if not str(k).startswith("zeit") and k not in RECHNERABHAENGIG}
    if isinstance(x, list):
        return [ohne_zeit(v) for v in x]
    return x


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--teil", action="append", choices=sorted(TEILE) + ["alle"], help="welche Teile (mehrfach möglich)")
    ap.add_argument("--check", action="store_true", help="neu rechnen und mit der Datei vergleichen (schreibt nichts)")
    args = ap.parse_args()
    teile = sorted(TEILE) if not args.teil or "alle" in args.teil else args.teil
    daten = json.load(open(JSON_PFAD, encoding="utf-8")) if os.path.exists(JSON_PFAD) else {}
    global fehler, pruefungen
    abweichung = False
    gesamt_fehler = 0
    for t in teile:
        zeilen.clear()
        fehler = pruefungen = 0
        t0 = time.time()
        neu = json.loads(json.dumps(TEILE[t]()))
        p(f"fertig {time.time() - t0:.0f} s")
        if args.check:
            alt = daten.get(SCHLUESSEL[t])
            gleich = alt is not None and ohne_zeit(alt) == ohne_zeit(neu)
            check(gleich, f"Teil {t}: neu gerechnet stimmt nicht mit der Datei überein")
            if isinstance(neu, dict) and "live_n" in neu:
                p(f"Hinweis (nicht verglichen, rechnerabhängig): live_n neu {neu['live_n']}, in der Datei {(alt or {}).get('live_n')}")
            abweichung |= not gleich
        else:
            daten[SCHLUESSEL[t]] = neu
        p(f"GESAMT: {pruefungen} Prüfungen, {fehler} Fehler")
        gesamt_fehler += fehler
        if not args.check:
            os.makedirs(LOG_DIR, exist_ok=True)
            with open(os.path.join(LOG_DIR, f"qeb_{t}.txt"), "w", encoding="utf-8", newline="\n") as f:
                f.write("\n".join(zeilen) + "\n")
            daten["meta"] = {"mess_reihe": MESS, "n_seeds": N_SEEDS, "hinweis": "Erzeugt von tools/qeb_make_tables.py; Zeiten hängen vom Rechner ab und werden beim --check nicht verglichen."}
            with open(JSON_PFAD, "w", encoding="utf-8", newline="\n") as f:
                json.dump(daten, f, ensure_ascii=False, indent=None, separators=(",", ":"), sort_keys=True)
                f.write("\n")
    sys.exit(1 if (gesamt_fehler or abweichung) else 0)


if __name__ == "__main__":
    main()
