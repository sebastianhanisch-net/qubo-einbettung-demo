"""Die Sprache der Hardware: Minor Embedding und Kettenstärke - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Stück 4 der Linie „Ising und QUBO“. Drei Experimente: der Chimera-Hardwaregraph mit der Clique-Konstruktion, die Falle „Eine eigene Heuristik reicht“ und die exakte Schwelle der
Kettenstärke; dazu die Quellenlage zu Hardware-Behauptungen. Alle Zahlen kommen aus den Modulen qeb_*.py oder aus qeb_eingefroren.json (tools/qeb_make_tables.py).

Lauffähig mit: streamlit run app.py
"""
import math
import time

import pandas as pd
import streamlit as st

# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
import modul_frisch

modul_frisch.aktualisieren(__file__)  # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import qeb_constants as C
import qeb_evaluation as EV
import qeb_visualization as V
from qeb_layout import dunkles_design, kopf_css
from qeb_presets import (
    SETTING_SPECS,
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    neuer_seed,
    schnellstart,
    sync_query_params,
)

modul_frisch.aktualisieren(__file__)  # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Die Sprache der Hardware – Sebastian Hanisch", layout="wide")


def de(x, nd=2):
    return EV.de(x, nd)


@st.cache_data(show_spinner=False, max_entries=64)
def _clique(M, L, n, beschnitten):
    info = EV.clique_in_chimera(M, L, n, beschnitten)
    info.pop("aufzaehlung_ketten", None)
    return info


@st.cache_data(show_spinner=False, max_entries=32)
def _heuristik(art, n, graph_nr, neustarts, zufalls_seed):
    return EV.heuristik_aufruf(art, n, graph_nr, neustarts, zufalls_seed)


@st.cache_data(show_spinner=False, max_entries=48)
def _kette(fam, n, seed):
    return EV.kette_analyse(fam, n, seed)


@st.cache_data(show_spinner=False)
def _karte():
    return EV.karte_zahlen()


@st.cache_data(show_spinner=False)
def _tabelle_dreieck(L):
    return EV.tabelle_dreieck(L)


def zahl(n):
    return f"{n:,}".replace(",", ".")


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in qeb_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🧩 Die Sprache der Hardware: Minor Embedding und Kettenstärke")
st.markdown(
    """
Ein Quanten-Annealer löst nicht die Matrix einer Aufgabe, sondern eine Matrix **auf einem festen Hardwaregraphen**, in dem jedes Qubit nur wenige Nachbarn hat. Damit eine beliebige Aufgabe dorthin
passt, wird jeder logische Knoten durch eine **Kette** (chain) aus mehreren Qubits ersetzt, die zusammenhalten müssen: das **Minor Embedding**. Diese Demo rechnet drei Dinge nach:
**wie viele Qubits** die Ketten kosten, **ob eine eigene Heuristik** für das Einbetten reicht, und **wie stark die Ketten** gehalten werden müssen (**Kettenstärke**, chain strength).
Sie gehört zur Linie „Ising und QUBO“ (Geschwister: Matrix, Strafgewicht, Annealing exakt, Übersetzungskosten).

Weiter unten: die Reiter der drei Experimente und der **Quellenlage**, dann **🚧 Wo die Annahmen enden**, **⚠️ Annahmen, Grenzen und bekannte Probleme** und **📐 Mathematische Formulierung**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/kettenstaerke-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Eine Spezialmaschine für solche Aufgaben ist fest verdrahtet: Jedes Qubit ist nur mit wenigen anderen verbunden. Damit eine Aufgabe passt, in der viele Variablen miteinander zusammenhängen, spielen mehrere Qubits gemeinsam eine Variable. Diese Gruppe heißt **Kette** (englisch Chain), das Zuordnen **Minor Embedding**. Je mehr Verbindungen eine Variable hat, desto länger wird ihre Kette und desto mehr Qubits werden belegt. Die Kette muss zusammenhalten; dafür sorgt die **Kettenstärke** (englisch Chain Strength), eine Strafe für jede Uneinigkeit in der Kette. Ist sie zu klein, bricht die Kette schon im besten Zustand; ist sie sehr groß, übertönt sie die eigentliche Aufgabe. Die Demo rechnet klassisch, baut den Hardwareplan nach und berechnet die Schwelle für kleine Aufgaben exakt.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/kettenstaerke-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("💬 In einfachen Worten", expanded=False):
    st.markdown(
        """
Stellen Sie sich einen Stadtplan vor, in dem von jeder Kreuzung nur wenige Straßen abgehen (der **Hardwaregraph**), und eine Aufgabe, in der jeder Knoten mit vielen anderen verbunden sein soll.
Ein Knoten der Aufgabe bekommt dann **mehrere Kreuzungen**, die zusammen wie eine einzige wirken (die **Kette**). Das kostet Platz: je mehr Verbindungen, desto längere Ketten und desto mehr Qubits.

Die Kette muss außerdem **zusammenhalten**. Dafür bekommt jede Verbindung innerhalb der Kette eine eigene Kopplung, die **Kettenstärke**. Ist sie zu schwach, bricht die Kette im besten Zustand
auseinander; ist sie zu stark, wird die eigentliche Aufgabe in den Zahlenbereich der Hardware gedrückt. Hier lässt sich die Grenze **exakt** angeben (für kleine Aufgaben), und die Demo zeigt sie.
"""
    )

with st.expander("So funktioniert die Demo", expanded=False):
    st.markdown(
        """
1. **Hardwaregraph (Chimera).** Eine Zelle verbindet 4 waagerechte mit 4 senkrechten Qubits; benachbarte Zellen sind durch je 4 Koppler verbunden. Die Demo baut den Graphen aus der Definition und zählt nach.
2. **Einbetten.** Die **Dreieckskonstruktion** bettet jede vollständige Aufgabe K_n mit n ≤ 4M in M × M Zellen ein; die **eigene Heuristik** sucht Ketten mit kürzesten Wegen (nicht minorminer).
3. **Kettenstärke.** Für kleine Einbettungen (höchstens 22 Qubits) zählt die Demo alle Zustände durch und liest die Schwelle r* exakt ab: darüber sind alle Grundzustände unversehrt.
4. **Regel für jede Aussage:** Sie gilt für die gewählte Graphart, die Größe und die Einbettung; was nicht gemessen ist, steht nicht da.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

# --- Seitenleiste ----------------------------------------------------------------------------------------------------------------------------

with st.sidebar:
    schnellstart()
    st.header("⚙️ Einstellungen")

    st.markdown("**1 · Hardwaregraph und Clique**")
    M = st.slider("Zellen je Seite M", *bounds("hw_M"), key="hw_M", help="Der Chimera-Graph hat M × M Zellen. Der Chimera-Chip C16 der 2000Q-Generation (2048 Qubits) hat 16 × 16 Zellen; spätere Generationen rechnet die Demo nicht (Advantage mit Pegasus-Topologie: 5640 gefertigte Qubits laut D-Wave-Dokumentation).")
    L = st.radio("Qubits je Zellenseite L", C.L_OPTIONEN, key="hw_L", horizontal=True, help="Eine Zelle ist ein vollständiger zweigeteilter Graph K(L, L). Beim Hersteller ist L = 4.")
    hw_n = st.slider("Aufgabe: vollständiger Graph K_n, n =", *bounds("hw_n"), key="hw_n", help="Alle n Knoten sind paarweise verbunden. Die Konstruktion deckt n ≤ L·M ab.")
    beschnitten = st.toggle("Konstruktion beschneiden", key="hw_beschnitten", help="Qubits entfernen, die keine Aufgabe erfüllen (zwei Qubits je Konstruktion, wenn n = L·M).")

    st.markdown("**2 · Eigene Heuristik gegen Konstruktion**")
    art = st.selectbox("Graphart", C.ARTEN, key="h_art", format_func=lambda a: C.ART_NAMEN[a], help="Clique: jeder mit jedem. G(n; p): Zufallsgraph, jede Kante mit Wahrscheinlichkeit p.")
    h_n = st.slider("Knoten n", *bounds("h_n"), key="h_n", help="Live bis n = 10; größere Fälle stehen als eingefrorene Messung weiter unten.")
    h_graph = st.slider("Graph-Nummer", *bounds("h_graph"), key="h_graph", disabled=(art == "clique"), help="Welcher der Zufallsgraphen (bei der Clique gibt es nur einen).")
    h_neustarts = st.slider("Neustarts der Heuristik", *bounds("h_neustarts"), key="h_neustarts", help="Die Heuristik wird mehrmals mit anderem Zufall gestartet; die beste gültige Einbettung zählt.")
    h_seed = st.number_input("Zufalls-Seed der Heuristik", *bounds("h_seed"), key="h_seed", step=1, help="Bestimmt die Neustarts. Dieselbe Eingabe gibt dieselbe Antwort.")
    st.button("🎲 Neuer Zufalls-Seed (Heuristik)", width="stretch", on_click=neuer_seed, args=("h_seed",))

    st.markdown("**3 · Kettenstärke**")
    fam = st.selectbox("Aufgabe", C.FAMILIEN, key="k_fam", format_func=lambda f: C.FAMILIEN_NAMEN[f], help="Welche Aufgabe in die Hardware eingebettet wird (beschnittene Dreieckseinbettung).")
    k_n = st.slider("Knoten n", *bounds("k_n"), key="k_n", help=f"Live bis n = {C.K_N_LIVE}; n = {C.K_N_MAX} rechnet auf Knopfdruck (bis 22 Qubits aufgezählt, einige Sekunden).")
    mit_seed = fam in C.FAMILIEN_MIT_SEED
    k_seed = st.number_input("Zufalls-Seed der Aufgabe", *bounds("k_seed"), key="k_seed", step=1, disabled=not mit_seed, help="Nummer der Zufallsinstanz (bei Clique, Pfad, Kanten ohne Wirkung).")
    st.button("🎲 Neue Aufgabe", width="stretch", on_click=neuer_seed, args=("k_seed",), disabled=not mit_seed)
    r = st.slider("Kettenstärke r (in Einheiten der größten Kopplung)", *bounds("k_r"), key="k_r", step=C.R_SCHRITT, help="J_c = r · max|J|. Ocean-Voreinstellung und Schwelle r* stehen im Diagramm.")

sync_query_params({k: st.session_state[k] for k in SETTING_SPECS})
r = round(float(r), 2)

tab1, tab2, tab3, tab4 = st.tabs(["1 · Hardwaregraph und Clique", "2 · Eigene Heuristik reicht?", "3 · Kettenstärke", "4 · Quellenlage"])

# ===================================================================================================================================================
# Reiter 1
# ===================================================================================================================================================
with tab1:
    st.markdown("## ❓ Kernfrage: Wie viele Qubits kostet es, wenn jeder Knoten mit jedem verbunden sein soll?")
    hw = EV.hardware(int(M), int(L))
    info = _clique(int(M), int(L), int(hw_n), bool(beschnitten))
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Qubits des Hardwaregraphen", zahl(hw["qubits"]), delta=f"C{M}, L = {L}", delta_color="off")
    a2.metric("Koppler", zahl(hw["koppler"]), delta="aus der Definition gezählt", delta_color="off")
    a3.metric("Höchster Grad", hw["hoechster_grad"], delta=f"{zahl(hw['grad'].get(hw['hoechster_grad'], 0))} Qubits mit diesem Grad", delta_color="off")
    a4.metric("Qubits der Einbettung", "–" if info["qubits"] is None else zahl(info["qubits"]), delta=f"K{hw_n}", delta_color="off")
    kind, text = EV.verdict_chimera(hw)
    getattr(st, kind)(text)
    kind, text = EV.verdict_clique(info)
    getattr(st, kind)(text)
    if info["qubits"] is not None:
        b1, b2, b3 = st.columns(3)
        b1.metric("Längste Kette", f"{info['laengste']} Qubits")
        b2.metric("Gradschranke (Untergrenze)", "–" if info["schranke"] is None else f"{info['schranke']} Qubits")
        b3.metric("Verhältnis Konstruktion ÷ Schranke", "–" if info["verhaeltnis"] is None else de(info["verhaeltnis"], 2), delta="Zähler: Qubits der Einbettung", delta_color="off")

    if info["ketten"] is not None and int(M) <= C.M_ZEICHNUNG:
        st.plotly_chart(V.zellenraster(int(M), int(L), info["ketten"], f"K{hw_n} in C{M}: je Kette eine Farbe, grau = nicht benutzt"), width="stretch", key="hw_zellen")
        st.caption("Jede Zelle hat links-rechts waagerechte und oben-unten senkrechte Qubits; ein Punkt markiert, wo eine Kette in einer Zelle von waagerecht auf senkrecht wechselt, ein kurzer Strich zwischen Zellen ist ein Kettenkoppler.")
    elif info["ketten"] is not None:
        st.caption(f"Das Zellenraster wird nur bis M = {C.M_ZEICHNUNG} gezeichnet; für C{M} stehen die Zahlen oben.")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Gradverteilung des Hardwaregraphen**")
        st.plotly_chart(V.gradverteilung(hw["grad"]), width="stretch", key="hw_grad")
    with c2:
        st.markdown(f"**Dreieckskonstruktion K_(L·M) in C_M, L = {L}**")
        zeilen = _tabelle_dreieck(int(L))
        st.plotly_chart(V.qubits_ueber_m(zeilen, int(M)), width="stretch", key="hw_qubits_m")
    st.caption("Zähleinheit: Qubits (Summe der Kettenlängen). Die Gradschranke gilt für jede Einbettung: ein Knoten vom Grad d braucht mindestens ⌈(d − 2)/(Δ − 2)⌉ Qubits, Δ = höchster Grad des Hardwaregraphen.")
    tab_df = pd.DataFrame(
        [
            {
                "M": z["M"],
                "n = L·M": z["n"],
                "Qubits roh": z["roh"],
                "Qubits beschnitten": z["beschnitten"],
                "längste Kette": z["laengste"],
                "Gradschranke": z["schranke"],
                "Verhältnis roh ÷ Schranke": None if z["verh_roh"] is None else round(z["verh_roh"], 3),
                "Prüfer": "bestanden" if z["gueltig"] else "FEHLER",
            }
            for z in zeilen
        ]
    )
    with st.expander("📋 Tabelle M = 1 bis 16 (live gerechnet, beide Prüfer)"):
        st.dataframe(tab_df, hide_index=True, width="stretch")
        st.caption("Beide Prüfer: der erste liest Nachbarlisten, der zweite die Kantenmenge. Eine Einbettung gilt nur, wenn beide sie bestätigen.")

# ===================================================================================================================================================
# Reiter 2
# ===================================================================================================================================================
with tab2:
    st.markdown("## ❓ Kernfrage: Reicht eine eigene Heuristik, um Ketten zu finden?")
    st.caption(
        "Die Heuristik ist eigener Code (kürzeste Wege mit Strafen für schon belegte Qubits, 120 Runden, nicht abgestimmt) und **nicht** minorminer. Sie wird gegen die auf n Knoten beschnittene "
        "Dreieckskonstruktion und die Gradschranke gestellt, Zähleinheit Qubits. Für n > 4M gibt es keine Konstruktion."
    )
    t0 = time.time()
    with st.spinner("Die Heuristik rechnet (bei n = 10 und 10 Neustarts einige Sekunden; auf einem langsameren Rechner entsprechend länger) …"):
        h = _heuristik(art, int(h_n), int(h_graph) if art != "clique" else 0, int(h_neustarts), int(h_seed))
    h_dauer = time.time() - t0
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Gradschranke", f"{h['schranke']} Qubits", delta="Untergrenze für jede Einbettung", delta_color="off")
    d2.metric("Konstruktion (beschnitten)", "keine" if h["konstruktion"] is None else f"{h['konstruktion']} Qubits", delta=f"C{h['M']}", delta_color="off")
    d3.metric("Eigene Heuristik (beste)", "keine gültige" if h["heuristik"] is None else f"{h['heuristik']} Qubits", delta=f"Erfolge {h['erfolge']} von {h['neustarts']}", delta_color="off")
    d4.metric("Rechenzeit dieses Aufrufs", f"{de(h['zeit'], 1)} s", delta="nur beim ersten Rechnen, danach aus dem Zwischenspeicher" if h_dauer < 0.05 else "gemessen", delta_color="off")
    kind, text = EV.verdict_heuristik(h)
    getattr(st, kind)(text)
    st.plotly_chart(V.heuristik_balken(h["schranke"], h["konstruktion"], h["heuristik"], f"{h['art']} n = {h['n']} auf C{h['M']}"), width="stretch", key="h_balken")
    if h["heuristik_ketten"] is not None and h["M"] <= C.M_ZEICHNUNG:
        e1, e2 = st.columns(2)
        with e1:
            st.plotly_chart(V.zellenraster(h["M"], 4, h["heuristik_ketten"], f"Heuristik: {h['heuristik']} Qubits, längste Kette {h['heuristik_laengste']}"), width="stretch", key="h_zellen_heur")
        with e2:
            if h["konstruktion_ketten"] is not None:
                st.plotly_chart(V.zellenraster(h["M"], 4, h["konstruktion_ketten"], f"Konstruktion beschnitten: {h['konstruktion']} Qubits, längste Kette {h['konstruktion_laengste']}"),
                                width="stretch", key="h_zellen_konstr")
            else:
                st.info("Keine Dreieckskonstruktion für diese Aufgabe (n > 4M).")

    with st.expander("📋 Eingefroren: 30 Zufalls-Seeds je Voreinstellung (10 Neustarts)"):
        fr = EV.lade_eingefroren()["heuristik_seeds"]
        zeilen = []
        for z in fr["faelle"]:
            zeilen.append({"Aufgabe": {"clique": "K", "g25": "G(n; 0,25)", "g50": "G(n; 0,5)"}[z["art"]] + f"{z['n'] if z['art'] == 'clique' else ''}" + ("" if z["art"] == "clique" else f", n = {z['n']}, Graph {z['graph']}"),
                           "Ziel": f"C{z['M']}", "Konstruktion (Qubits)": z["konstruktion"], "Gradschranke": z["schranke"],
                           "Klassen über 30 Zufalls-Seeds": ", ".join(f"{k} {v}" for k, v in sorted(z["klassen"].items(), key=lambda kv: -kv[1])),
                           "beste Qubits (kleinste / Median / größte)": f"{z['beste_min']} / {de(z['beste_median'], 1)} / {z['beste_max']}",
                           "stabil (≥ 27 von 30)": "ja" if z["stabil_seed0"] else "nein"})
        st.dataframe(pd.DataFrame(zeilen), hide_index=True, width="stretch")
        st.caption("Klassen: „kleiner“ = die Heuristik braucht weniger Qubits als die beschnittene Konstruktion, „gleich“, „größer“, „gefunden“ = es gibt keine Konstruktion, „keine“ = kein gültiger Lauf.")
    with st.expander("📋 Eingefroren: Cliquen K8 bis K20 und Zufallsgraphen"):
        fr = EV.lade_eingefroren()
        zeilen = []
        for z in fr["heuristik_cliquen"]:
            bs = [s["beste"] for s in z["seeds"] if s["beste"] is not None]
            zeilen.append({"n": z["n"], "Ziel": f"C{z['M']}", "Neustarts": z["neustarts"], "Zufalls-Seeds": len(z["seeds"]), "Konstruktion": str(z["konstruktion"]) if z["konstruktion"] is not None else "keine",
                           "Gradschranke": z["schranke"], "Heuristik (beste je Seed)": ", ".join(str(b) for b in bs) if bs else "keine gültige", "kleiner / gleich / größer": f"{z['kleiner']} / {z['gleich']} / {z['groesser']}"})
        st.dataframe(pd.DataFrame(zeilen), hide_index=True, width="stretch")
        zz = fr["heuristik_zufall"]
        st.markdown(f"**Zufallsgraphen** (n = 8, 12, 16, 20; p = 0,25 und 0,5; je 4 Graphen; Zufalls-Seed 0; 10 Neustarts; {len(zz['zellen'])} Graphen): gegen die beschnittene Dreieckskonstruktion "
                    f"**kleiner in {zz['kleiner']}, gleich in {zz['gleich']}, größer in {zz['groesser']}, ohne gültigen Lauf in {zz['ohne_erfolg']}** von {len(zz['zellen'])}.")
        st.dataframe(pd.DataFrame([{"n": z["n"], "Art": z["art"], "Graph": z["graph"], "Kanten": z["kanten"], "Konstruktion": z["konstruktion"], "Heuristik (beste)": str(z["beste"]) if z["beste"] is not None else "keine",
                                    "Erfolge von 10": z["erfolge"], "Gradschranke": z["schranke"]} for z in zz["zellen"]]), hide_index=True, width="stretch")
        st.caption("Die Konstruktion ist für dünne Graphen die auf n Knoten beschnittene K_(4M)-Konstruktion, kein eigenes Verfahren für diese Aufgabe. minorminer ist nicht gemessen.")

# ===================================================================================================================================================
# Reiter 3
# ===================================================================================================================================================
with tab3:
    st.markdown("## ❓ Kernfrage: Ab welcher Kettenstärke halten die Ketten im besten Zustand?")
    st.caption(
        "Gilt für die beschnittene Dreieckseinbettung der gewählten Aufgabe mit höchstens 22 Qubits (alle 2^Qubits Zustände werden aufgezählt) und für n ≤ 8. Die Kettenkopplung ist "
        "−J_c·s_a·s_b mit J_c = r · (größte Kopplung der Aufgabe); die Felder zählen für diese Größe nicht mit."
    )
    schluessel = (fam, int(k_n), int(k_seed) if mit_seed else 0)
    freigabe = st.session_state.get("k_acht_frei") == schluessel
    a = None
    if int(k_n) > C.K_N_LIVE and not freigabe:
        st.info(f"n = {k_n} rechnet erst auf Knopfdruck: bis zu 22 Qubits aufzuzählen dauert einige Sekunden (auf einem langsameren Rechner länger).")
        st.button(f"▶ Für n = {k_n} jetzt rechnen", key="k_acht_knopf", on_click=lambda s=schluessel: st.session_state.__setitem__("k_acht_frei", s))
    else:
        with st.spinner("Zählt alle Zustände der Einbettung durch (n = 8: bis 22 Qubits, einige Sekunden) …"):
            a = _kette(*schluessel)
    if a is not None:
        pt = EV.kette_punkt(a, r)
        f1, f2, f3, f4, f5 = st.columns(5)
        f1.metric("Qubits", a["qubits"], delta=f"{a['kettenkanten']} Kettenkoppler", delta_color="off")
        f2.metric("Längste Kette", f"{a['laengste']} Qubits")
        f3.metric("Schwelle r*", de(a["r_stern"], 2), delta="exakt, durch Aufzählung geprüft", delta_color="off")
        f4.metric("Dekodierschwelle", "–" if a["r_dek"] is None else de(a["r_dek"], 2), delta="ab hier alle größeren r richtig dekodiert", delta_color="off")
        f5.metric("Ocean-Voreinstellung", de(a["ocean"], 2), delta="Formel aus dwave-system", delta_color="off")
        kind, text, _ = EV.verdict_kette_punkt(a, r)
        getattr(st, kind)(text)
        st.plotly_chart(V.kettenkurve(a["gitter"], a["kurve_intakt"], a["kurve_dek"], a["r_stern"], r, a["ocean"]), width="stretch", key="k_kurve")
        g1, g2 = st.columns([3, 2])
        with g1:
            st.dataframe(
                pd.DataFrame(
                    [
                        {"Größe": "Grundzustände (Zahl)", "Wert": str(pt["n_gs"])},
                        {"Größe": "davon alle Ketten unversehrt", "Wert": str(pt["n_intact"])},
                        {"Größe": "davon zu einem logischen Optimum dekodiert (Mehrheitsentscheid)", "Wert": str(pt["n_dec"])},
                        {"Größe": "Energielücke zum ersten angeregten Zustand (Einheit der Energie)", "Wert": de(pt["luecke"], 3) if math.isfinite(pt["luecke"]) else "–"},
                        {"Größe": "Spreizung (größter ÷ kleinster Koeffizientenbetrag)", "Wert": de(pt["spreizung"], 1) if math.isfinite(pt["spreizung"]) else "–"},
                    ]
                ),
                hide_index=True,
                width="stretch",
            )
        with g2:
            if int(a["M"]) <= C.M_ZEICHNUNG:
                st.plotly_chart(V.zellenraster(a["M"], 4, a["ketten"], f"Einbettung in C{a['M']}"), width="stretch", key="k_zellen")
        st.caption(
            "Dekodieren (Mehrheitsentscheid je Kette, Gleichstand → +1) ist in r **nicht monoton**: Das Dekodierte kann optimal sein, obwohl eine Kette gebrochen ist. Das belegt „das Dekodierte ist optimal“, "
            "nicht „die Kette hält“."
        )

    st.markdown("### 🗺️ Karte über viele Aufgaben (eingefroren)")
    kz = _karte()
    st.markdown(
        f"Gezählt in **Instanzen mit mindestens einer Kettenkante**: {kz['n_instanzen']} Instanzen (Max-Cut, Zufalls-QUBO und ±1-Spinglas, Dichten 0,5 und 1,0, n = 6, 7, 8; {kz['n_ohne_kette']} weitere ohne Kette). "
        f"Bei **{kz['frueh']} von {kz['n_instanzen']}** dekodiert der Mehrheitsentscheid schon unterhalb von r* jeden Grundzustand zu einem logischen Optimum, bei {kz['spaet']} nie erst oberhalb; "
        f"bei den übrigen {kz['schwelle']} fällt die Dekodierschwelle mit r* zusammen (innerhalb der Gitterweite 0,01 der Dekodierschwelle; die Dekodierschwelle ist das kleinste Gitter-r, ab dem alle größeren Gitter-r richtig dekodieren, eine Aussage über genauere Abstände ist das nicht)."
        f"Die Ocean-Voreinstellung liegt bei {kz['ocean_ok']} von {kz['n_instanzen']} Instanzen bei oder über r*, der kleinste Quotient Voreinstellung ÷ r* ist {de(kz['ocean_min_quot'], 2)}."
    )
    rows = []
    namen = {"maxcut": "Max-Cut G(n; 0,5)", "qubo": "Zufalls-QUBO", "pm": "±1-Spinglas"}
    for z in kz["zeilen"]:
        q = z["quantile"]
        def anteil(lst, j):
            return f"{lst[j]} von {z['m']}"
        rows.append({"Familie": namen[z["fam"]], "n": "alle" if z["n"] is None else str(z["n"]), "Instanzen": z["m"],
                     "r*: kleinstes / 25 % / Median / 75 % / größtes": " / ".join(de(x, 2) for x in q),
                     "r* > 1": z["ueber1"],
                     **{f"alle unversehrt bei r = {de(kz['RS'][j], 2)}": anteil(z["intakt"], j) for j in (2, 3, 4, 5)},
                     "kippt vor r* (richtig dekodiert unter r*)": z["frueh"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(
        "Zähleinheit überall Instanzen, nicht Paare (Instanz, r). Aussagen gelten für n ≤ 8, die beschnittene Dreieckseinbettung und Ketten bis 3 Qubits (dünne Erweiterung bis n = 12: Ketten bis 4 Qubits, Auswahl, nur Instanzen mit höchstens 22 Qubits)."
    )

# ===================================================================================================================================================
# Reiter 4
# ===================================================================================================================================================
with tab4:
    st.markdown("## 📚 Quellenlage: Behauptung ↔ klassisches Gegenstück")
    st.warning(
        "Hier ist **nichts gemessen** und es wird **kein Vorteil behauptet oder bestritten**. Jede Zeile gibt wieder, was die Autoren unter ihren Bedingungen schreiben; gelesen wurden die frei zugänglichen arXiv-Fassungen."
    )
    st.dataframe(
        pd.DataFrame(
            [
                {"Jahr, Quelle": "2014, Rønnow u. a., Science 345, 420 (arXiv:1401.2910)", "Aussage (Bedingung)": "Kein Hinweis auf einen Quantenspeedup über den ganzen Datensatz zufälliger Spinglas-Instanzen auf dem D-Wave Two (bis 503 Qubits); beim Vergleich Instanz für Instanz uneindeutig.", "Gegenüber": "simuliertes klassisches und simuliertes Quanten-Annealing", "Einwand": "Gilt für diesen Benchmark. Laut King u. a. (2017) fehlt solchen Instanzen ein Phasenübergang bei endlicher Temperatur, Tunneln spielt dort vermutlich kaum eine Rolle."},
                {"Jahr, Quelle": "2015, Isakov u. a., Comput. Phys. Commun. 192, 265 (arXiv:1401.1084)", "Aussage (Bedingung)": "Optimierte Simulated-Annealing-Codes, auch für Chimera-Graphen, als Antwort auf eine Studie, in der der D-Wave-Rechner 3600-mal schneller war als das schnellste der verglichenen klassischen Programme.", "Gegenüber": "klassisches Simulated Annealing", "Einwand": "Die Zahlen der früheren Studie beziehen sich auf kleinere Aufgaben."},
                {"Jahr, Quelle": "2017, King u. a. (Hersteller), arXiv:1701.04579", "Aussage (Bedingung)": "Der Annealer erreicht Grundzustände bis zu 2600-mal schneller als die verglichenen Programme auf synthetischen Cluster-Instanzen; gezählt ist die reine Annealing-Zeit.", "Gegenüber": "HFS-Algorithmus sowie GPU-Fassungen von Simulated Annealing, Quanten-Monte-Carlo und Spin-Vektor-MC", "Einwand": "Die Autoren selbst: die logischen Probleme dahinter sind planar und ohne Felder, also polynomiell lösbar."},
                {"Jahr, Quelle": "2017, Mandrà, Katzgraber, Thomas, Quantum Sci. Technol. 2, 038501 (arXiv:1703.00622)", "Aussage (Bedingung)": "Planare logische Spinglas-Benchmarks ohne Felder lassen sich mit minimalem perfektem Matching exakt und polynomiell lösen; dort ist kein Quantenspeedup zu erwarten.", "Gegenüber": "exaktes Matching", "Einwand": "Gilt für planare logische Aufgaben; die Autoren schlagen nichtplanare vor."},
                {"Jahr, Quelle": "2018, Albash, Lidar, Phys. Rev. X 8, 031016 (arXiv:1705.07452)", "Aussage (Bedingung)": "Auf Instanzen mit gepflanzter Lösung aus frustrierten Schleifen und kleinen Tunnel-Gadgets skaliert der Annealer (D-Wave 2000Q) im getesteten Größenbereich besser als Simulated Annealing; kein Hinweis auf einen Quantenspeedup, da simuliertes Quanten-Annealing besser skaliert.", "Gegenüber": "Simulated Annealing, Spin-Vektor-MC, simuliertes Quanten-Annealing", "Einwand": "Der Vorteil gilt gegenüber Simulated Annealing, nicht gegenüber simuliertem Quanten-Annealing und Spin-Vektor-MC."},
                {"Jahr, Quelle": "2025, Munoz Bauza, Lidar, Phys. Rev. Lett. 134, 160601 (arXiv:2401.07184)", "Aussage (Bedingung)": "Skalierungsvorteil in der Näherungsoptimierung (Gütelücke mindestens 1,0 %) auf 2D-Spinglas-Instanzen mit hochpräzisen Kopplungen, mit Fehlerunterdrückung (QAC).", "Gegenüber": "PT-ICM (Parallel Tempering mit Cluster-Zügen)", "Einwand": "Nur Näherungsoptimierung; ohne QAC ist der Vorteil kleiner."},
                {"Jahr, Quelle": "2025, King u. a. (Hersteller), Science 388, 199 (arXiv:2403.00910)", "Aussage (Bedingung)": "Der Annealer erzeugt Proben nahe an Lösungen der Schrödinger-Gleichung (Quench-Dynamik von Spinglässern); mehrere führende Tensornetz- und neuronale Verfahren erreichen die Genauigkeit nach Angabe der Autoren nicht in vertretbarer Zeit.", "Gegenüber": "MPS, PEPS, neuronale Quantenzustände", "Einwand": "Das ist eine Simulation von Quantendynamik, keine Grundzustandsoptimierung einer QUBO."},
                {"Jahr, Quelle": "2025, Stopfer, Wagner, arXiv:2509.17876", "Aussage (Bedingung)": "Auf 270 Portfolio-Instanzen (bis 1000 Werte) ließ sich jede mit gemischt-ganzzahliger Programmierung in der Größenordnung von Sekunden beweisbar optimal lösen; die Quantenverfahren ließen sich nur bis 30 Werte testen.", "Gegenüber": "gemischt-ganzzahlige Programmierung", "Einwand": "Gilt für die untersuchte, varianzminimierende Fassung."},
            ]
        ),
        hide_index=True,
        width="stretch",
    )
    st.markdown(
        "**Was daraus für diese Demo folgt:** belegt ist die Sprache der Hardware (begrenzte Konnektivität, Ketten, endliche Genauigkeit) und dass jede Vorteilsbehauptung an Instanzklasse, Vergleichsverfahren, "
        "Messgröße und Datum gebunden ist. Für beliebige QUBO-Grundzustände ist in den gelesenen Quellen **kein** allgemeiner, unbestrittener Vorteil belegt. "
        "**Hardwarezahlen sind Herstellerangaben:** C16 mit 2048 Qubits und 6016 Kopplern (King u. a. 2017, 2000Q-Generation; die Demo zählt dieselben Zahlen aus der Definition nach); "
        "für spätere Generationen nennt die D-Wave-Dokumentation höhere Grade (Pegasus 15, Zephyr 20), die Demo rechnet sie nicht."
    )

# ===================================================================================================================================================
# Grenzen
# ===================================================================================================================================================
st.markdown("---")
st.subheader("🚧 Wo die Annahmen enden")
kz = _karte()
st.markdown(
    f"""
| Annahme | Was passiert, wenn sie verletzt ist | Wo steht das |
|---|---|---|
| **Die Heuristik ist eine eigene, nicht abgestimmte Heuristik.** | Gegen minorminer ist nichts gemessen; „die Heuristik gewinnt“ gilt nur gegen die beschnittene Dreieckskonstruktion bei dieser Graphart und Größe. | Reiter 2, Tabellen eingefroren |
| **Weniger Qubits heißt nicht besser.** | Die Heuristik findet bei Zufallsgraphen und K10 oft kürzere Gesamtlängen, bei den Cliquen K12 und K16 immer längere; ihre längsten Ketten sind oft länger (K16: 9 bis 12 gegen 5; bei den 32 Zufallsgraphen in 16 Fällen länger, in 9 gleich, in 7 kürzer). Ob solche Ketten eher brechen, ist **nicht gemessen**. | Reiter 2, Spalte „längste Kette“ |
| **Die Kettenstärke-Messung gilt für n ≤ 8 und Ketten bis 3 Qubits.** | Für größere Aufgaben ist die Aufzählung über 2^Qubits nicht mehr möglich; die dünne Erweiterung bis n = 12 ist eine Auswahl. | Reiter 3 |
| **r* = 1 genügt nicht.** | Bei {kz['r1_ueber_1']} von {kz['n_instanzen']} Instanzen liegt r* über 1 und bei {kz['r1_gleich_1']} genau bei 1 (Gleichstand: nicht alle Grundzustände unversehrt); bei Max-Cut-Cliquen K5 bis K8 liegt r* zwischen 1,33 und 3. | Reiter 3, Karte |
| **Die Ocean-Voreinstellung** | liegt in dieser Messung bei {kz['ocean_ok']} von {kz['n_instanzen']} Instanzen bei oder über r*; das gilt nur für n ≤ 8 (Formel nach dem Quelltext von dwave-system). | Reiter 3 |
| **Hardwarezahlen** | sind Herstellerangaben mit Datum; die Demo rechnet nur Chimera nach und nur die Zählung, keine Defekte. | Reiter 1, Reiter 4 |
"""
)

st.markdown("---")
st.subheader("⚠️ Annahmen, Grenzen und bekannte Probleme")
st.markdown(
    """
* **Einbettung und Kettenmodell:** Felder werden gleichmäßig auf die Qubits einer Kette verteilt, jede logische Kopplung gleichmäßig auf alle Koppler zwischen zwei Ketten. Andere Verteilungen verschieben r*.
* **Dekodieren:** Mehrheitsentscheid je Kette, Gleichstand zählt als +1. Andere Dekodierregeln sind nicht gemessen.
* **Rauschen, Defekte, Temperatur und Annealing-Dynamik** kommen nicht vor; die Demo betrachtet Grundzustände des physischen Ising-Modells, nicht die Ausgabe einer Maschine.
* **Zufall:** Instanzen und Heuristik laufen mit dem Generator SplitMix64 und festen Zufalls-Seeds; Messreihen ab 100000. Zeiten hängen vom Rechner ab; nur Bänder sind geprüft.
* **Die Heuristik** lehnt sich an die Idee von Cai, Macready und Roy (2014) an, gewichtet aber anders (Faktor 3 je Belegung mit Verlaufsstrafe statt D je Belegung, D = Durchmesser des Hardwaregraphen) und hängt alle Pfad-Qubits an die neue Kette.
* **Literatur** steht im Reiter 4 und im Abschnitt „Mathematische Formulierung“.
* **Urheberschaft:** Idee, Modell, Code und Erklärtexte sind KI-gestützt entstanden; die Prüfung ist automatisiert (Tests mit unabhängigen Referenzen) und durch Stichproben ergänzt.
"""
)

st.markdown("---")
with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/kettenstaerke-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind eine Aufgabe als Ising-Modell mit Kopplungen $J_{ij}$ und ein Hardwaregraph (Chimera); jeder logische Knoten bekommt eine Kette aus Qubits. Gesucht ist, wie viele Qubits die Ketten brauchen und ab welcher Kettenstärke $r$ alle Grundzustände unversehrt sind.

| Symbol | Bedeutung |
|---|---|
| $M$, $L$ | Chimera-Graph aus $M \times M$ Zellen mit je $L$ waagerechten und $L$ senkrechten Qubits |
| $\lvert V\rvert$, $\lvert E\rvert$ | Zahl der Qubits und der Koppler des Hardwaregraphen |
| $C_v$ | Kette des logischen Knotens $v$: zusammenhängende Qubit-Menge |
| $d_v$, $\Delta$ | Grad des Knotens $v$ in der Aufgabe, höchster Grad des Hardwaregraphen |
| $q_v$ | Zahl der Qubits der Kette von $v$ (untere Schranke) |
| $X(s)$ | Energie der auf die Ketten verteilten Aufgabe im Zustand $s$ |
| $P(s)$ | Summe $s_a s_b$ über die Kettenkoppler (am größten, wenn alle Ketten unversehrt sind) |
| $e$ | Zahl der Kettenkoppler |
| $J_c$, $r$ | Kettenstärke und ihr Verhältnis zum größten Kopplungsbetrag $\max\lvert J_{ij}\rvert$ |
| $x_1(p)$ | kleinste Aufgabenenergie $X$ unter den Zuständen mit $P = p$ |
| $r^*$ | Schwelle: darüber sind alle Grundzustände unversehrt |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/kettenstaerke-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown("**Hardwaregraph (Chimera).** Qubits $(x, y, u, k)$ mit $x, y \\in \\{0, \\dots, M-1\\}$, $u \\in \\{0, 1\\}$, $k \\in \\{0, \\dots, L-1\\}$. In jeder Zelle ist jedes waagerechte mit jedem senkrechten Qubit gekoppelt; waagerechte Qubits mit gleichem $(y, k)$ in Nachbarzellen $x, x+1$, senkrechte mit gleichem $(x, k)$ in Nachbarzellen $y, y+1$.")
    st.markdown("Anzahl der Qubits:")
    st.markdown(r"$$|V| = 2LM^2$$")
    st.markdown("Anzahl der Koppler:")
    st.markdown(r"$$|E| = L^2 M^2 + 2LM(M-1)$$")
    st.markdown("**Minor Embedding.** Zu jedem logischen Knoten $v$ gehört eine zusammenhängende Qubit-Menge (Kette) $C_v$, die Ketten sind paarweise disjunkt, und zu jeder logischen Kante $\\{u, v\\}$ gibt es mindestens einen Koppler zwischen $C_u$ und $C_v$. Gezählt wird $\\sum_v |C_v|$.")
    st.markdown("**Gradschranke.** Ein Knoten vom Grad $d$ braucht eine Kette aus mindestens einem Qubit; hat der Hardwaregraph höchsten Grad $\\Delta$, so hat eine Kette aus $q$ Qubits höchstens $q(\\Delta - 2) + 2$ äußere Nachbarn:")
    st.markdown(r"$$q_v \ge \max\left(1, \left\lceil \frac{d_v - 2}{\Delta - 2} \right\rceil\right)$$")
    st.markdown("**Kettenstärke.** Mit $X(s)$ als Energie der auf die Ketten verteilten Aufgabe und $P(s) = \\sum_{\\{a,b\\} \\in \\text{Kettenkoppler}} s_a s_b$ ist die physische Energie")
    st.markdown(r"$$E(s) = X(s) - J_c\, P(s), \qquad J_c = r \cdot \max |J_{ij}|$$")
    st.markdown("Der größte Wert von $P$ ist die Zahl $e$ der Kettenkoppler (alle Ketten unversehrt). Sei $x_1(p)$ die kleinste Aufgabenenergie $X$ unter den Zuständen mit $P = p$. Ein unversehrter Zustand ist genau dann Grundzustand, wenn $x_1(e) - J_c e \\le x_1(p) - J_c p$ für alle $p < e$. Daraus folgt die Schwelle")
    st.markdown(r"$$r^* = \frac{1}{\max|J|} \max_{p < e} \frac{x_1(e) - x_1(p)}{e - p}$$")
    st.markdown("Oberhalb von $r^*$ sind **alle** Grundzustände unversehrt, bei $r^*$ gibt es unversehrte und gebrochene zugleich, darunter **keinen** unversehrten (für $r^* > 0$; ist das Maximum null oder negativ, setzt die Demo $r^* = 0$, und es gibt kein „darunter“). Die Demo zählt $x_1(p)$ über alle $2^{\\text{Qubits}}$ Zustände (höchstens 22 Qubits). Die Tests prüfen den Satz an Handbeispielen, kleinen Instanzen und erzeugten Zufallsinstanzen; beim Erzeugen der Messdatei wird er an allen Karteninstanzen bei $r^* \\pm 0{,}02$ geprüft.")
    st.markdown("**Dekodieren.** Mehrheitsentscheid je Kette, Gleichstand zählt als $+1$. Der dekodierte Zustand kann ein logisches Optimum sein, obwohl eine Kette gebrochen ist; deshalb ist das Verdikt je Punkt $r$ zu lesen.")
    st.markdown("**Ocean-Voreinstellung** (nach dem Quelltext von `dwave-system`, Funktion `uniform_torque_compensation`): $1{,}414 \\cdot \\text{RMS}(J) \\cdot \\sqrt{\\bar d}$, in Einheiten von $\\max|J|$, mit mittlerem Grad $\\bar d$.")
    st.markdown(
        "**Literatur.** Choi: Minor-embedding in adiabatic quantum computation, Teil I (2008) und II (2011, mit der Dreieckskonstruktion TRIAD). "
        "Klymko, Sullivan, Humble (arXiv:1210.8395, 2012) zur Einbettung in Chimera-artige Gitter mit ausgefallenen Qubits; Boothby, King, Roy (arXiv:1507.04774, 2015) zu Cliquen auf Chimera. Weitere Quellen im Reiter 4."
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
