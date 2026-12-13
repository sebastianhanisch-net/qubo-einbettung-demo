"""Konstanten: Regler-Grenzen, feste Annahmen, Farben und Voreinstellungen (Presets) der drei Experimente."""

# --- Experiment 1: Hardwaregraph und Clique ---
M_MIN, M_MAX, DEFAULT_M = 1, 16, 2
L_OPTIONEN = (2, 3, 4)
DEFAULT_L = 4
HW_N_MIN, HW_N_MAX, DEFAULT_HW_N = 2, 64, 8
M_ZEICHNUNG = 6          # das Zellenraster wird nur bis M = 6 gezeichnet
M_ZWEITE_FASSUNG = 8     # die zweite Fassung der Chimera-Definition (Prädikat über alle Paare) läuft live bis M = 8

# --- Experiment 2: Falle „Eine eigene Heuristik reicht“ ---
ARTEN = ("clique", "g25", "g50")
ART_NAMEN = {"clique": "Clique K_n (alle Paare)", "g25": "Zufallsgraph G(n; 0,25)", "g50": "Zufallsgraph G(n; 0,5)"}
HEURISTIK_N_MIN, HEURISTIK_N_MAX, DEFAULT_HEURISTIK_N = 4, 10, 8   # Live-Grenze n ≤ 10: Regel R3 (≤ 5 s je Aufruf auf dem Messrechner), Messung in tools/messprotokoll/qeb_seeds.txt
NEUSTARTS_MIN, NEUSTARTS_MAX, DEFAULT_NEUSTARTS = 3, 10, 10
GRAPH_MIN, GRAPH_MAX = 0, 3
MESS_REIHE = 100000      # Mess-Seeds ab 100000: Zufalls-Seed s der Läufe gibt den Seed 100000 + s (keine Abstimm-Seeds, nichts wird abgestimmt)

# --- Experiment 3: Kettenstärke ---
FAMILIEN = ("clique", "maxcut", "pm", "qubo", "pfad", "paare")
FAMILIEN_NAMEN = {"clique": "Max-Cut auf der Clique K_n", "maxcut": "Zufalls-Max-Cut G(n; 0,5)", "pm": "±1-Spinglas (Dichte 0,5)", "qubo": "Zufalls-QUBO (Dichte 0,5)",
                  "pfad": "Pfad (n Knoten, Kopplung 1)", "paare": "Getrennte Kanten (Kopplung 1)"}
FAMILIEN_MIT_SEED = ("maxcut", "pm", "qubo")
K_N_MIN, K_N_MAX, K_N_LIVE, DEFAULT_K_N = 4, 8, 7, 7   # n = 8 nur per Knopf (bis 22 Qubits, einige Sekunden)
R_MIN, R_MAX, R_SCHRITT, DEFAULT_R = 0.0, 4.0, 0.05, 2.0
SEED_MAX = 999999
DEFAULT_SEED = 0

COLOR_CHOSEN = "#2F6B65"
COLOR_LINE = "#4c78a8"

# --- Voreinstellungen: je Experiment eine Gruppe; jedes Preset setzt alle Regler seiner Gruppe ---
PRESETS_HW = {
    "K8 in C2 (Dreieckskonstruktion)": {"hw_M": 2, "hw_L": 4, "hw_n": 8, "hw_beschnitten": True},
    "K5 in C1 (passt gerade)": {"hw_M": 1, "hw_L": 4, "hw_n": 5, "hw_beschnitten": True},
    "K6 in C1 (passt nicht)": {"hw_M": 1, "hw_L": 4, "hw_n": 6, "hw_beschnitten": True},
    "K64 in C16 (größte Größe)": {"hw_M": 16, "hw_L": 4, "hw_n": 64, "hw_beschnitten": True},
}
PRESETS_HW_HILFE = {
    "K8 in C2 (Dreieckskonstruktion)": "Eine vollständig verbundene Aufgabe mit 8 Variablen in 2 mal 2 Zellen: Ketten aus 3 Qubits, beschnitten 22 Qubits.",
    "K5 in C1 (passt gerade)": "Fünf Variablen in einer einzigen Zelle (8 Qubits): es passt, aber nur mit allen acht Qubits.",
    "K6 in C1 (passt nicht)": "Sechs Variablen in einer einzigen Zelle: die Aufzählung aller Einbettungen findet keine.",
    "K64 in C16 (größte Größe)": "Die größte geprüfte Größe: 64 Variablen in 16 mal 16 Zellen (2048 Qubits).",
}
PRESETS_H = {
    "K8 auf C2": {"h_art": "clique", "h_n": 8, "h_graph": 0, "h_neustarts": 10, "h_seed": 0},
    "K10 auf C3": {"h_art": "clique", "h_n": 10, "h_graph": 0, "h_neustarts": 10, "h_seed": 0},
    "K9 auf C2 (keine Konstruktion)": {"h_art": "clique", "h_n": 9, "h_graph": 0, "h_neustarts": 10, "h_seed": 0},
    "G(10; 0,25) Graph 1": {"h_art": "g25", "h_n": 10, "h_graph": 1, "h_neustarts": 10, "h_seed": 0},
    "G(10; 0,5) Graph 2": {"h_art": "g50", "h_n": 10, "h_graph": 2, "h_neustarts": 10, "h_seed": 0},
}
PRESETS_H_HILFE = {
    "K8 auf C2": "Vollständiger Graph mit 8 Knoten im kleinsten passenden Chimera-Graphen (n = 4M): die Konstruktion füllt C2 gerade aus (22 Qubits, Gradschranke 16); ob 22 das Minimum ist, ist nicht belegt.",
    "K10 auf C3": "Vollständiger Graph mit 10 Knoten, unter der K12-Konstruktion: dort ist sie nur beschnitten.",
    "K9 auf C2 (keine Konstruktion)": "Neun Knoten in 2 mal 2 Zellen: mehr als 4M, eine Dreieckskonstruktion gibt es nicht, nur die Heuristik kann es versuchen.",
    "G(10; 0,25) Graph 1": "Dünner Zufallsgraph mit 10 Knoten (Graph Nummer 1).",
    "G(10; 0,5) Graph 2": "Zufallsgraph mit 10 Knoten und halber Kantendichte (Graph Nummer 2).",
}
# Zufallsinstanzen der Voreinstellungen: erste Instanz-Nummer (ab 0), deren r* im Fenster Familienmedian ± 0,25 liegt (Regel vorab, tools/qeb_make_tables.py, Teil kette; Auswahl: tools/_an3.py)
PRESETS_K = {
    "K4 bei r = r* (Gleichstand)": {"k_fam": "clique", "k_n": 4, "k_seed": 0, "k_r": 1.0},
    "K5 unterhalb von r*": {"k_fam": "clique", "k_n": 5, "k_seed": 0, "k_r": 1.0},
    "K6 unterhalb von r*": {"k_fam": "clique", "k_n": 6, "k_seed": 0, "k_r": 1.5},
    "K7: gebrochen und trotzdem richtig": {"k_fam": "clique", "k_n": 7, "k_seed": 0, "k_r": 2.5},
    "K8 (rechnet auf Knopfdruck)": {"k_fam": "clique", "k_n": 8, "k_seed": 0, "k_r": 1.0},
    "Zufalls-Max-Cut, n = 7 (Instanz 1)": {"k_fam": "maxcut", "k_n": 7, "k_seed": 1, "k_r": 0.5},
    "Zufalls-QUBO, n = 7 (Instanz 0)": {"k_fam": "qubo", "k_n": 7, "k_seed": 0, "k_r": 0.1},
    "±1-Spinglas, n = 7 (Instanz 2)": {"k_fam": "pm", "k_n": 7, "k_seed": 2, "k_r": 0.5},
    "Zwei getrennte Kanten (keine Kette nötig)": {"k_fam": "paare", "k_n": 4, "k_seed": 0, "k_r": 1.0},
    "Pfad mit 5 Knoten (Kette, aber r* = 0)": {"k_fam": "pfad", "k_n": 5, "k_seed": 0, "k_r": 1.0},
}
PRESETS_K_HILFE = {
    "K4 bei r = r* (Gleichstand)": "Max-Cut auf dem vollständigen Graphen mit 4 Knoten, 6 Qubits: genau an der Schwelle sind unversehrte und gebrochene Grundzustände zugleich Grundzustand.",
    "K5 unterhalb von r*": "Max-Cut auf K5, 12 Qubits: unter der Schwelle ist kein Grundzustand unversehrt.",
    "K6 unterhalb von r*": "Max-Cut auf K6, 16 Qubits: unter der Schwelle sind die Ketten gebrochen, und nicht jeder gebrochene Grundzustand dekodiert richtig.",
    "K7: gebrochen und trotzdem richtig": "Max-Cut auf K7, 19 Qubits: alle Grundzustände sind gebrochen und dekodieren doch alle zu einem logischen Optimum; bei kleinerem r nicht.",
    "K8 (rechnet auf Knopfdruck)": "Max-Cut auf K8, 22 Qubits: die Aufzählung über 2^22 Zustände braucht einige Sekunden und startet erst auf Knopfdruck.",
    "Zufalls-Max-Cut, n = 7 (Instanz 1)": "Eine Zufallsinstanz mit Dichte 0,5: r* liegt in der Nähe des Familienmedians.",
    "Zufalls-QUBO, n = 7 (Instanz 0)": "Eine Zufalls-QUBO-Instanz mit Dichte 0,5 und ganzzahligen Koeffizienten bis 100: r* liegt in der Nähe des Familienmedians der Karte unten.",
    "±1-Spinglas, n = 7 (Instanz 2)": "Ein Spinglas mit Kopplungen ±1: gebrochene Grundzustände dekodieren hier schon bei kleinem r richtig.",
    "Zwei getrennte Kanten (keine Kette nötig)": "Randfall: kein Knoten braucht eine Kette, die Kettenstärke spielt keine Rolle.",
    "Pfad mit 5 Knoten (Kette, aber r* = 0)": "Randfall: die Einbettung hat Ketten, aber jedes r über 0 hält sie (r* = 0).",
}
