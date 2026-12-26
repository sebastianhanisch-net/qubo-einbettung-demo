# Die Sprache der Hardware: Minor Embedding und Kettenstärke – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-qubo-einbettung-demo.streamlit.app/)**

Stück 4 der Linie **Ising und QUBO** (Geschwister: Matrix, Strafgewicht, Annealing exakt, Übersetzungskosten) für die Website „Sebastian Hanisch – Operations Research und Machine Learning“. Repository: `github.com/sebastianhanisch-net/qubo-einbettung-demo`. Vehikel: ein Quanten-Annealer rechnet nicht auf der Matrix einer Aufgabe, sondern auf einem **festen Hardwaregraphen** mit wenigen Nachbarn je Qubit. Die Demo baut diesen Graphen (Chimera) aus der Definition, bettet Aufgaben mit **Ketten** ein (Minor Embedding) und rechnet an kleinen Beispielen exakt nach, wie stark die Ketten gehalten werden müssen (**Kettenstärke**, chain strength).

## Kernfrage

Wie viele Qubits kostet die Hardware-Sprache, reicht eine eigene Heuristik dafür, und ab welcher Kettenstärke halten die Ketten im besten Zustand? Drei Experimente, eine Quellenlage:

1. **Hardwaregraph und Clique:** Zählung des Chimera-Graphen aus der Definition (zweite Fassung als Gegenprobe), die Dreieckskonstruktion für vollständige Aufgaben K_n, die Gradschranke als Untergrenze, die vollständige Aufzählung in einer einzigen Zelle.
2. **Falle „Eine eigene Heuristik reicht“:** eine eigene Wegesuch-Heuristik gegen die beschnittene Dreieckskonstruktion, mit Zufalls-Seed, Neustarts und der Streuung über 30 Zufalls-Seeds.
3. **Kettenstärke:** die Schwelle r\* exakt (Aufzählung aller Zustände, höchstens 22 Qubits), der Mehrheitsentscheid beim Dekodieren, eine eingefrorene Karte über 599 Instanzen.
4. **Quellenlage:** Behauptung gegen klassisches Gegenstück, nichts gemessen.

## Befunde und Korrekturen gegenüber dem Plan

Die Messungen wurden mit eigenen Modulen und frischen Mess-Seeds (ab 100000) neu gerechnet. Abweichungen von den Zahlen des Plans (Vormessung V4 mit anderen Seeds). Die Plan-Zahlen in diesem Abschnitt sind in keinem Test enthalten (Vormessung, nicht Messung dieser README); die neu gemessenen Zahlen stehen mit Test in der Tabelle unten:

* **Ocean-Voreinstellung (nach dem Quelltext von `dwave-system`):** im Plan „in 598 von 598 Instanzen bei oder über r\*, kleinster Quotient 1,02“. Neu gemessen: **597 von 599**, kleinster Quotient **0,88** (±1-Spinglas, n = 8). Die Aussage „die Voreinstellung ist immer genug“ steht nirgends; sie gilt für n ≤ 8 und bricht in dieser Messung zweimal.
* **Kippt vor r\*:** Plan 189 von 598 (31,6 %); neu **191 von 599 (31,9 %)**; Familien QUBO 122 von 239, ±1-Spinglas 46 von 240, Max-Cut 23 von 120 (Plan: 102, 60, 27). Das Muster („die typische Instanz hat keinen Spielraum“, 408 von 599 ohne Abstand) bleibt; die Familien liegen aber weiter auseinander als in den Plan-Zahlen (größter ÷ kleinster Anteil 2,66, im Plan etwa 1,9).
* **r = 1 genügt nicht:** neu bei Max-Cut in 24 von 120, QUBO 208 von 239, ±1-Spinglas 53 von 240 sind alle Grundzustände bei r = 1 unversehrt (Plan: 25 von 119 und 213 von 239).
* **K10 auf C3:** Zufalls-Seed 0 wie im Plan 35 gegen 38 Qubits (längste Kette 5 gegen 4); über 30 Zufalls-Seeds neu **28 von 30 kleiner, 1 gleich, 1 größer** (Plan: 28 von 30).
* **Zufallsgraphen** (G(n; 0,25), G(n; 0,5), n = 8, 12, 16, 20, je vier Graphen, nur Zufalls-Seed 0): neu **28 kleiner, 1 gleich, 3 größer** von 32; die drei „größer“ liegen alle bei G(n; 0,5) mit n = 16 oder 20 (+2, +5 und +1 Qubits gegen die Konstruktion).
* **Dünne Erweiterung** n = 9 bis 12: neu **40 von 80** Instanzen passen mit höchstens 22 Qubits (Plan 29 von 80); eine Auswahl, kein Anteil der Instanzen.
* **Voreinstellungen der Kettenstärke:** die Zufallsinstanzen sind neu gewählt (erste Nummer im Fenster Familienmedian ± 0,25); die Cliquen K4 bis K8 sind mit dem Plan gleich.
* **Messzeiten:** nur als Rechnerband; die Live-Grenze der Falle ist **n ≤ 10** (Regel vorab: größtes Maximum je Aufruf höchstens 5 s auf dem Messrechner; n = 12 liegt darüber).
* **Zufalls-Seeds und Instanzen:** `qeb_rng.py` und `qeb_model.py` sind Kopien von `isq_rng.py` und `isq_model.py` (Stück 1). Die Instanzerzeuger der Kettenstärke-Messung (Max-Cut, QUBO, ±1-Spinglas) sind eigene Fassungen mit dem Seed-Schema der Vormessung V4 (`seed_of`), damit die Karte mit V4 vergleichbar bleibt; `qeb_model` dient den Tests als unabhängiger Rechenweg.

## Modell

Chimera-Graph C_M mit Zellen aus L waagerechten und L senkrechten Qubits (Hersteller: L = 4): 2LM² Qubits, L²M² + 2LM(M − 1) Koppler. Für C16 sind das **2048 Qubits und 6016 Koppler** (Herstellerangabe, King u. a. 2017; die Demo zählt dieselben Zahlen aus der Definition nach). Ein Minor Embedding ordnet jedem logischen Knoten eine zusammenhängende Qubit-Menge (Kette) zu; gezählt wird die Summe der Kettenlängen (Einheit: Qubits).

Kettenstärke: mit der Aufgabenenergie X(s) und P(s) = Σ s_a·s_b über die Kettenkoppler ist E(s) = X(s) − J_c·P(s), J_c = r · max|J|. Dann ist **r\* = max_{p<e} (x₁(e) − x₁(p)) / (e − p) / max|J|** (x₁(p): kleinstes X mit P = p; e: Zahl der Kettenkoppler, mindestens 1) die exakte Schwelle: darüber sind alle Grundzustände unversehrt, bei r\* gibt es unversehrte und gebrochene zugleich, darunter keinen unversehrten (für r\* > 0). Ist das Maximum null oder negativ, setzt die Demo r\* = 0 (51 von 599 Karteninstanzen); dann gibt es kein „darunter“, und „bei r\* unversehrte und gebrochene zugleich“ gilt nicht immer. Der Satz ist durch Aufzählung geprüft: Handbeispiele, kleine Instanzen mit exakten Brüchen, 200 erzeugte Zufallsinstanzen (mindestens 100 davon mit r\* > 0,011, geprüft bei r\* ± 0,01) und alle Karteninstanzen mit Kettenkante bei r\* ± 0,02 (beim Erzeugen der Messdatei, unterhalb nur für r\* > 0,02). Einzelheiten im 📐-Expander der App.

## Methodik

* **Hardware:** Erzeuger und Prädikat über alle Qubit-Paare (M ≤ 8) rechnen den Graphen zweimal; zwei Prüfer (Nachbarlisten gegen Kantenmenge) bestätigen jede Einbettung.
* **Konstruktion:** Dreieckskonstruktion K_{L·M} in C_M mit Kettenlänge M + 1, optional beschnitten; für n < L·M die ersten n Ketten, **kein** Spezialverfahren.
* **Heuristik:** eigene kürzeste-Wege-Heuristik (120 Runden, Strafen für belegte Qubits), Neustarts mit Zufalls-Seed; **nicht minorminer, nicht abgestimmt**. Sie lehnt sich an die Idee von Cai, Macready und Roy (arXiv:1406.2741) an, gewichtet ein Qubit aber mit (1 + Verlaufsstrafe) · 3^Belegung statt mit D^Belegung (D = Durchmesser des Hardwaregraphen) und hängt alle Pfad-Qubits an die neue Kette. Gradschranke: Qubits ≥ Σ_v max(1, ⌈(d_v − 2)/(Δ − 2)⌉).
* **Kettenstärke:** Aufzählung über 2^Qubits (höchstens 22) in Klassen nach P, Mehrheitsentscheid mit Gleichstand → +1; Ocean-Voreinstellung 1,414 · RMS · √(mittlerer Grad) (nach dem Quelltext von `dwave-system`, `uniform_torque_compensation`; hier auf die Ising-Fassung der Aufgabe angewandt und durch max|J| geteilt).
* **Mess-Seeds** ab 100000; es gibt keine Abstimm-Seeds (nichts wird abgestimmt). Die Messdatei `qeb_eingefroren.json` entsteht mit `tools/qeb_make_tables.py` (Teile kette, seeds, zufall, cliquen; `--check` rechnet neu und vergleicht, Zeiten und die daraus folgende Live-Grenze `live_n` ausgenommen); Protokolle in `tools/messprotokoll/`.

## Befunde (gemessen, keine Behauptungen)

Zähleinheiten: Qubits (Summe der Kettenlängen); Instanzen (mit mindestens einer Kettenkante); Zufalls-Seeds (30 Aufrufe der Heuristik, Zufalls-Seed 0 bis 29). Die Zahlen jeder Zeile der Tabelle werden im Test der letzten Spalte (`tests/test_claims.py`) aus der Messdatei oder den Modulen neu bestimmt; was eine Zeile nicht nennt, ist nicht getestet. Die Plan-Vergleiche im Abschnitt davor sind Messung der Vormessung, nicht im Test.

| Frage | Befund | Test |
|---|---|---|
| Wie viele Qubits braucht K8 in C2, und wie weit liegt das von der Untergrenze? | 22 Qubits (beschnitten) gegen **Schranke 16**: Verhältnis 22 ÷ 16 = 1,38 (Zähler: Qubits der Konstruktion). | `test_dreieckskonstruktion_verhaeltnis_faellt_von_1_5_auf_1_06` |
| Wird die Konstruktion mit der Größe enger an der Schranke? | Ja: das Verhältnis fällt von 1,50 (M = 1) auf 1,06 (M = 16, K64 mit 1086 gegen 1024 Qubits); gültig für alle M = 1 bis 16, L = 4. | dito |
| Was passiert in einer einzigen Zelle (C1)? | K4 braucht 6 Qubits (Schranke 4; 1656 Aufteilungen insgesamt, die kleinsten mit 6 Qubits, 288 davon), K5 passt nur mit allen 8 (96 Aufteilungen, alle mit 8 Qubits), für K6 gibt es keine Einbettung (vollständige Aufzählung). | `test_c1_k4_k5_k6_zahlen` |
| K8 auf C2: schlägt die eigene Heuristik die Konstruktion? | Nein, gleich: 22 gegen 22 Qubits, in 30 von 30 Zufalls-Seeds gleich (ob 22 das Minimum ist, ist nicht belegt). | `test_k8_auf_c2_gleich_in_30_von_30` |
| K10 auf C3? | Zufalls-Seed 0: 35 gegen 38 Qubits (längste Kette 5 gegen 4); über 30 Zufalls-Seeds 28 von 30 kleiner, 1 gleich, 1 größer. | `test_k10_auf_c3_kleiner_28_gleich_1_groesser_1` |
| K9 auf C2 (keine Konstruktion, n > 4M)? | Die Heuristik findet in allen 30 Zufalls-Seeds eine Einbettung, mit 26 bis 28 Qubits (Median 26; Schranke 18); im Zufalls-Seed 0 sind es 26 Qubits, und 5 von 10 Neustarts gelingen. | `test_k9_auf_c2_hat_keine_konstruktion_und_die_heuristik_findet_26` |
| Zufallsgraphen (Dichte 0,25 und 0,5)? | Bei den neun Zufallsgraphen der Voreinstellungen (n = 8 und 10): kleiner in 30 von 30 Zufalls-Seeds; über 32 Zufallsgraphen (n = 8, 12, 16, 20, je vier Graphen je Dichte, nur Zufalls-Seed 0) 28 kleiner, 1 gleich, 3 größer (alle drei bei G(n; 0,5), n = 16 oder 20: +2, +5 und +1 Qubits, je nur 3 gültige von 10 Neustarts), nur gegen die beschnittene K_{4M}-Konstruktion. | `test_zufallsgraphen_32_graphen_28_kleiner_1_gleich_3_groesser` |
| Cliquen mit n = 4M? | K8 gleich; K12, K16 verlieren: 47 bis 54 gegen 46 Qubits (K12), 90 bis 114 gegen 78 (K16), je fünf Zufalls-Seeds; K20 (10 Neustarts): ein gültiger Lauf mit 154 gegen 118 Qubits, ohne gültigen Lauf in 2 von 3. | `test_cliquen_n_gleich_4m_ab_k12_verliert_die_heuristik` |
| Wie groß darf die Falle live sein? | n ≤ 10 (Regel vorab: größtes Maximum je Aufruf höchstens 5 s auf dem Messrechner); n = 12 nur eingefroren. | `test_zeitgrenze_live_n_ist_10` |
| Ab welcher Kettenstärke halten die Ketten (Max-Cut auf Cliquen)? | r\* = 1, 4/3, 2, 3, 3 für K4 bis K8 (6, 12, 16, 19, 22 Qubits); über 1 ab K5. | `test_cliquen_k4_bis_k8_schwellen` |
| Kippt der Mehrheitsentscheid vor r\*? | **K7: 2,01 gegen 3,00**: alle Grundzustände gebrochen und doch alle richtig dekodiert (nicht monoton in r). Über die Karte: bei **191 von 599** Instanzen (31,9 %) dekodiert er schon unter r\* jeden Grundzustand zu einem logischen Optimum, bei den übrigen 408 liegt die Dekodierschwelle (kleinstes Gitter-r, Raster 0,01) höchstens 0,011 von r\* entfernt, bei keiner Instanz mehr als 0,011 darüber. | `test_karte_599_instanzen` |
| Genügt r = 1? | Nein: bei **109 von 599** Instanzen liegt r\* über 1 und bei 205 genau bei 1 (Gleichstand: nicht alle Grundzustände unversehrt); bei r = 1 sind alle Grundzustände unversehrt bei 24 von 120 (Max-Cut), 208 von 239 (QUBO), 53 von 240 (±1-Spinglas), zusammen **285 von 599**; bei r = 1,5 sind es 518 von 599, bei r = 4 alle 599. | `test_karte_je_familie_und_r_gleich_1` |
| Pro Familie, wie oft kippt es vor r\*? | QUBO 122 von 239 (51 %), ±1-Spinglas 46 von 240 (19 %), Max-Cut 23 von 120 (19 %): Faktor 2,66 zwischen QUBO und den beiden anderen (51,0 ÷ 19,2); bei den QUBO-Instanzen (ganzzahlige Koeffizienten bis 100, mit Feldern) kippt der Mehrheitsentscheid also etwa 2,7-mal so oft. Die Ursache ist nicht untersucht. | dito |
| Reicht die Ocean-Voreinstellung? | In **597 von 599** Instanzen bei oder über r\*; der kleinste Quotient Voreinstellung ÷ r\* ist **0,88** (nur n ≤ 8). | `test_karte_599_instanzen` |
| Dünne Erweiterung n = 9 bis 12? | Auswahl: **40 von 80** Instanzen passen mit höchstens 22 Qubits; r\* Median 0,34, größter Wert 2,0, bei r = 1,5 sind 38 von 40 alle unversehrt, Ketten 2 bis 4 Qubits. | `test_duenne_erweiterung_n_9_bis_12_ist_eine_auswahl` |
| Preis großer r? | Spreizung (größter ÷ kleinster Koeffizientenbetrag) bei r = 8 höchstens 2 mal die bei r = 4 (kleinster Wert 1,68). | `test_spreizung_verhaeltnis_hoechstens_2` |

## Ehrliche Grenzen

* **Die Heuristik ist eigener Code**, nicht minorminer und nicht abgestimmt; ein „die Heuristik ist besser“ steht nur mit Graphart, Größe und Gegner. Bei dünnen Graphen ist der Gegner die auf n Knoten beschnittene Cliquen-Konstruktion, kein eigenes Verfahren.
* **Weniger Qubits heißt nicht besser:** die Heuristik hat oft längere längste Ketten (K16: 9 bis 12 gegen 5; bei den 32 Zufallsgraphen in 16 Fällen länger, in 9 gleich, in 7 kürzer); ob solche Ketten eher brechen, ist **nicht gemessen**. Kürzere Gesamtlängen findet sie nur bei Zufallsgraphen (28 von 32) und K10 (28 von 30), bei den Cliquen K12 und K16 sind sie in allen fünf Zufalls-Seeds länger.
* **Die Messung der Kettenstärke gilt für n ≤ 8**, die beschnittene Dreieckseinbettung und Ketten bis 3 Qubits (dünne Erweiterung bis 4); größere Aufgaben lassen sich nicht über 2^Qubits aufzählen.
* **„Gebrochene Kette = falsches Ergebnis“ stimmt nicht:** der Mehrheitsentscheid belegt „das Dekodierte ist optimal“, nicht „die Kette hält“.
* **Hardwarezahlen** sind Herstellerangaben mit Datum (King u. a. 2017 für C16); Pegasus und Zephyr rechnet die Demo nicht. Kein Quantenvorteil wird behauptet oder bestritten; die Quellenlage nennt je Aussage Bedingung und Einwand, gelesen in den arXiv-Fassungen.
* **Rauschen, Defekte, Temperatur** kommen nicht vor; die Demo rechnet Grundzustände des physischen Ising-Modells, nicht die Ausgabe einer Maschine.
* **Zeiten** hängen vom Rechner ab; geprüft sind nur Bänder.
* **Urheberschaft:** Idee, Modell, Code und Erklärtexte sind KI-gestützt entstanden; die Prüfung ist automatisiert (unabhängige Referenzen, Orakeltests) und durch Stichproben ergänzt.

## Tests

208 Tests (`pytest tests -q`), Laufzeit etwa 70 bis 85 Sekunden (Messrechner, unter Last).

* **Handwerte und Zählung:** C1, C2, C3, C16 von Hand und aus den Formeln für M = 1 bis 16 und L = 2, 3, 4; Erzeuger gegen Prädikat über alle Paare (M ≤ 8); K8 in C2 (22 gegen 16), K64 in C16, K3 auf einem 4-Kreis (r\* = 1, mit Feld 3/4).
* **Orakel** (`tests/test_oracle_qubo_einbettung.py`): r\* und die Zahl der Grundzustände, Unversehrten und richtig Dekodierten gegen eine unabhängige Aufzählung mit exakten Brüchen; Minor-Prüfung der Einbettungen mit networkx.
* **Einheiten:** zwei Prüfer gegeneinander (auch auf absichtlich falschen Einbettungen und 300 Zufallsaufteilungen); Aufzählung in C1 gegen rohe Zuordnung aller Qubits.
* **Satz über r\*:** oberhalb alle unversehrt, darunter keiner (200 erzeugte Zufallsinstanzen, davon mindestens 100 mit r\* > 0,011 geprüft bei r\* ± 0,01; je Familie 24 Instanzen auch bei r\* selbst); Intakt-Identität; Spreizung; Randfälle (M = 1, n = 1 und 2, Graph ohne Kanten, n > 4M, Gleichstand bei r = r\*, mehr als 22 Qubits).
* **Verdikte:** jede Klasse jedes Verdikts, jede Voreinstellung, Satzverletzungen als Fehler.
* **Oberfläche:** AppTest (Standard, jede Voreinstellung, jeder Knopf, jeder Regler an den Grenzen, Permalink-Begrenzung), Layout, Footer, Laufzeit-Importe.
* **Claims:** die Zahlen der Befunde-Tabelle aus der Messdatei oder den Modulen (`tests/test_claims.py`; Plan-Vergleiche nicht); Kopiertests für `qeb_rng` und `qeb_model` mit eingefrorenen Werten.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-App: vier Reiter, Seitenleiste mit Schnellstart je Experiment |
| `qeb_chimera.py` | Chimera-Graph aus der Definition, Prädikatfassung, Zählformeln, zweiter Prüfer |
| `qeb_clique.py` | Dreieckskonstruktion, Beschneiden, erster Prüfer, Gradschranke |
| `qeb_aufzaehlung.py` | alle Cliquen-Einbettungen in einer Zelle |
| `qeb_heuristik.py` | eigene Wegesuch-Heuristik, Aufgaben der Falle, Klassen |
| `qeb_kette.py` | physisches Modell, Klassenaufzählung, r\*, Dekodieren |
| `qeb_instanzen.py` | Instanzen (Max-Cut, QUBO, ±1-Spinglas), Seed-Schema |
| `qeb_rng.py`, `qeb_model.py` | Kopien von `isq_rng.py`, `isq_model.py` (Stück 1) |
| `qeb_evaluation.py` | Kennzahlen, Verdikte, Karte aus der Messdatei |
| `qeb_presets.py`, `qeb_constants.py` | Permalink, Voreinstellungen (drei Auswahllisten), Regler-Grenzen |
| `qeb_visualization.py`, `qeb_layout.py` | Plotly-Abbildungen (Achsen gesperrt), fester Kopf |
| `qeb_eingefroren.json` | Messdatei (Mess-Seeds ab 100000) |
| `tools/qeb_make_tables.py`, `tools/messprotokoll/` | Erzeuger der Messdatei (`--check`) und Protokolle |
| `modul_frisch.py` | lädt nach einem Update veraltete Hilfsmodule neu |
| `tests/` | Tests wie oben beschrieben |

## Bewusst nicht umgesetzt

* Pegasus, Zephyr und andere Hardwaregraphen, Defekte und echte Annealer-Läufe (nur Herstellerangaben mit Datum).
* minorminer und andere Einbettungsverfahren als Gegner; die Heuristik ist eigener Code.
* Kettenbrüche in der Dynamik (Temperatur, Rauschen) und Kettenstärke für n > 8.
* Eine Aussage zu Quantenvorteil in irgendeine Richtung.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly, pandas und NumPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
