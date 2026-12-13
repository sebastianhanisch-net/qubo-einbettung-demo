"""Permalink (Begrenzen, Einrasten), Voreinstellungen und Zufalls-Seed-Knöpfe.

Drei Experimente, drei Gruppen von Reglern (`hw_*`, `h_*`, `k_*`). Die Voreinstellungen sind je Gruppe eine Auswahlliste im Schnellstart (viele Alternativen: Auswahlliste statt
Knöpfen); jede setzt **alle** Regler ihrer Gruppe. Die Anzeige der Auswahlliste ist zustandslos: sie zeigt die Voreinstellung, deren Werte genau den Reglern entsprechen, sonst „eigene Einstellung“.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import streamlit as st

import qeb_constants as C

EIGENE = "– eigene Einstellung –"


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: object
    default: object
    lo: float | None = None
    hi: float | None = None
    options: tuple | None = None


def _bool(x):
    if isinstance(x, bool):
        return x
    s = str(x).strip().lower()
    if s in ("1", "true", "ja"):
        return True
    if s in ("0", "false", "nein"):
        return False
    raise ValueError(x)


SETTING_SPECS = {
    "hw_M": SettingSpec("m", int, C.DEFAULT_M, C.M_MIN, C.M_MAX),
    "hw_L": SettingSpec("l", int, C.DEFAULT_L, options=C.L_OPTIONEN),
    "hw_n": SettingSpec("hn", int, C.DEFAULT_HW_N, C.HW_N_MIN, C.HW_N_MAX),
    "hw_beschnitten": SettingSpec("hb", _bool, True),
    "h_art": SettingSpec("ha", str, "clique", options=C.ARTEN),
    "h_n": SettingSpec("hen", int, C.DEFAULT_HEURISTIK_N, C.HEURISTIK_N_MIN, C.HEURISTIK_N_MAX),
    "h_graph": SettingSpec("hg", int, 0, C.GRAPH_MIN, C.GRAPH_MAX),
    "h_neustarts": SettingSpec("hr", int, C.DEFAULT_NEUSTARTS, C.NEUSTARTS_MIN, C.NEUSTARTS_MAX),
    "h_seed": SettingSpec("hs", int, C.DEFAULT_SEED, 0, C.SEED_MAX),
    "k_fam": SettingSpec("kf", str, "clique", options=C.FAMILIEN),
    "k_n": SettingSpec("kn", int, C.DEFAULT_K_N, C.K_N_MIN, C.K_N_MAX),
    "k_seed": SettingSpec("ks", int, C.DEFAULT_SEED, 0, C.SEED_MAX),
    "k_r": SettingSpec("kr", float, C.DEFAULT_R, C.R_MIN, C.R_MAX),
}
GRUPPEN = {
    "hw": {"titel": "1 · Hardwaregraph und Clique", "presets": C.PRESETS_HW, "hilfe": C.PRESETS_HW_HILFE, "schluessel": ("hw_M", "hw_L", "hw_n", "hw_beschnitten")},
    "h": {"titel": "2 · Eigene Heuristik gegen Konstruktion", "presets": C.PRESETS_H, "hilfe": C.PRESETS_H_HILFE, "schluessel": ("h_art", "h_n", "h_graph", "h_neustarts", "h_seed")},
    "k": {"titel": "3 · Kettenstärke", "presets": C.PRESETS_K, "hilfe": C.PRESETS_K_HILFE, "schluessel": ("k_fam", "k_n", "k_seed", "k_r")},
}
PRESET_KEYS = {k: k for k in SETTING_SPECS}   # Schlüssel in den Preset-Wörterbüchern = Schlüssel im Session State


def sel_key(gruppe: str) -> str:
    return f"preset_{gruppe}"


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def _einrasten(spec: SettingSpec, wert):
    """Wert auf den Bereich des Reglers begrenzen; ungültige Auswahlwerte geben None (dann bleibt der Standard)."""
    if spec.options is not None:
        return wert if wert in spec.options else None
    if spec.lo is not None:
        wert = max(spec.lo, wert)
    if spec.hi is not None:
        wert = min(spec.hi, wert)
    return wert


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf die Reglergrenzen begrenzt."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                wert = _einrasten(spec, spec.caster(qp[spec.url_param]))
            except (ValueError, TypeError):
                continue
            if wert is not None:
                st.session_state[state_key] = wert
    st.session_state["permalink_loaded"] = True


def sync_query_params(werte: dict):
    """`werte`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, wert in werte.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(wert)
    except Exception:
        pass


def _gleich(a, b) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        try:
            return abs(float(a) - float(b)) < 1e-9
        except (TypeError, ValueError):
            return False
    return a == b


def aktives_preset(gruppe: str):
    """Name der Voreinstellung der Gruppe, deren Werte GENAU den aktuellen Reglern entsprechen, sonst None. Zustandslos: verglichen wird jeder Regler der Gruppe
    (fehlt er im Preset, gilt sein Standardwert)."""
    for name, preset in GRUPPEN[gruppe]["presets"].items():
        if all(_gleich(st.session_state.get(k, SETTING_SPECS[k].default), preset.get(k, SETTING_SPECS[k].default)) for k in GRUPPEN[gruppe]["schluessel"]):
            return name
    return None


def apply_preset(gruppe: str):
    """Callback der Auswahlliste: setzt jeden Regler der Gruppe (auch einen, zu dem die Voreinstellung nichts sagt, auf seinen Standardwert)."""
    name = st.session_state.get(sel_key(gruppe))
    preset = GRUPPEN[gruppe]["presets"].get(name)
    if preset is None:
        return
    for k in GRUPPEN[gruppe]["schluessel"]:
        st.session_state[k] = preset.get(k, SETTING_SPECS[k].default)


def schnellstart():
    """Schnellstart oben in der Seitenleiste: je Experiment eine Auswahlliste mit Voreinstellungen (stellt die Regler ein, sie bleiben danach frei)."""
    st.header("🎯 Schnellstart")
    st.caption("Je Experiment ein Beispiel laden; die Regler bleiben danach frei:")
    for gruppe, g in GRUPPEN.items():
        if not g["presets"]:
            continue
        aktiv = aktives_preset(gruppe)
        st.session_state[sel_key(gruppe)] = aktiv if aktiv is not None else EIGENE
        st.selectbox(g["titel"], [EIGENE, *g["presets"]], key=sel_key(gruppe), on_change=apply_preset, args=(gruppe,),
                     help="\n\n".join(f"**{n}**: {t}" for n, t in g["hilfe"].items()))


def neuer_seed(state_key: str):
    """Würfelt einen neuen Zufalls-Seed in den Regler `state_key`."""
    st.session_state[state_key] = random.randint(0, C.SEED_MAX)
