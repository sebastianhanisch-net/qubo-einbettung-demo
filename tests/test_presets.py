"""Voreinstellungen: Vollständigkeit, gültige Werte, zustandslose Erkennung des aktiven Presets, Permalink-Begrenzung."""
from types import SimpleNamespace

import pytest

import qeb_constants as C
import qeb_presets as P


def _anderer_wert(spec, aktuell):
    if isinstance(aktuell, bool):
        return not aktuell
    if spec.options is not None:
        return next(o for o in spec.options if o != aktuell)
    return spec.hi if aktuell != spec.hi else spec.lo


@pytest.mark.parametrize("gruppe", list(P.GRUPPEN))
def test_jede_voreinstellung_hat_hilfe_und_setzt_alle_regler_ihrer_gruppe(gruppe):
    g = P.GRUPPEN[gruppe]
    assert g["presets"], gruppe
    assert set(g["presets"]) == set(g["hilfe"])
    for name, preset in g["presets"].items():
        assert set(preset) == set(g["schluessel"]), name
        assert g["hilfe"][name]


def test_voreinstellungswerte_liegen_in_den_reglergrenzen():
    for gruppe, g in P.GRUPPEN.items():
        for name, preset in g["presets"].items():
            for key, wert in preset.items():
                spec = P.SETTING_SPECS[key]
                if spec.options is not None:
                    assert wert in spec.options, (name, key)
                elif spec.lo is not None:
                    assert spec.lo <= wert <= spec.hi, (name, key, wert)


def test_gruppen_ueberdecken_alle_regler_genau_einmal():
    alle = [k for g in P.GRUPPEN.values() for k in g["schluessel"]]
    assert sorted(alle) == sorted(P.SETTING_SPECS) and len(alle) == len(set(alle))


def test_standardwerte_in_den_grenzen():
    for key, spec in P.SETTING_SPECS.items():
        if spec.options is not None:
            assert spec.default in spec.options
        elif spec.lo is not None:
            assert spec.lo <= spec.default <= spec.hi, key


def test_live_grenze_der_heuristik_ist_die_gemessene():
    from qeb_evaluation import lade_eingefroren

    assert lade_eingefroren()["heuristik_seeds"]["live_n"] == C.HEURISTIK_N_MAX == 10


def test_aktives_preset_ist_zustandslos(monkeypatch):
    zustand = {k: s.default for k, s in P.SETTING_SPECS.items()}
    monkeypatch.setattr(P, "st", SimpleNamespace(session_state=zustand))
    for gruppe, g in P.GRUPPEN.items():
        name, preset = next(iter(g["presets"].items()))
        zustand.update({k: preset.get(k, P.SETTING_SPECS[k].default) for k in g["schluessel"]})
        assert P.aktives_preset(gruppe) == name
        for schluessel in g["schluessel"]:  # jede Änderung irgendeines Reglers der Gruppe hebt die Markierung auf
            spec = P.SETTING_SPECS[schluessel]
            vorher = zustand[schluessel]
            zustand[schluessel] = _anderer_wert(spec, vorher)
            assert P.aktives_preset(gruppe) != name, schluessel
            zustand[schluessel] = vorher
        assert P.aktives_preset(gruppe) == name


def test_apply_preset_setzt_jeden_regler_der_gruppe(monkeypatch):
    zustand = {k: s.default for k, s in P.SETTING_SPECS.items()}
    zustand["h_seed"] = 12345  # ein Regler, den das Preset nicht ausdrücklich nennt, wird auf den Standardwert zurückgesetzt, falls es ihn nicht setzt
    monkeypatch.setattr(P, "st", SimpleNamespace(session_state=zustand))
    for gruppe, g in P.GRUPPEN.items():
        name = list(g["presets"])[-1]
        zustand[P.sel_key(gruppe)] = name
        P.apply_preset(gruppe)
        for k in g["schluessel"]:
            assert zustand[k] == g["presets"][name].get(k, P.SETTING_SPECS[k].default)
        assert P.aktives_preset(gruppe) == name


def test_einrasten_begrenzt_und_lehnt_ungueltige_auswahl_ab():
    spec = P.SETTING_SPECS["hw_M"]
    assert P._einrasten(spec, 99) == C.M_MAX and P._einrasten(spec, -5) == C.M_MIN
    assert P._einrasten(P.SETTING_SPECS["hw_L"], 7) is None and P._einrasten(P.SETTING_SPECS["hw_L"], 3) == 3
    assert P._einrasten(P.SETTING_SPECS["h_art"], "xyz") is None
