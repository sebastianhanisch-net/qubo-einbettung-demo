"""Kopiertests: qeb_rng und qeb_model sind Kopien von isq_rng und isq_model (ising-qubo-demo, MODULE_BEREIT_1) bis aufs Präfix.
Die eingefrorenen Werte unten stehen so auch in den Tests von ising-qubo-demo; weicht die Kopie ab, schlägt dieser Test an."""
import hashlib
from pathlib import Path

import numpy as np

import qeb_model as M
import qeb_rng as R

VORLAGE_ZEILEN = 83
VORLAGE_SHA256 = "d69b2b2fd67c1234cc0d79249676a662a2189d02803eea7d2edfb04b7a505a3f"
C5 = [(i, (i + 1) % 5, 1) for i in range(5)]


def test_rng_erste_83_zeilen_gleich_der_vorlage():
    text = Path(R.__file__).read_bytes().replace(b"\r\n", b"\n").split(b"\n")
    kopf = b"\n".join(text[:VORLAGE_ZEILEN]) + b"\n"
    assert hashlib.sha256(kopf).hexdigest() == VORLAGE_SHA256


def test_rng_referenzfolge_seed_0():
    r = R.SplitMix64(0)
    assert [r.next_u64() for _ in range(3)] == [0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4, 0x06C45D188009454F]


def test_rng_mix_seed_eingefroren():
    assert R.mix_seed() == 0
    assert R.mix_seed(701, 12, 20, 1, 0) == 10817938129738334530


def test_rng_und_modell_ohne_altes_praefix():
    for mod in (R, M):
        assert "isq_" not in Path(mod.__file__).read_text(encoding="utf-8")


def test_modell_fuenfzyklus_maxcut_von_hand():
    """Max-Cut auf C5: bestes Schnittmaß 4 (ein Kreis ungerader Länge lässt eine Kante ungeschnitten), 10 Grundzustände (2 Seiten × 5 Lagen der ungeschnittenen Kante); E_min = −4."""
    Q = M.maxcut_qubo(5, C5)
    E = M.energien_qubo(Q)
    emin, gi = M.grundzustaende(E)
    assert (emin, len(gi)) == (-4, 10)


def test_modell_ising_und_qubo_stimmen_ueberein():
    Q = M.maxcut_qubo(5, C5)
    h, J, c = M.qubo_zu_ising(Q)
    assert M.abweichungen(M.energien_qubo(Q), M.energien_ising(h, J, c)) == 0
    assert np.all(h == 0)
