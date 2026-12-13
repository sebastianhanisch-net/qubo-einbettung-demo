"""Gemeinsame Fixtures: kleine Instanzen und Zielgraphen, an denen jede Einheit von Hand geprüft wird (DEMO-PLAYBOOK §1b)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qeb_chimera import Zielgraph, chimera  # noqa: E402
from qeb_instanzen import Inst  # noqa: E402


@pytest.fixture(scope="session")
def c1():
    """Chimera C₁ (eine Zelle K4,4): 8 Qubits, 16 Koppler, jedes Qubit Grad 4 (von Hand)."""
    return chimera(1)


@pytest.fixture(scope="session")
def c2():
    return chimera(2)


@pytest.fixture
def vierzyklus():
    """Zielgraph: Kreis q0-q1-q2-q3-q0 (liegt in einer Chimera-Zelle). Handbeispiel der Kettenstärke."""
    return Zielgraph(4, [(0, 1), (1, 2), (2, 3), (0, 3)])


@pytest.fixture
def dreieck_maxcut():
    """Max-Cut des Dreiecks K3 mit Kopplung 1, kein Feld: Optimum −1 (Schnitt 2 von 3 Kanten, E = Σ s_i s_j = −1), sechs Grundzustände (alle bis auf ±(+,+,+))."""
    A = np.ones((3, 3)) - np.eye(3)
    return Inst("maxcut", 3, A, np.zeros(3), 0.0, {})
