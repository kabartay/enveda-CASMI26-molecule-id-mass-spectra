"""In-batch molecular network: links and rerank."""

from __future__ import annotations

import numpy as np

from casmi.adapters.network import links, rerank
from casmi.domain.candidates import Candidate
from casmi.domain.spectrum import MoleculeQuery, Spectrum

PEAKS = [91.05, 105.07, 119.08, 133.10, 147.11, 161.13, 175.14]


def _query(mid: str, precursor: float, peaks: list[float], mode: str = "positive") -> MoleculeQuery:
    s = Spectrum(f"{mid}-s", np.array(peaks), np.linspace(1.0, 0.4, len(peaks)), precursor, "[M+H]+", mode)
    return MoleculeQuery(mid, (s,))


def test_shifted_analogue_is_linked_and_unrelated_is_not() -> None:
    a = _query("A", 300.0, PEAKS)
    b = _query("B", 314.0, [p + 14.0 for p in PEAKS])  # every fragment keeps the +14 Da modification
    c = _query("C", 300.0, [50.0 + 7 * i for i in range(7)])
    d = _query("D", 300.0, PEAKS, mode="negative")
    net = links([a, b, c, d])
    assert net["A"]["B"] > 0.99 and net["B"]["A"] == net["A"]["B"]
    assert "C" not in net and "D" not in net.get("A", {})


def test_rerank_lifts_candidate_related_to_neighbour_top() -> None:
    ranked = {
        "A": [Candidate("CCCCCCCC", "X", 1.0, "pool"), Candidate("Oc1ccccc1CCO", "Y", 0.9, "pool")],
        "B": [Candidate("Oc1ccccc1CCCO", "Z", 1.0, "pool")],
    }
    out = rerank(ranked, {"A": {"B": 1.0}, "B": {"A": 1.0}}, lam=2.0)
    assert [c.key for c in out["A"]] == ["Y", "X"]
    alone = rerank(ranked, {}, lam=2.0)
    assert [c.key for c in alone["A"]] == ["X", "Y"]
