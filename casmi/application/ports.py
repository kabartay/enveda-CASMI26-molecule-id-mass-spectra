"""Ports: what the use cases need from the outside world, as structural Protocols.

Adapters in ``casmi.adapters`` implement these; use cases depend only on the Protocols, so a
test can pass a ten-line fake and an experiment can swap one search method for another.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Protocol

from casmi.domain.candidates import Candidate
from casmi.domain.spectrum import MoleculeQuery, ReferenceSpectrum


class StructureKeyer(Protocol):
    """Turns SMILES into the competition's identity key (tautomer-canonical InChIKey14)."""

    def key(self, smiles: str) -> str | None:
        """Identity key, or ``None`` when the SMILES does not parse."""
        ...


class QuerySource(Protocol):
    """Supplies the molecules to identify (the test file, or a held-out validation fold)."""

    def queries(self) -> Iterable[MoleculeQuery]:
        """Every query molecule with all its spectra."""
        ...


class ReferenceSource(Protocol):
    """Supplies labelled reference spectra (the training file)."""

    def references(
        self,
        *,
        libraries: Sequence[str] | None = None,
        ionization_mode: str | None = None,
        exclude_folds: Sequence[int] = (),
    ) -> Iterable[ReferenceSpectrum]:
        """Reference spectra, optionally restricted to libraries and mode, minus held-out folds."""
        ...


class CandidateGenerator(Protocol):
    """Proposes candidate structures for a query (library search, database retrieval, ...)."""

    def generate(self, query: MoleculeQuery) -> list[Candidate]:
        """Candidates with a first-pass score; order does not matter."""
        ...


class CandidateRanker(Protocol):
    """Re-scores candidates using all the evidence for a query."""

    def rank(self, query: MoleculeQuery, candidates: list[Candidate]) -> list[Candidate]:
        """The same candidates with new scores; order does not matter."""
        ...


class StructureScorer(Protocol):
    """Scores structures against a query's spectra without a candidate list (used to choose candidates)."""

    def scores(self, query: MoleculeQuery, smiles: Sequence[str]) -> list[float]:
        """One score per SMILES, higher is better; ``-inf`` for a structure that cannot be scored."""
        ...


class SubmissionSink(Protocol):
    """Writes predictions in the competition format."""

    def write(self, predictions: Mapping[str, Sequence[str]]) -> None:
        """Persist ``molecule_id`` to ranked SMILES."""
        ...
