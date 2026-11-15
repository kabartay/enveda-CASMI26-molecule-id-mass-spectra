"""CSV submission adapter, with the checks Kaggle applies before scoring (Evaluation page)."""

from __future__ import annotations

import csv
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from casmi.domain.candidates import MAX_RANK


class SubmissionError(ValueError):
    """The submission would be rejected by Kaggle."""


def validate(predictions: Mapping[str, Sequence[str]], expected_ids: Iterable[str] | None = None) -> None:
    """Raise ``SubmissionError`` if Kaggle would reject these predictions.

    Rejected when empty, a list is empty or longer than 25, a guess is blank or contains ``;``,
    or (given ``expected_ids``) a molecule is missing or unknown.
    """
    if not predictions:
        raise SubmissionError("submission is empty")
    for m, guesses in predictions.items():
        if not guesses:
            raise SubmissionError(f"no guesses for {m}")
        if len(guesses) > MAX_RANK:
            raise SubmissionError(f"{len(guesses)} guesses for {m}, at most {MAX_RANK}")
        for g in guesses:
            if not g.strip() or ";" in g:
                raise SubmissionError(f"invalid guess for {m}: {g!r}")
    if expected_ids is not None:
        expected = set(expected_ids)
        missing, unknown = expected - predictions.keys(), predictions.keys() - expected
        if missing:
            raise SubmissionError(f"{len(missing)} molecules missing, e.g. {sorted(missing)[:3]}")
        if unknown:
            raise SubmissionError(f"{len(unknown)} unknown molecules, e.g. {sorted(unknown)[:3]}")


def read(path: str | Path) -> dict[str, list[str]]:
    """Read a submission CSV; raises ``SubmissionError`` on a missing column or repeated id."""
    out: dict[str, list[str]] = {}
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        if not {"molecule_id", "smiles"} <= set(reader.fieldnames or ()):
            raise SubmissionError("columns molecule_id and smiles are required")
        for row in reader:
            m = row["molecule_id"]
            if m in out:
                raise SubmissionError(f"{m} appears more than once")
            out[m] = [g.strip() for g in (row["smiles"] or "").split(";") if g.strip()]
    return out


class CsvSubmission:
    """``SubmissionSink`` writing ``molecule_id,smiles`` with guesses joined by ``;``."""

    def __init__(self, path: str | Path, expected_ids: Iterable[str] | None = None) -> None:
        self.path = Path(path)
        self.expected_ids = list(expected_ids) if expected_ids is not None else None

    def write(self, predictions: Mapping[str, Sequence[str]]) -> None:
        """Validate, then write the file (parent directories are created)."""
        validate(predictions, self.expected_ids)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["molecule_id", "smiles"])
            for m, guesses in predictions.items():
                writer.writerow([m, ";".join(guesses)])
