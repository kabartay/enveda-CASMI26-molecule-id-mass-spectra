import pytest

from casmi.adapters.submission_csv import CsvSubmission, SubmissionError, read, validate


def test_round_trip(tmp_path):
    preds = {"m1": ["CCO", "CC"], "m2": ["C"]}
    path = tmp_path / "s.csv"
    CsvSubmission(path, ["m1", "m2"]).write(preds)
    assert read(path) == preds


@pytest.mark.parametrize("preds", [{}, {"m1": []}, {"m1": ["C"] * 26}, {"m1": ["C;C"]}, {"m1": [" "]}])
def test_rejected(preds):
    with pytest.raises(SubmissionError):
        validate(preds)


def test_missing_and_unknown_ids():
    with pytest.raises(SubmissionError, match="missing"):
        validate({"m1": ["C"]}, ["m1", "m2"])
    with pytest.raises(SubmissionError, match="unknown"):
        validate({"m1": ["C"], "x": ["C"]}, ["m1"])


def test_duplicate_id_rejected(tmp_path):
    path = tmp_path / "s.csv"
    path.write_text("molecule_id,smiles\nm1,C\nm1,CC\n")
    with pytest.raises(SubmissionError):
        read(path)
