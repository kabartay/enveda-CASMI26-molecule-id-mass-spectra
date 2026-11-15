import itertools

import pytest

from casmi.adapters.parquet_spectra import ParquetQuerySource, ParquetReferenceSource
from casmi.adapters.rdkit_structures import formula_and_mass
from casmi.adapters.submission_csv import read, validate
from casmi.domain.adducts import TEST_ADDUCTS, ppm_error
from casmi.domain.folds import fold_of


@pytest.mark.data
def test_test_file_queries(data_dir):
    queries = ParquetQuerySource(data_dir / "test.parquet").queries()
    assert len(queries) == 400
    assert sum(len(q.spectra) for q in queries) == 1213
    assert {s.adduct for q in queries for s in q.spectra} <= TEST_ADDUCTS.keys()
    validate(read(data_dir / "sample_submission.csv"), [q.molecule_id for q in queries])


@pytest.mark.data
def test_references_stream_with_filters(data_dir):
    source = ParquetReferenceSource(data_dir / "train.parquet", max_abs_ppm=10, batch_size=5000)
    refs = list(itertools.islice(source.references(ionization_mode="positive", exclude_folds=[0]), 200))
    assert len(refs) == 200
    assert all(r.spectrum.ionization_mode == "positive" for r in refs)
    assert all(fold_of(r.structure.ik14) != 0 for r in refs)
    assert all(abs(r.precursor_error_ppm) <= 10 for r in refs)
    assert all(r.spectrum.spectrum_id.startswith("train:") for r in refs)


@pytest.mark.data
def test_adduct_arithmetic_on_training_labels(data_dir):
    """Precursor m/z implied by structure mass and adduct matches the data within 10 ppm (median)."""
    source = ParquetReferenceSource(data_dir / "train.parquet", batch_size=5000)
    errors = []
    for ref in itertools.islice(source.references(libraries=["enveda-np-examples"]), 300):
        if ref.spectrum.adduct in TEST_ADDUCTS:
            expected = TEST_ADDUCTS[ref.spectrum.adduct].ion_mz(formula_and_mass(ref.structure.smiles)[1])
            errors.append(abs(ppm_error(ref.spectrum.precursor_mz, expected)))
    assert errors
    assert sorted(errors)[len(errors) // 2] < 10
