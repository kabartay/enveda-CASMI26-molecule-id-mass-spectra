import itertools

import polars as pl
import pytest

from casmi.adapters.parquet_spectra import ParquetReferenceSource
from casmi.adapters.rdkit_structures import ik14
from casmi.adapters.structure_cache import StructureCache, build, describe_all
from casmi.domain.folds import fold_of

CACHE = "data/cache/structure_keys.parquet"


def test_describe_all_in_order_and_unparsable():
    rows = describe_all(["CCO", "garbage", "OCC1OC(O)C(O)C(O)C1O"])
    assert [r[0] for r in rows] == ["CCO", "garbage", "OCC1OC(O)C(O)C(O)C1O"]
    assert rows[1][1:] == (None, None, None)
    assert rows[2][1:3] == ("WQZGKKKJIJFFOK", "C6H12O6")


def test_build_and_lookup_on_tiny_train(tmp_path):
    train = tmp_path / "train.parquet"
    pl.DataFrame(
        {
            "normalized_smiles": ["CCO", "CCO", "Oc1ccccc1"],
            "inchikey14": ["LFQSCWFLJHTTHZ", "LFQSCWFLJHTTHZ", "ISWSIDIOOBJBQZ"],
        }
    ).write_parquet(train)
    table = build(train, tmp_path / "keys.parquet", workers=1)
    assert table.height == 2
    cache = StructureCache.load(tmp_path / "keys.parquet")
    assert len(cache) == 2
    assert cache.get("CCO").key == ik14("CCO")
    assert cache.get("CCO").monoisotopic_mass == pytest.approx(46.041865, abs=1e-5)
    assert cache.get("absent") is None


@pytest.mark.data
def test_reference_structures_use_metric_key(data_dir):
    from pathlib import Path

    if not Path(CACHE).exists():
        pytest.skip("run `python -m casmi build-key-cache` first")
    source = ParquetReferenceSource(data_dir / "train.parquet", batch_size=5000, structures=StructureCache.load(CACHE))
    refs = list(itertools.islice(source.references(exclude_folds=[0]), 300))
    assert all(r.structure.ik14 == ik14(r.structure.smiles) for r in refs)
    assert all(fold_of(r.structure.ik14) != 0 for r in refs)
    assert all(r.structure.monoisotopic_mass for r in refs)
