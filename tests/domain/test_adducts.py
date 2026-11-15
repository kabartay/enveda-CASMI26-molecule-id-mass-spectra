import pytest

from casmi.domain.adducts import TEST_ADDUCTS, get_adduct, ppm_error

CAFFEINE = 194.080376  # C8H10N4O2
GLUCOSE = 180.063388  # C6H12O6


@pytest.mark.parametrize(
    ("adduct", "mass", "mz"),
    [
        ("[M+H]+", CAFFEINE, 195.087652),
        ("[M+Na]+", CAFFEINE, 217.069597),
        ("[M-H]-", GLUCOSE, 179.056112),
        ("[M+CH2O2-H]-", GLUCOSE, 225.061592),
        ("[M+Cl]-", GLUCOSE, 215.032790),
    ],
)
def test_ion_mz(adduct, mass, mz):
    assert abs(ppm_error(get_adduct(adduct).ion_mz(mass), mz)) < 0.5


def test_round_trip_all_test_adducts():
    assert len(TEST_ADDUCTS) == 10
    for a in TEST_ADDUCTS.values():
        assert a.neutral_mass(a.ion_mz(CAFFEINE)) == pytest.approx(CAFFEINE, abs=1e-9)
