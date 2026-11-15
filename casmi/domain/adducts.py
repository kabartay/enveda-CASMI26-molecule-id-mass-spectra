"""Adduct arithmetic: from a measured precursor m/z to the neutral monoisotopic mass and back.

Ion m/z = (multiplier * M + shift) / |charge|, where ``shift`` is the net mass added (or removed)
by the adduct, already corrected for the electrons gained or lost by the charge.
"""

from __future__ import annotations

from dataclasses import dataclass

# Monoisotopic masses (Da), IUPAC/NIST.
ELECTRON = 0.000548579909
H = 1.00782503207
C = 12.0
N = 14.0030740048
O = 15.99491461956  # noqa: E741 (element symbol)
NA = 22.9897692809
K = 38.96370668
CL = 34.96885268
PROTON = H - ELECTRON
WATER = 2 * H + O


@dataclass(frozen=True, slots=True)
class Adduct:
    """An ion type.

    Attributes:
        name: Standardised adduct string as in the competition data.
        shift: Net mass added to ``multiplier * M`` (Da), electrons included.
        charge: Signed ion charge.
        multiplier: Number of molecules in the ion (2 for ``[2M+H]+``).
    """

    name: str
    shift: float
    charge: int
    multiplier: int = 1

    def neutral_mass(self, precursor_mz: float) -> float:
        """Neutral monoisotopic mass M implied by a precursor m/z."""
        return (precursor_mz * abs(self.charge) - self.shift) / self.multiplier

    def ion_mz(self, neutral_mass: float) -> float:
        """Precursor m/z of a molecule with neutral monoisotopic mass ``neutral_mass``."""
        return (self.multiplier * neutral_mass + self.shift) / abs(self.charge)


def _pos(name: str, added: float) -> Adduct:
    return Adduct(name, added - ELECTRON, +1)


def _neg(name: str, added: float) -> Adduct:
    return Adduct(name, added + ELECTRON, -1)


# The ten adducts that occur in the test set (data-description page).
TEST_ADDUCTS: dict[str, Adduct] = {
    a.name: a
    for a in (
        _pos("[M+H]+", H),
        _pos("[M+NH4]+", N + 4 * H),
        _pos("[M-H2O+H]+", H - WATER),
        _pos("[M-2H2O+H]+", H - 2 * WATER),
        _pos("[M+Na]+", NA),
        _pos("[M+K]+", K),
        _neg("[M-H]-", -H),
        _neg("[M-H2O-H]-", -H - WATER),
        _neg("[M+CH2O2-H]-", C + 2 * H + 2 * O - H),
        _neg("[M+Cl]-", CL),
    )
}


def get_adduct(name: str) -> Adduct:
    """Look up a test-set adduct by its standardised name.

    Raises:
        KeyError: The adduct is not one of the ten test adducts.
    """
    return TEST_ADDUCTS[name]


def ppm_error(measured: float, expected: float) -> float:
    """Signed mass error in parts per million."""
    return (measured - expected) / expected * 1e6
