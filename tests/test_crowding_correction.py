"""PDCSAP depths are already crowding-corrected and must not be corrected again."""

import math

from transiteye.characterization.fitting import crowding_correction_factor


def test_pdcsap_is_never_crowding_corrected_again():
    assert crowding_correction_factor("PDCSAP_FLUX", 0.6) is None


def test_sap_uses_valid_crowdsap_only():
    assert crowding_correction_factor("SAP_FLUX", 0.6) == 0.6
    assert crowding_correction_factor("sap_flux ", 0.6) == 0.6
    for bad in (None, 0.0, 1.5, -0.1, math.nan):
        assert crowding_correction_factor("SAP_FLUX", bad) is None
