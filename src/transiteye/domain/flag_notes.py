"""Plain-language wording for the warning flags that the backend records on a signal.

This module only translates flags. It never derives a warning from the measurements.
"""

from __future__ import annotations

from collections.abc import Iterable

FLAG_NOTES = {
    "fit_failed": "The transit fit failed, so the values shown are rough detector estimates.",
    "fit_at_bound": "The fit stopped at a parameter limit.",
    "physical_fit_failed": "Physical-model fit failed.",
    "physical_quadrature_unvalidated": "Physical-model exposure integration is not validated.",
    "mcmc_unconverged": "The uncertainty sampling did not converge.",
    "preliminary_detection": "This is a preliminary detection; no full fit was made.",
    "period_ambiguous": "Gaps between sectors leave several periods possible; all are listed.",
    "weak_two_event": "Two-event period may be ambiguous.",
    "single_or_unconstrained_event": "Too few events were seen to constrain the period.",
    "single_event_period_unknown": "Only one event was seen, so the period is unknown.",
    "period_doubled_every_second_event_absent":
        "Every second event was absent, so the search period was doubled.",
    "true_period_may_be_double": "The true period may be twice the one shown.",
    "odd_even_mismatch": "Odd and even events differ in depth by more than 40%.",
    "odd_even_depth_mismatch": "Odd and even events differ significantly in depth.",
    "significant_secondary": "There is a significant second dip, as in an eclipsing binary.",
    "secondary_too_deep_for_planet": "The second dip is too deep for a planet.",
    "eccentric_secondary": "The second dip is not half a period from the first.",
    "stellar_density_inconsistent": "The transit shape does not match the star's catalogued density.",
    "grazing_geometry": "The transit is grazing, so its size is poorly constrained.",
    "companion_too_large_for_planet": "The companion is too large to be a planet.",
    "transit_source_offset": "The dimming source is offset from the target.",
    "fap_extrapolated": "The false-alarm probability is extrapolated beyond its calibration.",
    "model_pipeline_mismatch": "The classifier was trained on a different processing pipeline.",
    "model_search_policy_mismatch": "The classifier was trained with a different search policy.",
}


def describe_flags(flags: Iterable[str]) -> list[str]:
    """Return one sentence per flag, keeping the recorded name of any flag without wording."""
    return [FLAG_NOTES.get(flag, f"Recorded flag: {flag}.") for flag in flags]
