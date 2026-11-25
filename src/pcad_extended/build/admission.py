"""PCAD-only eligibility of an already prepared upstream CRS sample."""

from cadquery2crs.crs.body_state import final_live_bodies


def require_active_results(document):
    """End returns all active bodies; never add a target-result selection."""
    actual = set(final_live_bodies(document))
    expected = {reference["body"] for reference in document["result_bodies"]}
    if actual != expected:
        raise ValueError(
            "pcad_admission:final_live_body_mismatch:"
            + ",".join(sorted(actual ^ expected))
        )
