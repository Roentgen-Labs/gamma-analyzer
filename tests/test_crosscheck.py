"""V8: independent cross-check of the edge detection with pylinac (skipped when pylinac is not installed)."""

import numpy as np
import pytest
from synthetic import fff_model, flat_model, profile_scan

from gamma_analyzer import analyze_profile

pylinac_profile = pytest.importorskip("pylinac.core.profile")

FFF = {"20x20 s=3": fff_model(), "20x20 s=2": fff_model(s=2.0), "10x10": fff_model(e=50.0, k2=6e-5)}


def pylinac_hill_edges(scan, window_mm):
    """pylinac's Hill fit with our window: its hill_window_ratio is relative to the IP separation."""
    x, y = np.asarray(scan.positions, float), np.asarray(scan.values, float)
    first = pylinac_profile.HillProfilePhysical(values=y, x_values=x)
    sep = first.field_edge_idx("right") - first.field_edge_idx("left")
    prof = pylinac_profile.HillProfilePhysical(values=y, x_values=x, hill_window_ratio=window_mm / sep)
    return prof.field_edge_idx("left"), prof.field_edge_idx("right")


@pytest.mark.parametrize("name", list(FFF))
def test_hill_edges_agree_with_pylinac(name):
    scan = profile_scan(FFF[name], step=1.0, field=2 * FFF[name].e)
    a = analyze_profile(scan)
    left, right = pylinac_hill_edges(scan, 8.0)
    assert left == pytest.approx(a.get("ip_left"), abs=0.05)
    assert right == pytest.approx(a.get("ip_right"), abs=0.05)


def test_fifty_percent_edges_agree_with_pylinac():
    """pylinac takes 50 % of the profile maximum, IEC 60976 50 % of the CAX value: give pylinac the same level."""
    scan = profile_scan(flat_model(), step=1.0, fff=False)
    a = analyze_profile(scan)
    level = 50.0 * 100.0 / float(np.max(a.p))
    prof = pylinac_profile.FWXMProfilePhysical(values=np.asarray(scan.values, float),
                                               x_values=np.asarray(scan.positions, float), fwxm_height=level)
    width = prof.field_edge_idx("right") - prof.field_edge_idx("left")
    assert width == pytest.approx(a.get("width50"), abs=0.05)
