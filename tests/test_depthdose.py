"""V6: depth-dose parameters on analytic curves with exactly known values (spec section 9)."""

import numpy as np
import pytest
from synthetic import ElectronPDD, PhotonPDD, depth_scan

from gamma_analyzer import analyze_depth_dose
from gamma_analyzer.depthdose import (
    DepthDoseOptions,
    fit_dmax,
    r50_from_i50_cm,
    tpr2010_from_pdd10,
    tpr2010_from_pdd2010,
)
from gamma_analyzer.model import Curve, Modality, Scan

PHOTONS = {
    "4 MV-like": PhotonPDD(beta=0.50, mu=0.0034),
    "6 MV-like": PhotonPDD(beta=0.27, mu=0.0028),
    "10 MV-like": PhotonPDD(beta=0.16, mu=0.0022),
    "18 MV-like": PhotonPDD(beta=0.10, mu=0.0017),
}
DMAX_LIMIT_MM = 0.3  # quartic fit through the samples >= 95 %: worst bias 0.25 mm (4 MV-like) on these curves
PDD_LIMIT_PCT = 0.2  # normalised to the fitted maximum, which is up to 0.16 % above the true one (4 MV, 2 mm)


@pytest.mark.parametrize("step", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("name", list(PHOTONS))
def test_photon_dmax_and_pdd(name, step):
    m = PHOTONS[name]
    a = analyze_depth_dose(depth_scan(m, step=step))
    assert a.beam == "photon"
    assert a.get("dmax") == pytest.approx(m.dmax(), abs=DMAX_LIMIT_MM)
    for depth in (50.0, 100.0, 200.0):
        assert a.get(f"pdd{depth:g}") == pytest.approx(m.pdd(depth), abs=PDD_LIMIT_PCT), depth
    assert a.get("pdd20_10") == pytest.approx(m.pdd(200.0) / m.pdd(100.0), abs=5e-4)


def test_trs398_relations():
    assert tpr2010_from_pdd2010(0.58) == pytest.approx(1.2661 * 0.58 - 0.0595)
    assert tpr2010_from_pdd10(67.5) == pytest.approx(-0.7898 + 0.0329 * 67.5 - 0.000166 * 67.5 ** 2)
    assert r50_from_i50_cm(4.0) == pytest.approx(1.029 * 4.0 - 0.06)
    assert r50_from_i50_cm(12.0) == pytest.approx(1.059 * 12.0 - 0.37)


def test_tpr_estimates_only_for_reference_geometry():
    m = PHOTONS["6 MV-like"]
    ref = analyze_depth_dose(depth_scan(m, field=100.0, ssd=1000.0))
    assert ref.get("tpr20_10") == pytest.approx(tpr2010_from_pdd2010(ref.get("pdd20_10")))
    other = analyze_depth_dose(depth_scan(m, field=200.0, ssd=1000.0))
    assert other.get("tpr20_10") is None
    assert any("10x10 at SSD 100 cm" in n for n in other.notes)


def test_fff_notes():
    a = analyze_depth_dose(depth_scan(PHOTONS["6 MV-like"], fff=True))
    assert a.get("dmax") is not None
    assert any("FFF" in n for n in a.notes)


def test_short_curve_warns():
    a = analyze_depth_dose(depth_scan(PHOTONS["6 MV-like"], depth=150.0))
    assert a.get("pdd200") is None
    assert any("no PDD at 20 cm" in w for w in a.warnings)


def test_dmax_on_window_edge_falls_back_with_warning():
    m = PHOTONS["6 MV-like"]
    z = np.arange(30.0, 300.0, 1.0)  # starts beyond dmax
    fit = fit_dmax(z, m(z))
    assert fit.depth == 30.0 and fit.warnings


@pytest.mark.parametrize("name", ["6 MV-like", "18 MV-like"])
def test_dmax_noise(name, rng):
    """0.2 % noise at 1 mm steps: dmax within 0.6 mm (1 SD), no glitch false alarms."""
    m = PHOTONS[name]
    errs = []
    for _ in range(30):
        a = analyze_depth_dose(depth_scan(m, step=1.0, noise=0.2, rng=rng))
        errs.append(a.get("dmax") - m.dmax())
        assert not any("step or spike" in w for w in a.warnings)
    assert abs(np.mean(errs)) < 0.25
    assert np.std(errs) < 0.6


def test_glitch_detection():
    m = PHOTONS["6 MV-like"]
    scan = depth_scan(m, step=1.0)
    values = scan.values.copy()
    values[scan.positions >= 150.0] *= 1.006  # a 0.6 % step, as in a reference-chamber jump
    a = analyze_depth_dose(scan.__class__(curve=scan.curve, positions=scan.positions, values=values, meta=scan.meta))
    assert any("step or spike" in w and "149.5" in w for w in a.warnings)


def test_reference_spread_warning():
    m = PHOTONS["6 MV-like"]
    scan = depth_scan(m, step=1.0)
    ref = np.full(scan.positions.size, 20.0)
    ref[100:] = 18.5
    a = analyze_depth_dose(scan.__class__(curve=scan.curve, positions=scan.positions, values=scan.values,
                                          meta=scan.meta, reference_signal=ref))
    assert a.get("reference_spread") == pytest.approx(100 * 1.5 / ref.mean())
    assert any("reference chamber varied" in w for w in a.warnings)


def test_surface_dose_with_thimble_chamber_warns():
    scan = depth_scan(PHOTONS["6 MV-like"]).with_meta(detector_type="THIMBLE_CHAMBER/SEMIFLEX")
    a = analyze_depth_dose(scan)
    assert a.get("surface_dose") is not None
    assert any("thimble" in w for w in a.warnings)


# -- electrons -------------------------------------------------------------------------------------------------------
ELECTRONS = {
    "6 MeV-like": ElectronPDD(r=24.0, s=2.5, surface=0.75, b=4.0, tail=0.01),
    "9 MeV-like": ElectronPDD(r=37.0, s=3.5, surface=0.80, b=6.0, tail=0.015),
    "15 MeV-like": ElectronPDD(r=63.0, s=5.0, surface=0.88, b=10.0, tail=0.03),
}


@pytest.mark.parametrize("step", [0.5, 1.0])
@pytest.mark.parametrize("name", list(ELECTRONS))
def test_electron_ranges(name, step):
    m = ELECTRONS[name]
    a = analyze_depth_dose(depth_scan(m, step=step, depth=m.r + 80.0, modality=Modality.ELECTRON, energy=9.0))
    assert a.beam == "electron"
    for level in (90, 80, 50):  # normalised to the fitted maximum: R90 within 0.07 mm
        assert a.get(f"r{level}") == pytest.approx(m.depth_at(level), abs=0.1), level
    assert a.get("rp") == pytest.approx(m.rp(), abs=0.1)
    assert a.get("zref") == pytest.approx(0.6 * m.depth_at(50) - 1.0, abs=0.02)
    lo, hi = (float(v.replace(" mm", "")) for v in a.values["plateau99"].note.split(" to "))
    assert lo <= a.get("r100") <= hi and lo <= m.zmax() <= hi  # R100 lies on the 99 % plateau, like the true maximum
    tail_at_rp = 100.0 * m.tail_line(m.rp()) / m(m.zmax())
    assert a.get("dx") == pytest.approx(tail_at_rp, abs=0.1)


@pytest.mark.parametrize("name", list(ELECTRONS))
def test_rp_on_uneven_and_rounded_curves(name, rng):
    """Public scans change their step along the curve and are rounded to 0.1 %: the steepest tangent must not jump to
    the steepest pair of neighbouring samples."""
    m = ELECTRONS[name]
    end = m.r + 80.0
    for _ in range(5):
        z = np.cumsum(rng.uniform(0.3, 1.2, int(end / 0.75)))
        meta = depth_scan(m, modality=Modality.ELECTRON).meta
        rounded = Scan(curve=Curve.PDD, positions=z, values=np.round(m.pdd(z), 1), meta=meta)
        assert analyze_depth_dose(rounded).get("rp") == pytest.approx(m.rp(), abs=0.2)


def test_implausible_depths_are_noticed():
    """Depths in cm read as mm, or a wrong energy: the ranges do not fit the beam."""
    m = PHOTONS["6 MV-like"]
    good = depth_scan(m)
    assert not any("plausible" in w for w in analyze_depth_dose(good).warnings)
    for factor in (0.1, 10.0):
        wrong = Scan(curve=good.curve, positions=good.positions * factor, values=good.values, meta=good.meta)
        assert any("is not plausible for a photon beam" in w for w in analyze_depth_dose(wrong).warnings)
    e = ELECTRONS["9 MeV-like"]
    scan = depth_scan(e, depth=120.0, modality=Modality.ELECTRON, energy=9.0)
    assert not any("belongs to electrons" in w for w in analyze_depth_dose(scan).warnings)
    assert any("belongs to electrons of about 8.6 MeV, not 20 MeV" in w
               for w in analyze_depth_dose(scan.with_meta(energy=20.0)).warnings)


def test_flat_electron_peak_is_flagged():
    m = ELECTRONS["15 MeV-like"]
    a = analyze_depth_dose(depth_scan(m, step=1.0, depth=m.r + 80.0, modality=Modality.ELECTRON, energy=15.0))
    assert a.get("plateau99") > 10.0
    assert any("flat peak" in n for n in a.notes)
    b = analyze_depth_dose(depth_scan(ELECTRONS["6 MeV-like"], step=1.0, depth=110.0, modality=Modality.ELECTRON))
    assert not any("flat peak" in n for n in b.notes)


def test_electron_ionisation_curve():
    m = ELECTRONS["9 MeV-like"]
    scan = depth_scan(m, step=0.5, depth=m.r + 80.0, modality=Modality.ELECTRON, energy=9.0)
    a = analyze_depth_dose(scan, DepthDoseOptions(ionisation=True))
    i50 = m.depth_at(50)
    assert a.get("i50") == pytest.approx(i50, abs=0.02)
    assert a.get("r50") == pytest.approx(10.0 * r50_from_i50_cm(i50 / 10.0), abs=0.03)


def test_a_modality_forced_against_the_file_is_reported():
    """An electron curve analysed as photons lost R50, Rp and their tolerances without a word."""
    m = ELECTRONS["6 MeV-like"]
    electrons = depth_scan(m, step=1.0, depth=110.0, modality=Modality.ELECTRON, energy=6.0)
    a = analyze_depth_dose(electrons, DepthDoseOptions(beam="photon"))
    said = "the file states an electron beam, but the scan was analysed as a photon beam: check the beam type"
    assert a.get("r50") is None and said in a.warnings
    b = analyze_depth_dose(depth_scan(PhotonPDD()), DepthDoseOptions(beam="electron"))
    assert any(w.startswith("the file states a") and "analysed as an electron beam" in w for w in b.warnings)
    for scan, beam in ((electrons, "electron"), (depth_scan(PhotonPDD()), "photon"), (electrons, "auto")):
        assert not any("the file states" in w for w in analyze_depth_dose(scan, DepthDoseOptions(beam=beam)).warnings)


def test_electron_detected_from_shape():
    m = ELECTRONS["9 MeV-like"]
    scan = depth_scan(m, step=1.0, depth=m.r + 80.0, modality=Modality.ELECTRON).with_meta(modality=None)
    a = analyze_depth_dose(scan)
    assert a.beam == "electron"
    assert a.warnings


def test_electron_without_tail():
    m = ELECTRONS["9 MeV-like"]
    a = analyze_depth_dose(depth_scan(m, step=1.0, depth=m.r + 4.0, modality=Modality.ELECTRON))
    assert a.get("rp") is not None
    assert any("no bremsstrahlung tail" in w for w in a.warnings)


def test_invariances():
    m = PHOTONS["10 MV-like"]
    scan = depth_scan(m, step=1.0)
    base = analyze_depth_dose(scan)
    scaled = analyze_depth_dose(scan.__class__(curve=scan.curve, positions=scan.positions, values=scan.values * 77.7,
                                               meta=scan.meta))
    for key in ("dmax", "pdd100", "pdd200", "pdd20_10", "surface_dose"):
        assert scaled.get(key) == pytest.approx(base.get(key), rel=1e-9), key
    fine = analyze_depth_dose(depth_scan(m, step=0.5))
    for key in ("pdd100", "pdd200"):
        assert fine.get(key) == pytest.approx(base.get(key), abs=0.02), key
    assert fine.get("dmax") == pytest.approx(base.get("dmax"), abs=0.3)
