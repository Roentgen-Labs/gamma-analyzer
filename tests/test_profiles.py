"""V4-V5: profile parameters on analytic beams with exactly known values, and invariances (spec section 9)."""

import numpy as np
import pytest
from synthetic import ProfileModel, cut, fff_model, flat_model, profile_scan

from gamma_analyzer import analyze_profile
from gamma_analyzer.model import Curve, Modality, Scan, ScanMeta
from gamma_analyzer.profiles import ProfileOptions, iec_dm, iec_half_area, looks_unflattened

FFF_MODELS = {
    "20x20 s=2": fff_model(s=2.0),
    "20x20 s=3": fff_model(),
    "20x20 s=4.5": fff_model(s=4.5),
    "10x10": fff_model(e=50.0, k2=6e-5),
    "40x40 s=5": fff_model(e=200.0, s=5.0, k2=1.2e-5),
}

# Worst-case errors allowed at <= 2 mm sampling, noiseless (measured values in docs/METHODS.md):
#   method:      IP (mm)  RDV (%)  penumbra (mm)
IP_LIMITS = {"derivative": (0.02, 0.05, 0.02), "cubic": (0.05, 0.5, 0.08), "hill": (0.2, 1.6, 0.3)}
WIDTH_LIMIT = 0.01  # X90 / X75 / X60 widths, mm


def truth_fff(m: ProfileModel) -> dict:
    t = {"ip_left": m.inflection(-1), "ip_right": m.inflection(1)}
    for side, name in ((-1, "left"), (1, "right")):
        rdv = m.p(t[f"ip_{name}"])
        t[f"rdv_{name}"] = rdv
        t[f"penumbra_{name}"] = abs(m.crossing(0.4 * rdv, side) - m.crossing(1.6 * rdv, side))
    for level in (90, 75, 60):
        t[f"x{level}_width"] = m.crossing(level, 1) - m.crossing(level, -1)
    t["ip_separation"] = t["ip_right"] - t["ip_left"]
    return t


@pytest.mark.parametrize("method", ["hill", "cubic", "derivative"])
@pytest.mark.parametrize("step", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("name", list(FFF_MODELS))
def test_fff_parameters_against_truth(name, step, method):
    m = FFF_MODELS[name]
    a = analyze_profile(profile_scan(m, step=step, field=2 * m.e), ProfileOptions(edge_method=method))
    assert a.beam == "fff"
    t = truth_fff(m)
    ip_lim, rdv_lim, pen_lim = IP_LIMITS[method]
    for key in ("ip_left", "ip_right"):
        assert a.get(key) == pytest.approx(t[key], abs=ip_lim), key
    for key in ("rdv_left", "rdv_right"):
        assert a.get(key) == pytest.approx(t[key], abs=rdv_lim), key
    for key in ("penumbra_left", "penumbra_right"):
        assert a.get(key) == pytest.approx(t[key], abs=pen_lim), key
    for level in (90, 75, 60):
        assert a.get(f"x{level}_width") == pytest.approx(t[f"x{level}_width"], abs=WIDTH_LIMIT)
    assert a.get("symmetry") == pytest.approx(100.0, abs=1e-9)
    assert a.get("area_symmetry") == pytest.approx(0.0, abs=1e-9)
    assert a.get("oar_minus") == pytest.approx(m.p(-30.0), abs=0.002)
    if method == "hill":  # the Hill IP sits inside the true maximum gradient on these erfc edges
        assert a.get("ip_separation") < t["ip_separation"]


@pytest.mark.parametrize("method", ["hill", "cubic", "derivative"])
def test_fff_at_3mm_sampling(method):
    """Looser, documented limits for coarse (3 mm) sampling."""
    for m in FFF_MODELS.values():
        a = analyze_profile(profile_scan(m, step=3.0, field=2 * m.e), ProfileOptions(edge_method=method))
        t = truth_fff(m)
        assert a.get("ip_separation") == pytest.approx(t["ip_separation"], abs=0.7)
        for level in (90, 75, 60):
            assert a.get(f"x{level}_width") == pytest.approx(t[f"x{level}_width"], abs=0.1)
        assert any("penumbra sampled at 3 mm steps" in w for w in a.warnings)


def test_tilted_fff_symmetry():
    m = fff_model(tilt=4e-4)
    a = analyze_profile(profile_scan(m, step=1.0))
    half = a.get("evaluated_halfwidth")
    assert a.get("symmetry") == pytest.approx(m.symmetry(half), abs=0.005)
    assert a.get("area_symmetry") < 0  # more dose on the right


def test_fff_area_from_ip_separation():
    m = fff_model()
    a = analyze_profile(profile_scan(m, step=1.0))
    sep = a.get("ip_separation")
    assert a.get("evaluated_halfwidth") == pytest.approx(sep / 2 - 0.1 * sep, abs=1e-9)  # IEC: dm = 0.1 F
    nominal = analyze_profile(profile_scan(m, step=1.0), ProfileOptions(region="nominal"))
    assert nominal.get("evaluated_halfwidth") == pytest.approx(80.0)


def test_flattened_parameters_against_truth():
    m = flat_model()
    a = analyze_profile(profile_scan(m, step=1.0, fff=False))
    assert a.beam == "flattened"
    xl, xr = m.crossing(50, -1), m.crossing(50, 1)
    assert a.get("width50") == pytest.approx(xr - xl, abs=0.005)
    assert a.get("centre50") == pytest.approx(0.0, abs=1e-6)
    pen = abs(m.crossing(20, 1) - m.crossing(80, 1))
    assert a.get("penumbra_right") == pytest.approx(pen, abs=0.01)
    half = a.get("evaluated_halfwidth")
    assert half == pytest.approx((xr - xl) / 2 - 0.1 * (xr - xl), abs=0.005)
    assert a.get("flatness") == pytest.approx(m.flatness(half), abs=0.01)
    assert a.get("symmetry") == pytest.approx(100.0, abs=1e-9)
    assert a.get("horn_ratio") > 100.0


def test_flattened_tilted_symmetry_and_point_difference():
    m = flat_model(tilt=3e-4)
    a = analyze_profile(profile_scan(m, step=1.0, fff=False))
    half = a.get("evaluated_halfwidth")
    assert a.get("symmetry") == pytest.approx(m.symmetry(half), abs=0.005)
    assert a.get("symmetry_point_80") > 0  # signed right minus left


def test_small_fff_field_follows_aerb_rule():
    """AERB 2(c): FFF fields below 10x10 are evaluated as flattened beams when flatness is within +/-3 %."""
    small = fff_model(e=25.0, k2=6e-5)  # 5x5: dome variation in the IEC area well below 3 %
    a = analyze_profile(profile_scan(small, step=0.5, field=50.0))
    assert a.beam == "fff-small" and a.small_field_rule == "flattened"
    assert a.get("flatness") is not None and a.get("ip_separation") is None
    steep = fff_model(e=40.0, k2=5e-4)  # 8x8 with a steep dome: +/-3 % exceeded
    b = analyze_profile(profile_scan(steep, step=0.5, field=80.0))
    assert b.beam == "fff" and b.small_field_rule == "unflat"
    assert b.get("ip_separation") is not None
    forced = analyze_profile(profile_scan(small, step=0.5, field=50.0), ProfileOptions(small_fff="unflat"))
    assert forced.small_field_rule == "unflat"


def test_beam_type_guessed_when_not_in_file():
    scan = profile_scan(fff_model(), step=1.0)
    scan = scan.with_meta(fff=None)
    a = analyze_profile(scan)
    assert a.beam == "fff"
    assert any("beam type not stated" in w for w in a.warnings)
    flat = profile_scan(flat_model(), step=1.0, fff=False).with_meta(fff=None)
    assert analyze_profile(flat).beam == "flattened"


def warned(a, text: str) -> bool:
    return any(text in w for w in a.warnings)


def test_shape_rule_follows_the_field_size():
    """The dose at 70 % of the half-width separates FFF from flattened beams; the limit falls with the field size."""
    x = np.arange(-260.0, 260.01, 1.0)

    def shape(shoulder: float, width: float):  # dose falls quadratically to `shoulder` at 70 % of the half-width
        edge = 1 / (1 + np.exp((np.abs(x) - width / 2) / 1.5))
        return looks_unflattened(x, (100 - (100 - shoulder) * (x / (0.35 * width)) ** 2) * edge)

    for width, fff, flat in ((110, 93.6, 95.6), (150, 90.6, 94.6), (200, 85.6, 93.6), (280, 81.3, 91.3), (400, 75.5, 89.9)):
        assert shape(fff, width) is True and shape(flat, width) is False, width  # the closest public profiles
    assert shape(92.0, 80) is None  # small fields look alike
    assert shape(92.7, 150) is None  # in between


def test_wrong_beam_label_is_noticed():
    fff = profile_scan(fff_model(), step=1.0)
    flat = profile_scan(flat_model(), step=1.0, fff=False)
    assert not warned(analyze_profile(fff), "check the beam type") and not warned(analyze_profile(flat), "check the beam type")
    assert warned(analyze_profile(fff.with_meta(fff=False)), "has the shape of an FFF beam")
    assert warned(analyze_profile(flat.with_meta(fff=True)), "has the shape of a flattened beam")
    outside = fff.with_meta(fff=None, offaxis_crossplane_mm=95.0)  # along the field edge the shape says nothing
    assert warned(analyze_profile(outside), "not decidable from the profile")


@pytest.mark.parametrize("method", ["hill", "cubic", "derivative"])
@pytest.mark.parametrize("end", [20.0, 60.0, 90.0, 97.0, 99.0, 100.0])  # the edge is at 100 mm
def test_a_scan_that_stops_in_the_field_has_no_edge_there(end, method, rng):
    """The steepest point of what was measured, or the last sample, must not pass for an inflection point."""
    options = ProfileOptions(edge_method=method)
    for noise in (0.0, 0.2):
        whole = profile_scan(fff_model(), step=1.0, noise=noise, rng=rng)
        a, full = analyze_profile(cut(whole, hi=end), options), analyze_profile(whole, options)
        assert a.get("ip_left") == full.get("ip_left") and a.get("penumbra_left") == full.get("penumbra_left")
        assert a.get("x90_left") == full.get("x90_left")
        for key in ("ip_right", "rdv_right", "penumbra_right", "ip_separation", "ip_centre", "symmetry"):
            assert a.get(key) is None, key
        assert warned(a, f"the right field edge is not in the scan, which ends at +{end:.1f} mm")
        assert not warned(a, "the field measures") and not warned(a, "field centre")  # both would be about a wrong edge
        assert list(a.region_of([0.0, 95.0, -110.0])) == ["in-field", "penumbra", "out-of-field"]  # from the set-up
    mirrored = analyze_profile(cut(profile_scan(fff_model(), step=1.0), lo=-end), options)
    assert mirrored.get("ip_left") is None and mirrored.get("ip_right") is not None


def test_a_scan_just_past_the_edge_is_enough():
    s = profile_scan(fff_model(), step=1.0)
    full = analyze_profile(s)
    for end in (102.0, 103.0, 105.0):
        a = analyze_profile(cut(s, hi=end))
        assert a.get("ip_separation") == pytest.approx(full.get("ip_separation"), abs=0.3), end


def test_a_spike_in_the_field_is_not_an_edge():
    s = profile_scan(fff_model(), step=1.0)
    s.values[np.argmin(np.abs(s.positions - 40.0))] *= 1.3  # steeper than the penumbra
    a = analyze_profile(s)
    assert a.get("ip_right") == pytest.approx(-a.get("ip_left"), abs=1e-6)
    assert warned(a, "step or spike in the profile near +")


@pytest.mark.parametrize("where,drop", [(31.0, 1.5), (32.0, 0.5), (32.0, 1.5), (40.0, 1.5)])
def test_one_odd_sample_beside_the_edge_does_not_move_it(where, drop):
    """Two samples 0.1 mm apart, one of them slightly low, look like a steep gradient. The fit starts from the steepest
    sample: its window must follow the fitted edge. Found in a published Halcyon scan, joined from two halves."""
    m = fff_model(e=36.0, s=5.0, k2=1e-4)  # 6x6 at 30 cm depth
    s = profile_scan(m, step=1.0, half_range=80.0, field=60.0, depth=300.0)
    clean = analyze_profile(s)
    i = int(np.searchsorted(s.positions, where)) + 1
    s.positions = np.insert(s.positions, i, where + 0.1)
    s.values = np.insert(s.values, i, m(where + 0.1) * (1.0 - drop / 100.0))
    a = analyze_profile(s)
    assert a.beam == clean.beam == "fff"
    assert a.get("ip_right") == pytest.approx(clean.get("ip_right"), abs=0.05)
    assert a.get("ip_left") == pytest.approx(clean.get("ip_left"), abs=0.01)


def test_curvature_of_a_small_field_is_not_noise():
    """7 samples at 1.2 mm span a third of a 2x2 field: the rounded profile must not count as noise."""
    small = analyze_profile(profile_scan(flat_model(e=10.0, s=2.5), step=1.2, field=20.0, fff=False))
    assert small.get("noise") is None and not any("noise" in w for w in small.warnings)
    fine = analyze_profile(profile_scan(flat_model(e=20.0, s=2.5), step=0.5, field=40.0, fff=False))
    assert fine.get("noise") < 0.05
    noisy = analyze_profile(profile_scan(flat_model(e=50.0), step=1.0, field=100.0, fff=False, noise=0.4))
    assert noisy.get("noise") == pytest.approx(0.4, abs=0.15) and any(w.startswith("noise") for w in noisy.warnings)


def test_beam_type_of_a_half_scan():
    """A scan without the field edge on one side still shows whether the beam is flattened: the set-up gives the width."""
    fff = cut(profile_scan(fff_model(), step=1.0), hi=60.0)
    flat = cut(profile_scan(flat_model(), step=1.0, fff=False), hi=60.0)
    assert warned(analyze_profile(fff.with_meta(fff=False)), "has the shape of an FFF beam")
    assert warned(analyze_profile(flat.with_meta(fff=True)), "has the shape of a flattened beam")
    assert analyze_profile(fff.with_meta(fff=None)).beam == "fff"
    a = analyze_profile(flat)
    assert not warned(a, "check the beam type") and a.get("flatness") is None and a.get("width50") is None
    assert any("does not reach the 50 % level on both sides" in n for n in a.notes)
    shifted = fff.with_meta(fff=None, collimator_offset_inplane_mm=20.0)  # the edges are not where a centred field has them
    assert warned(analyze_profile(shifted), "not decidable from the profile")
    assert warned(analyze_profile(fff.with_meta(fff=None, ssd_mm=None)), "not decidable from the profile")


def test_field_width_against_the_set_up():
    s = profile_scan(fff_model(), step=1.0)  # 200 mm at SSD 900, depth 100
    assert not warned(analyze_profile(s), "the field measures")
    assert warned(analyze_profile(s.with_meta(ssd_mm=1000.0)), "but the set-up gives 220.0 mm")  # wrong SSD
    assert not warned(analyze_profile(s.with_meta(ssd_mm=None)), "the field measures")  # nothing to compare with
    swapped = analyze_profile(s.with_meta(field_inplane_mm=150.0))
    assert warned(swapped, "the two sizes may be exchanged")
    in_cm = Scan(curve=s.curve, positions=s.positions / 10, values=s.values, meta=s.meta)
    assert warned(analyze_profile(in_cm), "the unit of the positions (cm or mm)")
    assert warned(analyze_profile(s.with_meta(sad_mm=100.0)), "SSD, isocentre distance (100 mm) and depth")
    off = analyze_profile(s.with_meta(offaxis_crossplane_mm=95.0, ssd_mm=1000.0))
    assert not warned(off, "the field measures")  # along the edge of the field
    diagonal = profile_scan(fff_model(e=125.0), step=1.0, curve=Curve.DIAGONAL)  # corners cut off: 250 of 283 mm
    assert not warned(analyze_profile(diagonal), "the field measures")


def test_electron_field_width_gross_errors_only():
    """Applicators and scatter widen electron profiles by up to 26 % on public scans; only gross errors are reported."""
    meta = dict(modality=Modality.ELECTRON, fff=None, energy=9.0)
    wide = profile_scan(ProfileModel(e=60.0, s=6.0, k2=0.0), field=100.0, depth=20.0, ssd=1000.0).with_meta(**meta)
    assert not warned(analyze_profile(wide), "the field measures")
    assert warned(analyze_profile(wide.with_meta(field_inplane_mm=250.0)), "the field measures")


def test_diagonal_uses_the_iec_diagonal_distance():
    """IEC 60976: on a diagonal the area ends dd = 2 dm before the corner, with dm from the side of the field."""
    m = flat_model(e=141.42)
    a = analyze_profile(profile_scan(m, step=1.0, fff=False, curve=Curve.DIAGONAL))
    side = a.get("width50") / np.sqrt(2)
    assert side == pytest.approx(200.0, abs=1.0)
    assert a.get("evaluated_halfwidth") == pytest.approx(a.get("width50") / 2 - 2 * 0.1 * side, abs=1e-6)
    assert iec_half_area(100 * np.sqrt(2), side_ratio=np.sqrt(0.5)) == pytest.approx(50 * np.sqrt(2) - 20.0)
    small = analyze_profile(profile_scan(fff_model(e=60.0, k2=2e-5), step=0.5, field=85.0, curve=Curve.DIAGONAL))
    assert small.beam == "fff-small"  # 8.5x8.5, although its diagonal is longer than 10 cm


@pytest.mark.parametrize("model,fff", [(flat_model(shift=20.0), False), (fff_model(shift=20.0), True)])
def test_asymmetric_field_has_no_flatness_and_symmetry(model, fff):
    """The flattened area lies around the beam axis: next to the field edge it would describe the penumbra."""
    a = analyze_profile(profile_scan(model, step=1.0, fff=fff, half_range=160.0))
    assert a.get("symmetry") is None and a.get("flatness") is None and warned(a, "flatness and symmetry not evaluated")
    assert a.get("symmetry_point_80") is None
    slightly = analyze_profile(profile_scan(type(model)(**{**model.__dict__, "shift": 2.0}), step=1.0, fff=fff))
    assert slightly.get("symmetry") is not None and warned(slightly, "from the CAX (> 1 mm)")


def test_coarse_arrays_give_no_false_steps():
    """A profile bends too much for the step and noise tests over the 50-120 mm that 6-12 array chambers span."""
    for step in (5.0, 7.07, 10.0):
        a = analyze_profile(profile_scan(fff_model(), step=step))
        assert not warned(a, "step or spike") and not warned(a, "noise") and a.get("noise") is None


def test_step_in_a_profile_is_found():
    s = profile_scan(fff_model(), step=1.0)
    s.values[s.positions > 30.0] *= 1.004
    assert warned(analyze_profile(s), "step or spike in the profile near +30.5 mm: +0.3")


def test_electron_profile():
    m = ProfileModel(e=50.0, s=6.0, k2=0.0, tail=0.02)
    scan = profile_scan(m, step=1.0, field=100.0, depth=20.0, ssd=1000.0).with_meta(
        modality=Modality.ELECTRON, fff=None, energy=9.0)
    a = analyze_profile(scan)
    assert a.beam == "electron"
    sep = abs(m.crossing(50, 1) - m.crossing(90, 1))
    assert a.get("sep90_50_right") == pytest.approx(sep, abs=0.01)
    assert a.get("symmetry") == pytest.approx(100.0, abs=1e-9)


def test_a_beam_type_forced_against_the_file_is_reported():
    """An electron profile analysed as FFF gave FFF parameters and at most a remark on its shape."""
    scan = profile_scan(flat_model(), step=1.0, fff=False)
    cases = {"electron": scan.with_meta(modality=Modality.ELECTRON, fff=None), "flattened": scan,
             "wedged": scan.with_meta(wedge_angle=30.0), "photon": scan.with_meta(fff=None)}
    for stated, s in cases.items():
        assert s.stated_beam == stated
        said = "the file states " + {"electron": "an electron beam", "flattened": "a flattened beam",
                                     "wedged": "a wedged field", "photon": "a photon beam"}[stated]
        assert warned(analyze_profile(s, ProfileOptions(beam="fff")), said) is (stated != "photon")
        assert warned(analyze_profile(s, ProfileOptions(beam="electron")), said) is (stated != "electron")
        assert not warned(analyze_profile(s), said) and not warned(analyze_profile(s, ProfileOptions(beam="auto")), said)


def test_a_beam_type_is_filled_in_only_where_the_file_is_silent():
    bare = profile_scan(flat_model(), step=1.0).with_meta(modality=None, fff=None)
    photons = bare.with_meta(modality=Modality.PHOTON)
    assert (bare.stated_beam, photons.stated_beam) == (None, "photon")
    for scan in (bare, photons):
        assert [scan.with_beam(b).stated_beam for b in ("fff", "flattened")] == ["fff", "flattened"]
        assert scan.with_beam("fff").meta.modality is Modality.PHOTON and scan.meta.fff is None  # a copy
    assert bare.with_beam("electron").stated_beam == "electron" and photons.with_beam("electron") is photons
    for changes in ({"modality": Modality.ELECTRON}, {"fff": False}, {"fff": True}, {"wedge_angle": 45.0}):
        stated = photons.with_meta(**changes)
        assert all(stated.with_beam(b) is stated for b in ("fff", "flattened", "electron"))
    with pytest.raises(ValueError, match="beam must be"):
        bare.with_beam("proton")


def test_wedged_profile_gamma_only():
    scan = profile_scan(flat_model(tilt=3e-3), step=1.0, fff=False).with_meta(wedge_angle=30.0)
    a = analyze_profile(scan, ProfileOptions(beam="wedged"))
    assert a.beam == "wedged" and a.get("flatness") is None and a.get("width50") is not None


def test_wedged_field_width_gross_errors_only():
    """The thick side of a wedge moves the 50 % point inwards: a published 30x30 with a 60 degree wedge measures 81 %."""
    x = np.arange(-190.0, 190.5, 1.0)
    dose = np.exp(-0.0062 * x) * flat_model(e=165.0)(x)
    meta = ScanMeta(modality=Modality.PHOTON, energy=6.0, field_inplane_mm=300.0, field_crossplane_mm=300.0,
                    depth_mm=100.0, ssd_mm=1000.0, sad_mm=1000.0, wedge_angle=60.0)
    s = Scan(curve=Curve.CROSSPLANE, positions=x, values=dose, meta=meta)
    a = analyze_profile(s)
    assert a.beam == "wedged" and 0.75 < a.width / 330.0 < 0.9 and not warned(a, "the field measures")
    assert warned(analyze_profile(s.with_meta(field_crossplane_mm=150.0)), "the field measures")
    in_cm = Scan(curve=s.curve, positions=x / 10, values=dose, meta=meta)
    assert warned(analyze_profile(in_cm), "the unit of the positions (cm or mm)")


def test_regions():
    a = analyze_profile(profile_scan(fff_model(), step=1.0))
    labels = a.region_of(np.array([0.0, 70.0, 95.0, 100.0, 102.0, 130.0]))  # Pb (0.4 RDV) is at ~102.5 mm
    assert list(labels) == ["in-field", "in-field", "penumbra", "penumbra", "penumbra", "out-of-field"]


def test_iec_area_table():
    assert iec_dm(49.0) is None
    assert iec_dm(50.0) == 10.0 and iec_dm(100.0) == 10.0
    assert iec_dm(200.0) == pytest.approx(20.0) and iec_dm(300.0) == pytest.approx(30.0)
    assert iec_dm(400.0) == 30.0
    assert iec_half_area(49.8, 50.0) == pytest.approx(49.8 / 2 - 10.0)  # a 5x5 that measures 49.8 mm
    assert iec_half_area(49.8) is None


def test_profile_without_set_up():
    """A bare profile (CSV) is analysed, with the shape-based beam guess and no nominal-field dependent values."""
    m = flat_model()
    x = np.arange(-140.0, 140.01, 1.0)
    scan = Scan(curve=Curve.PROFILE, positions=x, values=m(x), meta=ScanMeta(), source="bare")
    a = analyze_profile(scan)
    assert a.beam == "flattened" and a.get("flatness") is not None


def test_rejects_depth_dose():
    scan = Scan(curve=Curve.PDD, positions=np.arange(0, 10.0), values=np.ones(10), meta=ScanMeta())
    with pytest.raises(ValueError):
        analyze_profile(scan)


# -- noise (Monte Carlo) ---------------------------------------------------------------------------------------------
def test_noise_effect_on_fff_parameters(rng):
    """0.3 % noise at 1 mm: IP separation and X60 stay within 0.1 mm (1 SD); the noise is reported and warned."""
    m = fff_model()
    clean = analyze_profile(profile_scan(m, step=1.0))
    sep, x60, noise = [], [], []
    for _ in range(25):
        a = analyze_profile(profile_scan(m, step=1.0, noise=0.3, rng=rng))
        sep.append(a.get("ip_separation") - clean.get("ip_separation"))
        x60.append(a.get("x60_width") - clean.get("x60_width"))
        noise.append(a.get("noise"))
    assert abs(np.mean(sep)) < 0.03 and np.std(sep) < 0.05
    assert abs(np.mean(x60)) < 0.05 and np.std(x60) < 0.1
    assert 0.2 < np.mean(noise) < 0.33
    assert any("flatness and symmetry" in w for w in a.warnings)


# -- V5: invariances -------------------------------------------------------------------------------------------------
KEYS = ("ip_separation", "penumbra_left", "penumbra_right", "x90_width", "x75_width", "x60_width", "symmetry",
        "oar_minus", "oar_plus", "rdv_left", "rdv_right")


@pytest.fixture(scope="module")
def base():
    return analyze_profile(profile_scan(fff_model(tilt=2e-4), step=1.0))


def test_scale_invariance(base):
    scan = profile_scan(fff_model(tilt=2e-4), step=1.0)
    scaled = Scan(curve=scan.curve, positions=scan.positions, values=scan.values * 1234.5, meta=scan.meta)
    a = analyze_profile(scaled)
    for k in KEYS + ("ip_left", "ip_right"):
        assert a.get(k) == pytest.approx(base.get(k), rel=1e-9, abs=1e-9), k


def test_shift_invariance(base):
    m = fff_model(tilt=2e-4)
    shifted = ProfileModel(**{**m.__dict__, "shift": 1.0, "tilt": 0.0})
    a0 = analyze_profile(profile_scan(ProfileModel(**{**m.__dict__, "tilt": 0.0}), step=1.0))
    a = analyze_profile(profile_scan(shifted, step=1.0))
    assert a.get("ip_left") - a0.get("ip_left") == pytest.approx(1.0, abs=0.02)
    assert a.get("ip_right") - a0.get("ip_right") == pytest.approx(1.0, abs=0.02)
    assert a.get("ip_centre") == pytest.approx(1.0, abs=0.02)
    for k in ("ip_separation", "x60_width", "x75_width", "penumbra_left"):
        assert a.get(k) == pytest.approx(a0.get(k), abs=0.03), k


def test_mirror_invariance(base):
    scan = profile_scan(fff_model(tilt=2e-4), step=1.0)
    mirrored = Scan(curve=scan.curve, positions=-scan.positions[::-1], values=scan.values[::-1], meta=scan.meta)
    a = analyze_profile(mirrored)
    assert a.get("ip_left") == pytest.approx(-base.get("ip_right"), abs=1e-6)
    assert a.get("rdv_left") == pytest.approx(base.get("rdv_right"), abs=1e-6)
    assert a.get("penumbra_left") == pytest.approx(base.get("penumbra_right"), abs=1e-6)
    assert a.get("oar_minus") == pytest.approx(base.get("oar_plus"), abs=1e-9)
    assert a.get("symmetry") == pytest.approx(base.get("symmetry"), abs=1e-9)
    assert a.get("area_symmetry") == pytest.approx(-base.get("area_symmetry"), abs=1e-9)
    for k in ("ip_separation", "x90_width", "x75_width", "x60_width"):
        assert a.get(k) == pytest.approx(base.get(k), abs=1e-6), k


@pytest.mark.parametrize("step", [0.5, 2.0])
def test_resampling_invariance(base, step):
    a = analyze_profile(profile_scan(fff_model(tilt=2e-4), step=step))
    for k in ("ip_separation", "x90_width", "x75_width", "x60_width"):
        assert a.get(k) == pytest.approx(base.get(k), abs=0.05), k
    for k in ("penumbra_left", "penumbra_right"):
        assert a.get(k) == pytest.approx(base.get(k), abs=0.1), k
    assert a.get("symmetry") == pytest.approx(base.get("symmetry"), abs=0.01)


def test_offset_sampling_grid():
    """Samples that do not include x = 0: the CAX value comes from the quadratic fit."""
    m = fff_model()
    a = analyze_profile(profile_scan(m, step=1.0, offset=0.37))
    t = truth_fff(m)
    assert a.get("ip_separation") == pytest.approx(t["ip_separation"], abs=2 * IP_LIMITS["hill"][0])
    assert a.get("x60_width") == pytest.approx(t["x60_width"], abs=0.01)
    assert a.get("cax_difference") == pytest.approx(0.0, abs=0.01)
