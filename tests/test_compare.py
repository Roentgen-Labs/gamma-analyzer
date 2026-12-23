"""Pairing, tolerance checks, gamma and verdicts of baseline-versus-measurement comparisons."""

import json
from datetime import datetime

import numpy as np
import pytest
from synthetic import ElectronPDD, PhotonPDD, ProfileModel, cut, depth_scan, fff_model, flat_model, profile_scan

from gamma_analyzer import Comparison, ComparisonOptions, analyze, compare, pair_scans
from gamma_analyzer.compare import NotComparable, check_limits, setup_differences
from gamma_analyzer.export import comparison_dict, document, scan_info, write_comparison_csv, write_gamma_curve_csv
from gamma_analyzer.model import Curve, Modality
from gamma_analyzer.protocols.aerb import ToleranceSet


def row(c: Comparison, key: str):
    return next(r for r in c.rows if r.key == key)


def test_identical_scans_pass():
    s = profile_scan(fff_model(), step=1.0)
    c = compare(s, s)
    assert c.verdict == "pass" and c.kind == "profile:fff"
    assert c.gamma.pass_rate == 100.0 and c.gamma.maximum == 0.0
    assert all(r.deviation in (None, 0.0) for r in c.rows)
    assert row(c, "ip_separation").status == "pass"
    assert row(c, "ip_left").status == "info"


@pytest.mark.parametrize("fff", [True, False])
def test_a_comparison_without_the_field_edge_is_incomplete(fff):
    """What was measured agrees perfectly, but the field size was not measured: that is not a pass."""
    whole = profile_scan(fff_model() if fff else flat_model(), step=1.0, fff=fff)
    short = cut(whole, hi=60.0)
    size = "ip_separation" if fff else "width50"
    for ref, meas, where in ((whole, short, "the measurement"), (short, whole, "the baseline"),
                             (short, short, "the baseline and the measurement")):
        c = compare(ref, meas)
        assert c.gamma.pass_rate == 100.0 and not c.failures
        assert c.verdict == "incomplete" and size in [r.key for r in c.not_evaluated]
        assert c.missing.startswith(f"no value in {where} for: ") and row(c, size).label in c.missing
        assert size in comparison_dict(c)["not_evaluated"]
    c = compare(whole, whole)
    assert c.verdict == "pass" and c.not_evaluated == [] and c.missing is None
    blurred = profile_scan(fff_model(s=8.0) if fff else flat_model(s=8.0), step=1.0, fff=fff)
    shifted = compare(whole, cut(blurred, hi=60.0))
    assert shifted.verdict == "fail" and shifted.missing  # a failure stays a failure


def test_missing_is_not_the_same_as_not_defined():
    """A value that both scans lack is missing when it could have been measured, and n/a when the protocol does not
    define it for the set-up."""
    short = cut(profile_scan(flat_model(), step=1.0, fff=False), hi=101.0)  # past the 50 % level, but not down to 20 %
    c = compare(short, short)
    assert row(c, "width50").status == "pass" and row(c, "penumbra_right").status == "missing"
    assert c.verdict == "incomplete" and c.missing == ("no value in the baseline and the measurement for: "
                                                       "Penumbra right (80-20 %)")
    small = profile_scan(flat_model(e=15.0, s=2.0), step=1.0, field=30.0, fff=False)
    c = compare(small, small)  # IEC 60976 defines the flattened area from 5x5 cm
    assert row(c, "flatness").status == row(c, "symmetry").status == "n/a" and c.verdict == "pass"
    aside = profile_scan(flat_model(e=50.0, shift=30.0), step=1.0, field=100.0, fff=False)
    c = compare(aside, aside)  # the area around the axis would reach the penumbra
    assert row(c, "symmetry").status == "n/a" and c.verdict == "pass"
    centred = profile_scan(flat_model(e=50.0), step=1.0, field=100.0, fff=False)
    assert "symmetry" in [r.key for r in compare(centred, aside).not_evaluated]


def test_a_depth_dose_that_ends_early_is_incomplete():
    whole = depth_scan(PhotonPDD())
    c = compare(whole, cut(whole, hi=150.0))
    assert c.verdict == "incomplete" and [r.key for r in c.not_evaluated] == ["tpr20_10"]
    other = whole.with_meta(field_inplane_mm=200.0, field_crossplane_mm=200.0)  # TPR20,10 applies to 10x10 only
    c = compare(other, other)
    assert row(c, "tpr20_10").status == "n/a" and c.verdict == "pass"


def test_an_aerb_limit_that_cannot_be_checked_is_not_a_pass():
    """AERB gives electron profiles limits but no constancy tolerance: without a tail or an edge nothing was left to fail."""
    whole = profile_scan(flat_model(e=50.6, s=4.0), step=1.0, fff=None, field=100.0, depth=13.0, ssd=1000.0).with_meta(
        modality=Modality.ELECTRON, energy=6.0)
    assert compare(whole, whole).verdict == "pass"
    ends_early = cut(whole, -45.0, 200.0)
    for baseline in (whole, ends_early):
        c = compare(baseline, ends_early)
        assert c.verdict == "incomplete" and "penumbra_left" in [k.key for k in c.not_evaluated]
        assert c.missing.startswith("no value in the measurement for: 90-50 % separation left")
        assert not c.limit_failures and "sep90_50_left" in comparison_dict(c)["not_evaluated"]
    assert compare(ends_early, whole).verdict == "pass"  # every limit applies to the measurement, and all were checked

    depth_dose = depth_scan(ElectronPDD(r=25.0, s=3.0), modality=Modality.ELECTRON, energy=6.0, depth=100.0)
    no_tail = cut(depth_dose, 0.0, 28.0)
    assert compare(depth_dose, depth_dose).verdict == "pass"
    c = compare(depth_dose, no_tail)
    assert c.verdict == "incomplete" and c.missing == "no value in the measurement for: X-ray contamination (tail at Rp)"


def test_electron_limits_apply_at_their_depth_only():
    """AERB 2.7: the limits hold near dmax; profiles in air or deeper have wider edges by nature."""
    wide = profile_scan(ProfileModel(e=100.0, s=11.0, k2=0.0, k4=0.0, tail=0.0), step=1.0, fff=None).with_meta(
        modality=Modality.ELECTRON, energy=12.0, ssd_mm=1000.0)

    def limits(**meta):
        a = analyze(wide.with_meta(**meta))
        assert a.beam == "electron" and a.get("sep90_50_left") > 10.0
        return {k.key: k.passed for k in check_limits(a)}

    assert limits(depth_mm=28.0) == {"sep90_50_left": False, "sep90_50_right": False, "symmetry": True}
    assert limits(depth_mm=20.0)["sep90_50_left"] is False
    for depth in (None, 0.0, 5.0, 45.0):
        assert limits(depth_mm=depth) == {}, depth
    assert limits(depth_mm=28.0, energy=None) == {}
    assert limits(depth_mm=28.0, energy=20.0)["symmetry"] and limits(depth_mm=48.1, energy=20.0) == {}
    assert "sep90_50_left" not in limits(depth_mm=28.0, field_inplane_mm=60.0, field_crossplane_mm=60.0)  # small cut-out


def test_wider_fff_field_fails_ip_separation():
    ref = profile_scan(fff_model(), step=1.0)
    meas = profile_scan(fff_model(e=101.5), step=1.0)
    c = compare(ref, meas)
    r = row(c, "ip_separation")
    assert r.deviation == pytest.approx(3.0, abs=0.05) and r.status == "fail"
    assert c.verdict == "fail"
    assert c.gamma.regions["in-field"][1] == 100.0
    assert c.gamma.regions["penumbra"][1] == 100.0  # a 1.5 mm edge shift is within 2 mm DTA
    one_one = c.extra_gamma[0]
    assert one_one.criteria.dta_mm == 1.0 and one_one.regions["penumbra"][1] < 100.0


def test_symmetry_change_fails():
    ref = profile_scan(fff_model(), step=1.0)
    meas = profile_scan(fff_model(tilt=3e-4), step=1.0)  # about 5 % over the evaluated area
    c = compare(ref, meas)
    r = row(c, "symmetry")
    assert r.status == "fail" and r.deviation_unit == "% rel."


def test_percent_mode_points_versus_relative():
    ref = profile_scan(fff_model(), step=1.0)
    meas = profile_scan(fff_model(k2=4.1e-5), step=1.0)  # steeper dome: OAR at 30 mm lower
    rel = row(compare(ref, meas), "oar_minus")
    pts = row(compare(ref, meas, ComparisonOptions(percent_mode="points")), "oar_minus")
    assert rel.deviation == pytest.approx(100 * (pts.measured - pts.reference) / pts.reference)
    assert pts.deviation == pytest.approx(pts.measured - pts.reference)
    assert rel.deviation_unit == "% rel." and pts.deviation_unit == "% pts"


def test_field_size_remark_outside_aerb_field():
    s = profile_scan(fff_model(e=50.0, k2=6e-5), step=1.0, field=100.0)
    c = compare(s, s)
    assert "AERB defines this tolerance for 20x20 cm" in row(c, "ip_separation").remark
    assert row(c, "oar_minus").remark == ""


def test_setup_mismatch_is_refused_unless_forced():
    ref = profile_scan(fff_model(), step=1.0)
    meas = ref.with_meta(energy=10.0)
    with pytest.raises(NotComparable, match="energy"):
        compare(ref, meas)
    c = compare(ref, meas, force=True)
    assert c.overridden and "energy" in c.overridden[0]
    with pytest.raises(NotComparable):
        compare(ref, depth_scan(PhotonPDD()), force=True)


def test_informative_differences():
    ref = profile_scan(fff_model(), step=1.0).with_meta(detector="Chamber A", measured=datetime(2026, 1, 1))
    meas = ref.with_meta(detector="Chamber B", measured=datetime(2025, 1, 1), processing="SMOOTHED_CORR")
    blocking, info = setup_differences(ref, meas)
    assert not blocking
    text = " ".join(info)
    assert "Chamber A" in text and "older than the reference" in text and "SMOOTHED_CORR" in text
    electrons = [depth_scan(ElectronPDD()).with_meta(modality=Modality.ELECTRON, fff=None, raw={"WEDGE": name})
                 for name in ("App10x10", "App15x15")]
    assert "electron applicator differs: App10x10 vs App15x15" in setup_differences(*electrons)[1]
    assert "electron applicator" not in " ".join(setup_differences(electrons[0], electrons[0])[1])


def test_pairing():
    refs = [profile_scan(fff_model(), step=1.0, curve=Curve.INPLANE),
            profile_scan(fff_model(), step=1.0, curve=Curve.CROSSPLANE),
            depth_scan(PhotonPDD(), fff=True)]
    old = refs[0].with_meta(measured=datetime(2024, 1, 1))
    new = refs[0].with_meta(measured=datetime(2025, 6, 1))
    meas = [profile_scan(fff_model(), step=1.0, curve=Curve.CROSSPLANE), depth_scan(PhotonPDD(), fff=True),
            profile_scan(fff_model(), step=1.0, curve=Curve.INPLANE).with_meta(energy=10.0),
            profile_scan(fff_model(), step=1.0, curve=Curve.INPLANE)]
    pairs = pair_scans(refs[1:] + [old, new], meas)
    assert pairs[0].reference is refs[1]
    assert pairs[1].reference is refs[2]
    assert pairs[2].reference is None and "no matching reference" in pairs[2].notes[0]
    assert pairs[3].reference is new and "2 references match" in pairs[3].notes[0]


def test_the_nearest_baseline_is_named():
    """A 12x12 field without a baseline: the message must name the 10x10 one, not the first of the file."""
    refs = [depth_scan(PhotonPDD(), field=f) for f in (30.0, 100.0, 300.0)]
    for k, s in enumerate(refs):
        s.source, s.index = "baseline", k + 1
    note = pair_scans(refs, [depth_scan(PhotonPDD(), field=120.0)])[0].notes[0]
    assert note == f"no matching reference; nearest ({refs[1].label}) differs in: field 100x100 vs 120x120 mm"
    refs[1] = refs[1].with_meta(ssd_mm=900.0)  # two differences now
    assert "field 30x30 vs 120x120" in pair_scans(refs, [depth_scan(PhotonPDD(), field=120.0)])[0].notes[0]
    one_side = setup_differences(refs[0], refs[0].with_meta(field_crossplane_mm=50.0))[0]
    assert one_side == ["cross-plane field 30 vs 50 mm"]


def test_small_fff_measurement_follows_reference_path():
    ref = profile_scan(fff_model(e=25.0, k2=6e-5), step=0.5, field=50.0)
    meas = profile_scan(fff_model(e=25.3, k2=6e-5), step=0.5, field=50.0)
    c = compare(ref, meas)
    assert c.reference_analysis.beam == c.measured_analysis.beam == "fff-small"
    assert c.kind == "profile:fff-small"
    assert row(c, "width50").status == "pass"


def test_flattened_acceptance_limit():
    m = flat_model(k2=-1.2e-5, k4=0.0)  # horns: about 112 % at the edge of a 20x20 flattened area
    s = profile_scan(m, step=1.0, fff=False, field=200.0, depth=100.0, ssd=900.0)
    c = compare(s, s)
    flat = [k for k in c.limits if k.key == "flatness" and k.scan == "measured"]
    assert flat and not flat[0].passed
    assert c.verdict == "fail"  # an acceptance limit fails even when nothing changed


def test_depth_dose_comparison():
    ref = depth_scan(PhotonPDD(), step=1.0)
    meas = depth_scan(PhotonPDD(mu=0.0030), step=1.0)  # softer beam: PDD10 about 1.7 % lower
    c = compare(ref, meas)
    r = row(c, "pdd100")
    assert r.status == "fail" and r.deviation < -1.0  # FLATTENED_DEPTH_DOSE: +/-1 %
    assert set(c.gamma.regions) <= {"build-up", "fall-off", "tail"}


def test_tolerance_override():
    ref = depth_scan(PhotonPDD(), step=1.0)
    meas = depth_scan(PhotonPDD(mu=0.0030), step=1.0)
    tol = ToleranceSet().with_override("pdd:photon", "pdd100", 5.0)
    c = compare(ref, meas, ComparisonOptions(tolerances=tol))
    assert row(c, "pdd100").status == "pass" and "changed locally" in row(c, "pdd100").tolerance.source
    with pytest.raises(KeyError):
        ToleranceSet().with_override("pdd:photon", "nonsense", 1.0)


def test_centring_for_gamma():
    ref = profile_scan(fff_model(), step=1.0)
    meas = profile_scan(ProfileModel(shift=1.5), step=1.0)
    plain = compare(ref, meas)
    centred = compare(ref, meas, ComparisonOptions(centre_profiles=True))
    assert centred.shifts[1] == pytest.approx(1.5, abs=0.05)
    assert centred.gamma.pass_rate >= plain.gamma.pass_rate
    assert centred.gamma.maximum < 0.1


def test_export(tmp_path):
    ref = profile_scan(fff_model(), step=1.0)
    c = compare(ref, profile_scan(fff_model(e=100.5), step=1.0))
    doc = document("comparison", [comparison_dict(c)])
    text = json.dumps(doc)
    back = json.loads(text)
    assert back["items"][0]["verdict"] == c.verdict
    assert "Not a medical device" in back["disclaimer"]
    write_comparison_csv([c], tmp_path / "c.csv")
    write_gamma_curve_csv(c, tmp_path / "g.csv")
    lines = (tmp_path / "g.csv").read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("position_mm") and len(lines) == c.gamma.x.size + 1
    assert "gamma_pass_rate" in (tmp_path / "c.csv").read_text(encoding="utf-8")


def test_nan_free_json_for_missing_values():
    s = depth_scan(PhotonPDD(), step=1.0, depth=150.0)
    c = compare(s, s)
    text = json.dumps(document("comparison", [comparison_dict(c)]), allow_nan=False)
    assert '"pdd200"' in text


def test_gamma_uses_percent_of_cax():
    """Profiles are compared in percent of their own CAX value: a global output change does not affect gamma."""
    ref = profile_scan(fff_model(), step=1.0)
    louder = ref.__class__(curve=ref.curve, positions=ref.positions, values=ref.values * 1.05, meta=ref.meta)
    c = compare(ref, louder)
    assert c.gamma.maximum == pytest.approx(0.0, abs=1e-9)
    assert np.allclose(c.measured_analysis.p, c.reference_analysis.p)


# -- axis directions, off-axis lines, diagonals ----------------------------------------------------------------------
def lopsided(**meta):
    """An in-plane profile with 3 % more dose on the right."""
    return profile_scan(fff_model(tilt=3e-4), step=1.0).with_meta(**meta)


def notes(c: Comparison) -> str:
    return " ".join(c.warnings + c.setup_notes)


def test_opposite_axis_directions_are_mirrored():
    """PTW files state where positive positions point: a scan stored the other way round is turned before comparing."""
    ref = lopsided(inplane_axis="TARGET_GUN", crossplane_axis="LEFT_RIGHT")
    meas = ref.mirrored()
    assert meas.meta.inplane_axis == "GUN_TARGET" and meas.values[0] == ref.values[-1]
    c = compare(ref, meas)
    assert c.verdict == "pass" and c.gamma.maximum == pytest.approx(0.0, abs=1e-9)
    assert "the measurement was mirrored" in notes(c) and "TARGET_GUN" in notes(c)
    assert "fits the reference better" not in notes(c)
    cross = lopsided(inplane_axis="GUN_TARGET", crossplane_axis="LEFT_RIGHT").with_curve(Curve.CROSSPLANE)
    other = cross.with_meta(inplane_axis="TARGET_GUN")  # the axis that was not scanned does not matter
    assert "mirrored" not in notes(compare(cross, other))


def test_unstated_opposite_direction_is_noticed():
    ref = lopsided()
    c = compare(ref, ref.mirrored())
    assert c.gamma.maximum > 0.3 and "with left and right exchanged the measurement fits the reference better" in notes(c)
    one = compare(lopsided(inplane_axis="TARGET_GUN"), ref)
    assert "stated for only one scan (TARGET_GUN)" in notes(one) and "fits the reference better" not in notes(one)


def test_no_mirror_warning_without_a_reason(rng):
    symmetric = profile_scan(fff_model(), step=1.0)
    noisy = [profile_scan(fff_model(), step=1.0, noise=0.2, rng=rng) for _ in range(10)]
    changed = profile_scan(fff_model(tilt=3e-4), step=1.0)  # a real asymmetry against a symmetric baseline
    for meas in [symmetric.mirrored(), changed, *noisy]:
        assert "fits the reference better" not in notes(compare(symmetric, meas))


def test_mirrored_scan():
    s = lopsided(collimator_offset_inplane_mm=10.0, inplane_axis="GUN_TARGET")
    m = s.mirrored()
    assert m.positions[0] == -s.positions[-1] and (m.meta.collimator_offset_inplane_mm, m.meta.inplane_axis) == (
        -10.0, "TARGET_GUN")
    assert s.mirrored(relabel=False).meta.inplane_axis == "GUN_TARGET"  # the statement in the file was wrong
    back = m.mirrored()
    assert np.array_equal(back.positions, s.positions) and np.array_equal(back.values, s.values) and back.meta == s.meta
    with pytest.raises(ValueError, match="no left and right"):
        depth_scan(PhotonPDD()).mirrored()


def test_off_axis_lines_are_paired_by_position():
    base = profile_scan(fff_model(), step=1.0, curve=Curve.CROSSPLANE)
    refs = [base.with_meta(offaxis_inplane_mm=v) for v in (-40.0, 0.0, 40.0)]
    pairs = pair_scans(refs, [base.with_meta(offaxis_inplane_mm=40.0), base.with_meta(offaxis_inplane_mm=20.0)])
    assert pairs[0].reference is refs[2]
    assert pairs[1].reference is None and "in-plane off-axis position" in pairs[1].notes[0]
    along = base.with_meta(offaxis_crossplane_mm=5.0)  # an offset along the scanned axis is not a different line
    assert setup_differences(refs[1], along)[0] == []
    # the same line in a file whose in-plane axis runs the other way
    a, b = refs[2].with_meta(inplane_axis="TARGET_GUN"), refs[0].with_meta(inplane_axis="GUN_TARGET")
    assert setup_differences(a, b)[0] == [] and setup_differences(a, refs[2].with_meta(inplane_axis="GUN_TARGET"))[0]


def test_asymmetric_fields_are_paired_by_their_centre():
    s = profile_scan(fff_model(), step=1.0)
    blocking, _ = setup_differences(s, s.with_meta(collimator_offset_inplane_mm=20.0))
    assert blocking == ["in-plane field centre 0 vs 20 mm"]
    off_axis_pdd = depth_scan(PhotonPDD()).with_meta(offaxis_crossplane_mm=50.0)
    assert "cross-plane off-axis position 0 vs 50 mm" in setup_differences(depth_scan(PhotonPDD()), off_axis_pdd)[0]


def test_diagonals():
    d = profile_scan(fff_model(e=140.0, tilt=2e-4), step=1.0, curve=Curve.DIAGONAL)
    first, second = d.with_meta(diagonal="FIRST_DIAGONAL"), d.with_meta(diagonal="SECOND_DIAGONAL")
    assert setup_differences(first, second)[0] == ["diagonal FIRST_DIAGONAL vs SECOND_DIAGONAL"]
    a45, m45 = d.with_meta(scan_angle_deg=45.0), d.with_meta(scan_angle_deg=-45.0)
    assert setup_differences(a45, m45)[0] == ["direction of the diagonal 45 vs -45 deg"]
    assert setup_differences(a45, d.with_meta(scan_angle_deg=45.8))[0] == []
    turned = a45.mirrored()  # the same line scanned from the other end
    assert turned.meta.scan_angle_deg == -135.0 and setup_differences(a45, turned)[0] == []
    c = compare(a45, turned)
    assert c.gamma.maximum == pytest.approx(0.0, abs=1e-9) and "mirrored" in notes(c)
    assert c.measured.meta.scan_angle_deg == 45.0
    # one axis reversed: +45 deg in one file is -45 deg in the other
    x, y = a45.with_meta(inplane_axis="TARGET_GUN"), m45.with_meta(inplane_axis="GUN_TARGET")
    assert setup_differences(x, y)[0] == []
    assert any("make sure that it is the same diagonal" in n for n in setup_differences(d, a45)[1])


def test_gantry_and_collimator_angles_are_reported():
    s = profile_scan(fff_model(), step=1.0).with_meta(gantry_deg=0.0, collimator_deg=0.0)
    blocking, info = setup_differences(s, s.with_meta(gantry_deg=90.0, collimator_deg=0.2))
    assert blocking == [] and info == ["gantry angle differs: 0 vs 90 deg"]


def test_acceptance_limits_only_for_scans_through_the_beam_axis():
    s = profile_scan(flat_model(), step=1.0, fff=False)
    keys = {c.key for c in check_limits(analyze(s))}
    assert keys == {"flatness", "symmetry"}
    assert check_limits(analyze(s.with_meta(offaxis_crossplane_mm=40.0))) == []
    # a 30x30 field is 424 mm along its diagonal, but it is still a "5x5 to 30x30" field
    big = profile_scan(flat_model(e=212.0), step=1.0, fff=False, field=300.0, curve=Curve.DIAGONAL)
    assert next(c.limit.text for c in check_limits(analyze(big)) if c.key == "flatness") == "<= 106"


def test_scan_info_lists_the_geometry():
    s = profile_scan(fff_model(), step=1.0).with_meta(offaxis_crossplane_mm=20.0, inplane_axis="GUN_TARGET")
    info = scan_info(s)
    assert info["offaxis_mm"] == {"inplane": 0.0, "crossplane": 20.0} and info["axis_direction"] == "GUN_TARGET"
    assert "off axis 0/20 mm" in info["description"] and json.dumps(info)
