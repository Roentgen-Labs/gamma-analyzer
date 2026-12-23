"""The readers and the analysis on beam scans that other people have published (docs/VALIDATION.md).

The files are not part of this repository; without them these tests are skipped. To get them (7 MB):

    python tools/fetch_public_data.py --varian      (without --varian: only the files that are not Varian's own data)
"""

import importlib.util
import sys
from functools import cache
from pathlib import Path

import numpy as np
import pytest

from gamma_analyzer import ComparisonOptions, analyze, compare, read_file
from gamma_analyzer.model import Modality, Scan
from gamma_analyzer.profiles import analyze_profile

TESTS = Path(__file__).parent
ROOT = TESTS / "data" / "public"
pytestmark = pytest.mark.skipif(not ROOT.is_dir(), reason="no public data: run python tools/fetch_public_data.py")

PYMCC, BISTRO, BEAMSCHEME = "pymcc/pymcc/testfiles_mcc/", "bistromath/output/", "beamscheme/TestFiles/"
VARIAN = "truebeam/references/TB_RepresentativeData_Eclipse/W2CAD/"
FFF6, FFF10 = VARIAN + "6FFF/6X FFFOpen_PRF_sorted.ASC", VARIAN + "10FFF/10X FFF_Open_PRF_sorted.ASC"
FFF6_RFA = "truebeam/rfa_W2CAD/6FFF/6X FFFOpen_PRF_sorted_rfa.ASC"
MV6, MV15 = VARIAN + "6MV/6 MV_Open_PRF_sorted.ASC", VARIAN + "15MV/15MV_Open_PRF_sorted.ASC"
PDD6 = VARIAN + "6MV/6 MV_Open_PDD_sorted.ASC"
HALCYON, UW_PDD, UW_PROFILES = "goldenbeam/MeasuredGB.txt", "mppg/P06_Open_OPD_2.ASC", "mppg/P06_Open_OPP.ASC"
MCC, W2CAD, RFA, OMNIPRO = "PTW CC-Export (mcc)", "w2CAD", "IBA RFA-300 ASCII (BDS)", "IBA OmniPro-Accept text"

#: file: (format, scans in the file, scans that can be analysed)
FILES = {
    PYMCC + "10x10FFF.mcc": (MCC, 2, 2),
    PYMCC + "30x30FFFxy.mcc": (MCC, 2, 2),
    PYMCC + "10x10xy.mcc": (MCC, 2, 2),
    PYMCC + "10x10PDD.mcc": (MCC, 1, 1),
    PYMCC + "10x10oa.mcc": (MCC, 2, 0),  # field beside the axis: the scans do not cover the axis
    PYMCC + "E6_20X20pddxy.mcc": (MCC, 3, 3),
    PYMCC + "E20_20x20pddxy.mcc": (MCC, 3, 3),
    PYMCC + "x1500.mcc": (MCC, 53, 53),
    PYMCC + "starcheck.mcc": (MCC, 16, 8),  # 8 rows of 4 chambers
    BISTRO + "selftest16_snc.snctxt": ("Sun Nuclear 3D SCANNER text", 1, 1),
    BISTRO + "selftest17_OmniPro_v7.txt": (OMNIPRO, 1, 1),
    BISTRO + "selftest18_RFA300.asc": (RFA, 10, 10),
    BISTRO + "selftest19_PTW.mcc": (MCC, 4, 4),
    BISTRO + "selftest20_OmniPro_v74.txt": (OMNIPRO, 1, 1),
    BISTRO + "selftest20_OmniPro_v74_pdd.txt": (OMNIPRO, 1, 1),
    BISTRO + "selftest22_fanline.txt": (OMNIPRO, 0, 0),
    BISTRO + "selftest25_OmniPro_v6_mm.txt": (OMNIPRO, 1, 1),
    BISTRO + "selftest26_w2CAD.asc": (W2CAD, 1, 1),
    BISTRO + "selftest28_FFF.mcc": (MCC, 1, 1),
    BISTRO + "selftest29_FFF.mcc": (MCC, 1, 1),
    BISTRO + "selftest33_FFF_p1.mcc": (MCC, 1, 1),
    BEAMSCHEME + "PTWTest20x20.mcc": (MCC, 27, 21),  # rows outside the field: no signal on the axis
    BEAMSCHEME + "X06 NONE 20X20 CR 00 BEA 140724 12'23.mcc": (MCC, 27, 27),
    UW_PDD: (W2CAD, 14, 14),
    UW_PROFILES: (W2CAD, 30, 30),
    HALCYON: (W2CAD, 35, 35),
    "dta1d/data/1D/10x10/measurements/PRF x15 MV 10x10 ssd=90 d=5cm.csv": ("IBA scan table (CSV)", 2, 2),
    "beameclipse/todosLosPDD.txt": (OMNIPRO, 30, 30),
    VARIAN + "6FFF/6X FFFOpen_PDD_sorted.ASC": (W2CAD, 8, 8),
    FFF6: (W2CAD, 40, 40),
    FFF6_RFA: (RFA, 40, 40),
    VARIAN + "10FFF/10X FFF_Open_PDD_sorted.ASC": (W2CAD, 8, 8),
    FFF10: (W2CAD, 41, 41),
    PDD6: (W2CAD, 8, 8),
    MV6: (W2CAD, 40, 40),
    VARIAN + "6MV/60/6 MV_W60U_LNG_sorted.ASC": (W2CAD, 10, 10),
    MV15: (W2CAD, 40, 40),
    VARIAN + "GGPB/06MeV_15x15.ASC": (W2CAD, 1, 1),
    VARIAN + "GGPB/09MeV_15x15.ASC": (W2CAD, 1, 1),
    VARIAN + "GGPB/22MeV_15x15.ASC": (W2CAD, 1, 1),
}

#: files that are not lists of scans, and what the message must say
REFUSED = {
    BISTRO + "selftest07.wtx": "export the scan as RFA-300 ASCII or as text",
    BEAMSCHEME + "SNCTest10x10.txt": "MapCHECK measurement is a detector map",
    VARIAN + "6FFF/6X_FFF_OF.txt": "table of output factors",
}


@cache
def load(path: str):
    if not (ROOT / path).exists():
        pytest.skip(f"{path} not downloaded")
    return read_file(ROOT / path)


def scan(path: str, index: int) -> Scan:
    return next(s for s in load(path).scans if s.index == index)


def tool(name: str):
    spec = importlib.util.spec_from_file_location(name, TESTS.parent / "tools" / f"{name}.py")
    module = sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_downloaded_file_is_tested():
    sources = tool("fetch_public_data").SOURCES
    assert {f"{name}/{path}" for name, source in sources.items() for path in source[4]} == {*FILES, *REFUSED}


# -- reading ------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("path", FILES)
def test_file_is_read_and_agrees_with_itself(path):
    """Format, number of scans and refusals are as expected, and no scan differs from itself."""
    fmt, scans, usable = FILES[path]
    result = load(path)
    assert (result.format, len(result.scans)) == (fmt, scans)
    done = 0
    for s in result.scans:
        try:
            c = compare(s, s, ComparisonOptions(extra_criteria=()))
        except ValueError as exc:
            assert any(why in str(exc) for why in ("usable samples", "is not positive", "does not cover the central axis"))
            continue
        done += 1
        assert c.gamma.pass_rate == 100.0 and c.gamma.maximum == 0.0 and not c.failures, s.label
        assert c.verdict != "incomplete" or c.missing, s.label
    assert done == usable


@pytest.mark.parametrize("path", REFUSED)
def test_what_is_not_a_scan_is_refused(path):
    if not (ROOT / path).exists():
        pytest.skip(f"{path} not downloaded")
    with pytest.raises(ValueError, match=REFUSED[path]):
        read_file(ROOT / path)


def test_fan_lines_are_skipped_with_a_reason():
    assert any("fan line" in w for w in load(BISTRO + "selftest22_fanline.txt").warnings)


def test_w2cad_and_rfa300_hold_the_same_scans():
    """Varian's 6 MV FFF profiles in w2CAD, and converted to RFA-300 ASCII by somebody else."""
    a, b = load(FFF6).scans, load(FFF6_RFA).scans
    for s, t in zip(a, b, strict=True):
        assert s.curve is t.curve and s.meta.field_inplane_mm == t.meta.field_inplane_mm
        assert s.meta.field_crossplane_mm == t.meta.field_crossplane_mm and s.meta.depth_mm == t.meta.depth_mm
        np.testing.assert_allclose(s.positions, t.positions, atol=0.051)
        np.testing.assert_allclose(s.values / s.values.max(), t.values / t.values.max(), atol=2e-4)


# -- values that others have published or calculated --------------------------------------------------------------
#: results that the pymcc project gives for its own files
PUBLISHED = [
    (PYMCC + "10x10PDD.mcc", 1, {"pdd100": 67.119, "pdd200": 38.524, "tpr20_10": 0.66720, "surface_dose": 47.713}),
    (PYMCC + "E6_20X20pddxy.mcc", 1, {"r80": 19.986, "r50": 23.788}),
    (PYMCC + "E6_20X20pddxy.mcc", 2, {"width50": 204.024, "centre50": 0.317}),
    (PYMCC + "E6_20X20pddxy.mcc", 3, {"width50": 203.394, "centre50": 0.499}),
    (PYMCC + "starcheck.mcc", 15, {"width50": 276.497, "centre50": -1.750}),
    (PYMCC + "starcheck.mcc", 16, {"width50": 275.696, "centre50": 0.128}),
]
#: tolerances for these: percent, a ratio, mm
CLOSE = {"pdd100": 0.02, "pdd200": 0.02, "tpr20_10": 0.0005, "surface_dose": 0.02, "r80": 0.05, "r50": 0.05,
         "width50": 0.15, "centre50": 0.05}


@pytest.mark.parametrize("path,index,values", PUBLISHED)
def test_published_results(path, index, values):
    a = analyze(scan(path, index))
    for key, value in values.items():
        assert a.get(key) == pytest.approx(value, abs=CLOSE[key]), key


def test_practical_range_against_the_published_one():
    """pymcc gives 29.795 mm. Rp depends on how the steepest tangent is found, which its README does not say."""
    assert analyze(scan(PYMCC + "E6_20X20pddxy.mcc", 1)).get("rp") == pytest.approx(29.795, abs=0.25)


@pytest.mark.parametrize("field_mm,rate,largest", [(30, 100.0, 0.986), (40, 100.0, 0.579), (60, 100.0, 0.704),
                                                   (80, 100.0, 0.718), (100, 100.0, 0.459), (200, 100.0, 0.330),
                                                   (300, 100.0, 0.850), (400, 99.71, 1.408)])
def test_gamma_of_two_linacs_equals_pymedphys(field_mm, rate, largest):
    """6 MV depth doses of two clinics; 2 %/2 mm global. The numbers are those of PyMedPhys 0.41 with a 0.02 mm search."""
    pair = [next(s for s in load(p).scans if s.meta.field_inplane_mm == s.meta.field_crossplane_mm == field_mm)
            .with_meta(energy=6.0, fff=False) for p in (PDD6, UW_PDD)]
    c = compare(*pair)
    assert c.gamma.pass_rate == pytest.approx(rate, abs=0.01)
    assert c.gamma.maximum == pytest.approx(largest, abs=0.002)


# -- the results of this program: they must not change unnoticed ----------------------------------------------------
FFF_KEYS = ("ip_left", "ip_right", "ip_separation", "penumbra_left", "penumbra_right", "x90_width", "x75_width",
            "x60_width", "symmetry")
FLAT_KEYS = ("width50", "penumbra_left", "penumbra_right", "flatness", "symmetry")
ELECTRON_KEYS = ("r100", "r90", "r80", "r50", "rp", "dx")
PHOTON_KEYS = ("dmax", "pdd50", "pdd100", "pdd200", "tpr20_10")
RESULTS = [
    # PTW mcc, 10 MV FFF, 10 cm deep at SSD 90 cm: the field size is the set-up
    (PYMCC + "10x10FFF.mcc", 1, FFF_KEYS, (-49.820, 49.572, 99.392, 5.596, 5.582, 57.877, 90.614, 96.990, 101.203)),
    (PYMCC + "10x10FFF.mcc", 2, FFF_KEYS, (-49.897, 49.685, 99.582, 5.045, 4.951, 57.844, 91.096, 97.478, 100.256)),
    (PYMCC + "30x30FFFxy.mcc", 1, FFF_KEYS, (-149.388, 149.595, 298.982, 7.724, 7.914, 64.612, 130.018, 209.278, 100.431)),
    (PYMCC + "30x30FFFxy.mcc", 2, FFF_KEYS, (-149.635, 149.505, 299.140, 6.929, 6.916, 65.108, 130.511, 209.677, 100.294)),
    (BISTRO + "selftest28_FFF.mcc", 1, FFF_KEYS,
     (-149.740, 150.360, 300.100, 7.760, 7.546, 90.428, 176.841, 266.397, 101.361)),
    (BISTRO + "selftest29_FFF.mcc", 1, FFF_KEYS,
     (-100.138, 99.655, 199.793, 8.028, 8.205, 113.871, 187.291, 196.794, 101.253)),
    # Halcyon golden beam data, SSD 90 cm
    (HALCYON, 3, FFF_KEYS, (-99.665, 99.649, 199.315, 9.063, 9.131, 105.068, 177.789, 194.442, 100.062)),
    (HALCYON, 33, FFF_KEYS, (-49.872, 49.872, 99.744, 7.635, 7.635, 78.543, 93.827, 97.693, 100.030)),
    # TrueBeam, 10 cm deep at SSD 100 cm: 1.1 x the set-up
    (FFF6, 23, FFF_KEYS[2:], (109.640, 7.513, 7.507, 83.363, 103.562, 107.298, 100.336)),
    (FFF6, 28, FFF_KEYS[2:], (220.099, 9.098, 8.994, 109.677, 191.166, 214.765, 100.438)),
    (FFF6, 38, FFF_KEYS[2:], (439.539, 12.237, 12.337, 118.826, 235.135, 359.757, 100.136)),
    (FFF6_RFA, 28, FFF_KEYS[2:], (220.099, 9.098, 8.994, 109.677, 191.166, 214.765, 100.438)),
    (FFF10, 23, FFF_KEYS[2:], (109.268, 7.743, 7.794, 64.467, 98.837, 105.466, 100.208)),
    (FFF10, 28, FFF_KEYS[2:], (219.659, 8.839, 8.792, 70.824, 139.245, 202.626, 100.441)),
    (FFF10, 39, FFF_KEYS[2:], (439.749, 10.633, 10.633, 72.827, 147.226, 239.917, 100.000)),
    (MV6, 23, FLAT_KEYS, (110.525, 6.752, 6.814, 104.822, 100.232)),
    (MV6, 28, FLAT_KEYS, (221.105, 8.031, 8.104, 104.029, 100.437)),
    (MV6, 38, FLAT_KEYS, (441.882, 10.323, 10.323, 105.072, 100.000)),
    (MV15, 23, FLAT_KEYS, (110.636, 7.483, 7.493, 104.132, 100.396)),
    (MV15, 28, FLAT_KEYS, (221.099, 8.366, 8.410, 103.200, 100.298)),
    # other formats and detectors
    (PYMCC + "10x10xy.mcc", 1, FLAT_KEYS, (100.290, 5.184, 5.215, 104.042, 100.783)),
    (PYMCC + "10x10xy.mcc", 2, FLAT_KEYS, (100.770, 4.648, 4.506, 103.670, 100.517)),
    (BISTRO + "selftest16_snc.snctxt", 1, FLAT_KEYS, (419.816, 8.027, 8.058, 102.176, 100.488)),
    (BISTRO + "selftest17_OmniPro_v7.txt", 1, FLAT_KEYS, (221.466, 5.852, 5.778, 104.615, 101.970)),
    (BISTRO + "selftest18_RFA300.asc", 2, FLAT_KEYS, (421.076, 7.052, 7.068, 101.912, 100.670)),
    (BISTRO + "selftest18_RFA300.asc", 5, FLAT_KEYS, (None,) * 5),  # 20 cm deep: the scan ends inside the field
    ("dta1d/data/1D/10x10/measurements/PRF x15 MV 10x10 ssd=90 d=5cm.csv", 1, FLAT_KEYS,
     (95.317, 6.932, 6.806, 104.426, 100.658)),
    (PYMCC + "starcheck.mcc", 4, ("width50", "flatness", "symmetry"), (200.143, 103.201, 100.486)),
    (VARIAN + "6MV/60/6 MV_W60U_LNG_sorted.ASC", 1, ("width50",), (405.827,)),
    # depth doses
    (VARIAN + "6FFF/6X FFFOpen_PDD_sorted.ASC", 5, PHOTON_KEYS, (13.190, 84.509, 63.460, 34.688, 0.633)),
    (VARIAN + "10FFF/10X FFF_Open_PDD_sorted.ASC", 5, PHOTON_KEYS, (21.574, 90.305, 70.995, 43.017, 0.708)),
    (PDD6, 5, PHOTON_KEYS, (13.978, 86.010, 66.312, 38.049, 0.667)),
    (UW_PDD, 2, PHOTON_KEYS, (14.942, 86.484, 67.086, 38.891, 0.674)),
    (PYMCC + "E6_20X20pddxy.mcc", 1, ELECTRON_KEYS, (13.472, 18.167, 19.998, 23.792, 29.639, 0.895)),
    (PYMCC + "E20_20x20pddxy.mcc", 1, ELECTRON_KEYS, (25.689, 61.074, 69.443, 83.409, 99.919, 5.828)),
    (VARIAN + "GGPB/06MeV_15x15.ASC", 1, ELECTRON_KEYS, (12.547, 17.333, 19.270, 23.531, 29.723, 0.900)),
    (VARIAN + "GGPB/09MeV_15x15.ASC", 1, ELECTRON_KEYS, (20.302, 27.415, 30.111, 35.759, 43.748, 1.431)),
    (VARIAN + "GGPB/22MeV_15x15.ASC", 1, ELECTRON_KEYS, (23.993, 62.034, 71.730, 87.866, 105.710, 7.560)),
    ("beameclipse/todosLosPDD.txt", 3, ELECTRON_KEYS, (26.759, 38.056, 41.874, 49.147, 60.038, 1.989)),
]


@pytest.mark.parametrize("path,index,keys,values", RESULTS)
def test_results_do_not_change(path, index, keys, values):
    s = scan(path, index)
    a = analyze(s.with_meta(fff=True) if path in (FFF6, FFF6_RFA, FFF10) else s)
    assert [None if (v := a.get(k)) is None else round(v, 3) for k in keys] == pytest.approx(list(values), abs=0.011)


# -- finding a change: what the program is for ----------------------------------------------------------------------
STUDY = tool("validation_study")


@pytest.mark.parametrize("drift", STUDY.DRIFTS, ids=lambda d: d.what)
def test_a_known_change_of_a_real_scan_is_reported(drift):
    """A field 1 or 2.5 mm wider, a tilted beam, another energy: the size of the change and the verdict must be right."""
    before = scan(drift.path, drift.index)
    exact, reported = drift.run(noise_pct=0.0)
    expected = drift.applied
    if expected is None:  # the symmetry ratio of the scan after the change, calculated here
        half = exact.reference_analysis.get("evaluated_halfwidth")
        x, t = np.sort(before.positions), np.linspace(0.0, half, 5001)
        y = before.values[np.argsort(before.positions)] * (1 + drift.tilt_per_mm * x)
        ratio = np.interp(t, x, y) / np.interp(-t, x, y)
        expected = 100.0 * float(np.maximum(ratio, 1 / ratio).max()) - exact.reference_analysis.get("symmetry")
    assert reported == pytest.approx(expected, abs=0.03)
    noisy, reported = drift.run()  # measured again, with 0.1 % noise
    assert reported == pytest.approx(expected, abs=0.3 if drift.key == "symmetry" else 0.1)
    assert exact.verdict == noisy.verdict == drift.verdict
    assert noisy.gamma.pass_rate == 100.0  # gamma 2 %/2 mm sees none of these


# -- statements about many scans ------------------------------------------------------------------------------------
def test_field_size_of_fff_beams_is_the_collimator_setting():
    """AERB: the distance of the inflection points is the field size. 59 profiles from four sources, 10x10 to 40x40."""
    off = []
    for path in (FFF6, FFF10, HALCYON, PYMCC + "30x30FFFxy.mcc", BISTRO + "selftest28_FFF.mcc"):
        for s in load(path).scans:
            if s.curve.is_profile and s.projected_field_mm and s.nominal_field_mm >= 100.0:
                off.append(analyze(s.with_meta(fff=True)).get("ip_separation") - s.projected_field_mm)
    assert len(off) == 59 and max(map(abs, off)) < 2.0 and abs(float(np.mean(off))) < 0.6


@pytest.mark.parametrize("path,fff", [(FFF6, True), (FFF10, True), (HALCYON, True), (PYMCC + "30x30FFFxy.mcc", True),
                                      (BISTRO + "selftest28_FFF.mcc", True), (MV6, False), (MV15, False),
                                      (UW_PROFILES, False), (BISTRO + "selftest18_RFA300.asc", False)])
def test_beam_type_is_never_guessed_wrong(path, fff):
    """When the file does not say FFF or flattened, the shape decides from 10x10 on, or the program says that it cannot."""
    decided = 0
    for s in load(path).scans:
        if not s.curve.is_profile or (s.nominal_field_mm or 0.0) < 100.0:
            continue
        a = analyze_profile(s.with_meta(modality=Modality.PHOTON, energy=None, fff=None))
        if any("beam type" in w and "not decidable" in w for w in a.warnings):
            continue
        assert (a.beam == "fff") is fff, s.label
        decided += 1
    assert decided >= (1 if "selftest" in path or "pymcc" in path else 5)


@pytest.mark.parametrize("path", [FFF6, FFF10, MV6, MV15, UW_PROFILES, HALCYON])
def test_no_false_alarms_on_good_scans(path):
    """Commissioning-grade profiles: no warning about noise, steps, the field width or the beam type."""
    for s in load(path).scans:
        if not s.curve.is_profile:
            continue
        a = analyze(s.with_meta(energy=10.0 if path == FFF10 else 15.0 if path == MV15 else 6.0,
                                fff=path in (FFF6, FFF10, HALCYON)))
        bad = [w for w in a.warnings if any(k in w for k in ("noise ", "step or spike", "the field measures", "has the shape of"))]
        assert not bad, f"{s.label}: {bad}"


def test_a_scan_labelled_with_the_wrong_beam_type_is_noticed():
    """selftest33: half profiles of an FFF beam in a file that says 'flattened'."""
    s = scan(BISTRO + "selftest33_FFF_p1.mcc", 1)
    assert s.meta.fff is False and any("FFF" in w for w in analyze(s).warnings)
