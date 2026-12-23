"""V7: file readers on small synthetic files with known content (spec section 9)."""

from datetime import datetime

import numpy as np
import pytest

from gamma_analyzer import Curve, Modality, read_file, read_text
from gamma_analyzer.readers.common import NotAScanLine, day_month_year, number, numbers, scan_line
from gamma_analyzer.readers.detect import decode, sniff
from gamma_analyzer.readers.mcc import parse_date


def warned(scan_or_file, text: str) -> bool:
    return any(text in w for w in scan_or_file.warnings)


# -- parts shared by the readers -------------------------------------------------------------------------------------
def test_numbers():
    assert number(" 12,5 ") == 12.5 and number("-1.5e2") == -150.0 and number(".5") == 0.5
    assert number("12.5 mm") is None and number("") is None and number(None) is None
    assert numbers("10,5 x 20.0 cm") == [10.5, 20.0] and numbers("-20\t20") == [-20.0, 20.0] and numbers("none") == []


@pytest.mark.parametrize("text,expected", [
    ("22/05/2021 11:05:56 a. m.", datetime(2021, 5, 22, 11, 5, 56)),
    ("5/22/2021 11:05:56 PM", datetime(2021, 5, 22, 23, 5, 56)),
    ("22-05-2021", datetime(2021, 5, 22)),
    ("06/06/2012", datetime(2012, 6, 6)),
])
def test_dates_with_one_possible_meaning(text, expected):
    assert day_month_year(text) == (expected, None)


@pytest.mark.parametrize("text", ["06/12/2012 14:46", "22/05/21", "31/31/2020", "yesterday"])
def test_dates_that_could_be_misread_are_not_used(text):
    date, problem = day_month_year(text)
    assert date is None and problem


def test_scan_line_kinds():
    t, zero = np.linspace(-50, 50, 11), np.zeros(11)
    y = scan_line(inplane=t, crossplane=zero, depth=zero + 100)
    assert (y.curve, y.depth_mm, y.off_axis, y.warnings) == (Curve.INPLANE, 100.0, False, [])
    x = scan_line(inplane=zero + 40, crossplane=t, depth=zero - 100)  # some programs count depth downwards
    assert (x.curve, x.depth_mm, x.offaxis_inplane_mm) == (Curve.CROSSPLANE, 100.0, 40.0) and "off axis" in x.warnings[0]
    z = scan_line(inplane=zero, crossplane=zero, depth=-np.linspace(0, 300, 11))
    assert z.curve is Curve.PDD and z.positions[-1] == 300.0 and "sign was reversed" in z.warnings[0]
    tilted = scan_line(inplane=t, crossplane=zero, depth=100 + t / 66.0)
    assert tilted.curve is Curve.INPLANE and "depth changes by 1.5 mm" in tilted.warnings[0]


def test_scan_line_diagonals():
    t, depth = np.linspace(-50, 50, 11), np.full(11, 100.0)
    for sign in (1, -1):
        d = scan_line(inplane=sign * t, crossplane=t, depth=depth)
        assert d.curve is Curve.DIAGONAL and d.angle_deg == pytest.approx(45.0 * sign)
        assert d.positions == pytest.approx(t * np.sqrt(2))  # positive towards positive cross-plane positions
    parallel = scan_line(inplane=t + 20, crossplane=t, depth=depth)
    assert (parallel.offaxis_inplane_mm, parallel.offaxis_crossplane_mm) == pytest.approx((10.0, -10.0))


@pytest.mark.parametrize("line", [
    (np.linspace(0, 40, 11), np.zeros(11), np.linspace(0, 300, 11)),  # fan line
    (np.linspace(-50, 50, 11) ** 2 / 50, np.linspace(-50, 50, 11), np.zeros(11)),  # curved
    (np.zeros(11), np.zeros(11), np.zeros(11)),  # one point
])
def test_lines_that_are_neither_profile_nor_depth_dose(line):
    with pytest.raises(NotAScanLine):
        scan_line(*line)


# -- PTW mcc ---------------------------------------------------------------------------------------------------------
def test_mcc(data):
    fr = read_file(data / "sample.mcc")
    assert fr.format.startswith("PTW")
    assert [s.curve for s in fr.scans] == [Curve.INPLANE, Curve.PDD, Curve.PROFILE]
    prof, pdd, star = fr.scans
    assert prof.positions.tolist() == [-2.0, -1.0, 0.0, 1.0, 2.0]
    assert prof.values.tolist() == pytest.approx([0.095, 0.0985, 0.1, 0.0986, 0.0951])
    assert prof.reference_signal.tolist() == pytest.approx([20.0, 20.01, 20.02, 19.99, 20.0])
    m = prof.meta
    assert (m.machine, m.modality, m.energy, m.fff) == ("TestLinac", Modality.PHOTON, 6.0, True)
    assert (m.field_inplane_mm, m.field_crossplane_mm, m.depth_mm, m.ssd_mm, m.sad_mm) == (200, 200, 100, 900, 1000)
    assert m.detector == "Test chamber (F)" and m.detector_type == "THIMBLE_CHAMBER/SEMIFLEX"
    assert m.measured == datetime(2026, 1, 5, 8, 30, 15)
    assert prof.projected_field_mm == pytest.approx(200.0)  # SSD 900 + depth 100 = SAD
    assert prof.warnings == []
    assert pdd.reference_signal is None and pdd.meta.fff is False and pdd.meta.depth_mm is None
    assert pdd.meta.processing == "SMOOTHED_CORR"
    assert any("CORRECTIONS=SMOOTHED_CORR" in w for w in pdd.warnings)
    assert star.meta.modality is Modality.ELECTRON and star.meta.fff is None
    assert any("STAR_PROFILE" in w for w in star.warnings)


def test_mcc_crlf_and_bom(data):
    raw = (data / "sample.mcc").read_text(encoding="utf-8").replace("\n", "\r\n")
    fr = read_text(decode(b"\xef\xbb\xbf" + raw.encode("utf-8")))
    assert len(fr.scans) == 3 and fr.scans[0].values.size == 5


def test_mcc_unknown_filter_and_missing_data():
    text = ("BEGIN_SCAN_DATA\n BEGIN_SCAN 1\n  MODALITY=X\n  FILTER=WEIRD\n  SCAN_CURVETYPE=PDD\n  BEGIN_DATA\n"
            "   0.0 1.0\n   1.0 2.0\n  END_DATA\n END_SCAN 1\n BEGIN_SCAN 2\n  SCAN_CURVETYPE=PDD\n  BEGIN_DATA\n"
            "  END_DATA\n END_SCAN 2\n BEGIN_SCAN 3\n  SCAN_CURVETYPE=TABLE\n  BEGIN_DATA\n   0 1\n  END_DATA\n"
            " END_SCAN 3\nEND_SCAN_DATA\n")
    fr = read_text(text)
    assert len(fr.scans) == 1
    assert fr.scans[0].meta.fff is None and any("FILTER=WEIRD" in w for w in fr.scans[0].warnings)
    assert any("no data" in w for w in fr.warnings) and any("TABLE" in w for w in fr.warnings)


def mcc(rows="-2.0 1.0\n-1.0 2.0\n0.0 3.0\n1.0 2.0\n2.0 1.0", **keys):
    """The first scan of a small mcc file with the given keys."""
    keys = {"SCAN_CURVETYPE": "CROSSPLANE_PROFILE", "MODALITY": "X"} | keys
    body = "\n".join(f"{k}={v}" for k, v in keys.items())
    return read_text(f"BEGIN_SCAN_DATA\nBEGIN_SCAN 1\n{body}\nBEGIN_DATA\n{rows}\nEND_DATA\nEND_SCAN 1\nEND_SCAN_DATA\n"
                     ).scans[0]


@pytest.mark.parametrize("text,expected", [
    ("X", Modality.PHOTON), ("CO", Modality.PHOTON), ("E", Modality.ELECTRON), ("EL", Modality.ELECTRON), ("P", None)])
def test_mcc_modality(text, expected):
    s = mcc(MODALITY=text)
    assert s.meta.modality is expected and warned(s, "MODALITY=P not recognised") is (expected is None)


def test_mcc_array_file():
    """Arrays write the number of the chamber where water-tank files have the reference signal."""
    s = mcc("-10.0 1.0 #12\n0.0 2.0 #13\n10.0 1.0 #14", SCAN_DEVICE="OCTAVIUS_1500_XDR", SCAN_DEPTH="0.00")
    assert s.values.tolist() == [1.0, 2.0, 1.0] and s.reference_signal is None
    assert s.meta.depth_mm is None and warned(s, "does not state the depth")
    assert mcc(SCAN_DEVICE="MP3", SCAN_DEPTH="0.00").meta.depth_mm == 0.0  # in-air scans in a tank frame
    assert mcc(SCAN_DEVICE="OCTAVIUS_1500_XDR", SCAN_DEPTH="50.0").meta.depth_mm == 50.0


def test_mcc_geometry():
    m = mcc(INPLANE_AXIS_DIR="GUN_TARGET", CROSSPLANE_AXIS_DIR="LEFT_RIGHT", GANTRY="0.00", COLL_ANGLE="90.0",
            SCAN_OFFAXIS_INPLANE="-40.0", COLL_OFFSET_INPLANE="0.0", COLL_OFFSET_CROSSPLANE="25.0").meta
    assert (m.inplane_axis, m.crossplane_axis, m.gantry_deg, m.collimator_deg) == ("GUN_TARGET", "LEFT_RIGHT", 0.0, 90.0)
    assert (m.offaxis_inplane_mm, m.offaxis_crossplane_mm) == (-40.0, 0.0)
    assert (m.collimator_offset_inplane_mm, m.collimator_offset_crossplane_mm) == (0.0, 25.0)
    assert mcc(INPLANE_AXIS_DIR="UPWARDS").meta.inplane_axis is None


def test_mcc_oblique_scans():
    size = {"FIELD_INPLANE": "100", "FIELD_CROSSPLANE": "100"}
    s = mcc(SCAN_ANGLE="-26.57", **size)
    assert s.curve is Curve.DIAGONAL and s.meta.scan_angle_deg == -26.57 and warned(s, "oblique scan")
    assert s.nominal_field_mm == pytest.approx(100 / np.cos(np.radians(26.57)))  # not corner to corner
    assert mcc(SCAN_CURVETYPE="INPLANE_PROFILE", SCAN_ANGLE="-26.57").meta.scan_angle_deg == pytest.approx(63.43)
    for angle in ("0.00", "90.00", "-90.0"):  # some programs write 90 for every in-plane scan
        assert mcc(SCAN_CURVETYPE="INPLANE_PROFILE", SCAN_ANGLE=angle).curve is Curve.INPLANE
    d = mcc(SCAN_DIAGONAL="SECOND_DIAGONAL", **size)
    assert d.curve is Curve.DIAGONAL and d.meta.diagonal == "SECOND_DIAGONAL"
    assert d.nominal_field_mm == pytest.approx(100 * np.sqrt(2))


def test_mcc_corrections_and_wedge():
    plain = mcc(CORRECTIONS="AIR_DENSITY_CORR;CROSSCALIB_CORR;")  # factors for the whole scan
    assert plain.meta.processing is None and plain.warnings == []
    changed = mcc(CORRECTIONS="AIR_DENSITY_CORR;SMOOTHED_CORR;SYMMETRY_CORR")
    assert changed.meta.processing == "SMOOTHED_CORR;SYMMETRY_CORR" and warned(changed, "should be processed alike")
    named = mcc(WEDGE="W45L")
    assert named.meta.wedge_angle is None and warned(named, "wedge 'W45L'")
    assert mcc(WEDGE="NONE").warnings == [] and warned(mcc(WEDGE_ANGLE="45"), "gamma only")


@pytest.mark.parametrize("name,fff", [("FFF", True), ("FF", False), ("WFF", False), ("wff", False)])
def test_mcc_filter(name, fff):
    """BeamScan exports of Elekta linacs call the flattened beam WFF, with flattening filter."""
    s = mcc(FILTER=name)
    assert s.meta.fff is fff and s.warnings == []


@pytest.mark.parametrize("name", ["App10x10", "App6x6", "7"])
def test_mcc_electron_applicator_is_not_a_wedge(name):
    """PTW software writes the electron applicator into the WEDGE entry."""
    s = mcc(MODALITY="EL", FILTER="FF", WEDGE=name)
    assert s.meta.wedge_angle is None and s.warnings == []


@pytest.mark.parametrize("text,expected", [
    ("09-Apr-2026 10:31:31", datetime(2026, 4, 9, 10, 31, 31)),
    ("13-APR-2026 15:46:12", datetime(2026, 4, 13, 15, 46, 12)),
    ("01-Dec-2025", datetime(2025, 12, 1)),
    ("nonsense", None),
])
def test_mcc_dates_do_not_depend_on_locale(text, expected):
    assert parse_date(text) == expected


# -- IBA OmniPro / RFA-300 ASCII -------------------------------------------------------------------------------------
def test_omnipro(data):
    fr = read_file(data / "omnipro_sample.asc")
    assert fr.format.startswith("IBA")
    pdd, prof = fr.scans
    assert pdd.curve is Curve.PDD
    assert pdd.positions.tolist() == [0.0, 10.0, 15.0, 20.0, 50.0, 100.0]
    assert pdd.values.tolist() == [45.0, 98.0, 100.0, 99.1, 86.4, 66.9]
    m = pdd.meta
    assert (m.modality, m.energy, m.ssd_mm, m.field_crossplane_mm, m.field_inplane_mm) == (Modality.PHOTON, 6.0,
                                                                                          1000.0, 100.0, 100.0)
    assert m.detector_type == "ION_CHAMBER" and m.measured == datetime(2026, 3, 15, 14, 5, 30)
    assert pdd.warnings == []
    assert prof.curve is Curve.INPLANE and prof.meta.depth_mm == 20.0  # X moves; the depth comes from Z
    assert prof.meta.modality is Modality.ELECTRON and prof.meta.detector_type == "SEMICONDUCTOR"
    assert warned(prof, "axes read as X = in-plane")
    assert warned(prof, "%PTS says 6 points but 5")


def rfa300(points, **codes):
    codes = {"SCN": "PRO", "FSZ": "100\t100", "BMT": "PHO\t6.0", "SSD": "1000", "PRD": "1000"} | codes
    body = "\n".join(f"%{k} \t{v}" for k, v in codes.items())
    lines = "\n".join("= \t" + "\t".join(f"{v}" for v in row) for row in points)
    return read_text(f":MSR\t1\n:SYS BDS 0\n%VNR 1.0\n{body}\n{lines}\n:EOM\n:EOF\n")


def test_omnipro_diagonal_positions():
    """Diagonal scans: signed distance along the scan line, positive towards +cross-plane (= +Y in RFA-300 files)."""
    s = rfa300([(t, -t, 100.0, 100 - abs(t)) for t in (-10.0, -5.0, 0.0, 5.0, 10.0)], SCN="DIA").scans[0]
    assert s.curve is Curve.DIAGONAL and s.meta.scan_angle_deg == pytest.approx(-45.0)
    assert s.positions == pytest.approx(np.array([10.0, 5.0, 0.0, -5.0, -10.0]) * np.sqrt(2))
    assert s.meta.depth_mm == 100.0


def test_omnipro_axes_field_size_and_decimal_commas():
    """In-plane size first; programs that write decimal commas and %PRD in mm are read as well."""
    s = rfa300([("0,0", f"{t},5", "50,0", "99,5") for t in (-10, -5, 0, 5, 10)], FSZ="400\t150", PRD="50,0",
               BMT="PHO\t6,0 (FFF)").scans[0]
    assert s.curve is Curve.CROSSPLANE and s.positions.tolist() == [-10.5, -5.5, 0.5, 5.5, 10.5]
    assert (s.meta.field_inplane_mm, s.meta.field_crossplane_mm, s.meta.depth_mm) == (400.0, 150.0, 50.0)
    assert (s.meta.energy, s.meta.fff) == (6.0, True) and s.values[0] == 99.5 and not warned(s, "%PRD")


def test_omnipro_positions_decide_what_was_scanned():
    line = [(0.0, t, 100.0, 50.0) for t in (-10.0, -5.0, 0.0, 5.0, 10.0)]
    s = rfa300(line, SCN="DPT", PRD="300").scans[0]
    assert s.curve is Curve.CROSSPLANE and warned(s, "the file calls this scan DPT") and warned(s, "%PRD 300")
    off = rfa300([(40.0, *p[1:]) for p in line]).scans[0]
    assert off.meta.offaxis_inplane_mm == 40.0 and warned(off, "off axis")
    fan = rfa300([(t, 0.0, 10 * t, 50.0) for t in (0.0, 5.0, 10.0, 15.0, 20.0)])
    assert fan.scans == [] and warned(fan, "depth and lateral position change together")


# -- w2CAD -----------------------------------------------------------------------------------------------------------
def test_w2cad(data):
    fr = read_file(data / "w2cad_sample.asc")
    assert fr.format == "w2CAD"
    pdd, prof = fr.scans
    assert pdd.curve is Curve.PDD and pdd.positions.tolist() == [0.0, 15.0, 50.0, 100.0]
    assert pdd.values.tolist() == [48.0, 100.0, 86.0, 67.0]
    assert pdd.meta.measured == datetime(2026, 3, 15)
    assert prof.curve is Curve.CROSSPLANE and prof.meta.depth_mm == 100.0
    assert prof.meta.detector_type == "DIODE"
    assert pdd.warnings == prof.warnings == []


def w2cad(points, comments="", **codes):
    body = "\n".join(f"%{k} {v}" for k, v in codes.items())
    lines = "\n".join("<" + " ".join(f"{v:+06.1f}" for v in row) + ">" for row in points)
    return read_text(f"$NUMS 001\n$STOM\n{comments}\n{body}\n{lines}\n$ENOM\n$ENOF\n")


def test_w2cad_setup():
    line = [(0.0, t, 15.0, 50.0) for t in (-20.0, -10.0, 0.0, 10.0, 20.0)]
    s = w2cad(line, "# Detector: CC 13 Field\n# machine: Unit 1 6 FFF", BMTY="PHO", ENERGY="006.00", FLSZ="400*150",
              TYPE="WLP", WDGL="60", AXIS="Y", SSD="1000", DPTH="015", PNTS="5").scans[0]
    m = s.meta
    assert s.curve is Curve.INPLANE and (m.field_inplane_mm, m.field_crossplane_mm) == (400.0, 150.0)
    assert (m.energy, m.fff, m.wedge_angle, m.detector, m.machine) == (6.0, True, 60.0, "CC 13 Field", "Unit 1 6 FFF")
    assert warned(s, "wedged field")
    odd = w2cad(line, AXIS="X", DPTH="100", PNTS="7").scans[0]
    assert odd.curve is Curve.INPLANE and odd.meta.depth_mm == 15.0
    assert warned(odd, "%AXIS X does not agree") and warned(odd, "%DPTH 100 mm") and warned(odd, "%PNTS says 7")
    assert w2cad([(5.0 * i, 0.0, 50.0 * i, 9.0) for i in range(6)]).scans == []  # fan line


def test_w2cad_depth_dose_with_the_depth_in_the_first_column():
    """Eclipse writes its open-beam depth doses like this. As a profile at depth 0 they would be nonsense."""
    points = [(t, 0.0, 0.0, 100.0 - t) for t in (0.0, 10.0, 20.0, 50.0, 100.0)]
    s = w2cad(points, BMTY="ELE", ENERGY="009.00", TYPE="MeasuredDepthDosesForOpenBeam").scans[0]
    assert s.curve is Curve.PDD and s.positions.tolist() == [0.0, 10.0, 20.0, 50.0, 100.0]
    assert s.meta.depth_mm is None and s.meta.offaxis_crossplane_mm == 0.0 and warned(s, "read as a depth dose")
    assert w2cad(points, TYPE="OPD").scans[0].curve is Curve.PDD
    assert w2cad(points, TYPE="OPP").scans[0].curve is Curve.CROSSPLANE  # half a profile, and called a profile
    across = [(t, 0.0, 0.0, 100.0 - abs(t)) for t in (-20.0, -10.0, 0.0, 10.0, 20.0)]
    assert w2cad(across, TYPE="OPD").scans[0].curve is Curve.CROSSPLANE  # there is no depth of -20 mm
    at_depth = [(t, 0.0, 50.0, 100.0 - t) for t in (0.0, 10.0, 20.0, 50.0, 100.0)]
    assert w2cad(at_depth, TYPE="OPD").scans[0].curve is Curve.CROSSPLANE


# -- generic text / CSV ----------------------------------------------------------------------------------------------
def test_csv_semicolon_decimal_comma_and_cm(data):
    fr = read_file(data / "profile_semicolon.csv")
    assert len(fr.scans) == 2
    s = fr.scans[0]
    assert s.positions.tolist() == [-10.0, -5.0, 0.0, 5.0, 10.0]  # header says cm
    assert s.values.tolist() == [97.5, 99.0, 100.0, 99.1, 97.4]
    assert s.curve is Curve.PROFILE
    assert any("set-up" in w for w in s.warnings)


def test_text_depth_dose_guess_and_override():
    text = "depth\tdose\n0\t50\n10\t100\n20\t95\n50\t85\n100\t67\n"
    assert read_text(text).scans[0].curve is Curve.PDD
    forced = read_text(text, curve=Curve.INPLANE, position_unit="cm")
    assert forced.scans[0].curve is Curve.INPLANE and forced.scans[0].positions.tolist() == [0, 100, 200, 500, 1000]
    with pytest.raises(ValueError, match="fewer than 5"):
        read_text("0\t50\n10\t100\n")


def test_text_with_no_numbers():
    with pytest.raises(ValueError):
        read_text("hello\nworld\n")


ROWS = "-20,{0}\n-10,{0}\n0,{0}\n10,{0}\n20,{0}\n"


def test_text_with_named_coordinates():
    """Tables with all three coordinates: the first column alone would be the wrong one."""
    s = read_text("Inline [mm],Crossline [mm],Depth [mm],Dose\n" + "".join(
        f"0,{t},100,{99 - abs(t)}\n" for t in (-20, -10, 0, 10, 20))).scans[0]
    assert s.curve is Curve.CROSSPLANE and s.positions.tolist() == [-20, -10, 0, 10, 20] and s.meta.depth_mm == 100.0
    assert s.values.tolist() == [79, 89, 99, 89, 79] and not warned(s, "guessed")
    xyz = read_text("X (cm);Y (cm);Z (cm);Dose\n" + "".join(f"0;0;{z};{50 + z}\n" for z in range(6))).scans[0]
    assert xyz.curve is Curve.PDD and xyz.positions[-1] == 50.0 and warned(xyz, "columns read as X = cross-plane")
    crossline = read_text("Crossline (mm),Dose\n-20,9\n-10,10\n0,10\n10,10\n20,9\n").scans[0]
    assert crossline.curve is Curve.CROSSPLANE


def test_text_units():
    rows = "\n".join(f"{t}\t{100 - t * t}" for t in (-5, -2.5, 0, 2.5, 5))
    s = read_text("Field size 10 cm\nPosition [mm]\tDose\n" + rows).scans[0]  # the column line says mm
    assert s.positions[-1] == 5.0 and not warned(s, "unit")
    unknown = read_text(rows).scans[0]
    assert warned(unknown, "millimetres assumed") and warned(unknown, "if they are in centimetres, choose cm")


def test_text_several_curves():
    fr = read_text("pos,A,B,C\n" + "\n".join(f"{t},{9 - abs(t)},7,{8 - abs(t)}" for t in (-6, -3, 0, 3, 6)))
    assert [s.meta.raw["column"] for s in fr.scans] == ["A", "C"] and warned(fr, "1 columns with one constant value")
    depths = read_text("30,50,100\n" + "\n".join(f"{t},{90 - abs(t)},{80 - abs(t)},{70 - abs(t)}" for t in (-60, -30, 0, 30, 60)))
    assert [s.meta.raw["column"] for s in depths.scans] == ["30", "50", "100"]


@pytest.mark.parametrize("text,reason", [
    (ROWS.format(1) + "\nSecond curve\n" + ROWS.format(2), "2 separate tables"),
    ("\n".join(f"{(t * 7) % 11},{t}" for t in range(12)), "does not hold positions"),
    (ROWS.format(5), "every column after the first is constant"),
    ("\n".join(",".join(str(r + c) for c in range(50)) for r in range(6)), "table with 50 columns"),
    ("3,4,5,7,10\n" + "\n".join(f"{f},0.9,0.93,0.95,0.97,{0.9 + f / 100}" for f in (3, 4, 5, 7, 10)), "output factors"),
    ("X06,60,95,100,10,10,Gy/MU,\n3,4,5,\n" + "\n".join(f"{f},0.88,0.89,0.9{f % 10}," for f in (3, 4, 5, 7, 10, 15, 20)),
     "output factors"),  # wedge factors: fewer widths than lengths
    ("3,4,5,7,10,15,20\n" + "\n".join(f"{f}," + ",".join(["0.9"] * 7) for f in (3, 4, 5, 7, 10)), "output factors"),
    ("Output factor table\n" + ROWS.format(1), "output factors is not a scan"),
    ("** MapCHECK Measured Data\n" + ROWS.format(1), "detector map"),
    ('"XYZ"\n"05-JAN-2026"\n' + ROWS.format(1), "WMS/RFAplus"),
])
def test_tables_that_would_be_misread_are_refused(text, reason):
    with pytest.raises(ValueError, match=reason):
        read_text(text)


# -- recognising files -----------------------------------------------------------------------------------------------
def test_sniffing():
    assert sniff("BEGIN_SCAN_DATA\n") == "mcc"
    assert sniff(":MSR 1\n%VNR 1.0\n") == "omnipro"
    assert sniff("$NUMS 001\n$STOM\n") == "w2cad"
    assert sniff("1,2\n3,4\n") == "text"
    assert decode("Position;Dose\n".encode("cp1252")) == "Position;Dose\n"
    assert decode("Position;Größe\n".encode("cp1252")) == "Position;Größe\n"
    assert decode("Position\tDose\n".encode("utf-16"))  # "Unicode text" of Excel == "Position\tDose\n"


@pytest.mark.parametrize("data,hint", [
    (b"PK\x03\x04rest", "save the sheet as CSV"), (b"\xd0\xcf\x11\xe0rest", "save the sheet as CSV"),
    (b"%PDF-1.7", "a PDF"), (b"\x89HDF\r\n", "HDF5"), (b"abc\x00\x01", "binary")])
def test_binary_files_are_refused_with_a_hint(data, hint):
    with pytest.raises(ValueError, match=hint):
        decode(data)


def test_missing_file():
    with pytest.raises(FileNotFoundError):
        read_file("does-not-exist.mcc")
