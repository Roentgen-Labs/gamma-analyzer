"""Text exports of OmniPro-Accept (versions 6 and 7/8), the IBA scan table and the Sun Nuclear 3D SCANNER.

The snippets are written for these tests; only their layout follows the public example files (docs/VALIDATION.md).
"""

from datetime import datetime

import pytest

from gamma_analyzer import Curve, Modality, read_text
from gamma_analyzer.readers.detect import sniff


def warned(scan_or_file, text: str) -> bool:
    return any(text in w for w in scan_or_file.warnings)


# -- OmniPro-Accept 7/8 ----------------------------------------------------------------------------------------------
def v7(rows, date="22/05/2021 11:05:56", **changes):
    keys = {"Clinic": "City Hospital", "Address": "1 Main Street", "Telephone": "555 0100", "Email": "a@b.example",
            "Operator": "J. Doe", "Radiation device": "Unit 1 Accelerator", "Energy": "6 MV", "Field detector": "CC13",
            "SAD": "1000 mm", "SSD": "900 mm", "Field size": "100 x 200 mm", "Scan type": "Beam"} | changes
    body = "\n".join(f"{k}:\t{v}" for k, v in keys.items())
    return (f"{date}\n{body}\nPoints [mm]:\nInline\tCrossline\tDepth\tNormalized field\tCurrent field\tRatio\n"
            + "\n".join("\t".join(row) for row in rows) + "\n")


PROFILE = [("0,0", f"{t},0", "100,0", f"{4900 - abs(t)},5", "1500", f"{99 - abs(t) / 10}".replace(".", ","))
           for t in (-20, -10, 0, 10, 20)]


def test_version_7():
    fr = read_text(v7(PROFILE))
    assert sniff(v7(PROFILE)) == "omnipro-text" and fr.format == "IBA OmniPro-Accept text" and fr.warnings == []
    s = fr.scans[0]
    m = s.meta
    assert s.curve is Curve.CROSSPLANE and s.positions.tolist() == [-20, -10, 0, 10, 20]
    assert s.values.tolist() == [97.0, 98.0, 99.0, 98.0, 97.0]  # the ratio, not the field signal
    assert (m.machine, m.modality, m.energy, m.fff) == ("Unit 1", Modality.PHOTON, 6.0, None)
    assert (m.sad_mm, m.ssd_mm, m.depth_mm, m.detector) == (1000.0, 900.0, 100.0, "CC13")
    assert (m.field_inplane_mm, m.field_crossplane_mm) == (100.0, 200.0) and warned(s, "read as 100 mm in-plane x 200 mm")
    assert m.measured == datetime(2021, 5, 22, 11, 5, 56) and m.inplane_axis is m.crossplane_axis is None


def test_contact_details_are_not_kept():
    s = read_text(v7(PROFILE)).scans[0]
    kept = " ".join(f"{k} {v}" for k, v in s.meta.raw.items()).lower()
    assert not any(word in kept for word in ("hospital", "main street", "555", "example", "doe"))


def test_version_7_without_reference_chamber():
    s = read_text(v7([(*row[:5], "0,7") for row in PROFILE])).scans[0]
    assert s.values.tolist() == [4880.5, 4890.5, 4900.5, 4890.5, 4880.5] and warned(s, "the field signal alone is used")


def test_version_7_several_curves_and_electrons():
    depth = [("0,0", "0,0", f"{z},0", "1", "1", f"{100 - z}") for z in (0, 10, 20, 30)]
    text = v7(PROFILE) + v7(depth, date="06/12/2012 14:46:31", Energy="9 MeV", Quantity="Ionization") + v7(
        [(row[1], row[1], *row[2:]) for row in PROFILE])
    first, second, third = read_text(text).scans
    assert [first.index, second.index, third.index] == [1, 2, 3]
    assert second.curve is Curve.PDD and second.meta.modality is Modality.ELECTRON and second.meta.ionisation
    assert second.meta.measured is None and warned(second, "could be day/month or month/day")
    assert third.curve is Curve.DIAGONAL and third.meta.scan_angle_deg == pytest.approx(45.0)


def test_version_7_fan_line_is_skipped():
    fr = read_text(v7([("0,0", f"{z / 10}", f"{z}", "1", "1", "50") for z in (0, 100, 200, 300)]) + v7(PROFILE))
    assert len(fr.scans) == 1 and warned(fr, "curve 1 (Beam): depth and lateral position change together")


# -- OmniPro-Accept 6 ------------------------------------------------------------------------------------------------
V6 = """Clinic:\tCity Hospital
Address\t1 Main Street
Radiation device\tU02
Energy\t6 MV Photon
Gantry\t0 \u00b0 (0\u00b0: up)
SSD, SAD [cm]:\t90\t100
Field size [cm x cm]:\t10 x 20
Field position inline (min, max) [cm]:\t-5\t5
Field position crossline (min, max) [cm]:\t-5\t15
Measurement time:\t2020-03-04 10:11:12
CurveType:\tCrossline Profile
Points [cm]:\tInline\tCrossline\tDepth\tRelative Dose
\t0.0\t-2.0\t10.0\t97.0
\t0.0\t-1.0\t10.0\t99.0
\t0.0\t0.0\t10.0\t100.0
\t0.0\t1.0\t10.0\t99.5
\t0.0\t2.0\t10.0\t98.0
"""


def test_version_6():
    fr = read_text(V6)
    s = fr.scans[0]
    m = s.meta
    assert s.curve is Curve.CROSSPLANE and s.positions.tolist() == [-20, -10, 0, 10, 20] and m.depth_mm == 100.0
    assert s.values.tolist() == [97.0, 99.0, 100.0, 99.5, 98.0]
    assert (m.machine, m.modality, m.energy, m.ssd_mm, m.sad_mm) == ("U02", Modality.PHOTON, 6.0, 900.0, 1000.0)
    assert (m.field_inplane_mm, m.field_crossplane_mm) == (100.0, 200.0) and m.gantry_deg == 0.0
    assert (m.collimator_offset_inplane_mm, m.collimator_offset_crossplane_mm) == (0.0, 50.0)  # jaws -5 and +15 cm
    assert m.measured == datetime(2020, 3, 4, 10, 11, 12)
    assert not any("Hospital" in v or "Street" in v for v in m.raw.values())


def test_version_6_quantity_wedge_and_missing_points():
    text = V6.replace("CurveType:", "Quantity:\tCharge\nWedge:\t45 IN\nCurveType:")
    s = read_text(text).scans[0]
    assert warned(s, "the file holds 'Charge', not dose") and s.meta.wedge_angle == 45.0 and warned(s, "gamma only")
    empty = read_text(V6.split("\t0.0\t-2.0")[0])
    assert empty.scans == [] and warned(empty, "no data points")


# -- IBA scan table (CSV) --------------------------------------------------------------------------------------------
IBA_CSV = """ScanColor,ScanType,RadiationType,Energy,Medium,FieldSize
"Color [A=255, R=0, G=0, B=255]",Crossline,Photons,15,Water,"10, 20"
,Crossline(cm),Inline(cm),Depth(cm),Dose(%)
,-2,0,5,97
,-1,0,5,99
,0,0,5,100
"Color [A=255, R=255, G=0, B=0]",Depth,Electrons,9,Water,"10, 10"
,Crossline(cm),Inline(cm),Depth(cm),Dose(%)
,0,0,0,80
,0,0,1,95
,0,0,2,100
,0,0,3,oops
"""


def test_iba_csv():
    fr = read_text(IBA_CSV)
    assert fr.format == "IBA scan table (CSV)"
    a, b = fr.scans
    assert a.curve is Curve.CROSSPLANE and a.positions.tolist() == [-20, -10, 0] and a.meta.depth_mm == 50.0
    assert (a.meta.modality, a.meta.energy) == (Modality.PHOTON, 15.0)
    assert (a.meta.field_inplane_mm, a.meta.field_crossplane_mm) == (100.0, 200.0)
    assert a.meta.ssd_mm is None and warned(a, "the SSD is not in the file")
    assert b.curve is Curve.PDD and b.meta.modality is Modality.ELECTRON and b.positions.tolist() == [0, 10, 20]
    assert warned(b, "1 lines not understood")


# -- Sun Nuclear 3D SCANNER ------------------------------------------------------------------------------------------
SNC = """BEGIN SCAN
Institution\tCity Hospital
Operator\tJ. Doe
Scan Date\t5/22/2021
Delivery System\tUnit 1
Summary Beam Type\tPhoton
Summary Energy (MV/MeV)\t6.00
Summary FieldSize X (cm)\t20.00
Summary FieldSize Y (cm)\t10.00
Source to Surface Distance (cm)\t90.0
Gantry Angle (deg)\t0.0
BEGIN DOSE TABLE
Action\tInitial Scan
X (cm)\tY (cm)\tZ (cm)\tRelative Dose (%)
-2.0\t0.0\t10\t90
0.0\t0.0\t10\t100
2.0\t0.0\t10\t91
END DOSE TABLE
BEGIN DOSE TABLE
Action\tSmooth
X (cm)\tY (cm)\tZ (cm)\tRelative Dose (%)
-2.0\t0.0\t10\t90.5
0.0\t0.0\t10\t100
2.0\t0.0\t10\t90.8
END DOSE TABLE
END SCAN
"""


def test_sun_nuclear():
    fr = read_text(SNC)
    assert sniff(SNC) == "snc" and fr.format == "Sun Nuclear 3D SCANNER text"
    s = fr.scans[0]
    m = s.meta
    assert s.curve is Curve.CROSSPLANE and s.positions.tolist() == [-20, 0, 20] and m.depth_mm == 100.0
    assert s.values.tolist() == [90.5, 100.0, 90.8] and warned(s, "2 dose tables") and warned(s, "'Smooth'")
    assert (m.machine, m.modality, m.energy, m.ssd_mm, m.gantry_deg) == ("Unit 1", Modality.PHOTON, 6.0, 900.0, 0.0)
    assert (m.field_inplane_mm, m.field_crossplane_mm) == (100.0, 200.0)  # Y is the in-plane size
    assert m.measured == datetime(2021, 5, 22)
    assert not {"Institution", "Operator"} & set(m.raw)


def test_sun_nuclear_scan_without_table():
    empty = "BEGIN SCAN\nSummary Beam Type\tPhoton\nEND SCAN\n"
    fr = read_text(empty + SNC)
    assert len(fr.scans) == 1 and warned(fr, "scan 1: no dose table")
