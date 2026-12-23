"""The PDF report and its figures (report.py, plots.py): structure, content, the command line and the CSV texts
behind the downloads. The comparisons are those of the synthetic example shipped with the app."""

import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from synthetic import cut

from gamma_analyzer import compare, pair_scans, read_file, report
from gamma_analyzer.cli import main
from gamma_analyzer.compare import ComparisonOptions, LimitCheck
from gamma_analyzer.depthdose import analyze_depth_dose
from gamma_analyzer.export import (
    analysis_csv,
    comparison_csv,
    gamma_curve_csv,
    write_analysis_csv,
    write_comparison_csv,
    write_gamma_curve_csv,
)
from gamma_analyzer.profiles import analyze_profile
from gamma_analyzer.protocols.aerb import Limit, ToleranceSet
from gamma_analyzer.report import (
    Badge,
    ReportInfo,
    Sub,
    analysis_report,
    comparison_report,
    findings,
    gamma_rows,
    limit_rows,
    limit_text,
    num,
    overall_verdict,
    parameter_rows,
    summary_rows,
    text_width_mm,
    wrap,
)

pytest.importorskip("matplotlib")

from gamma_analyzer.plots import DARK, LIGHT, analysis_png, comparison_png, key_points, pair_curves  # noqa: E402

EXAMPLES = Path(report.__file__).with_name("examples")
WHEN = datetime(2026, 12, 1, 9, 30)
PNG = b"\x89PNG\r\n\x1a\n"


def example_pairs(options: ComparisonOptions | None = None):
    pairs = pair_scans(read_file(EXAMPLES / "example_baseline.mcc").scans,
                       read_file(EXAMPLES / "example_measurement.mcc").scans)
    comparisons = [compare(p.reference, p.measured, options) for p in pairs if p.reference is not None]
    return comparisons, [p for p in pairs if p.reference is None]


@pytest.fixture(scope="module")
def example():
    return example_pairs()


def check_pdf(data: bytes) -> int:
    """Header, cross-reference offsets and trailer of a PDF; returns the page count."""
    assert data.startswith(b"%PDF-1.4\n") and data.endswith(b"%%EOF\n")
    startxref = int(re.search(rb"startxref\n(\d+)\n%%EOF\n$", data).group(1))
    xref = data[startxref:]
    assert xref.startswith(b"xref\n0 ")
    count = int(re.match(rb"xref\n0 (\d+)\n", xref).group(1))
    offsets = re.findall(rb"(\d{10}) 00000 n \n", xref)
    assert len(offsets) == count - 1
    for n, off in enumerate(offsets, 1):
        assert data[int(off):].startswith(b"%d 0 obj" % n), n
    pages = int(re.search(rb"/Type /Pages\s+/Kids \[[^\]]*\]\s+/Count (\d+)", data).group(1))
    assert len(re.findall(rb"/Type /Page[^s]", data)) == pages
    return pages


@pytest.fixture
def drawn(monkeypatch) -> list[str]:
    """The text drawn on the pages of the next report (the PDF itself stores glyph numbers, not searchable text)."""
    texts: list[str] = []
    finish = report.Doc.finish

    def capture(doc, subject):
        data = finish(doc, subject)
        for fig in doc.pages:
            texts.extend(t.get_text() for t in fig.texts)
            for ax in fig.axes:
                texts.extend(t.get_text() for t in ax.texts)
                if ax.get_legend():
                    texts.extend(t.get_text() for t in ax.get_legend().get_texts())
        return data

    monkeypatch.setattr(report.Doc, "finish", capture)
    return texts


# -- text helpers ------------------------------------------------------------------------------------------------
def test_numbers_use_typographic_signs():
    assert num(None) == num(float("nan")) == "\u2013"
    assert num(-1.234) == "\u22121.23" and num(2.5, 1, signed=True) == "+2.5"
    assert num(-0.004) == "0.00" and num(-0.004, signed=True) == "+0.00"  # never "-0.00"
    assert limit_text("-1 to 1") == "\u22121 to 1"
    assert limit_text("<= 3") == "\u2264 3" and limit_text(">= 95") == "\u2265 95"


def test_wrap_fits_the_width():
    text = "The separation of the inflection points differs from the baseline by more than the tolerance. " * 6
    lines = wrap(text, 60.0, 8.0)
    assert len(lines) > 5 and " ".join(lines) == text.strip()
    assert all(text_width_mm(line, 8.0) <= 60.0 for line in lines)
    long = wrap("x" * 400, 30.0, 8.0, bold=True)  # a word longer than the line is broken
    assert "".join(long) == "x" * 400 and all(text_width_mm(line, 8.0, True) <= 30.0 for line in long)
    assert text_width_mm("WWW", 10.0) > text_width_mm("iii", 10.0) > 0


# -- table contents ----------------------------------------------------------------------------------------------
def test_rows_of_the_failing_comparison(example):
    comparisons, _ = example
    c = comparisons[0]
    assert c.verdict == "fail" and c.gamma_ok
    checked, other = parameter_rows(c)
    assert len(checked) == sum(r.tolerance is not None for r in c.rows) and other
    ip = next(row for row in checked if row[0].main.startswith("Separation of IPL and IPR"))
    assert ip[4] == "+2.98 mm" and ip[5] == "\u00b12 mm" and ip[6] == Badge("fail", "FAIL")
    assert "AERB QA format 6.8" in ip[0].sub
    text = findings(c)
    assert len(text) == 2 and all("(tolerance \u00b12 mm)" in f for f in text)

    regions, rows = gamma_rows(c)
    assert regions == list(c.gamma.regions) and len(rows) == 1 + len(c.extra_gamma)
    assert rows[0][0] == Sub(c.gamma.criteria.label, "action level \u2265 95 % of points")
    assert rows[0][1] == "100.0 %" and rows[0][-1] == Badge("pass", "pass")
    assert all(r[-1] == Badge(None, "info") for r in rows[1:])

    summary = summary_rows(comparisons)
    assert [r[-1] for r in summary] == [Badge("fail", "FAIL")] + [Badge("pass", "pass")] * 3
    assert summary[0][4] == "; ".join(text) and summary[1][4] == "none"


def test_limit_rows_mark_the_measurement_and_the_baseline_differently():
    limit = Limit("symmetry", None, 3.0, "AERB QA format 2.6.3", "flattened")
    rows = limit_rows([LimitCheck("measured", "symmetry", "Symmetry", 3.4, limit, False),
                       LimitCheck("reference", "symmetry", "Symmetry", 3.2, limit, False),
                       LimitCheck("measured", "symmetry", "Symmetry", 1.2, limit, True),
                       LimitCheck("measured", "symmetry", "Symmetry", None, limit, None)])
    assert [r[0] for r in rows] == ["Measured", "Baseline", "Measured", "Measured"]
    assert [r[-1] for r in rows] == [Badge("fail", "OUTSIDE"), Badge("warn", "outside"), Badge("pass", "within"),
                                     Badge("warn", "not measured")]
    assert rows[0][2] == "3.40" and rows[0][3] == "\u2264 3"
    assert len(limit_rows([LimitCheck("measured", "s", "S", 1.0, limit, True)], with_scan=False)[0]) == 5


# -- reports -----------------------------------------------------------------------------------------------------
def test_comparison_report_structure_and_content(example, drawn):
    comparisons, unpaired = example
    info = ReportInfo(institution="Clinic (A) \u2013 \u00e9t\u00e9", measured_by="A. Physicist",
                      comments="Monthly beam data check.", created=WHEN)
    data = comparison_report(comparisons, unpaired, info)
    pages = check_pdf(data)
    assert pages >= 1 + len(comparisons)
    assert b"/Title (Beam data constancy check)" in data and b"/Creator (gamma-analyzer " in data
    assert re.search(rb"/CreationDate \(D:\d{14}Z\)", data)  # UTC: see Doc.finish
    text = "\n".join(drawn)
    for expected in ("FAIL: 1 of 4 comparisons outside tolerance", "Clinic (A) \u2013 \u00e9t\u00e9",
                     "Measurements without a baseline (not compared)", "example_measurement.mcc#5",
                     "Monthly beam data check.", "Reviewed by (qualified medical physicist)", "+2.98 mm",
                     f"page {pages} of {pages}", "2026-12-01 09:30", report.DISCLAIMER):
        assert expected in text, expected
    for n, c in enumerate(comparisons, 1):
        assert f"{n}. {c.measured.describe()}" in text


def test_report_is_deterministic_for_a_given_time(example):
    comparisons, unpaired = example
    info = ReportInfo(created=WHEN)
    assert comparison_report(comparisons[:1], unpaired, info) == comparison_report(comparisons[:1], unpaired, info)


def test_report_lists_local_tolerance_changes(drawn):
    tolerances = (ToleranceSet().with_override("profile:fff", "ip_separation", 3.5)
                  .with_override("pdd:electron", "r50", None))
    comparisons, _ = example_pairs(ComparisonOptions(tolerances=tolerances))
    c = comparisons[0]
    ip = next(r for r in c.rows if r.key == "ip_separation")
    assert ip.status == "pass" and ip.tolerance.source.endswith("[changed locally]")
    assert c.verdict == "fail"  # the X60 width is still 2.6 mm wider
    assert all(r.tolerance is None for r in comparisons[3].rows if r.key == "r50")
    check_pdf(comparison_report(comparisons, info=ReportInfo(created=WHEN)))
    text = "\n".join(drawn)
    assert ("Changed locally: Separation of the inflection points (field size), FFF photon profiles (AERB un-flat "
            "beam): \u00b13.5 mm (was \u00b12 mm); R50, electron depth doses: removed (was \u00b14 %)") in " ".join(
        text.split())


def test_report_of_an_incomplete_comparison(example, drawn):
    comparisons, _ = example
    failing, good = comparisons[:2]
    c = compare(good.reference, cut(good.measured, hi=60.0))
    assert (good.verdict, c.verdict) == ("pass", "incomplete") and findings(c) == [c.missing] and not findings(good)
    assert [r[-1] for r in summary_rows([good, c])] == [Badge("pass", "pass"), Badge("warn", "INCOMPLETE")]
    assert overall_verdict([good]) == ("pass", "PASS: the comparison is within tolerance")
    assert overall_verdict([good, good], 1) == ("pass", "PASS: all 2 comparisons within tolerance; 1 scan not compared")
    assert overall_verdict([c], 3) == ("warn", "INCOMPLETE: a parameter could not be evaluated; 3 scans not compared")
    assert overall_verdict([failing]) == ("fail", "FAIL: the comparison is outside tolerance")
    assert overall_verdict([failing, c]) == ("fail", "FAIL: 1 of 2 comparisons outside tolerance, 1 incomplete")
    check_pdf(comparison_report([good, c], info=ReportInfo(created=WHEN)))
    text = " ".join(" ".join(drawn).split())
    assert "INCOMPLETE: in 1 of 2 comparisons a parameter could not be evaluated" in text
    assert "No value in the measurement for: Separation of IPL and IPR" in text and "PASS: all" not in text


def test_logo_is_placed_on_the_first_page(example, drawn):
    comparisons, _ = example
    logo = comparison_png(comparisons[1], dpi=40)
    data = comparison_report(comparisons[:1], info=ReportInfo(logo=logo, created=WHEN))
    assert check_pdf(data) >= 2 and b"/Subtype /Image" in data
    # a file that is not an image does not stop the report
    data = comparison_report(comparisons[:1], info=ReportInfo(logo=b"not an image", created=WHEN))
    assert check_pdf(data) >= 2 and b"/Subtype /Image" not in data
    assert any("the logo could not be read" in t for t in drawn)


def test_analysis_report(drawn):
    scans = read_file(EXAMPLES / "example_measurement.mcc").scans
    analyses = [analyze_profile(s) if s.curve.is_profile else analyze_depth_dose(s) for s in scans]
    data = analysis_report(analyses, ReportInfo(title="Beam data analysis", created=WHEN))
    assert check_pdf(data) >= 2 and b"/Title (Beam data analysis)" in data
    text = "\n".join(drawn)
    for a in analyses:
        assert a.scan.describe() in text
    assert "AERB acceptance limits" in text and "R50" in text


def test_empty_comparison_report_says_so(drawn):
    _, unpaired = example_pairs()
    check_pdf(comparison_report([], unpaired, ReportInfo(created=WHEN)))
    assert "No measurement could be paired with a baseline" in drawn


# -- figures -----------------------------------------------------------------------------------------------------
def test_figures(example):
    comparisons, _ = example
    for theme in (LIGHT, DARK):
        png = comparison_png(comparisons[0], theme, dpi=60)
        assert png.startswith(PNG)
        width, height = np.frombuffer(png[16:24], ">u4")
        assert (width, height) == (round(180 / 25.4 * 60), round(125 / 25.4 * 60))
    assert analysis_png(comparisons[3].measured_analysis, dpi=60).startswith(PNG)


def test_figure_data(example):
    comparisons, _ = example
    pc = pair_curves(comparisons[0])
    assert pc.profile and pc.norm_label == "CAX" and pc.x_label == "Position (mm)"
    assert pc.measured_on_x.shape == pc.gamma.shape == pc.dose_difference.shape == pc.x.shape
    np.testing.assert_allclose(pc.dose_difference, comparisons[0].gamma.dose_difference, equal_nan=True)
    assert pc.failing.sum() == 0 and np.nanmax(pc.gamma) < 1.0
    pdd = pair_curves(comparisons[2])
    assert not pdd.profile and pdd.norm_label == "Dmax" and pdd.x_label == "Depth (mm)"

    marks = {m.label.split()[0]: m for m in key_points(comparisons[0].measured_analysis)}
    assert set(marks) == {"IPL", "IPR"}
    assert marks["IPR"].x - marks["IPL"].x == pytest.approx(comparisons[0].measured_analysis.get("ip_separation"))
    electron = {m.label.split()[0]: m for m in key_points(comparisons[3].measured_analysis)}
    assert set(electron) == {"dmax", "R50", "Rp"} and electron["R50"].y == 50.0 and electron["Rp"].y == 0.0


# -- command line and downloads ----------------------------------------------------------------------------------
def test_cli_writes_pdf_reports(tmp_path, capsys):
    out = tmp_path / "compare.pdf"
    args = ["compare", "-r", str(EXAMPLES / "example_baseline.mcc"), "-m", str(EXAMPLES / "example_measurement.mcc"),
            "-q", "--pdf", str(out), "--institution", "Clinic", "--measured-by", "A. Physicist"]
    assert main(args) == 2  # one measured scan has no baseline in the example
    assert check_pdf(out.read_bytes()) >= 5 and b"/Author (Clinic)" in out.read_bytes()
    out2 = tmp_path / "analysis.pdf"
    assert main(["analyze", str(EXAMPLES / "example_measurement.mcc"), "-q", "--pdf", str(out2)]) == 0
    assert b"/Title (Beam data analysis)" in out2.read_bytes()


def test_csv_texts_are_the_files(example, tmp_path):
    comparisons, _ = example
    write_comparison_csv(comparisons, tmp_path / "c.csv")
    assert (tmp_path / "c.csv").read_bytes() == comparison_csv(comparisons).encode("utf-8")
    write_gamma_curve_csv(comparisons[0], tmp_path / "g.csv")
    assert (tmp_path / "g.csv").read_bytes() == gamma_curve_csv(comparisons[0]).encode("utf-8")
    analyses = [c.measured_analysis for c in comparisons]
    write_analysis_csv(analyses, tmp_path / "a.csv")
    assert (tmp_path / "a.csv").read_bytes() == analysis_csv(analyses).encode("utf-8")
    lines = comparison_csv(comparisons).splitlines()
    assert len(lines) > 20 and "gamma_pass_rate" in comparison_csv(comparisons)
